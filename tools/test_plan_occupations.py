"""Exercise the occupation adapter with synthetic maps and the pinned planner."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import plan_occupations as occupations


class OccupationPlan(unittest.TestCase):
    def setUp(self):
        self.mapped = {}

        def entry(source, owners, *routines):
            self.mapped[source] = dict(rust_paths=owners, translated_routines=routines,
                                       source_blob="blob-" + source)

        for name in ("wgauss", "w0gauss", "w1gauss"):
            routines = (name, "w2gauss") if name == "w0gauss" else (name,)
            entry(f"Modules/{name}.f90", ["src/smearing.rs"], *routines)
        entry("PW/src/sumkg.f90", ["src/pw/sumkg.rs"], "sumkg", "sumkg1", "sumkg2")
        for name in ("iweights", "weights"):
            entry(f"PW/src/{name}.f90", ["src/pw/iweights.rs"], name, name + "_only")
        entry("PW/src/efermig.f90", ["src/pw/efermig.rs"], "efermig")
        entry("PW/src/gweights.f90", ["src/pw/gweights.rs"], "gweights_only", "gweights", "gweights_mix")
        entry("epw.f90", ["src/epw/utilities.rs"], "dos_ef_seq", "fermi_dirac")
        entry("elphon.f90", ["src/ph/mod.rs", "src/epw/utilities.rs"], "dos_ef")
        entry("d2mxc.f90", ["src/ph/mod.rs"], "d2mxc")
        for replacement in (
            patch.object(occupations.port_status, "read_map", return_value=({}, self.mapped, 0, set())),
            patch.object(occupations.oracle, "source_hashes", side_effect=lambda paths: dict.fromkeys(paths, "hash")),
            patch.object(occupations.oracle, "PROBES", {"fermi": (), "smearing": (), "iweights": ()}),
        ):
            replacement.start()
            self.addCleanup(replacement.stop)

    def test_shared_kernel_reaches_every_group_once(self):
        result = occupations.plan(["Modules/w0gauss.f90"])
        self.assertEqual(result, occupations.plan())
        self.assertTrue(result["planning_only"])
        self.assertEqual(result["waves"], [["smearing"], ["epw", "sumkg"],
                                           ["efermig", "iweights", "ph_dos_ef"], ["gweights"]])
        self.assertEqual(result["suggested_cases"], ["fermi", "iweights", "smearing"])
        self.assertEqual(len(result["groups"]["smearing"]["sources"]), 3)
        self.assertTrue(all("keys" not in group for group in result["groups"].values()))

    def test_integer_weight_owner_and_spin_dependency(self):
        for path in ("PW/src/iweights.f90", "PW/src/weights.f90", "src/pw/iweights.rs"):
            result = occupations.plan([path])
            self.assertEqual(result["waves"], [["iweights"]])
            self.assertEqual(result["suggested_cases"], ["iweights"])
        self.assertIn("iweights", occupations.plan(["src/pw/sumkg.rs"])["groups"])

    def test_leaf_and_mixed_changes(self):
        result = occupations.plan(["src/epw/utilities.rs"])
        self.assertEqual(result["waves"], [["epw"], ["ph_dos_ef"]])
        self.assertEqual(result["suggested_cases"], ["smearing"])
        self.assertEqual(result["groups"]["ph_dos_ef"]["sources"], {"elphon.f90": "blob-elphon.f90"})
        self.assertEqual(result["groups"]["epw"]["outputs"], {"src/epw/utilities.rs": "hash"})
        result = occupations.plan(["src/pw/efermig.rs"])
        self.assertEqual(result["waves"], [["efermig"], ["gweights"]])
        self.assertEqual(result["suggested_cases"], ["fermi", "smearing"])
        out = io.StringIO()
        with redirect_stdout(out):
            occupations.main(["--changed", "src/ph/mod.rs", "--changed", "PW/src/gweights.f90"])
        self.assertEqual(set(json.loads(out.getvalue())["groups"]), {"ph_dos_ef", "gweights"})

    def test_reject_unknown_or_ambiguous_scope(self):
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            occupations.main(["--changed", "epw.f90", "--changed", "d2mxc.f90"])
        self.mapped["other.f90"] = self.mapped["epw.f90"]
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            occupations.plan()
        del self.mapped["PW/src/efermig.f90"]
        with self.assertRaisesRegex(ValueError, "efermig"):
            occupations.plan()


class PlaneWavePlan(unittest.TestCase):
    def test_fft_changes_reach_both_hamiltonian_entry_points(self):
        plan = occupations.plan(["FFTXlib/src/fft_scalar.FFTW.f90", "src/pw/fft_wave.rs"], scope="pw-action")
        self.assertEqual(plan["waves"], [["wave"], ["hamiltonian"]])
        self.assertEqual(plan["suggested_cases"], ["pw_action"])
        self.assertEqual(len(plan["source_paths"]), len(set(plan["source_paths"])))
        self.assertIn("PW/src/vloc_psi_acc.f90", plan["source_paths"])
        self.assertIn("PW/src/h_psi.f90", plan["source_paths"])

    def test_joint_reciprocal_owner_and_independent_geometry(self):
        plan = occupations.plan(["src/pw/fft_types.rs", "PW/src/kpoint_grid.f90"], scope="pw-action")
        self.assertEqual(plan["waves"], [["geometry", "reciprocal"], ["wave"], ["hamiltonian"]])
        self.assertIn("Modules/recvec_subs.f90", plan["source_paths"])
        self.assertEqual(plan["suggested_cases"], ["pw_action", "pw_geometry"])
        with self.assertRaises(ValueError):
            occupations.plan(["src/pw/geometry.rs", "src/pw/not_mapped.rs"], scope="pw-action")

    def test_electronic_state_changes_reach_only_dependent_checks(self):
        plan = occupations.plan(["src/lapack/cholesky.rs", "PW/src/init_us_2.f90"], scope="electrons")
        self.assertEqual(plan["suggested_cases"],
                         ["cholesky", "davidson", "electrons", "projectors", "scf", "w90_interpolation"])
        self.assertEqual(plan["waves"][-1], ["scf"])
        self.assertNotIn("rho", plan["groups"])
        self.assertIn("PW/src/mix_rho.f90", plan["source_paths"])
        self.assertEqual(occupations.plan(["src/pw/mix.rs"], scope="electrons")["suggested_cases"], ["scf"])

    def test_density_wave_and_hamiltonian_share_the_fft_change(self):
        plan = occupations.plan(["FFTXlib/src/fft_scalar.FFTW.f90"], scope="electrons")
        self.assertEqual(plan["suggested_cases"], ["electrons", "pw_action", "scf"])
        self.assertIn("rho", plan["groups"])
        self.assertIn("hamiltonian", plan["groups"])
        self.assertEqual(plan["waves"][0], ["wave"])


class CrystalPlan(unittest.TestCase):
    def test_paw_and_radial_changes_reach_their_callers(self):
        plan = occupations.plan(["src/pw/paw_onecenter.rs"], scope="crystal")
        self.assertEqual(plan, occupations.plan(["upflib/paw_variables.f90"], scope="crystal"))
        self.assertEqual(plan["waves"][:3], [["paw"], ["mix"], ["scf"]])
        self.assertEqual(plan["suggested_cases"], ["crystal", "paw", "scf"])
        for path in ("src/upf/radial.rs", "Modules/radial_gradients.f90"):
            shared = occupations.plan([path], scope="crystal")
            self.assertTrue({"crystal", "paw", "ld1"} <= set(shared["suggested_cases"]))
        self.assertIn("upfconv", occupations.plan(["upflib/radial_grids.f90"], scope="crystal")["suggested_cases"])

    def test_indefinite_solve_reaches_mixing_and_forces(self):
        plan = occupations.plan(["src/lapack/indefinite.rs"], scope="crystal")
        self.assertEqual(plan["waves"][:3], [["factor"], ["mix"], ["scf"]])
        self.assertEqual(set(plan["waves"][3]), {"forces", "density_file"})
        self.assertEqual(set(plan["waves"][4]), {"dos", "relax", "stress"})
        self.assertEqual(plan["suggested_cases"], ["crystal", "indefinite", "ld1", "scf", "structured_refine"])
        self.assertIn("PW/src/force_corr.f90", plan["source_paths"])

    def test_shared_input_and_subspace_owners(self):
        for path in ("src/xc/wrapper_gga.rs", "src/pw/read_namelists_module.rs"):
            self.assertIn("ld1", occupations.plan([path], scope="crystal")["suggested_cases"])
        selected = occupations.plan(["Modules/read_namelists.f90", "src/lapack/unitary.rs"], scope="crystal")
        self.assertTrue({"crystal","scf","ibrav2cell","pwi2xsf","reduction_q","davidson","w90_interpolation","upfconv"}
                        <= set(selected["suggested_cases"]))
        self.assertEqual(len(selected["source_paths"]),len(set(selected["source_paths"])))
        self.assertIn("PW/src/non_scf.f90", selected["source_paths"])

    def test_force_change_does_not_repeat_unrelated_linear_algebra(self):
        selected = occupations.plan(["PW/src/force_us.f90"], scope="crystal")
        self.assertEqual(selected["suggested_cases"],["crystal"])
        self.assertEqual(set(selected["groups"]), {"forces", "relax", "stress"})

    def test_metal_and_restart_paths(self):
        selected = occupations.plan(["PW/src/efermig.f90"], scope="crystal")
        self.assertTrue({"gweights", "forces", "stress", "density_file", "dos"} <= set(selected["groups"]))
        self.assertIn("fermi", selected["suggested_cases"])
        selected = occupations.plan(["src/pw/io_base.rs"], scope="crystal")
        self.assertEqual(selected["suggested_cases"], ["crystal"])
        self.assertEqual(selected["waves"], [["density_file"], ["dos"]])
        self.assertEqual(set(selected["source_paths"]), {"Modules/io_base.f90", "PP/src/dosg.f90"})
