"""Plan focused checks for occupations, the PW operator and serial electronic states."""

import argparse
import json
from collections import defaultdict

import oracle
import port_status
from port2rust_pin import core


# Rust owner, mapped declarations in scope, direct prerequisites, focused checks.
# A change to gweights.rs can affect both the fixed-energy and solver paths.
GROUPS = {
    "smearing": ("src/smearing.rs", ("wgauss", "w0gauss", "w1gauss", "w2gauss"),
                 (), ("smearing", "fermi")),
    "sumkg": ("src/pw/sumkg.rs", ("sumkg", "sumkg1", "sumkg2"), ("smearing",), ("fermi",)),
    # This Rust owner uses BandGrid and selected_spin from sumkg.rs.
    "iweights": ("src/pw/iweights.rs", ("iweights", "iweights_only", "weights", "weights_only"),
                 ("sumkg",), ("iweights",)),
    "efermig": ("src/pw/efermig.rs", ("efermig",), ("sumkg",), ("fermi",)),
    "gweights": ("src/pw/gweights.rs", ("gweights", "gweights_mix", "gweights_only"),
                 ("efermig", "sumkg", "smearing"), ("smearing", "fermi")),
    "epw": ("src/epw/utilities.rs", ("fermi_dirac", "dos_ef_seq"), ("smearing",), ("smearing",)),
    "ph_dos_ef": ("src/ph/mod.rs", ("dos_ef",), ("epw",), ("smearing",)),
}


# The reciprocal-vector and FFT descriptor code call each other. A change
# in either direction requires rebuilding the entire group.
ACTION = {
    "sort": ("src/sort.rs", ("hpsort_eps",), (), ("sort", "rgen")),
    "geometry": ("src/pw/geometry.rs", ("kpoint_grid", "cryst_to_cart"), (), ("pw_geometry",)),
    "fft_support": ("src/pw/fft_support.rs", ("good_fft_dimension", "allowed", "good_fft_order"),
                    (), ("pw_action",)),
    "reciprocal": (("src/pw/fft_types.rs", "src/pw/recvec_subs.rs", "src/pw/fft_ggen.rs"),
                   ("realspace_grid_init", "fft_stick_index", "ggen", "fft_set_nl"),
                   ("fft_support", "sort"), ("pw_action",)),
    "basis": ("src/pw/gk_sort.rs", ("gk_sort", "n_plane_waves"), ("sort",), ("pw_action",)),
    "index": ("src/pw/klist.rs", ("init_igk",), ("basis",), ("pw_action",)),
    "kinetic": ("src/pw/kinetic.rs", ("g2_kin",), ("basis",), ("pw_action",)),
    "wave": (("src/pw/fft_wave.rs", "src/pw/fft_helper_subroutines.rs", "src/pw/fft_scalar_FFTW.rs"),
             ("cfft3ds", "invfft_y", "fwfft_y", "fftx_c2psi_k",
                                    "fftx_psi2c_k", "wave_r2g", "wave_g2r"),
             ("reciprocal",), ("pw_action",)),
    "hamiltonian": ("src/pw/hamiltonian.rs", ("vloc_psi_k_acc", "h_psi_", "h_psi"),
                    ("geometry", "index", "kinetic", "wave"), ("pw_action",)),
}
# The integrated path owns its extra FFT entry points in the same group as
# the wave transforms. Keep a single owner even for shared original files.
def electronic_groups():
    groups = dict(ACTION)
    groups.update({name: GROUPS[name] for name in ("smearing", "sumkg", "iweights")})
    paths, procedures, depends, checks = groups["wave"]
    groups["wave"] = (paths, (*procedures, "cfft3d", "fftx_oned2threed", "fftx_threed2oned"), depends, checks)
    groups.update({
        "rho": ("src/pw/fft_rho.rs", ("rho_r2g_1spin", "rho_g2r_1spin"), ("wave",), ("electrons",)),
        "radial": (("src/pw/beta_mod.rs", "src/pw/vloc_mod.rs"),
                   ("init_tab_beta", "interp_beta", "init_tab_vloc", "interp_vloc", "vloc_of_g"),
                   (), ("projectors",)),
        "overlap": ("src/pw/becmod.rs", ("calbec_k", "calbec_bec_type"), (), ("projectors",)),
        "projectors": (("src/pw/nonlocal.rs", "src/pw/dfunct.rs", "src/pw/uspp_init.rs"),
                       ("struc_fact", "init_us_1", "newd_nous", "init_us_2", "init_us_2_acc",
                        "add_vuspsi", "add_vuspsi_k", "s_psi", "s_psi_"),
                       ("radial", "overlap"), ("projectors",)),
        "cholesky": ("src/lapack/cholesky.rs", ("ZPOTRF2",), (), ("cholesky",)),
        "reduced": (("src/lapack/hermitian.rs", "src/lapack/selected_eigen.rs"),
                    ("ZHEGV", "ZHEGVX", "ZHEEV", "ZHEEVX", "ZSTEQR", "ZSTEIN", "DSTEBZ"),
                    ("cholesky",), ("davidson", "w90_interpolation")),
        "davidson": ("src/pw/davidson.rs", ("cegterg", "g_psi", "MYDDOT_VECTOR_GPU", "laxlib_cdiaghg"),
                     ("reduced",), ("davidson",)),
        "electrons": ("src/pw/electrons.rs", ("setlocal", "usnldiag", "diag_bands_k", "get_rho_k",
                                              "sum_band_k", "e_band"),
                      ("rho", "hamiltonian", "projectors", "davidson", "iweights"), ("electrons",)),
        "mix": ("src/pw/mix.rs", ("mix_rho", "rho_ddot", "mix_type_AXPY"), ("electrons",), ("scf",)),
        "rgen": ("src/lattice/rgen.rs", ("rgen",), ("sort",), ("rgen",)),
        "scf": ("src/pw/self_consistency.rs", ("electrons_scf", "v_of_rho", "v_h", "v_xc",
                                                "ewald", "set_vrs", "delta_e", "delta_escf"),
                ("mix", "rgen"), ("scf",)),
    })
    return groups


def crystal_groups():
    """Extend the component plan through both standard input and the full PW comparison."""
    groups = electronic_groups()
    def extend(name, routines=(), depends=(), checks=()):
        output, original, predecessors, required = groups[name]
        groups[name] = (output, (*original, *routines), (*predecessors, *depends), (*required, *checks))

    groups.update({
        "mesh": ("src/upf/radial.rs", ("do_mesh", "hartree", "series"),
                 (), ("ld1", "upfconv", "upf")),
        "radial_gradient": ("src/upf/radial_gradients.rs", ("radial_gradient", "fit_pol"),
                            (), ("ld1",)),
        "paw": (("src/pw/paw_init.rs", "src/pw/paw_onecenter.rs", "src/pw/paw_symmetry.rs",
                 "src/pw/paw_variables.rs", "src/pw/d_matrix.rs", "src/pw/add_paw_to_deeq.rs"),
                ("PAW_init_onecenter", "PAW_potential", "PAW_ddot", "PAW_symmetrize_ddd",
                 "d_matrix", "add_paw_to_deeq"),
                ("mesh", "radial_gradient", "pbe", "symmetry"), ("paw", "crystal")),
        "namelists": ("src/pw/read_namelists_module.rs", ("read_namelists",), (),
                      ("crystal", "ibrav2cell", "pwi2xsf", "upfconv", "ld1")),
        "symmetry": (("src/pw/symm_base.rs", "src/pw/symme.rs"),
                     ("set_sym_bl", "find_sym", "irreducible_BZ", "sym_rho", "symvector"),
                     ("geometry", "reciprocal"), ("cubic_symmetry",)),
        "cards": ("src/pw/read_cards_module.rs", ("read_cards", "card_atomic_species",
                   "card_atomic_positions", "card_cell_parameters", "card_kpoints"),
                  ("namelists", "symmetry"), ("crystal",)),
        "atomic": ("src/pw/rhoat_mod.rs", ("init_tab_rhoat", "interp_rhoat", "atomic_rho_g", "potinit"),
                   ("radial", "rho"), ("crystal",)),
        "random": ("src/pw/random_numbers.rs", ("randy",), (), ("crystal",)),
        "factor": ("src/lapack/indefinite.rs", ("DSYTRF", "DSYTRI"), (),
                   ("indefinite", "structured_refine", "ld1")),
        "transforms": (("src/lapack/reflector.rs", "src/lapack/unitary.rs",
                        "src/lapack/block_reflector.rs", "src/lapack/reduction_q.rs"),
                       ("ZLARF", "ZUNG2L", "ZUNM2L", "ZUNGTR", "ZUNMTR", "ZUNGQL", "ZLARFB"),
                       (), ("reflector", "unitary", "unitary_panels", "reduction_q")),
        "pbe": (("src/xc/qe_drivers_gga.rs", "src/xc/wrapper_gga.rs", "src/pw/gradients.rs",
                 "src/xc/exch_gga.rs", "src/xc/corr_gga.rs"),
                ("pbex", "pbec", "gcxc", "xc_gcx", "xc_gcx_", "fft_gradient_g2r", "fft_graddot",
                 "gradcorr"), ("rho",), ("crystal", "ld1")),
        "forces": ("src/pw/forces.rs", ("force_lc", "force_us", "force_ew", "force_corr", "forces"),
                   ("scf", "atomic", "symmetry"), ("crystal",)),
    })
    for name in ("efermig", "gweights"):
        groups[name] = GROUPS[name]
    groups.update({
        "core": ("src/pw/rhoc_mod.rs", ("init_tab_rhc", "interp_rhc", "interp_drhc"),
                 ("radial",), ("crystal",)),
        "spin": ("src/pw/scf.rs", ("rhoz_or_updw",),
                 ("rho", "namelists", "index"), ("crystal",)),
        "density_file": ("src/pw/io_base.rs", ("write_rhog", "read_rhog"),
                         ("scf",), ("crystal",)),
        "dos": ("src/dosg.rs", ("dos_g",), ("density_file", "gweights"), ("crystal",)),
        "stress": ("src/pw/stress.rs", ("stress", "stres_loc", "stres_gradcorr", "stres_har",
                    "stres_ewa", "stres_knl", "stres_us", "stres_us_k", "stres_cc"),
                   ("forces", "pbe", "core"), ("crystal",)),
        "relax": (("src/pw/bfgs_module.rs", "src/pw/move_ions.rs", "src/pw/extrapolation.rs"),
                  ("bfgs", "init_bfgs", "reset_bfgs", "update_inverse_hessian",
                   "energy_wolfe_condition", "gradient_wolfe_condition", "compute_trust_radius",
                   "scnorm", "move_ions", "extrapolate_charge"),
                  ("forces", "atomic"), ("crystal",)),
    })
    extend("index", ("set_kup_and_kdw",))
    extend("namelists", ("set_occupations",), checks=("jdos_gaus",))
    extend("symmetry", ("copy_sym", "is_group", "mcm", "symmatrix", "checkallsym"))
    extend("atomic", ("set_rhoc",), ("core",))
    extend("rho", ("rho_g2r_Nspin", "rho_r2g_Nspin"))
    extend("radial", ("dvloc_of_g", "interp_dvloc"), ("mesh",))
    extend("projectors", ("gen_us_dj", "gen_us_dy", "gen_us_dj_base", "gen_us_dy_base", "dylmr2"))
    extend("forces", ("force_cc",))
    extend("reduced", ("ZHPEVX",), ("transforms",), ("w90_localisation",))
    extend("davidson", ("rotate_wfc_k",))
    extend("electrons", ("setup", "init_wfc", "rotate_wfc", "non_scf", "c_bands_nscf"),
           ("cards", "random", "spin", "gweights"))
    extend("mix", depends=("factor", "paw"))
    extend("scf", ("compute_magnetization",), ("pbe", "atomic"), ("crystal",))
    return groups


SCOPES = {"occupations": GROUPS, "pw-action": ACTION, "electrons": electronic_groups(),
          "crystal": crystal_groups()}


def project_for(scope, mapped):
    # Index the distributed map once. Each output group names the exact
    # subset of procedures in scope, including files with several owners.
    by_rust = defaultdict(list)
    for path, entry in mapped.items():
        for rust in entry["rust_paths"]:
            by_rust[rust].append(path)
    sources, groups = {}, []
    for name, (output, routines, depends, checks) in SCOPES[scope].items():
        owners = (output,) if isinstance(output, str) else output
        paths = dict.fromkeys(path for owner in owners for path in by_rust[owner])
        inputs, found = [], []
        for path in paths:
            entry = mapped[path]
            selected = [r for r in entry["translated_routines"] if r in routines]
            # Include state-only modules such as paw_variables in both directions.
            if selected or not entry["translated_routines"]:
                found.extend(selected)
                inputs.append(path)
                sources[path] = entry["source_blob"]
        if not core.case_coverage(routines, found)["complete"]:
            raise ValueError(f"missing or ambiguous {scope} mapping for {output}")
        if not set(checks).issubset(oracle.PROBES):
            raise ValueError(f"unregistered comparison for {name}")
        groups.append(dict(id=name, inputs=inputs, outputs=oracle.source_hashes(owners),
                           depends=depends, required=checks, configuration="serial-planning-only",
                           policy="no-verification"))
    return dict(sources=sources, groups=groups, rules={})


def plan(changed=None, *, scope="occupations", mapped=None):
    if mapped is None:
        mapped = port_status.read_map(oracle.PROJECT)[1]
    project = project_for(scope, mapped)
    selection = None if changed is None else {"paths": list(dict.fromkeys(changed))}
    result = core.plan(project, changed=selection)
    groups = {name: {key: row[key] for key in ("depends", "sources", "outputs", "required")}
              for name, row in result["groups"].items()}
    return dict(planning_only=True,
                scope=scope, source_paths=list(dict.fromkeys(path for item in groups.values()
                                                             for path in item["sources"])),
                limits="Selected serial callers only. Use the full suite for changes outside this graph.",
                waves=result["waves"], groups=groups,
                suggested_cases=sorted({case for group in groups.values() for case in group["required"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, default="occupations")
    parser.add_argument("--changed", action="append", metavar="PATH",
                        help="QE source or Rust path, repeat for multiple changes. Omit for the whole scope.")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(plan(args.changed, scope=args.scope), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
