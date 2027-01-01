"""Protocol and completeness checks for the collinear and ionic PW runs."""

import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import pw_lsda
import pw_relax
from validate_crystal import band_blocks


class CollinearChecks(unittest.TestCase):
    def test_xml_joins_channels_per_k_and_pw_separates_the_two_blocks(self):
        root = ElementTree.fromstring(
            """<output><magnetization><lsda>true</lsda><total>0.1</total>
            <absolute>0.2</absolute></magnetization>
            <band_structure><nbnd_up>1</nbnd_up><nbnd_dw>1</nbnd_dw><nks>2</nks>
            <ks_energies><npw>5</npw><k_point weight="0.25">0 0 0</k_point>
            <eigenvalues>1 2</eigenvalues><occupations>1 0</occupations></ks_energies>
            <ks_energies><npw>6</npw><k_point weight="0.75">0.1 0 0</k_point>
            <eigenvalues>3 4</eigenvalues><occupations>0 1</occupations></ks_energies>
            </band_structure></output>"""
        )
        row = pw_lsda.original(root, dict(rho=({}, {})), band_blocks)
        self.assertEqual([k[3][0] for k in row["bands"]], [2.0, 6.0, 4.0, 8.0])
        self.assertEqual([k[4][0] for k in row["bands"]], [0.25, 0.0, 0.0, 0.75])
        root.find("band_structure/nbnd_dw").text = "2"
        with self.assertRaises(ValueError):
            pw_lsda.original(root, dict(rho=({}, {})), band_blocks)

    def test_missing_magnetic_density_or_moment_is_a_failure(self):
        def parse(lines):
            return pw_lsda.candidate(lines, lambda s: dict(rest=s))

        header = "magnetization 0.5 0.6\n"
        coefficient = "rho_spin 0 0 0 0.125 0\n"
        for bad in [header, coefficient, header + coefficient * 2]:
            with self.assertRaises(ValueError):
                parse(bad)
        row = parse("grid 8 8 8\n" + header + coefficient)
        self.assertEqual(row["rest"], "grid 8 8 8")
        self.assertEqual(row["rho_spin"][(0, 0, 0)], (0.125, 0.0))


class IonicChecks(unittest.TestCase):
    def test_step_index_is_optional_but_must_be_ordered_if_present(self):
        schema = """<espresso><step><scf_conv><convergence_achieved>true</convergence_achieved>
            <n_scf_steps>4</n_scf_steps></scf_conv>
            <atomic_structure><atomic_positions><atom index="1">0 0 0</atom>
            <atom index="2">1 0 0</atom></atomic_positions></atomic_structure>
            <total_energy><etot>-1.25</etot></total_energy>
            <forces>0.2 0 0 -0.2 0 0</forces></step>
            <output><convergence_info><opt_conv><convergence_achieved>true</convergence_achieved>
            </opt_conv></convergence_info></output></espresso>"""
        root = ElementTree.fromstring(schema)
        root.insert(1, ElementTree.fromstring(schema).find("step"))
        output = "bfgs converged in 2 scf cycles and 1 bfgs steps\nJOB DONE."
        with patch.object(ElementTree, "parse", return_value=root):
            rows = pw_relax.original(Path("."), output)
            self.assertEqual(rows[0]["etot"], -2.5)
            self.assertEqual(rows[1]["force"][:3], [0.4, 0.0, 0.0])
            root.findall("step")[1].set("n_step", "1")
            with self.assertRaises(ValueError):
                pw_relax.original(Path("."), output)

    def test_relaxation_inputs_keep_the_cell_and_displace_one_atom(self):
        scf = b"calculation='scf'\nATOMIC_SPECIES\nSi 0.0 0.0 0.0\nSi 0.25 0.25 0.25\n"
        text = pw_relax.relax_input(scf, "si")
        self.assertIn(b"calculation='relax'", text)
        self.assertIn(b"&IONS\n  ion_dynamics='bfgs'\n/\nATOMIC_SPECIES", text)
        self.assertIn(b"Si 0.24 0.25 0.25", text)
        stress = scf.replace(b"'scf'", b"'scf', tstress=.true.")
        self.assertEqual(pw_relax.relax_input(stress, "gaas"), text.replace(b"0.24", b"0.25"))
        for bad in (scf.replace(b"0.25 0.25 0.25", b"0.5 0.5 0.5"), scf + b"ATOMIC_SPECIES\n"):
            with self.assertRaises(ValueError):
                pw_relax.relax_input(bad, "si")

    def test_every_coordinate_and_force_is_required_at_every_evaluation(self):
        rows = pw_relax.candidate(
            "ionic 1 7 -3.1\natom 1 0 0 0 0.1 0 0\natom 2 1 1 1 -0.1 0 0\n"
            "ionic 2 8 -3.2\natom 1 0.1 0 0 0 0 0\natom 2 0.9 1 1 0 0 0"
        )
        counts = Counter()

        def check(field, left, right):
            self.assertEqual(left, right)
            counts[field] += 1

        report = pw_relax.compare(rows, rows, check)
        self.assertTrue(pw_relax.coverage(report, counts))
        counts["relax_position"] -= 1
        self.assertFalse(pw_relax.coverage(report, counts))
        for bad in (rows[:1], [rows[0], rows[1] | dict(force=[])], [rows[0], rows[1] | dict(nscf=7)]):
            with self.assertRaises(ValueError):
                pw_relax.compare(rows, bad, check)
