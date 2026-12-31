"""Reject missing, malformed and numerically different output of the programs for force constants."""

from decimal import Decimal
from pathlib import Path
import sys
import tempfile
import unittest

import oracle
import phonon_text
import validate_q2r as q2r


CELL = "   1   1   1  {:18.11E}\n"
HEADER = "\n     Program Q2R v.7.6 starts on 31Dec2026\n\n     1024 " + phonon_text.HEADER
CLOCK = "\n     Q2R          :      0.01s CPU      0.02s WALL\n\n\n   This run was terminated on:   0: 0: 0\n\n"
FOOTER = CLOCK + phonon_text.RULER + phonon_text.FOOTER


def run(value=0.125, charge="      1.5000000", stdout="  nqs=            1\n", status=0):
    """The observation of a run with one force constant and one effective charge."""
    crystal = " T   1.2500000000000000     \n" + charge + 2 * "      0.0000000" + "\n"
    return dict(exit=status, files={"stdout": stdout, "crystal.fc": crystal + CELL.format(value)})


class TextComparison(unittest.TestCase):
    def test_numbers_are_separated_from_text_and_from_each_other(self):
        text, numbers = phonon_text.split(" q= -12.5000-1000.2500 alas.444.fc 3 1.5E-02")
        self.assertEqual([number.value for number in numbers], [Decimal(x) for x in ("-12.5", "-1000.25", "0.015")])
        self.assertEqual([number.unit for number in numbers], [Decimal(x) for x in ("1E-4", "1E-4", "0.001")])
        self.assertEqual(text, " q=<12:4:0><22:4:0> alas.444.fc 3<44:1:3>")
        # Tags of XML files contain points.
        self.assertEqual(phonon_text.split("<PHI.1.2>"), ("<PHI.1.2>", []))

    def test_a_list_directed_number_has_the_form_of_its_magnitude(self):
        def form(*numbers):
            return phonon_text.split("  " + "  ".join(numbers))[0]
        small, large = " 9.4853179329310630E-002", "0.49209690776124582     "
        for number in (large, " 0.0000000000000000     ", " 12.500000000000000     ", "-1.2500000000000000     "):
            self.assertEqual(form(small, small), "<26:listed><52:listed>")
            self.assertEqual(form(number, small), form(small, small), number)
            self.assertEqual(form(small, number), form(small, small), number)
        # The wrong form for the magnitude, a digit less, another column and a missing blank.
        for number in ("0.04853179329310630     ", " 4.9209690776124582E-001", " 0.4920969077612458     ",
                       " 9.485317932931063E-0002", "0.49209690776124582    ", " " + small):
            self.assertNotEqual(form(small, number), form(small, small), number)
        self.assertEqual(phonon_text.split(" 0.1250000     x")[0], "<10:7:0>     x")

    def test_the_messages_of_the_environment_are_removed(self):
        for body, rest in (("\n  text\n", ""), ("", "\n  a citation\n")):
            self.assertEqual(phonon_text.messages(HEADER + body + FOOTER + rest, "Q2R"), body + rest)
        self.assertEqual(phonon_text.messages(HEADER + "\n %%%\n", "Q2R"), "\n %%%\n")
        with self.assertRaises(ValueError):
            phonon_text.messages("Segmentation fault\n", "Q2R")

    def test_the_allowance_is_one_printed_unit_and_the_noise(self):
        rule = phonon_text.nearby("1.0e-14")
        for left, right, passed in (
            ("1.00000000000E+00", "9.99999999990E-01", True),
            ("1.00000000000E+00", "1.00000000002E+00", False),
            ("1.00000000000E-18", "9.00000000000E-15", True),
            ("0.00000000000E+00", "9.00000000000E-15", True),
            ("0.00000000000E+00", "1.00000000000E-13", False),
            ("-0.0000000", "0.0000000", True),
            ("0.1000000", "0.1000002", False),
        ):
            for pair in ((left, right), (right, left)):
                self.assertIs(rule(*map(phonon_text.Printed.read, pair)), passed, pair)

    def test_every_kind_of_difference_fails(self):
        def failed(right):
            row = phonon_text.compare_runs(["alas"], [run()], [right], q2r.judge)
            self.assertEqual(row["cases"], 1)
            return row["failed_cases"], row["results"][0]["first_difference"].get("field")

        self.assertEqual(failed(run()), (0, None))
        self.assertEqual(failed(run(0.125 + 2.0e-13)), (0, None))
        self.assertEqual(failed(run(0.125 + 2.0e-11)), (1, "force_constants"))
        self.assertEqual(failed(run(charge="      1.5000001")), (0, None))
        self.assertEqual(failed(run(charge="      1.5000003")), (1, "charges"))
        self.assertEqual(failed(run(charge="       1.500000")), (1, "text"))
        self.assertEqual(failed(run(stdout="  nqs=            2\n")), (1, "text"))
        self.assertEqual(failed(run(stdout="")), (1, "lines"))
        self.assertEqual(failed(run(status=1)), (1, "exit"))
        self.assertEqual(failed(dict(exit=0, files={"stdout": ""})), (1, "files"))

    def test_an_undefined_reference_is_not_accepted(self):
        for value in ("NaN", 18 * "*"):
            left = run()
            left["files"]["crystal.fc"] += f"   1   1   1  {value:>18}\n"
            with self.assertRaises(ValueError):
                phonon_text.compare_runs(["alas"], [left], [left], q2r.judge)


class ForceConstants(unittest.TestCase):
    def test_a_small_sum_of_imaginary_parts_equals_the_message_of_success(self):
        def failed(*texts):
            sides = [run(stdout=f"\n      {text}\n") for text in texts]
            return phonon_text.compare_runs(["alas"], sides[:1], sides[1:], q2r.judge)["failed_cases"]

        self.assertEqual(failed(q2r.SUCCESS, q2r.WARNING + "1.500000E-12"), 0)
        self.assertEqual(failed(q2r.WARNING + "4.344657E-06", q2r.WARNING + "4.344658E-06"), 0)
        self.assertEqual(failed(q2r.SUCCESS, q2r.WARNING + "2.500000E-12"), 1)

    def test_lines_and_tags_select_the_rule(self):
        for name, tag, line, kind in (
            ("stdout", "", "  alpha Ewald:    2.8098", "exact"),
            ("stdout", "", "  Norm of the difference between old and new effective charges: 0.5", "charges"),
            ("crystal.fc", "", CELL.format(-0.5).rstrip("\n"), "force_constants"),
            ("crystal.fc", "", "  2    2  2 10.5000000  0.0000000  0.0000000", "exact"),
            ("crystal.fc", "", "      1.5000000     -0.0000000      0.0000000", "charges"),
            ("crystal.fc.xml", "IFC_LR", "  1.0E+00", "force_constants"),
            ("crystal.fc.xml", "Z_AT_.2", "  1.0E+00", "charges"),
            ("crystal.fc.xml", "AT", "  1.0E+00", "exact"),
        ):
            self.assertEqual(q2r.kind(name, tag, line), kind, line)

    def test_a_run_returns_its_messages_and_new_files(self):
        script = ("import pathlib, sys\n"
                  "text = pathlib.Path(sys.argv[2]).read_text() if sys.argv[1:] else sys.stdin.read()\n"
                  "pathlib.Path('crystal.fc').write_text(text.upper())\n"
                  "print(sorted(p.name for p in pathlib.Path('elph_dir').glob('*')))\n")
        files = {"q2r.in": b"&input /\n", "a2Fq2r.51.1": b"1.0\n"}
        for name in ("al", "alas"):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                work = Path(folder) / "work"
                work.mkdir()
                for filename, data in files.items():
                    (work / filename).write_bytes(data)
                program = Path(folder) / "program"
                program.write_text(f"#!{sys.executable}\n{script}")
                program.chmod(0o700)
                found = q2r.execute(name, program, False, work, files, None)
                self.assertEqual(found, dict(exit=0, files={"stdout": "['a2Fq2r.51.1']\n",
                                                            "crystal.fc": "&INPUT /\n"}))

    def test_the_input_names_the_files_when_the_grid_is_missing(self):
        lines = q2r.CASES["alas_one_dim"].command.splitlines()
        self.assertEqual(lines, ["&input", "fildyn='alas.dyn', flfrc='crystal.fc', zasr='one-dim'", "/",
                                 "1 1 1", "1", "alas.dyn1"])
        self.assertIn("fildyn='alas.dyn.xml'", q2r.CASES["alas_xml"].command)

    def test_every_case_needs_all_its_values_from_both_references(self):
        def evidence():
            results = [dict(case=name, exit=case.exit, files=["stdout"],
                            measurements=dict(lines=1, text=9, force_constants=case.constants,
                                              imaginary=(1 + case.sigmas) * (not case.exit)))
                       for name, case in q2r.CASES.items()]
            builds = {opt: dict(q2r="a") for opt in ("O0", "O3")}
            return dict(cases=len(q2r.CASES), reference_builds=builds, comparisons=[dict(results=results)])

        self.assertEqual(q2r.CASES["bn_long_range"].constants, 2 * 36 * 64)
        self.assertEqual(q2r.CASES["al_linewidth"].constants, 11 * 9 * 64)
        self.assertTrue(q2r.coverage(evidence()))
        changes = [
            lambda report: report["reference_builds"].pop("O3"),
            lambda report: report["reference_builds"]["O0"].pop("q2r"),
            lambda report: report["comparisons"][0]["results"].pop(),
            lambda report: report["comparisons"][0]["results"][0]["measurements"].update(force_constants=1),
            lambda report: report["comparisons"][0]["results"][0]["measurements"].update(lines=0),
            lambda report: report["comparisons"][0]["results"][0].update(exit=1),
        ]
        for change in changes:
            report = evidence()
            change(report)
            self.assertFalse(q2r.coverage(report))


if __name__ == "__main__":
    oracle.cli(unittest.main, "q2r comparison")
