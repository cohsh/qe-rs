"""Accept equivalent and reject missing or numerically different results of whole interpolations."""

import math
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import oracle
import phonon_text
from test_dynmat import fixed, mode_lines
import validate_interpolation as interpolation
import validate_phonon as phonon


UNITS = dict(amu_ry=900.0, ry_to_thz=3000.0)
MODES = 3 * phonon.NAT
SQUARE = 4.0e4  # squared frequency of all modes in 1/cm^2


def run(name="si_c2h", *, constant=0.25, tensor=13.5, charge=1.5, square=SQUARE, path=0.5, status=0):
    """The files of a crystal whose numbers of one kind are all equal."""
    case = interpolation.CASES[name]
    row = [math.sqrt(square)] * MODES
    points = range(interpolation.POINTS)
    tensors = [] if case.metal else [fixed([tensor] * 3, 24, 12)] * 3 + [fixed([charge] * 3, 15, 7)] * 3 * phonon.NAT
    constants = [f"   1   1   1  {constant:18.11E}"] * MODES**2 * case.cells
    files = {
        "crystal.fc": ["  1    2  2 10.2000000  0.0000000  0.0000000", *tensors, *constants],
        "matdyn.freq": [f" &plot nbnd={MODES:4}, nks={len(points):4} /",
                        *(10 * " " + fixed([0.5, 0.0, 0.0], 10, 6) + "\n" + fixed(row, 10, 4) for _ in points)],
        "matdyn.freq.gp": [f"{path:10.6f}   " + fixed(row, 10, 4) for _ in points],
        "matdyn.modes": [line for _ in points for line in mode_lines(" q = ", row, [[1.0] * MODES] * MODES)],
    }
    return dict(exit=status, files={key: "\n".join(lines) for key, lines in files.items()})


def compare(*sides, name="si_c2h"):
    return interpolation.compare([name], sides[:1], sides[1:], UNITS)["results"][0]


class Acceptance(unittest.TestCase):
    def failed(self, name="si_c2h", **changes):
        """The kind of the first failure. The change of the reference must fail in the same way."""
        fields = [compare(*pair, name=name)["first_difference"].get("field")
                  for pair in ((run(name), run(name, **changes)), (run(name, **changes), run(name)))]
        self.assertEqual(*fields)
        return fields[0]

    def test_each_kind_has_its_own_bound(self):
        constant = math.sqrt(2.0) * 3.0e-6 + 1.0e-5
        square = 6 * (math.sqrt(8.0) * constant + 1.0e-5) / (28.0855 * 900.0) * (3000.0 / 0.0299792458) ** 2
        for key, value, bound, field in (
            ("constant", 0.25, constant, "file_matrices"),
            ("tensor", 13.5, 1.0e-5, "file_tensors"),
            ("charge", 1.5, 2.0e-5, "charges"),
            ("square", SQUARE, square, "w2"),
            # The length of the path has six decimals. Only the last one may differ.
            ("path", 0.5, 1.6e-6, "file_geometry"),
        ):
            for sign in (-1.0, 1.0):
                self.assertIsNone(self.failed(**{key: value + 0.9 * sign * bound}), key)
                self.assertEqual(self.failed(**{key: value + 1.2 * sign * bound}), field, key)

    def test_a_metal_has_no_long_range_part(self):
        constant = math.sqrt(2.0) * 3.0e-6
        self.assertIsNone(self.failed("al2_sym", constant=0.25 + 0.9 * constant))
        self.assertEqual(self.failed("al2_sym", constant=0.25 + 1.2 * constant), "file_matrices")

    def test_the_status_and_the_files_are_exact(self):
        self.assertEqual(self.failed(status=1), "exit")
        left, right = run(), run()
        del right["files"]["matdyn.freq.gp"]
        self.assertEqual(compare(left, right)["first_difference"]["field"], "files")
        right = run()
        right["files"]["matdyn.modes"] = right["files"]["matdyn.modes"].replace("freq (    1)", "freq (    2)")
        self.assertEqual(compare(left, right)["first_difference"]["field"], "text")

    def test_the_representations_are_exact_but_not_the_marks(self):
        def groups(mark, number):
            found = run("al2_sym")
            found["files"]["matdyn.freq.rap"] = (" &plot_rap nbnd_rap=   6, nks_rap=   1 /\n"
                                                 f"            0.500000  0.000000  0.000000     {mark}\n"
                                                 f"         1         1{number:10}\n")
            return found

        for mark, number, field in (("F", 2, None), ("T", 3, "text")):
            row = compare(groups("T", 2), groups(mark, number), name="al2_sym")
            self.assertEqual(row["first_difference"].get("field"), field)

    def test_the_rule_follows_from_the_line_or_the_tag(self):
        for name, tag, line, kind in (
            ("crystal.fc", "", "   2   1   2  -1.25000000000E-01", "file_matrices"),
            ("crystal.fc", "", fixed([13.5, 0.0, 0.0], 24, 12), "file_tensors"),
            ("crystal.fc", "", fixed([1.5, 0.0, 0.0], 15, 7), "charges"),
            ("crystal.fc", "", "    1    1      0.0000000000      0.0000000000      0.2500000000", "file_geometry"),
            ("crystal.fc.xml", "IFC.1.1.1.1.1.1.1", "  1.0E+00", "file_matrices"),
            ("crystal.fc.xml", "EPSILON", "  1.0E+00", "file_tensors"),
            ("crystal.fc.xml", "Z_AT_.1", "  1.0E+00", "charges"),
            ("crystal.fc.xml", "AT", "  1.0E+00", "file_geometry"),
            ("matdyn.freq.rap", "", fixed([0.5, 0.0, 0.0], 10, 6), "file_geometry"),
        ):
            self.assertEqual(interpolation.kind(name, tag, line), kind, line)


class Runs(unittest.TestCase):
    def test_every_crystal_needs_all_its_values(self):
        def covered(change=lambda report: None):
            results = [compare(run(name), run(name), name=name) for name in interpolation.CASES]
            builds = {opt: dict(ph="a", q2r="b", matdyn="c") for opt in ("O0", "O3")}
            report = dict(cases=len(results), reference_builds=builds, comparisons=[dict(results=results)])
            change(report)
            return interpolation.coverage(report)

        self.assertEqual(interpolation.expected_counts(interpolation.CASES["mgo_sym"]),
                         dict(file_matrices=288, w2=120, file_tensors=9, charges=18))
        self.assertTrue(covered())
        self.assertFalse(covered(lambda report: report["reference_builds"]["O3"].pop("matdyn")))
        self.assertFalse(covered(lambda report: report["comparisons"][0]["results"].pop()))
        for field in ("file_matrices", "w2", "file_tensors", "charges"):
            self.assertFalse(covered(
                lambda report: report["comparisons"][0]["results"][1]["measurements"].update({field: 1})), field)

    def test_the_inputs_differ_in_the_grid_the_format_and_the_threshold(self):
        with mock.patch.object(phonon, "with_ground_state", lambda source, report, inputs: {
                name: {"crystal.in": sample.encode(), "ph.in": text} for name, (sample, text) in inputs.items()}):
            samples = interpolation.input_files("source", {})
        self.assertEqual({name: files["crystal.in"].decode() for name, files in samples.items()},
                         dict(si_c2h="si-c2h", mgo_sym="mgo-sym", al2_sym="al2-sym"))
        for name, texts in dict(
            si_c2h=("nq1=2, nq2=2, nq3=2", "fildyn='dyn'", "tr2_ph=1.0d-14", "flfrc='crystal.fc'"),
            mgo_sym=("nq1=2, nq2=2, nq3=2", "fildyn='dyn'", "tr2_ph=1.0d-18", "flfrc='crystal.fc'"),
            al2_sym=("nq1=1, nq2=2, nq3=2", "fildyn='dyn.xml'", "tr2_ph=1.0d-14", "flfrc='crystal.fc.xml'"),
        ).items():
            files = samples[name]
            for key, text in zip(("ph.in", "ph.in", "ph.in", "matdyn.in"), texts, strict=True):
                self.assertIn(text, files[key].decode(), name)
            self.assertIn(texts[1], files["q2r.in"].decode(), name)
            # q2r.x adds the extension to the name of its output.
            self.assertIn("flfrc='crystal.fc'", files["q2r.in"].decode(), name)

    def test_each_side_runs_its_own_programs_in_order(self):
        calls = []

        def respond(exe, work, *_):
            calls.append(str(exe))
            (work / "dyn0").write_text("grid")

        def observe(program, label, work, env, command):
            calls.append((str(program), label, command, (work / "dyn0.xml").exists()))
            return dict(exit=len(calls) == 2, files={"stdout": "text", f"{program.stem}.out": command})

        files = {key: key.encode() for key in interpolation.INPUTS}
        for name, exe, reference in (("al2_sym", "qe/pw.x", True), ("si_c2h", "rust/qe-pw", False)):
            calls.clear()
            with (self.subTest(name), tempfile.TemporaryDirectory() as folder,
                  mock.patch.object(phonon, "original_response" if reference else "response", respond),
                  mock.patch.object(phonon_text, "observe", observe)):
                found = interpolation.execute(name, Path(exe), reference, Path(folder), files, {})
            programs = (("qe/q2r.x", "Q2R"), ("qe/matdyn.x", "MATDYN")) if reference else (
                ("rust/q2r", None), ("rust/matdyn", None))
            self.assertEqual(calls, [exe, *((*program, key, reference) for program, key in zip(programs, files))])
            # The status of either program counts, and the messages are left to the other drivers.
            self.assertEqual(found, dict(exit=1, files={"q2r.out": "q2r.in", "matdyn.out": "matdyn.in"}))


if __name__ == "__main__":
    oracle.cli(unittest.main, "interpolation comparison")
