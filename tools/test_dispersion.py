"""Reject grids whose list, computed q points or observations are incomplete or different."""

from functools import partial
from pathlib import Path
import tempfile
import unittest

import oracle
import validate_dispersion as dispersion
import validate_phonon as phonon
from test_phonon import (TR2, UNITS, changed, damaged_files, ground, lines, records, reference_run, report,
                         species)


def heading(cell):
    return "     Calculation of q = " + "".join(f"{x:12.7f}" for x in cell.vector)


def listing(case):
    """The file dyn0 of q_points.f90."""
    rows = ["".join(f"{size:4d}" for size in case.divisions), f"{len(case.cells):4d}"]
    return "\n".join((*rows, *("".join(f"{x:24.15E}" for x in cell.vector) for cell in case.cells), ""))


def reference_grid(work, case, found):
    """Write the files of a ph.x run on a grid and return its standard output."""
    (work / "dyn0").write_text(listing(case))
    text = ["     Program PHONON"]
    for iq, cell in case.points.items():
        text += ["", heading(cell), reference_run(work, found[iq], iq, types=species(cell))]
    if case.divisions == dispersion.LINES:
        rows = [f" &plot nbnd={phonon.MODES:4d}, nks={len(case.cells):4d} /"]
        for iq, cell in case.points.items():
            rows += [10 * " " + "".join(f"{x:10.6f}" for x in cell.vector),
                     "".join(f"{omega:10.4f}" for _, omega in found[iq]["ph_freq"].values())]
        (work / "dyn.freq").write_text("\n".join([*rows, ""]))
    return "\n".join(text)


def transcript(case, found):
    """The phonon records of qe-pw for a grid."""
    text = [line for iq in case.computed for line in (f"ph_iq {iq}", *lines(found[iq]))]
    return text + [f"ph_x_q {iq} " + " ".join(map(repr, cell.vector)) for iq, cell in enumerate(case.cells, 1)]


def observed(case, text):
    return dispersion.candidate(*phonon.split_points(text), TR2, case)


def stopped(work, side, case):
    """Both programs write the same files here."""
    return dispersion.finished(work, side, case, ground(case.cells[0]))


class DispersionChecks(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.case = dispersion.CASES["si_sym"]
        self.found = {iq: records(cell) for iq, cell in self.case.points.items()}

    def test_every_grid_is_the_union_of_the_stars_of_its_points(self):
        for name, case in dispersion.CASES.items():
            with self.subTest(case=name):
                nq1, nq2, nq3 = case.divisions
                lines = case.divisions == dispersion.LINES
                self.assertEqual(lines, name == "si_c2h_path")
                self.assertTrue(lines or sum(cell.star for cell in case.cells) == nq1 * nq2 * nq3)
                self.assertEqual(len({(cell.sample, cell.crystal) for cell in case.cells}), 1)
                self.assertTrue(all(cell.group * cell.star == cell.crystal for cell in case.cells))
                (center,) = (cell for cell in case.cells if cell.q == phonon.GAMMA)
                self.assertEqual((case.cells.index(center), center.nscf), (int(lines), lines))
                self.assertEqual(center.tensors, () if center.metal else tuple(phonon.TENSORS))
                self.assertFalse(any(cell.tensors for cell in case.cells if cell != center))

    def test_the_input_requests_the_grid_and_its_part(self):
        text = phonon.response_input("", self.case.settings, False).decode()
        self.assertTrue(text.endswith("/\n"))
        self.assertIn("ldisp=.true., nq1=2, nq2=2, nq3=2, lqdir=.true.,", text)
        self.assertEqual(phonon.threshold(text.encode()), TR2)
        lines = dispersion.CASES["si_c2h_path"]
        text = phonon.response_input(lines.ends, lines.settings, False).decode()
        self.assertTrue(text.endswith("/\n3\n0.5 0.5 0.5 1\n0.0 0.0 0.0 1\n0.0 0.0 1.0 1\n"))
        part = dispersion.CASES["si_c2h_part"]
        self.assertTrue(part.settings.endswith("lqdir=.true., start_q=2, last_q=3"))
        self.assertEqual([name for name, case in dispersion.CASES.items() if "start_q" in case.settings],
                         ["si_c2h_part"])

    def test_the_original_must_compute_the_requested_points_in_order(self):
        text = reference_grid(self.work, self.case, self.found)
        result = dispersion.original(self.work, text, self.case)
        self.assertEqual(result["listed"], [cell.vector for cell in self.case.cells])
        self.assertEqual([point["star"][0] for point in result["points"].values()], result["listed"])
        first, second, third = map(heading, self.case.cells)
        for bad in (text.replace(second, ""), text.replace(second, third), text.replace(third, f"{third}\n{third}"),
                    text.replace(first, "")):
            with self.assertRaises(ValueError):
                dispersion.original(self.work, bad, self.case)
        damaged_files(self, self.work, (
            ("dyn0", "   2   2   2", "   2   2   1"),
            ("dyn0", "\n   3\n", "\n   4\n"),
            ("dyn2.xml", "<NUMBER_OF_Q>\n4", "<NUMBER_OF_Q>\n3"),
        ), partial(dispersion.original, self.work, text, self.case))
        points = stopped(self.work, result, self.case)["points"]
        self.assertEqual([list(point["files"]) for point in points.values()],
                         [["dyn1.xml", "dyn0"], ["dyn2.xml"], ["dyn3.xml"]])
        (self.work / "dyn4.xml").write_text("")
        with self.assertRaises(ValueError):
            stopped(self.work, result, self.case)

    def test_the_candidate_must_compute_the_requested_points(self):
        part = dispersion.CASES["si_c2h_part"]
        found = {iq: records(cell) for iq, cell in part.points.items()}
        result = observed(part, transcript(part, found))
        self.assertEqual((list(result["points"]), len(result["listed"])), ([2, 3], 6))
        for case, computed in ((part, (2,)), (self.case, (1, 2)), (self.case, (2, 3))):
            rows = found if case is part else self.found
            with self.subTest(computed=computed), self.assertRaises(ValueError):
                observed(case, transcript(case._replace(computed=computed), rows))

    def test_one_difference_is_attributed_to_its_point(self):
        name = "si_sym"
        text = reference_grid(self.work, self.case, self.found)
        ref = stopped(self.work, dispersion.original(self.work, text, self.case), self.case)
        got = stopped(self.work, observed(self.case, transcript(self.case, self.found)), self.case)
        result = dispersion.compare([name], [ref], [got], UNITS)
        self.assertEqual((result["cases"], result["failed_cases"], result["failures"]), (1, 0, []))
        self.assertEqual([row["case"] for row in result["results"]], [f"{name}/{iq}" for iq in (1, 2, 3)])
        index = (1, 1, 2, 3, 1)
        other = self.found | {2: changed(self.found[2], "ph_phi", index, (9.0, 9.0))}
        got = stopped(self.work, observed(self.case, transcript(self.case, other)), self.case)
        result = dispersion.compare([name], [ref], [got], UNITS)
        self.assertEqual((result["failed_cases"], result["failures"]), (1, [f"{name}/2"]))
        listed = got["listed"]
        for bad in (listed[:-1], [*listed, listed[0]], [listed[0], *listed[:0:-1]],
                    [listed[0], (0.5, -0.5, 0.5 + 2.0e-13), listed[2]]):
            with self.subTest(size=len(bad)), self.assertRaises(ValueError):
                dispersion.compare([name], [ref], [dict(got, listed=bad)], UNITS)

    def test_a_complete_report_needs_every_computed_point(self):
        cases = dispersion.CASES
        sides = []
        for case in cases.values():
            with tempfile.TemporaryDirectory() as folder:
                work = Path(folder)
                found = {iq: records(cell) for iq, cell in case.points.items()}
                text = reference_grid(work, case, found)
                sides.append((stopped(work, dispersion.original(work, text, case), case),
                              stopped(work, observed(case, transcript(case, found)), case)))
        row = dispersion.compare(cases, *zip(*sides), UNITS)
        self.assertEqual((row["failures"], len(row["results"])), ([], 14))
        covered = partial(dispersion.coverage, report(cases, row))
        self.assertTrue(covered())
        self.assertFalse(dispersion.coverage(report(row["results"], row)))
        dropped = row["results"].pop()
        self.assertFalse(covered())
        row["results"].append(row["results"][0])
        self.assertFalse(covered())
        row["results"][-1] = dropped
        self.assertTrue(covered())
        dropped["measurements"]["star"] = 0
        self.assertFalse(covered())

    def test_the_driver_uses_the_program_of_the_direct_comparison(self):
        self.assertEqual(oracle.probe_name("tools/validate_dispersion.py"),
                         oracle.probe_name("tools/validate_phonon.py"))


if __name__ == "__main__":
    unittest.main()
