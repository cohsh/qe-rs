"""Reject missing, repeated, malformed and numerically different phonon observations."""

from itertools import product
import json
import math
from pathlib import Path
import tempfile
import unittest

import oracle
import validate_phonon as phonon


MODES, ATOMS, AXES = (range(1, size + 1) for size in (phonon.MODES, phonon.NAT, 3))
MASS = 2.0
TR2 = 1.0e-14
RESIDUALS = (1.0e-8, 1.0e-16)
SCF = dict(steps=9, dr2=1.0e-13, etot=-15.5)
UNITS = dict(amu_ry=1.0, ry_to_thz=1.0)


def records():
    """Complete converged qe-pw records of a two-atom cell with distinct, exactly printed values."""
    found = {
        "ph_xq": {(): (0.0, 0.0, 0.0)},
        "ph_ewald_alpha": {(): (2.8,)},
        "ph_nirr": {(): (phonon.MODES,)},
        "ph_npert": {(irr,): (1,) for irr in MODES},
        "ph_dyn0": {(mu, nu): (0.125 * mu, -0.5 * nu) for mu, nu in product(MODES, MODES)},
        "ph_iter": {(irr, step): (1.0e-2 / step, 0.7, RESIDUALS[step - 1], 11.75)
                    for irr, step in product(MODES, (1, 2))},
        "ph_rec": {(irr, mu, nu): (0.25 * irr + mu, 0.0625 * nu) for irr, mu, nu in product(MODES, MODES, MODES)},
        "ph_phi": {index: (0.125 * sum(index), 0.25 * index[2]) for index in product(ATOMS, ATOMS, AXES, AXES)},
        "ph_freq": {(nu,): (0.5 * nu - 1.0, 16.0 * nu - 32.0) for nu in MODES},
    }
    found["ph_w2"] = {index: (math.copysign(thz * thz, thz),) for index, (thz, _) in found["ph_freq"].items()}
    return found


def word(value):
    return f"{value:.17e}" if isinstance(value, float) else str(value)


def lines(found):
    """Render the records as qe-pw prints them."""
    return [" ".join(map(word, (key, *index, *values))) for key, rows in found.items() for index, values in rows.items()]


def changed(found, key, index, values=None):
    """Replace or add one record, or drop it when no values are given."""
    rows = dict(found[key])
    rows.pop(index, None)
    if values is not None:
        rows[index] = values
    return found | {key: rows}


def node(name, *parts):
    return "\n".join((f"<{name}>", *map(str, parts), f"</{name}>"))


def reals(name, values):
    return node(name, *(f"{value:24.15E}" for value in values))


def stored(cells, order, *prefix):
    """List a complex matrix in Fortran storage order, where the first index runs fastest."""
    span = range(1, order + 1)
    return [part for column in span for row in span for part in cells[(*prefix, row, column)]]


def reference_run(work, found):
    """Write the files of a ph.x run with these observables and return its standard output."""
    save = work / phonon.SAVE
    save.mkdir(parents=True)
    for irr in (0, *MODES):
        cells = stored(found["ph_rec"], phonon.MODES, irr) if irr else stored(found["ph_dyn0"], phonon.MODES)
        (save / f"dynmat.1.{irr}.xml").write_text(
            node("Root", node("PM_HEADER", node("DONE_IRR", "true")),
                 node("PARTIAL_MATRIX", reals("PARTIAL_DYN", cells))))
    patterns = []
    for irr in MODES:
        unit = [0.0] * (2 * phonon.MODES)
        unit[2 * (irr - 1)] = 1.0
        patterns.append(node(f"REPRESENTION.{irr}", node("NUMBER_OF_PERTURBATIONS", 1),
                             node("PERTURBATION.1", reals("DISPLACEMENT_PATTERN", unit))))
    (save / "patterns.1.xml").write_text(
        node("Root", node("IRREPS_INFO", node("QPOINT_NUMBER", 1), node("QPOINT_GROUP_RANK", 1),
                          node("MINUS_Q_SYM", "false"), node("NUMBER_IRR_REP", phonon.MODES), *patterns)))
    (work / "dyn.xml").write_text(node(
        "Root",
        node("GEOMETRY_INFO", node("NUMBER_OF_TYPES", 1), node("NUMBER_OF_ATOMS", phonon.NAT),
             reals("MASS.1", [MASS]), node("NUMBER_OF_Q", 1)),
        node("DYNAMICAL_MAT_.1", reals("Q_POINT", found["ph_xq"][()]),
             *(reals(f"PHI.{na}.{nb}", stored(found["ph_phi"], 3, na, nb)) for na, nb in product(ATOMS, ATOMS))),
        node("FREQUENCIES_THZ_CMM1", *(reals(f"OMEGA.{nu}", found["ph_freq"][nu,]) for nu in MODES)),
    ))
    text = [f"     Alpha used in Ewald sum = {found['ph_ewald_alpha'][()][0]:8.4f}"]
    for irr in MODES:
        text += ["", "", f"     Representation #{irr:4d} mode #{irr:4d}"]
        for step in (1, 2):
            thresh, mix, dr2, average = found["ph_iter"][irr, step]
            text += ["", f"      iter # {step:3d} total cpu time :{0.5:8.1f} secs   av.it.: {average:5.1f}",
                     f"      thresh={thresh:10.3E} alpha_mix = {mix:6.3f} |ddv_scf|^2 = {dr2:10.3E}"]
        text += ["", "     Convergence has been achieved "]
    return "\n".join((*text, "", "     JOB DONE.", ""))


class PhononChecks(unittest.TestCase):
    def setUp(self):
        self.found = records()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.text = reference_run(self.work, self.found)
        self.ref = dict(phonon.original(self.work, self.text), scf=SCF)

    def judged(self, found, **scf):
        """Compare one candidate transcript with the unchanged reference."""
        got = dict(phonon.candidate(lines(found), TR2), scf=SCF | scf)
        return phonon.compare(["si"], [self.ref], [got], UNITS)

    def first_failure(self, key, index, values):
        row = self.judged(changed(self.found, key, index, values))
        difference = row["results"][0]["first_difference"]
        self.assertEqual(row["failed_cases"], int(bool(difference)))
        return difference.get("field")

    def test_reference_files_are_read_by_tag_and_storage_order(self):
        ref, found = self.ref, self.found
        self.assertEqual((ref["xq"], ref["alpha"], ref["masses"], ref["nsymq"], ref["minus_q"]),
                         ((0.0, 0.0, 0.0), 2.8, [MASS], 1, False))
        self.assertEqual((ref["dyn0"], ref["phi"]), (found["ph_dyn0"], found["ph_phi"]))
        self.assertEqual(ref["rec"][3][2, 5], found["ph_rec"][4, 2, 5])
        self.assertEqual(ref["freq"], list(found["ph_freq"].values()))
        self.assertEqual(ref["history"][5], [(1.0e-2, "0.700", 1.0e-8, "11.8"), (5.0e-3, "0.700", 1.0e-16, "11.8")])
        for name, old, new in (
            ("dyn.xml", "<NUMBER_OF_Q>\n1", "<NUMBER_OF_Q>\n2"),
            ("dyn.xml", "OMEGA.6>", "OMEGA.7>"),
            ("dyn.xml", "</Root>", ""),
            ("patterns.1.xml", "<QPOINT_GROUP_RANK>\n1", "<QPOINT_GROUP_RANK>\n2"),
            ("patterns.1.xml", "<NUMBER_OF_PERTURBATIONS>\n1", "<NUMBER_OF_PERTURBATIONS>\n2"),
            ("patterns.1.xml", "1.000000000000000E+00", "5.000000000000000E-01"),
            ("dynmat.1.3.xml", "true", "false"),
            ("dynmat.1.0.xml", "</PARTIAL_DYN>", "0.0\n</PARTIAL_DYN>"),
        ):
            path = next(self.work.rglob(name))
            text = path.read_text()
            self.assertIn(old, text)
            path.write_text(text.replace(old, new))
            with self.subTest(name=name, old=old), self.assertRaises(ValueError):
                phonon.original(self.work, self.text)
            path.write_text(text)
        with self.assertRaises(ValueError):
            phonon.original(self.work, self.text.replace("JOB DONE.", ""))
        (self.work / "dyn.xml").unlink()
        with self.assertRaises(OSError):
            phonon.original(self.work, self.text)

    def test_reference_text_must_show_every_converged_representation_in_order(self):
        for old, new in (
            ("Convergence has been achieved", "No convergence has been achieved"),
            ("     Convergence has been achieved \n", ""),
            ("iter #   2", "iter #   3"),
            ("thresh=", "limit="),
            ("mode #   4", "mode #   5"),
            ("Alpha used", "Beta used"),
            ("JOB DONE.", self.text.splitlines()[0]),
        ):
            self.assertIn(old, self.text)
            with self.subTest(old=old), self.assertRaises(ValueError):
                phonon.iterations(self.text.replace(old, new, 1))

    def test_candidate_records_must_be_known_complete_unique_finite_and_converged(self):
        found = self.found
        good = lines(found)
        got = phonon.candidate(good, TR2)
        self.assertEqual(got["rec"][3][2, 5], found["ph_rec"][4, 2, 5])
        self.assertEqual(got["history"][1], [found["ph_iter"][2, 1], found["ph_iter"][2, 2]])
        self.assertEqual(got["w2"][:3], [-0.25, 0.0, 0.25])
        for bad in (
            good + ["ph_other 1"],
            good + good[:1],
            good[1:],
            lines(changed(found, "ph_rec", (6, 6, 6))),
            lines(changed(found, "ph_dyn0", (1, 1), (math.nan, 0.0))),
            lines(changed(found, "ph_phi", (1, 1, 1, 1), (math.inf, 0.0))),
            lines(changed(found, "ph_w2", (1,), ())),
            lines(changed(found, "ph_nirr", (), (phonon.MODES - 1,))),
            lines(changed(found, "ph_npert", (2,), (2,))),
            lines(changed(found, "ph_iter", (3, 1))),
            lines(changed(found, "ph_iter", (3, 2), (5.0e-3, 0.7, TR2, 11.75))),
            lines(changed(found, "ph_iter", (3, 1), (1.0e-2, 0.7, 0.5 * TR2, 11.75))),
            lines(changed(found, "ph_iter", (3, 2), (5.0e-3, 0.7, -1.0e-16, 11.75))),
        ):
            with self.subTest(last=bad[-1]), self.assertRaises(ValueError):
                phonon.candidate(bad, TR2)

    def test_fixed_criteria_decide_each_field(self):
        row = self.judged(self.found)
        result = row["results"][0]
        json.dumps(row, sort_keys=True, allow_nan=False)
        self.assertEqual((row["failed_cases"], result["first_difference"]), (0, {}))
        self.assertEqual(result["measurements"], phonon.expected_counts([2] * phonon.MODES))
        self.assertEqual(result["limits"], dict(w2=phonon.MATRIX * phonon.MODES / MASS))
        for field, key, index, values in (
            ("dyn0", "ph_dyn0", (2, 3), (0.25 + 4.0e-6, -1.5)),
            ("rec", "ph_rec", (4, 2, 3), (3.0, 0.1875 - 4.0e-6)),
            ("phi", "ph_phi", (1, 2, 3, 1), (0.875, 0.75 + 4.0e-6)),
            ("ewald_alpha", "ph_ewald_alpha", (), (2.8001,)),
            ("thresh", "ph_iter", (5, 1), (1.002e-2, 0.7, 1.0e-8, 11.75)),
            ("alpha_mix", "ph_iter", (5, 1), (1.0e-2, 0.7006, 1.0e-8, 11.75)),
            ("residual", "ph_iter", (5, 1), (1.0e-2, 0.7, 1.0404e-8, 11.75)),
            ("averlt", "ph_iter", (5, 1), (1.0e-2, 0.7, 1.0e-8, 11.875)),
            ("w2", "ph_w2", (3,), (0.25 + 1.0e-5,)),
            (None, "ph_dyn0", (2, 3), (0.25 + 2.0e-6, -1.5)),
            (None, "ph_ewald_alpha", (), (2.80004,)),
            (None, "ph_iter", (5, 1), (1.0005e-2, 0.7004, 1.0201e-8, 11.8125)),
            (None, "ph_w2", (3,), (0.25 + 8.0e-6,)),
            (None, "ph_freq", (3,), (0.75, 99.0)),
        ):
            with self.subTest(field=field, key=key):
                self.assertEqual(self.first_failure(key, index, values), field)

    def test_ground_state_q_point_and_iteration_counts_must_agree(self):
        energy = self.judged(self.found, etot=SCF["etot"] + 1.0e-8)
        self.assertEqual(energy["results"][0]["first_difference"]["field"], "etot")
        # The second step stays within the residual allowance but has not converged.
        longer = changed(changed(self.found, "ph_iter", (2, 2), (5.0e-3, 0.7, 1.0e-13, 11.75)),
                         "ph_iter", (2, 3), (1.0e-4, 0.7, 1.0e-16, 11.75))
        row = self.judged(longer)
        result = row["results"][0]
        self.assertEqual((row["failures"], result["first_difference"]["field"]), (["si"], "iterations"))
        self.assertEqual(result["iterations"], [[2] * phonon.MODES, [2, 3, 2, 2, 2, 2]])
        for bad in (dict(steps=SCF["steps"] + 1), dict(dr2=phonon.crystal.CONV_THR)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.judged(self.found, **bad)
        with self.assertRaises(ValueError):
            self.judged(changed(self.found, "ph_xq", (), (0.0, 0.0, 0.5)))

    def test_complete_report_meets_the_registered_counts(self):
        cases = list(phonon.CASES)
        got = dict(phonon.candidate(lines(self.found), TR2), scf=SCF)
        row = phonon.compare(cases, [self.ref] * len(cases), [got] * len(cases), UNITS)
        report = dict(cases=len(cases), comparisons=[row],
                      reference_builds={opt: {"ph": "digest"} for opt in ("O0", "O3")})
        self.assertTrue(phonon.coverage(report))
        row["results"][0]["measurements"]["w2"] -= 1
        self.assertFalse(phonon.coverage(report))

    def test_threshold_comes_from_the_shared_input(self):
        text = (oracle.PROJECT / phonon.PH_INPUT).read_bytes()
        self.assertEqual(phonon.threshold(text), TR2)
        for bad in (text.replace(b"tr2_ph", b"tr2"), text + text):
            with self.assertRaises(ValueError):
                phonon.threshold(bad)
