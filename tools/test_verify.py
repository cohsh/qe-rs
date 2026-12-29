"""Regression tests for verification evidence and incomplete comparisons."""
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

import verify


class ComparisonEvidence(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(rust_profile=profile, fortran_flags=[flag], failed_cases=0, cases=3)
            for profile in ("release", "debug") for flag in ("-O3", "-O0")
        ]
        self.report = dict(reference_commit=verify.REFERENCE_COMMIT, passed=True,
                           comparisons=self.rows, cases=3)

    def test_complete_and_invalid_evidence(self):
        self.assertEqual(verify.report_counts("cell", self.report)["comparison_records"], 4)
        for change in (dict(cases=0), dict(comparisons=[]), dict(comparisons=self.rows[:-1]),
                       dict(comparisons=self.rows[1:] + self.rows[-1:]),
                       dict(reference_commit="wrong"), dict(passed=False)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                verify.report_counts("cell", self.report | change)
        self.rows[1].pop("cases")
        with self.assertRaises(ValueError):
            verify.report_counts("cell", self.report)
        self.rows[1].update(cases=3, failed_cases=1)
        with self.assertRaises(ValueError):
            verify.report_counts("cell", self.report)

    def test_reject_empty_selection_and_missing_spin_checks(self):
        with self.assertRaises(ValueError):
            verify.verify(None, None, iter(()), "gfortran", False)
        for row in self.rows:
            row.update(retained_values=4)
        self.assertEqual(verify.report_counts("smearing", self.report)["inputs"], 3)
        self.rows[0].update(retained_values=3)
        with self.assertRaises(ValueError):
            verify.report_counts("smearing", self.report)

    def test_dependency_pin_and_default_optimization(self):
        report = dict(self.report, lapack_commit=verify.pinned_commits()["external/lapack"])
        for row in self.rows:
            row.update(configuration="default-" + row["fortran_flags"][0][1:])
        self.assertEqual(verify.report_counts("rgen", report)["inputs"], 3)
        with self.assertRaises(ValueError):
            verify.report_counts("rgen", report | dict(lapack_commit="wrong"))
        self.rows[0]["fortran_flags"].append("-ffrontend-optimize")
        with self.assertRaises(ValueError):
            verify.report_counts("rgen", report)

    def test_reader_domain_and_legacy_coverage(self):
        runs = [dict(row, reader=reader, case="first", passed=True, lines=2, real_values=1,
                     reference_domain="defined" if reader == "new" else "undefined-runtime")
                for reader in ("new", "v1") for row in self.rows]
        report = dict(self.report, inputs=[dict(name="first", legacy=True)], runs=runs,
                      source_snapshot_unchanged=True)
        self.assertEqual(verify.report_counts("upf", report)["undefined_records"], 4)
        runs[0]["real_values"] = 0
        with self.assertRaises(ValueError):
            verify.report_counts("upf", report)
        runs[0]["real_values"] = 1
        details = {}
        runs[-1].update(passed=False, lines=0)
        with self.assertRaisesRegex(ValueError, "comparison failed"):
            verify.report_counts("upf", report, details=details)
        self.assertEqual(details["failed_records"], 1)
        self.assertEqual(details["undefined_records"], 4)
        runs.pop()
        with self.assertRaises(ValueError):
            verify.report_counts("upf", report)

    def test_failed_prerequisite_stops_before_build(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(verify, "candidate_hashes", return_value={}), \
                patch.object(verify.subprocess, "run", return_value=CompletedProcess([], 1)) as run:
            out = Path(tmp) / "results"
            self.assertFalse(verify.verify(Path(tmp), out, ["recips"], "gfortran", True))
            run.assert_called_once()
            with self.assertRaises(FileExistsError):
                verify.verify(Path(tmp), out, ["recips"], "gfortran", True)

    def test_c_builds_require_c_flags(self):
        self.report["cases_by_routine"] = dict(gcor2=1, corpbe=1, corpbespin=1)
        for row in self.rows:
            row.update(output_values=14, retained_values=4)
        with self.assertRaises(KeyError):
            verify.report_counts("pbecor", self.report)
        for row in self.rows:
            row["c_flags"] = row.pop("fortran_flags")
        self.assertEqual(verify.report_counts("pbecor", self.report)["comparison_records"], 4)

        self.rows[0]["retained_values"] = 0
        with self.assertRaisesRegex(ValueError, "retained"):
            verify.report_counts("pbecor", self.report)

    def test_every_comparison_driver_is_registered(self):
        paths = {file.stem.removeprefix("validate_") for file in Path(__file__).parent.glob("validate_*.py")}
        self.assertCountEqual(paths, verify.DRIVERS)
