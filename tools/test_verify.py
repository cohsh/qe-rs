"""Regression tests for verification evidence and incomplete comparisons."""
import json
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
        with self.assertRaisesRegex(ValueError, "focused"):
            verify.report_counts("cell", self.report | dict(input_selection={"available": 3}, selection_complete=True))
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
        with self.assertRaisesRegex(ValueError, "PHonon"):
            verify.report_counts("smearing", self.report)
        for row in self.rows:
            row.update(phonon_values=3)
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

    def test_reject_missing_order_or_truncated_pade_output(self):
        from validate_epw import ORDERS

        counts = {str(n): 1 for n in ORDERS}
        total = sum(4 * n + 2 for n in ORDERS)
        report = dict(self.report, cases_by_order=counts, cases=len(ORDERS))
        for row in self.rows:
            row.update(cases=len(ORDERS), output_values=total)
        self.assertEqual(verify.report_counts("epw", report)["inputs"], len(ORDERS))
        counts["5"] = counts.pop("4")
        with self.assertRaisesRegex(ValueError, "orders"):
            verify.report_counts("epw", report)
        counts["4"] = counts.pop("5")
        self.rows[0]["output_values"] = total - 1
        with self.assertRaisesRegex(ValueError, "EPW output"):
            verify.report_counts("epw", report)

    def test_complete_norm_families_and_workspace(self):
        from validate_norms import ROUTINES, WIDTH

        report = dict(self.report, routines=ROUTINES, lapack_commit=verify.pinned_commits()["external/lapack"])
        for row in self.rows:
            row.update(output_values=WIDTH * 3, failures=0)
        self.assertEqual(verify.report_counts("norms", report)["inputs"], 3)
        for names in (ROUTINES[:-1], ROUTINES + ["extra"], [ROUTINES[0]] + ROUTINES[0:-1]):
            with self.assertRaisesRegex(ValueError, "routine coverage"):
                verify.report_counts("norms", report | dict(routines=names))
        self.rows[0]["output_values"] -= 1
        with self.assertRaisesRegex(ValueError, "incomplete numerical"):
            verify.report_counts("norms", report)

    def test_nan_encoding_diagnostics_never_excuse_changed_storage(self):
        from validate_rotations import WIDTH, compare

        initial = [0] * (WIDTH - 1)
        cases = [("sdot", "ieee", 1, 1, 1, initial)]
        expected = [*initial, 0xFFF8000000000000]
        actual = [*initial, 0x7FF8000000000000]
        result = compare(cases, [expected], [actual])
        self.assertEqual(result["accepted_differences"], {"nan_encoding": 1})
        self.assertEqual(result["failed_cases"], 0)
        self.assertEqual(result["accepted_examples"][0]["field"], WIDTH - 1)
        actual[0] = 1 << 63
        result = compare(cases, [expected], [actual])
        self.assertEqual(result["failed_cases"], 1)
        self.assertEqual(result["failure_examples"][0]["field"], 0)

    def test_complete_rotation_outputs_and_inactive_storage(self):
        from validate_rotations import ROUTINES, WIDTH

        size = len(ROUTINES)
        for row in self.rows:
            row.update(cases=size, output_values=WIDTH * size, retained_values=1)
        report = dict(self.report, cases=size, cases_by_routine=dict.fromkeys(ROUTINES, 1),
                      lapack_commit=verify.pinned_commits()["external/lapack"])
        self.assertEqual(verify.report_counts("rotations", report)["inputs"], size)
        for changed in (dict(retained_values=0), dict(output_values=WIDTH * size - 1)):
            original = self.rows[0]
            self.rows[0] = original | changed
            with self.assertRaisesRegex(ValueError, "rotation"):
                verify.report_counts("rotations", report)
            self.rows[0] = original
        report["cases_by_routine"]["extra"] = report["cases_by_routine"].pop(ROUTINES[0])
        with self.assertRaisesRegex(ValueError, "rotation"):
            verify.report_counts("rotations", report)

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
            summary = json.loads((out / "summary.json").read_bytes())
            self.assertEqual(list(summary["steps"]), ["status"])
            self.assertEqual(summary["comparison_seconds"], 0)
            self.assertGreaterEqual(summary["elapsed_seconds"], summary["steps"]["status"]["elapsed_seconds"])
            with self.assertRaises(FileExistsError):
                verify.verify(Path(tmp), out, ["recips"], "gfortran", True)

    def test_invalid_jobs_rejected_before_output(self):
        for value in (0, -1, True, 1.5, "bad"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                verify.verify(None, None, ["cell"], "gfortran", False, jobs=value)
            with self.subTest(workers=value), self.assertRaises(ValueError):
                verify.verify(None, None, ["cell"], "gfortran", False, workers_per_case=value)

    def synthetic_run(self, *, fail=None, changed=False, extra=(), **options):
        """Exercise the actual pool with synthetic reports and separate log files."""
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "results"
            calls = []
            diagnostics = []

            def run(command, *, stdout, **kwargs):
                name = Path(stdout.name).stem
                calls.append(name)
                if "--diagnose" in command:
                    diagnostics.append(name)
                stdout.write(name.encode())
                if name == "names":
                    report = out / "names" / "report.json"
                    report.parent.mkdir()
                    report.write_text(json.dumps(dict(passed=True, coverage=dict(actual={}))))
                if "--report" in command:
                    report = command[command.index("--report") + 1]
                    report.write_text(json.dumps(self.report | dict(passed=name != fail)))
                return CompletedProcess(command, int(name == fail))

            requested = ["cell", "d2mxc", "cell", "cell_wrappers", *extra]
            snapshots = [{}, {"source": "modified"} if changed else {}]
            with patch.object(verify, "candidate_hashes", side_effect=snapshots), \
                    patch.object(verify.subprocess, "run", side_effect=run):
                passed = verify.verify(Path(tmp), out, requested, "gfortran", True, **options)
            summary = json.loads((out / "summary.json").read_bytes())
            self.assertEqual(summary["passed"], passed)
            self.assertEqual(calls[:4], ["status", "inventory", "names", "rust"])
            self.assertEqual(summary["requested"], ["cell", "d2mxc", "cell_wrappers", *extra])
            self.assertCountEqual(diagnostics, summary.get("diagnose", []))
            self.assertCountEqual(calls[4:], summary["requested"])
            self.assertEqual(list(summary["steps"]), calls[:4] + summary["requested"])
            self.assertGreaterEqual(summary["elapsed_seconds"], summary["comparison_seconds"])
            for name, entry in summary["steps"].items():
                self.assertEqual((out / (name + ".log")).read_text(), name)
                self.assertGreaterEqual(entry["elapsed_seconds"], 0)
                if name in summary["requested"]:
                    self.assertGreaterEqual(summary["comparison_seconds"], entry["elapsed_seconds"])
            return summary

    def test_diagnostics_only_extend_selected_drivers_and_keep_failures(self):
        with self.assertRaisesRegex(ValueError, "select ld1 or upfconv"):
            self.synthetic_run(diagnose=True)
        for drivers in (("upfconv",), ("ld1", "upfconv")):
            summary = self.synthetic_run(extra=drivers, diagnose=True)
            self.assertEqual(summary["diagnose"], list(drivers))
            # These synthetic reports lack file and iteration measurements.
            self.assertFalse(summary["passed"])
            self.assertTrue(summary["steps"]["cell"]["passed"])

    def test_parallel_and_serial_evidence_match(self):
        serial = self.synthetic_run()
        # Consume futures in reverse order to force a different completion order
        # without depending on scheduling delays.
        with patch.object(verify, "as_completed", side_effect=lambda pending: reversed(tuple(pending))):
            parallel = self.synthetic_run(jobs=2)
        self.assertTrue(serial["passed"] and parallel["passed"])
        self.assertEqual((serial["jobs"], parallel["jobs"]), (1, 2))
        for name, row in serial["steps"].items():
            other = parallel["steps"][name]
            row.pop("elapsed_seconds")
            other.pop("elapsed_seconds")
            self.assertEqual(row, other)

    def test_parallel_failure_preserves_other_reports(self):
        summary = self.synthetic_run(jobs=2, fail="cell")
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["steps"]["cell"]["error"], "comparison failed")
        for name in ("d2mxc", "cell_wrappers"):
            self.assertTrue(summary["steps"][name]["passed"])
            self.assertEqual(summary["steps"][name]["comparison_records"], 4)

    def test_parallel_rejects_changed_candidate(self):
        summary = self.synthetic_run(jobs=2, changed=True)
        self.assertTrue(all(row["passed"] for row in summary["steps"].values()))
        self.assertFalse(summary["unchanged"])
        self.assertFalse(summary["passed"])

    def test_wannier90_requires_all_coordinates_and_lattice_outputs(self):
        self.report["wannier90_commit"] = verify.pinned_commits()["external/wannier90"]
        for row in self.rows:
            row.update(output_values=3 * 38, failures=0)
        self.assertEqual(verify.report_counts("w90_utility", self.report)["inputs"], 3)
        self.rows[0]["output_values"] = 3 * 9
        with self.assertRaisesRegex(ValueError, "incomplete numerical"):
            verify.report_counts("w90_utility", self.report)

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

    def test_phonon_requires_both_references_every_case_and_all_counts(self):
        import validate_phonon as phonon

        steps = list(range(3, 3 + phonon.MODES))

        def evidence(change=None):
            npert = [1] * phonon.MODES
            results = [dict(case=name, iterations=[list(steps), list(steps)], npert=[npert, npert],
                            points=[4 * cell.nscf] * 2, patterns=dict(nsymq=cell.group),
                            field=[[[]] * 5 * cell.field] * 2, text_lines=9,
                            measurements=phonon.expected_counts(cell, npert, steps, 4 * cell.nscf, 5))
                       for name, cell in phonon.CASES.items()]
            builds = {opt: {"ph": "digest"} for opt in ("O0", "O3")}
            for row in self.rows:
                row.update(cases=len(results), results=results)
            if change:
                change(results, builds)
            return dict(self.report, cases=len(phonon.CASES), reference_builds=builds)

        self.assertEqual(verify.report_counts("phonon", evidence())["inputs"], len(phonon.CASES))
        grid = list(phonon.CASES).index("si_sym_grid_field")
        for change in (
            lambda results, builds: builds["O3"].clear(),
            lambda results, builds: builds.pop("O0"),
            lambda results, builds: results.pop(),
            lambda results, builds: results.append(results[0]),
            lambda results, builds: results[0]["measurements"].update(rec=0),
            lambda results, builds: results[1]["measurements"].pop("averlt"),
            lambda results, builds: results[2]["iterations"][0].pop(),
            lambda results, builds: results[3]["iterations"][0].append(0),
            lambda results, builds: results[4]["patterns"].update(nsymq=1),
            lambda results, builds: results[4]["measurements"].update(names=0),
            lambda results, builds: results[0].update(points=[4, 4]),
            lambda results, builds: results[grid].update(points=[0, 0]),
            lambda results, builds: results[grid].update(field=[[], []]),
            lambda results, builds: results[grid]["measurements"].pop("epsilon"),
            lambda results, builds: results[-1]["measurements"].pop("zstarue"),
            lambda results, builds: results[0].update(field=[[[]], [[]]]),
            lambda results, builds: results[0].update(text_lines=0),
            lambda results, builds: results[grid]["measurements"].update(file_matrices=71),
        ):
            with self.assertRaisesRegex(ValueError, "incomplete phonon"):
                verify.report_counts("phonon", evidence(change))
        report = evidence()
        self.rows[0]["failed_cases"] = 1
        with self.assertRaisesRegex(ValueError, "comparison failed"):
            verify.report_counts("phonon", report)

    def test_every_comparison_driver_is_registered(self):
        paths = {file.stem.removeprefix("validate_") for file in Path(__file__).parent.glob("validate_*.py")}
        self.assertCountEqual(paths, verify.DRIVERS)

    def test_linked_utilities_require_both_builds_and_all_session_outputs(self):
        from pw_reference import configuration
        from standalone import Session

        for name in verify.UTILITIES:
            with self.subTest(name=name), patch.object(verify, "import_module") as load:
                load.return_value.corpus.return_value = [
                    ("default", Session(outputs=("data", "info"))),
                    ("custom", Session(outputs=("out",))),
                    ("error", Session(exit_code=1)),
                ]
                builds = {key: {name: "a" * 64, "configure": configuration(key)} for key in ("O0", "O3")}
                data = dict(self.report, reference_builds=builds, case_names=["default", "custom", "error"])
                for row in self.rows:
                    flag = row["fortran_flags"][0]
                    row.update(output_files=3, output_rows=6, fortran_flags=[flag, *configuration(flag[1:])],
                               output_sha256={case: dict.fromkeys(item.outputs, "b" * 64)
                                              for case, item in load.return_value.corpus.return_value})
                self.assertEqual(verify.report_counts(name, data)["inputs"], 3)
                for value in (True, "unknown", ""):
                    builds["O3"][name] = value
                    with self.assertRaisesRegex(ValueError, "reference executable"):
                        verify.report_counts(name, data)
                builds["O3"][name] = "a" * 64
                self.rows[-1]["output_sha256"]["custom"]["out"] = "missing"
                with self.assertRaisesRegex(ValueError, "output for custom"):
                    verify.report_counts(name, data)
                self.rows[-1]["output_files"] = 2
                with self.assertRaisesRegex(ValueError, "incomplete"):
                    verify.report_counts(name, data)
