"""Audit synthetic saved reports without building probes or accessing a checkout."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import compare_runs
import oracle
import verify
from port2rust_pin import PIN


def report(name):
    rows = [dict(rust_profile=profile, fortran_flags=[opt], failed_cases=0, cases=1)
            for profile in ("debug", "release") for opt in ("-O0", "-O3")]
    data = dict(reference_commit=oracle.REFERENCE_COMMIT, rustc="rust", cargo="cargo", platform="test",
                fortran_compiler="compiler", validator_sha256="validator", comparison_tools_sha256={},
                acceptance="exact", corpus_sha256="inputs", passed=True)
    if name == "upf":
        scripts = {"tools/upf_dump.f90": "dump", "tools/upf_reader_driver.f90": "reader"}
        runs = [dict(row, reader=reader, case="one", passed=True, reference_domain="defined", lines=2,
                     real_values=1, rust_sha256="values") for row in rows for reader in ("new", "v1")]
        return dict(data, inputs=[dict(name="one", legacy=True)], runs=runs, environment={},
                    sources={"source": "fixed"}, schema_writer_driver_sha256="writer",
                    rust_sources=scripts, rust_sources_after=scripts.copy(), source_snapshot_unchanged=True)
    data.update(cases=1, comparisons=rows, oracle_driver_sha256="driver", source_sha256={"file": "fixed"},
                rust_source_sha256={"src/example.rs": "before"})
    if name == "rgen":
        for row in rows:
            row.update(configuration="default-" + row["fortran_flags"][0][1:])
        front = [dict(r, configuration=r["configuration"].replace("default", "frontend"),
                      fortran_flags=r["fortran_flags"] + ["-ffrontend-optimize"]) for r in rows]
        data.update(environment={}, lapack_commit=oracle.LAPACK_COMMIT, explicit_frontend_comparisons=front,
                    explicit_frontend_passed=True, original_fortran_O0_vs_O3=dict(cases=1, failed_cases=1),
                    fortran_matmul_lowering={r["configuration"]: {} for r in rows + front}, passed=False)
        rows[0]["failed_cases"] = 1
    else:
        data["rust_build_environment"] = {"CARGO_TARGET_DIR": "before"}
    return data


def save_run(root, name="cell", changed=False, *, extra_steps=(), **extra):
    """Write a single synthetic driver report and its consistent summary."""
    data = report(name) | extra
    raw = json.dumps(data).encode()
    (root / f"{name}.json").write_bytes(raw)
    steps = {key: dict(passed=True, exit=0) for key in ("status", "inventory", "names", *extra_steps)}
    steps[name] = dict(verify.report_counts(name, data, require_pass=False), passed=data["passed"],
                       exit=int(not data["passed"]), sha256=oracle.sha(raw))
    summary = dict(unchanged=not changed, steps=steps, requested=[name], reference_commit=oracle.REFERENCE_COMMIT,
                   passed=data["passed"] and not changed)
    (root / "summary.json").write_text(json.dumps(summary))
    return summary


class SavedComparisons(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.base, self.current = [Path(workspace.name) / name for name in ("base", "current")]
        for path in (self.base, self.current):
            path.mkdir()

    def compare(self, code, *args):
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(compare_runs.main([str(self.base), str(self.current), *args]), code)
        return json.loads(output.getvalue())

    def test_candidate_and_build_location_may_change(self):
        with patch.object(oracle, "run") as run:
            run.return_value.stdout = "version"
            tools = oracle.metadata("compiler", {}, __file__, ())["comparison_tools_sha256"]
        self.assertEqual(tools["port2rust"], PIN)
        self.assertIn("tools/port2rust_pin.py", tools)
        save_run(self.base)
        for change in (dict(validator_sha256="revised"), dict(comparison_tools_sha256=tools)):
            with self.subTest(field=next(iter(change))):
                save_run(self.current, rust_source_sha256={"src/example.rs": "after"},
                         rust_build_environment={"CARGO_TARGET_DIR": "after"}, **change)
                case = self.compare(0)["cases"]["cell"]
                self.assertEqual(case["status"], "unchanged")
                self.assertTrue(case["tooling_changed"])

    def test_unequal_conditions_and_invalid_reports(self):
        save_run(self.base)
        for change in (dict(changed=True), dict(acceptance="other"), dict(corpus_sha256="other"),
                       dict(fortran_compiler="other"), dict(rust_build_environment={"OMP_NUM_THREADS": "2"})):
            with self.subTest(change=change):
                save_run(self.current, **change)
                self.compare(2)
        save_run(self.current)
        (self.current / "cell.json").write_text("{}")
        self.compare(2)

    def test_union_and_explicit_selection(self):
        save_run(self.base)
        save_run(self.current, "d2mxc")
        self.assertEqual(self.compare(2)["counts"], {"incomparable": 2})
        self.assertEqual(list(self.compare(2, "--case", "cell")["cases"]), ["cell"])

    def test_unchanged_failure_and_rgen_diagnostics(self):
        save_run(self.base, "rgen")
        save_run(self.current, "rgen")
        self.assertEqual(self.compare(0)["cases"]["rgen"]["status"], "unchanged_failure")
        for key in ("original_fortran_O0_vs_O3", "explicit_frontend_comparisons", "comparisons"):
            data = report("rgen")[key]
            (data[0] if isinstance(data, list) else data)["details"] = "difference"
            save_run(self.current, "rgen", **{key: data})
            self.assertEqual(self.compare(1)["cases"]["rgen"]["sections"], [key])
        extra = report("rgen")["explicit_frontend_comparisons"]
        extra[0] = extra[2]
        for invalid in ([], extra):
            save_run(self.current, "rgen", explicit_frontend_comparisons=invalid)
            self.compare(2)

    def test_new_call_audit_is_reported_and_later_changes_remain_visible(self):
        args = dict(routines=["apply"])
        save_run(self.base, **args)
        save_run(self.current, call_arity=dict(checked=1, mismatches=[]), **args)
        self.assertEqual(self.compare(0)["cases"]["cell"]["added_diagnostics"], ["call_arity"])
        save_run(self.base, call_arity=dict(checked=2, mismatches=[]), **args)
        self.assertEqual(self.compare(1)["cases"]["cell"]["sections"], ["call_arity"])
        with self.assertRaisesRegex(ValueError, "call-arity"):
            save_run(self.current, call_arity=dict(checked=0, mismatches=[]), **args)

    def test_reader_output_digests_and_callers(self):
        save_run(self.base, "upf")
        data = report("upf")
        data["runs"][0]["rust_sha256"] = "different"
        save_run(self.current, "upf", **data)
        self.assertEqual(self.compare(1)["cases"]["upf"]["sections"], ["runs"])
        for key in ("rust_sources", "rust_sources_after"):
            data[key]["tools/upf_dump.f90"] = "revised"
        save_run(self.current, "upf", **data)
        self.compare(2)
