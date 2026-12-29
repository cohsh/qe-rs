"""Run the paired verification workflow with synthetic trees and child results."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

import compare_runs
from test_compare_runs import report, save_run
import verify
import verify_pair


class Pair(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name).resolve()
        self.base, self.current = root / "older tree", root / "current"
        self.source, self.out = root / "reference", root / "results"
        self.source.mkdir()
        for tree in (self.base, self.current):
            for name in ("tools", "src", "reference", "tests"):
                (tree / name).mkdir(parents=True)
            for name in ("Cargo.toml", "Cargo.lock", "README.md", "TARGETS.md",
                         "tools/verify.py", "tools/validate_cell.py", "tools/validate_rgen.py"):
                (tree / name).touch()
        self.calls = {}
        self.overrides = {}

    def child(self, command, *, cwd, stdout, env, **kwargs):
        self.assertNotIn(cwd, self.calls)
        self.calls[cwd] = (command, env)
        out = command[command.index("--output") + 1]
        self.assertEqual(out.parent, self.out)
        self.assertEqual(command[2], "tools/verify.py")
        self.assertEqual(command.count("--case"), 1)
        self.assertFalse(kwargs.get("shell", False))
        stdout.write(cwd.name.encode())
        if cwd in self.overrides:
            return self.overrides[cwd](out)
        name = command[command.index("--case") + 1]
        steps = [key for option, key in (("--batch-build", "probes"), ("--rust-tests", "rust"))
                 if option in command]
        out.mkdir()
        summary = save_run(out, name, extra_steps=steps)
        return CompletedProcess(command, int(not summary["passed"]))

    def run_pair(self, code, *args):
        stream = io.StringIO()
        with (patch.object(verify, "PROJECT", self.current),
              patch.object(verify_pair.subprocess, "run", side_effect=self.child),
              redirect_stdout(stream), redirect_stderr(io.StringIO())):
            actual = verify_pair.main(["--source", str(self.source), "--baseline", str(self.base),
                                       "--output", str(self.out), *args])
        self.assertEqual(actual, code)
        data = json.loads(stream.getvalue())
        self.assertEqual(data, json.loads((self.out / "summary.json").read_bytes()))
        self.assertIs(data["passed"], code == 0)
        return data

    def test_independent_builds_and_current_only_options(self):
        with patch.dict(os.environ, {"CARGO_TARGET_DIR": "shared", verify.BUILT_PROBES: "stale"}):
            data = self.run_pair(0, "--case", "cell", "--case", "cell", "--jobs", "8",
                                 "--workers-per-case", "4", "--batch-build", "--rust-tests")
        self.assertEqual(data["counts"], {"unchanged": 1})
        self.assertEqual(list(self.calls), [self.base, self.current])
        for tree, label in ((self.base, "base"), (self.current, "current")):
            command, env = self.calls[tree]
            self.assertEqual(command[command.index("--jobs") + 1], "8")
            self.assertIn("--rust-tests", command)
            for option in ("--workers-per-case", "--batch-build"):
                self.assertEqual(option in command, tree == self.current)
            self.assertNotIn(verify.BUILT_PROBES, env)
            self.assertEqual(Path(env["CARGO_TARGET_DIR"]), self.out / label / "target")
            self.assertEqual((self.out / f"{label}.log").read_text(), tree.name)
        for key in ("TMPDIR", "TEMP", "TMP"):
            self.assertNotEqual(self.calls[self.base][1][key], self.calls[self.current][1][key])

    def test_matching_failures_still_fail(self):
        data = self.run_pair(1, "--case", "rgen")
        self.assertEqual(data["counts"], {"unchanged_failure": 1})

    def test_changes_are_reported_even_when_both_runs_pass(self):
        def altered(out):
            out.mkdir()
            rows = report("cell")["comparisons"]
            rows[0]["exact_bit_matches"] = 0
            save_run(out, comparisons=rows)
            return CompletedProcess([], 0)

        self.overrides[self.current] = altered
        data = self.run_pair(1, "--case", "cell")
        self.assertEqual(data["counts"], {"changed": 1})

    def test_partial_selection_cannot_pass(self):
        data = self.run_pair(2, "--case", "cell", "--case", "d2mxc")
        self.assertEqual(data["counts"], {"unchanged": 1, "incomparable": 1})
        self.assertEqual(data["base"]["unavailable"], ["d2mxc"])

    def test_unusable_baseline_does_not_stop_current(self):
        self.overrides[self.base] = lambda out: CompletedProcess([], 2)
        with patch.object(compare_runs, "compare") as compare:
            data = self.run_pair(2, "--case", "cell")
            compare.assert_not_called()
        self.assertTrue(data["current"]["passed"])
        self.assertEqual(data["base"]["exit"], 2)

    def test_missing_inputs_and_older_driver_are_explicit(self):
        (self.base / "tests").rmdir()
        (self.base / "tools/validate_cell.py").unlink()
        data = self.run_pair(2, "--case", "cell")
        self.assertEqual(list(self.calls), [self.current])
        self.assertEqual(data["base"]["missing"], ["tests"])
        self.assertEqual(data["base"]["unavailable"], ["cell"])

    def test_failed_probe_build_prevents_comparison(self):
        def broken(out):
            out.mkdir()
            data = save_run(out, extra_steps=["probes"])
            file = out / "summary.json"
            data["steps"]["probes"].update(passed=False, exit=1)
            file.write_text(json.dumps(data))
            return CompletedProcess([], 0)

        self.overrides[self.current] = broken
        with patch.object(compare_runs, "compare") as compare:
            self.run_pair(2, "--case", "cell", "--batch-build")
            compare.assert_not_called()

    def test_reject_existing_or_nested_output_before_execution(self):
        for path in (self.base, self.source, self.current, self.out):
            self.out = path / "nested"
            if not path.exists():
                self.out.mkdir(parents=True)
            with self.subTest(output=self.out), self.assertRaises(SystemExit):
                self.run_pair(2, "--case", "cell")
        self.assertFalse(self.calls)
