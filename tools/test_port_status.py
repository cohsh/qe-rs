"""Checks for source selection and workflow claims in port_status."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import port_status


class SourceSelection(unittest.TestCase):
    files = {"EPW/z.f90": "a", "EPW/sub/a.f90": "b", "EPW/mapped.f90": "c",
             "EPWextra/other.f90": "d", "external/wannier90/w.F90": "e",
             "external/wannier90-other/w.F90": "f", "PW/mapped.f90": "g"}
    entry = {"status": "implemented", "rust_paths": ["src/example.rs"],
             "translated_routines": ["example"]}
    mapped = {"EPW/mapped.f90": entry, "PW/mapped.f90": entry}

    def query(self, *args):
        data = self.files, self.mapped, 2, set()
        output = io.StringIO()
        with patch.object(port_status, "read_map", return_value=data), redirect_stdout(output):
            status = port_status.main(args)
        return status, json.loads(output.getvalue())

    def test_chart_handles_small_coverage_and_does_not_round_up_to_complete(self):
        counts = port_status.Counter(total=1000)
        for count, expected in ((0, "··"), (1, "▏·"), (250, "▌·"), (999, "█▉"), (1000, "██")):
            counts["Compared"] = count
            self.assertEqual(port_status.bar(counts, 2), expected)

    def test_pending_uses_exact_group_and_sorted_paths(self):
        self.assertEqual(self.query("--pending", "EPW"), (0, [
            {"source_path": "EPW/sub/a.f90", "source_blob": "b"},
            {"source_path": "EPW/z.f90", "source_blob": "a"},
        ]))
        self.assertEqual(self.query("--pending", "external/wannier90"), (0, [
            {"source_path": "external/wannier90/w.F90", "source_blob": "e"},
        ]))

    def test_mapped_group_differs_from_unknown_group(self):
        self.assertEqual(self.query("--pending", "PW"), (0, []))
        for name in ("epw", "external", "EPW/sub"):
            with self.subTest(name=name), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    self.query("--pending", name)
                self.assertEqual(caught.exception.code, 2)

    def test_find_keeps_case_insensitive_mapped_lookup(self):
        self.assertEqual(self.query("--find", "EPW/MAPPED"), (0, [self.entry]))
        self.assertEqual(self.query("--find", "z.f90"), (1, []))


class WorkflowClaims(unittest.TestCase):
    def test_require_each_claimed_entry(self):
        claims = {"supported_qe_executables": ["epw.x"], "supported_qe_libraries": ["libwannier.a"]}
        mapped = {port_status.TARGETS[name]: {} for name in ("epw.x", "libwannier.a")}
        for path in mapped:
            with self.assertRaisesRegex(ValueError, "unmapped entry point"):
                port_status.supported_targets(claims, mapped.keys() - {path})
        self.assertEqual(port_status.supported_targets(claims, mapped), {"epw.x", "libwannier.a"})
        self.assertEqual(port_status.supported_targets({"supported_qe_executables": []}, mapped), set())

    def test_unknown_target(self):
        with self.assertRaisesRegex(ValueError, "unknown entry point"):
            port_status.supported_targets({"supported_qe_executables": ["unknown.x"]}, {})
