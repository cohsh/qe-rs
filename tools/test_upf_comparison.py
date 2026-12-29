"""Synthetic UPF dump and process records for the comparison driver."""
from subprocess import CompletedProcess
import unittest
from unittest.mock import patch

import validate_upf as upf


class UpfComparison(unittest.TestCase):
    dump = b"0000000000000000\nupf.energy 7FF8000000000001\nNAN\nupf.r NAN\nupf.shape SKIP\n"

    def test_equal_words_and_text_keep_distinct_counts(self):
        self.assertEqual(upf.compare_dump(self.dump, self.dump), {
            "passed": True, "lines": 5, "real_values": 2, "real_bit_matches": 2,
            "text_matches": 3, "explicit_skip_lines": 1, "nan_values": 3,
            "nan_classification_matches": 2, "failure_examples": [],
        })
        self.assertEqual(upf.compare_dump(b"", b""), {"passed": True, "failure_examples": []})

    def test_changed_payload_signed_zero_label_and_line_count(self):
        other = b"8000000000000000\nupf.energy 7ff8000000000002\nNAN\nupf.other NAN\n"
        row = upf.compare_dump(self.dump, other)
        self.assertFalse(row["passed"])
        self.assertEqual((row["nan_bit_differences"], row["real_values"]), (1, 2))
        self.assertNotIn("real_bit_matches", row)
        self.assertEqual(row["failure_examples"], [
            {"field": "line_count", "fortran": 5, "rust": 4},
            {"line": 0, "fortran": "0000000000000000", "rust": "8000000000000000"},
            {"line": 3, "fortran": "upf.r NAN", "rust": "upf.other NAN"},
        ])

    def observation(self, dump, *, status=0, diagnostic=b""):
        output = diagnostic
        if dump is not None:
            output += b"@@UPF_DUMP_BEGIN\n" + dump + b"@@UPF_DUMP_END\n"
        result = CompletedProcess([], status, output, b"message")
        with patch.object(upf, "run", return_value=result):
            return upf.invoke([], None, {})

    def test_only_equal_dump_counts_are_reused(self):
        cached = {}
        left = self.observation(self.dump)
        right = self.observation(self.dump)
        with patch.object(upf, "compare_dump", wraps=upf.compare_dump) as parse:
            for expected in (left, self.observation(self.dump)):
                for actual in (right, self.observation(self.dump)):
                    self.assertTrue(upf.compare_invocations(expected, actual, cached)["passed"])
            parse.assert_called_once()
            changed = self.observation(self.dump, diagnostic=b"warning\n")
            row = upf.compare_invocations(left, changed, cached)
            self.assertFalse(row["passed"])
            self.assertNotEqual(row["fortran_sha256"], row["rust_sha256"])
            self.assertEqual(row["diagnostic_mismatch"], {"fortran": "", "rust": "warning\n"})
            failed = self.observation(self.dump, status=1)
            self.assertFalse(upf.compare_invocations(failed, right, cached)["passed"])
            self.assertFalse(upf.compare_invocations(left, failed, cached)["passed"])
            self.assertTrue(upf.compare_invocations(left, right, cached)["passed"])
            parse.assert_called_once()
            changed = self.observation(self.dump.replace(b"SKIP", b"absent"))
            self.assertFalse(upf.compare_invocations(left, changed, cached)["passed"])
            self.assertTrue(upf.compare_invocations(left, right, {})["passed"])
            self.assertEqual(parse.call_count, 3)

    def test_missing_dump_preserves_failure_and_output_prefix(self):
        missing = self.observation(None, diagnostic=b"x" * 2100)
        row = upf.compare_invocations(missing, missing, {})
        self.assertFalse(row["passed"])
        self.assertEqual(row["failure"], "missing dump")
        self.assertEqual(row["rust_stdout"], "x" * 2000)
        self.assertEqual(row["oracle_stderr"], "message")
        self.assertNotIn("lines", row)
