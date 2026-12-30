"""Synthetic UPF dump and process records for the comparison driver."""
from pathlib import Path
from subprocess import CompletedProcess
import unittest
from unittest.mock import call, patch

import validate_upf as upf
import validate_upf_sections as sections


class UpfComparison(unittest.TestCase):
    dump = b"0000000000000000\nupf.energy 7FF8000000000001\nNAN\nupf.r NAN\nupf.shape SKIP\n"

    def test_complete_sections_require_all_arrays_and_no_skips(self):
        arrays = "".join(f"upf.{name} A\n" for name in sections.REQUIRED)
        frame = f"@@UPF_DUMP_BEGIN\nIERR 0\n{arrays}@@UPF_DUMP_END\n@@SECTION_END\n"
        cases = [sections.FIXTURE]
        parsed = sections.parse_output(frame, cases)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            sections.compare(cases, parsed, parsed)
        for replacement in ("", "upf.beta A\nupf.beta A\n", "SKIP\n", "UNDEFINED\n"):
            with self.assertRaises(RuntimeError):
                sections.parse_output(frame.replace("upf.beta A\n", replacement), cases)

    def test_real_projector_prefix_and_information_are_independent(self):
        case = "tests/fixtures/upf/C.UPF"
        def frame(arrays):
            allocated = "".join(f"upf.{name} A\n" for name in arrays)
            return f"@@UPF_DUMP_BEGIN\nIERR 0\n{allocated}@@UPF_DUMP_END\n@@SECTION_END\n"
        numeric = frame(sections.NUMERIC)
        info = frame(sections.INFO)
        self.assertEqual(len(sections.parse_output(numeric+info,[case])),2)
        for invalid in (numeric, info+numeric, numeric+numeric, frame(sections.REQUIRED)+info):
            with self.assertRaises((RuntimeError, ValueError)):
                sections.parse_output(invalid,[case])

    def test_only_the_unoptimized_reader_shares_objects_with_the_writer(self):
        files = ["types.f90", "upf_dump.f90", "upf_reader_driver.f90"]
        objects = ["types.o", "upf_dump.o"]
        env = {"LC_ALL": "C"}
        debug, release = Path("O0"), Path("O3")
        low, high = ["-O0", "-fcheck=bounds"], ["-O3", "-fcheck=bounds"]
        with (patch.object(upf, "run") as compile_units,
              patch.object(upf.harness, "compile_program") as program):
            upf.build_upf("fc", debug, files, env, low, "reader0", writer="writer")
            upf.build_upf("fc", release, files, env, high, "reader3", writer="writer")
        compile_units.assert_called_once_with(["fc", *low, "-c", *files[:-1]], cwd=debug, env=env)
        self.assertEqual(program.call_args_list, [
            call("fc", debug, [*objects, files[-1]], env, low, "reader0"),
            call("fc", debug, [*objects, "writer_driver.f90"], env, low, "writer"),
            call("fc", release, files, env, high, "reader3"),
        ])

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
