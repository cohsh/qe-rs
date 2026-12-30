"""Exercise output coverage and exact stream comparison without a native build."""
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

import standalone


class ProgramSessions(unittest.TestCase):
    def observe(self, *, session=standalone.Session(), stdout=b"one\n", stderr=b"", status=0, files=()):
        def process(argv, folder, stdin, **kwargs):
            for name, data in files:
                (folder / name).write_bytes(data)
            return CompletedProcess(argv, status, stdout, stderr)
        with tempfile.TemporaryDirectory() as temp, patch.object(standalone.harness, "run", process):
            return standalone.observe("program", Path(temp), {}, "sample", session)

    def test_stream_only_cases_still_require_a_record(self):
        self.assertEqual(self.observe(), (b"one\n", b"", {}))
        with self.assertRaisesRegex(RuntimeError, "empty program"):
            self.observe(stdout=b"")
        with self.assertRaisesRegex(RuntimeError, "unexpected exit"):
            self.observe(status=1)
        with self.assertRaisesRegex(RuntimeError, "file set"):
            self.observe(files=(("surprise", b"x"),))

    def test_input_mutation_and_missing_or_extra_products_are_failures(self):
        session = standalone.Session(files=(("in", b"data"),), outputs=("out",))
        output = (("out", b"result"),)
        self.assertEqual(self.observe(session=session, files=output)[2], dict(out=b"result"))
        for files in ((), (*output, ("in", b"changed")), (*output, ("extra", b"data"))):
            with self.subTest(files=files), self.assertRaises(RuntimeError):
                self.observe(session=session, files=files)

    def test_first_file_difference_and_line_number_are_preserved(self):
        expected = (b"ok", b"", {"a": b"1\n2\n"})
        actual = (b"ok", b"", {"a": b"1\n3\n"})
        result = standalone.compare([("sample",)], [expected], [actual])
        self.assertEqual(result["failed_cases"], 1)
        failure = result["failure_examples"][0]["differences"][0]
        self.assertEqual((failure["stream"], failure["line"], failure["byte"]), ("file/a", 2, 2))
