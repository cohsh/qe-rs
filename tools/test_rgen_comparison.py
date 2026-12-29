"""Exercise the rgen process boundary and reporting with synthetic replies."""
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import oracle
import validate_rgen as rgen


class IndependentProbes(unittest.TestCase):
    def test_error_exit_belongs_to_the_implementation(self):
        case = dict(name="stop", input_line="rgen 0 0 0\n")
        for reference, status in ((True, 86), (False, 0)):
            reply = CompletedProcess([], status, "ERR 7 4142\n", "")
            with patch.object(rgen, "run", return_value=reply):
                record = rgen.execute("probe", case, Path("."), {}, reference)
                self.assertEqual(record, dict(kind="ERR", code=7, message="AB", bits=(), exit_code=status))
                with self.assertRaisesRegex(RuntimeError, "expected exit"):
                    rgen.execute("probe", case, Path("."), {}, not reference)

    def test_preserve_independent_calls_digests_and_lowering_diagnostics(self):
        cases = [dict(name="zero", op="norm", first=1, second=1, bits=(0,)),
                 dict(name="stop", op="rgen", first=1, second=0, bits=(0,) * 22)]
        calls = []

        def compile_pair(compiler, temp, files, env, flags, *, prefix):
            pair = {}
            for opt in ("-O0", "-O3"):
                build = temp / (prefix + opt[1:])
                build.mkdir()
                pair[opt] = (build / "reference", [opt, *flags])
            return pair

        def run(command, cwd, input_text=None, env=None, *, check=True):
            if "-S" in command:
                self.assertEqual(command[-1].parent, cwd)
                command[-1].write_text(f"{cwd.name} matmul_r8\n")
                return CompletedProcess(command, 0)
            self.assertFalse(check)
            reference = command[0].name == "reference"
            self.assertEqual(cwd, command[0].parent if reference else rgen.repo)
            calls.append(input_text)
            if input_text.startswith("rgen "):
                return CompletedProcess(command, 86 if reference else 0, "ERR 7 4142\n", "")
            word = int(reference and cwd.name == "default-O0")
            return CompletedProcess(command, 0, f"OK 0 1 {word:016x}\n", "")

        args = SimpleNamespace(seed=1, random_cases=0, lapack=None, profiles=("debug", "release"), report=None)
        metadata = {"source_sha256": {"external/lapack/BLAS/SRC/dnrm2.f": "digest"}}
        with (patch.object(oracle, "prepare", return_value=(args, None, "compiler", {})),
              patch.object(oracle, "metadata", return_value=metadata),
              patch.object(oracle, "stage_sources", return_value=[]),
              patch.object(oracle, "compile_oracles", compile_pair),
              patch.object(oracle, "build_rust", return_value=Path("rust")),
              patch.object(oracle, "write_report", side_effect=lambda _, report: report),
              patch.object(oracle, "corpus_hash", wraps=oracle.corpus_hash) as hashes,
              patch.object(oracle, "map_cases", wraps=oracle.map_cases) as dispatch,
              patch.object(rgen, "make_corpus", return_value=cases),
              patch.object(rgen, "run", run),
              patch.object(rgen, "protocol", wraps=rgen.protocol) as encoded):
            report = rgen.main()
        self.assertEqual(encoded.call_count, len(cases))
        self.assertEqual(hashes.call_count, 1 + 4 + 2)
        self.assertEqual(dispatch.call_count, 6)
        self.assertCountEqual(calls, [rgen.protocol(case) for case in cases] * 6)
        self.assertEqual(report["corpus_sha256"], oracle.corpus_hash(cases))
        self.assertFalse(report["passed"])
        self.assertTrue(report["explicit_frontend_passed"])
        self.assertEqual(report["original_fortran_O0_vs_O3"]["failed_cases"], 1)
        for label, lowering in report["fortran_matmul_lowering"].items():
            self.assertEqual(lowering["runtime_matmul_references"], [f"{label} matmul_r8"])
        for row in report["comparisons"] + report["explicit_frontend_comparisons"]:
            self.assertEqual(row["fatal_cases"], 1)
            self.assertEqual(row["failed_cases"], int(row["configuration"] == "default-O0"))
            records = [dict(kind="OK", code=0, message="", bits=(0,), exit_code=0),
                       dict(kind="ERR", code=7, message="AB", bits=(), exit_code=0)]
            self.assertEqual(row["rust_output_sha256"], oracle.corpus_hash(records))
            records[0]["bits"] = (row["failed_cases"],)
            records[1]["exit_code"] = 86
            self.assertEqual(row["fortran_output_sha256"], oracle.corpus_hash(records))
