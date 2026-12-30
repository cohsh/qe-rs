"""Exercise the rgen process boundary and reporting with synthetic replies."""
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import oracle
import validate_rgen as rgen


class IndependentProbes(unittest.TestCase):
    def test_agreement_uses_every_record_and_the_original_nan_policy(self):
        def ok(*bits):
            return dict(kind="OK", code=0, message="", bits=bits)

        zero = ok(0)
        negative = ok(1 << 63)
        nan = ok(0x7FF8000000000001)
        other_nan = ok(0xFFF8000000000002)
        stopped = dict(kind="ERR", code=5, message="rgen:too many r-vectors", bits=())
        # Include a mismatch beyond compare's sixteen-example display limit.
        o0 = [nan, zero, negative, zero, stopped] + [zero] * 17
        o3 = [other_nan, zero, zero, negative, zero] + [zero] * 17
        rust = [nan, negative, negative, negative, ok(0, 0)] + [negative] * 17
        cases = [dict(name=f"case-{i}", op="rgen", input_line="synthetic") for i in range(len(rust))]

        def matches(left, right):
            flags = []
            row = rgen.compare(cases, left, right, matches=flags)
            self.assertEqual(row["failed_cases"], flags.count(False))
            return flags

        result = rgen.default_agreement(cases, matches(o0, o3), matches(o0, rust), matches(o3, rust))
        self.assertEqual(result["counts"], dict(all_agree=1, fortran_agrees_rust_differs=18,
                                                rust_matches_O0_only=1, rust_matches_O3_only=1,
                                                all_differ=1))
        differences = result["differing_cases"]
        self.assertEqual(differences["fortran_agrees_rust_differs"][-1], "case-21")
        self.assertEqual(differences["rust_matches_O0_only"], ["case-2"])
        self.assertEqual(differences["rust_matches_O3_only"], ["case-3"])
        self.assertEqual(differences["all_differ"], ["case-4"])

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
        supplementary = rgen.matmul_cases()
        self.assertEqual([case["name"] for case in supplementary], ["dtau-times-bg", "at-times-ds"])
        self.assertTrue(all(len(case["bits"]) == 22 for case in supplementary))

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
            if input_text.startswith("rgen 512 "):
                # Deliberately disagree in every extra case, even for the frontend.
                first = int(reference)
                return CompletedProcess(command, 0, f"OK 1 4 {first:016x} 0 0 0\n", "")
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
        self.assertEqual(encoded.call_count, len(cases) + len(supplementary))
        self.assertEqual(hashes.call_count, 1 + 4 + 2)
        self.assertEqual(dispatch.call_count, 6)
        self.assertCountEqual(calls, [rgen.protocol(case) for case in cases + supplementary] * 6)
        self.assertEqual(report["corpus_sha256"], oracle.corpus_hash(cases))
        self.assertEqual(report["cases"], len(cases))
        self.assertEqual(report["case_operations"], {"norm": 1, "rgen": 1})
        for case in supplementary:
            row = report["matmul_diagnostics"][case["name"]]
            self.assertEqual(row["input"], rgen.protocol(case).strip())
            self.assertEqual(len(row["outputs"]), 6)
            for label, record in row["outputs"].items():
                word = int(not label.startswith("rust-"))
                self.assertEqual(record["bits"][0], f"{word:016x}")
        for profile in args.profiles:
            row = report["default_agreement"][profile]
            self.assertEqual(row["counts"]["all_agree"], 1)
            self.assertEqual(row["differing_cases"], {"rust_matches_O3_only": ["zero"]})
        self.assertFalse(report["passed"])
        self.assertTrue(report["explicit_frontend_passed"])
        self.assertEqual(report["original_fortran_O0_vs_O3"]["failed_cases"], 1)
        for label, lowering in report["fortran_matmul_lowering"].items():
            self.assertEqual(lowering["runtime_matmul_references"], [f"{label} matmul_r8"])
        for row in report["comparisons"] + report["explicit_frontend_comparisons"]:
            self.assertEqual(row["cases"], len(cases))
            self.assertEqual(row["fatal_cases"], 1)
            self.assertEqual(row["failed_cases"], int(row["configuration"] == "default-O0"))
            records = [dict(kind="OK", code=0, message="", bits=(0,), exit_code=0),
                       dict(kind="ERR", code=7, message="AB", bits=(), exit_code=0)]
            self.assertEqual(row["rust_output_sha256"], oracle.corpus_hash(records))
            records[0]["bits"] = (row["failed_cases"],)
            records[1]["exit_code"] = 86
            self.assertEqual(row["fortran_output_sha256"], oracle.corpus_hash(records))
