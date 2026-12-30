"""Check the numerical boundary of the serial wavefunction probe."""
import unittest

import oracle
import validate_pw_action as action
import verify


class PlaneWaveAction(unittest.TestCase):
    def setUp(self):
        self.case = next(action.corpus(17))
        self.sizes = action.layout(self.case[0], 1)
        self.words = [0] * sum(self.sizes.values())
        self.words[2] = oracle.float_bits(1.)

    def test_inactive_and_index_words_remain_exact(self):
        ref = self.sizes, self.words
        for field, expected in ((0, 1), (self.sizes["basis"], 0), (-1, 1)):
            with self.subTest(field=field):
                altered = self.words.copy()
                altered[field] = oracle.float_bits(-0.)
                row = action.compare([self.case], [ref], [(self.sizes, altered)])
                self.assertEqual(row["failed_cases"], expected)

    def test_cannot_omit_a_stage_or_return_an_extra_column(self):
        line = " ".join(f"{word:016x}" for word in self.words)
        self.assertEqual(action.parse_output(line, [self.case]), [(self.sizes, tuple(self.words))])
        with self.assertRaises(RuntimeError):
            action.parse_output(line + " 0000000000000000", [self.case])
        runs = [dict(rust_profile=p, fortran_flags=[opt], stage_values=self.sizes,
                     output_values=len(self.words), cases=1, failed_cases=0)
                for p in ("debug", "release") for opt in ("-O0", "-O3")]
        report = dict(reference_commit=verify.REFERENCE_COMMIT, cases=1, comparisons=runs, passed=True)
        verify.report_counts("pw_action", report)
        runs[1]["stage_values"] = {k: v for k, v in self.sizes.items() if k != "local"}
        with self.assertRaisesRegex(ValueError, "plane-wave"):
            verify.report_counts("pw_action", report)
