"""Exercise spherical harmonic diagnostics without running either implementation."""
import math
import sys
import unittest

from oracle import float_bits
import validate_ylmr2 as ylm


class HarmonicComparison(unittest.TestCase):
    @staticmethod
    def row(left, right, *, ng=1, initial=None, lmax2=None):
        case = dict(name="grid", ng=ng, lmax2=len(left) // ng if lmax2 is None else lmax2,
                    initial=(0,) * len(left) if initial is None else initial)
        return ylm.compare([case], [dict(status="ok", values=left)], [dict(status="ok", values=right)])

    def test_hex_records_include_empty_arrays_and_preserve_ieee_words(self):
        case = dict(name="empty", ng=0, lmax2=2, g=(), gg=(),
                    initial=(float_bits(-0.0), 0x7ff0000000000001, 1))
        words = "8000000000000000 7ff0000000000001 0000000000000001"
        self.assertEqual(ylm.serialize([case]), f"2 0 0 0 3\n\n\n{words}\n")
        self.assertEqual(ylm.parse_output(f"ok {words.upper()}\n", [case])[0]["values"], case["initial"])
        for output in ("", "ok 0 0", "ok 0 0 10000000000000000", "ok 0 0 -1"):
            with self.subTest(output=output), self.assertRaises(RuntimeError):
                ylm.parse_output(output, [case])

    def test_mixed_class_counts_and_column_major_failure_positions(self):
        neg, one = float_bits(-0.0), float_bits(1.0)
        inf, nan = float_bits(math.inf), 0x7ff8000000000001
        left = [0, neg, one, one, inf, inf | neg, nan, nan, 1, nan, inf, neg]
        right = [neg, neg, one, one + 1, inf, inf, nan, nan ^ neg ^ 1, 1, one, nan, one]
        result = self.row(left, right, ng=2)
        examples = result.pop("failure_examples")
        self.assertEqual(result, {
            "cases_compared": 1, "fatal_diagnostics_compared": 0, "output_values": 12,
            "bitwise_equal_values": 5, "finite_values_with_bit_differences": 3,
            "signed_zero_bit_differences": 1, "differing_nan_bits": 1,
            "differing_nan_signs": 1, "differing_nan_payloads": 1,
            "nonfinite_classification_mismatches": 3, "untouched_values_compared": 0,
            "failures": 4, "max_abs_error": 1.0, "max_relative_error_nonzero_oracle": math.ulp(1.0),
            "oracle_output_classes": {"finite-nonzero": 3, "nan": 3, "infinite": 3, "zero": 3},
        })
        self.assertEqual([(r["output_index"], r["vector"], r["harmonic"]) for r in examples],
                         [(5, 1, 2), (9, 1, 4), (10, 0, 5), (11, 1, 5)])

    def test_untouched_storage_requires_the_initial_bits_even_for_equal_outputs(self):
        nan = 0x7ff8000000000001
        left = [0, nan, 0]
        right = [0, nan + 1, 0]
        for ng, lmax2, untouched in ((1, 1, 2), (-1, -2, 3)):
            result = self.row(left, right, ng=ng, lmax2=lmax2, initial=[0, nan, float_bits(-0.0)])
            self.assertEqual(result["untouched_values_compared"], untouched)
            self.assertEqual(result["differing_nan_bits"], 1)
            self.assertEqual([r["output_index"] for r in result["failure_examples"]], [1, 2])

    def test_tolerance_boundary_overflow_and_limited_examples(self):
        edge = float_bits(ylm.ABS_TOLERANCE)
        result = self.row([0] * 11, [edge] + [edge + 1] * 10)
        self.assertEqual(result["failures"], 10)
        self.assertEqual([r["output_index"] for r in result["failure_examples"]], list(range(1, 9)))
        self.assertEqual(result["max_relative_error_nonzero_oracle"], 0.0)
        largest = sys.float_info.max
        overflow = self.row([float_bits(largest)], [float_bits(-largest)])
        self.assertEqual(overflow["max_abs_error"], "infinity")
        self.assertEqual(overflow["max_relative_error_nonzero_oracle"], "infinity")

    def test_diagnostic_mismatch_keeps_both_records(self):
        cases = [dict(name="invalid")]
        wanted = ylm.parse_output("fatal|21| ylmr2|bad input\n", cases)
        got = ylm.parse_output("fatal|22| ylmr2|bad input\n", cases)
        result = ylm.compare(cases, wanted, got)
        self.assertEqual(result["fatal_diagnostics_compared"], 1)
        self.assertEqual(result["failures"], 1)
        self.assertEqual(result["failure_examples"], [
            {"case": "invalid", "fortran": wanted[0], "rust": got[0]}])
