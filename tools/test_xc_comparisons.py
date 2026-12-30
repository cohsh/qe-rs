"""Check numerical and storage criteria independently of native execution."""
import math
import unittest

import oracle
import validate_d2mxc as ph
import validate_pbecor as pbe
import validate_pz as pz


class XcComparisons(unittest.TestCase):
    def test_scaled_bound_rounds_before_multiplication(self):
        reference = 2.0 ** -53
        tolerance = 3 * 2.0 ** -42
        left = oracle.float_bits(reference)
        edge = oracle.float_bits(reference + tolerance)
        self.assertEqual(oracle.finite_match(left, edge, tolerance), (True, tolerance))
        self.assertEqual(oracle.finite_match(left, edge + 1, tolerance),
                         (False, math.nextafter(tolerance, math.inf)))

    def test_density_response_is_strictly_relative(self):
        value = oracle.float_bits(1e-18)
        for bad in (0.0, -1e-18, 1.001e-18, math.inf, math.nan):
            got = oracle.float_bits(bad)
            self.assertEqual(ph.compare([0], [(value,)], [(got,)])["failed_cases"], 1)
        self.assertEqual(ph.compare([0], [(value,)], [(value + 1,)])["failed_cases"], 0)

    def test_pz_finite_and_exact_zero(self):
        case = next(pz.corpus())
        for a, b in ((0.0, -0.0), (0.0, 1e-25), (math.nan, math.nan), (math.inf, math.inf)):
            row = pz.compare([case], [(0, oracle.float_bits(a))], [(0, oracle.float_bits(b))])
            self.assertEqual(row["failed_cases"], 1)

    def test_pbe_retention_is_per_process_and_exact(self):
        case = next(case for case in pbe.corpus()
                    if case.routine == "corpbe" and case.lgga == 0 and case.mode == "KEEP")
        one = oracle.float_bits(1.0)
        source = (one,) * case.extent
        rust = (one + 1,) * case.extent
        expected = (False, [(source, source)])
        actual = (True, [(rust, rust)])
        row = pbe.compare([case], expected, actual)
        self.assertEqual((row["retained_values"], row["failed_cases"]), (3, 0))
        actual = (True, [(rust, (*rust[:-1], one))])
        self.assertEqual(pbe.compare([case], expected, actual)["failed_cases"], 1)
        with self.assertRaises(RuntimeError):
            pbe.compare([case], expected, expected)
