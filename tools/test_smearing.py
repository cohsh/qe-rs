"""Check the comparison rules independently of numerical execution."""
import math
import unittest

import oracle
import validate_smearing as smearing


class SmearingComparison(unittest.TestCase):
    def test_inactive_columns_keep_signed_zero_and_do_not_use_tolerance(self):
        case = next(item for item in smearing.corpus(1, 0) if item[1] == 2)
        reference = [0] * 14
        reference[5:7] = case[2][9:11]
        result = reference.copy()
        result[4] = oracle.float_bits(smearing.TOL)
        compare = lambda: smearing.compare([case], [reference], [result])
        self.assertEqual(compare()["failed_cases"], 0)
        result[5] = 0
        self.assertEqual(compare()["failed_cases"], 1)
        result[5] = reference[5]
        for value in (2 * smearing.TOL, math.inf, math.nan):
            result[4] = oracle.float_bits(value)
            self.assertEqual(compare()["failed_cases"], 1)

    def test_small_fermi_tail_must_not_be_rounded_to_zero(self):
        case = next(smearing.corpus(1, 0))
        expected = [oracle.float_bits(math.exp(-200.0))] + [0] * 13
        self.assertEqual(smearing.compare([case], [expected], [[0] * 14])["failed_cases"], 1)

    def test_zero_temperature_rejects_shared_invalid_values(self):
        case = next(smearing.corpus(1, 0))
        for value in (math.nan, math.inf, 0.25):
            record = [0] * 14
            record[10] = oracle.float_bits(value)
            self.assertEqual(smearing.compare([case], [record], [record])["failed_cases"], 1)

    def test_phonon_dos_has_its_own_reference_field(self):
        case = next(smearing.corpus(1, 0))
        expected = [0] * 14
        got = expected.copy()
        got[-1] = oracle.float_bits(1.0)
        row = smearing.compare([case], [expected], [got])
        self.assertEqual(row["failed_cases"], 1)
        self.assertEqual(row["failure_examples"][0]["field"], 13)

    def test_missing_record_is_an_error(self):
        with self.assertRaises(RuntimeError):
            oracle.parse_hex_records("", [object()], width=14)
