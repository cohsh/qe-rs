"""Ensure long records preserve bitwise padding, NaN and signed-zero obligations."""

import unittest

import oracle


class MatrixWords(unittest.TestCase):
    cases = (("panel", "guard", (0,)),)
    words = (0, 1 << 63, 0x7FF8000000000001, 0x7FF0000000000000, oracle.float_bits(-17.0)) * 1024

    def test_equal_record_keeps_all_class_counts(self):
        result = oracle.compare_words(self.cases, [self.words], [tuple(list(self.words))], "bitwise")
        self.assertEqual(result["oracle_output_classes"],
                         {"zero": 2048, "nan": 1024, "infinite": 1024, "finite-nonzero": 1024})
        self.assertEqual(result["exact_bit_matches"], 5120)
        self.assertEqual(result["failures"], 0)

    def test_last_component_and_nan_payload_are_checked(self):
        other = list(self.words)
        other[2] ^= 2
        other[-1] ^= 1
        other[1] = 0
        for mode, count in (("bitwise", 3), ("classification", 2)):
            result = oracle.compare_words(self.cases, [self.words], [tuple(other)], mode)
            self.assertEqual(result["failures"], count)
            self.assertEqual(result["differing_nan_payloads"], 1)
            self.assertEqual(result["failures_by_output"][5119], 1)
        with self.assertRaises(ValueError):
            oracle.compare_words(self.cases, [self.words], [self.words[:-1]], "classification")
