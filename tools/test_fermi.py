"""Synthetic checks on the PW Fermi energy observation protocol."""
import math
import unittest

import oracle
import validate_fermi as fermi
import verify


class FermiObservations(unittest.TestCase):
    def test_ordered_warnings_same_in_both_protocols(self):
        numbers = " ".join(["0000000000000000"] * fermi.WIDTH)
        messages = ("     Spin Component #  1\n"
                    "     Warning: too many iterations in bisection     Ef (eV) =      1.000000 Num. electrons =   0.500000\n"
                    "     Spin Component #  1\n"
                    "     Minimization algorithm failed to find Fermi energy: reverting to bisection\n"
                    "     Possible cause: smearing is larger than the electronic band-gap.\n")
        expected = fermi.parse_output(messages + "mix\n" + numbers, [None])
        got = fermi.parse_output("warning 1 1\nwarning 1 3\nmix\n" + numbers, [None])
        self.assertEqual(got, expected)
        newton = "Warning: too many iterations in Newtons minimization\nEf (eV) = 1.000000 Num. electrons = 0.500000  Num. steps = 300\n"
        self.assertEqual(fermi.parse_output("mix\n" + newton + numbers, [None])[0][0], ((), ((0, 2),)))
        for text in ("mix\nmix\n" + numbers, "Spin Component # 1\nwarning 2 3\nmix\n" + numbers,
                     newton.splitlines()[0] + "\nmix\n" + numbers, messages, "warning 0 3\n", numbers + "\nwarning 1 1", numbers[:-17], "unknown\n" + numbers):
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                fermi.parse_output(text, [None])

    def test_spins_keep_all_inactive_words_for_both_calls(self):
        case = next(item for item in fermi.corpus() if item[1] == 2)
        record = [0] * fermi.WIDTH
        record[5:8] = record[13:16] = case[2][13:16]
        expected = [(((), ()), record)]
        row = fermi.compare([case], expected, expected)
        self.assertEqual((row["retained_values"], row["failed_cases"]), (6, 0))
        for index in (5, 13):
            got = record.copy()
            got[index] = 0
            self.assertEqual(fermi.compare([case], expected, [(((), ()), got)])["failed_cases"], 1)
        self.assertEqual(fermi.compare([case], expected, [((((2, 3),), ()), record)])["failed_cases"], 1)
        record[3] = oracle.float_bits(math.inf)
        self.assertEqual(fermi.compare([case], expected, expected)["failed_cases"], 1)

    def test_reject_missing_mixed_results_or_fallback(self):
        rows = [dict(cases=3, failed_cases=0, output_values=57, retained_values=12,
                     fallbacks=6, narrow_cases=3, rust_profile=profile, fortran_flags=[opt])
                for profile in ("debug", "release") for opt in ("-O0", "-O3")]
        data = dict(cases=3, passed=True, comparisons=rows, reference_commit=oracle.REFERENCE_COMMIT,
                    cases_by_spin={"0": 1, "1": 1, "2": 1})
        self.assertEqual(verify.report_counts("fermi", data)["comparison_records"], 4)
        for field in ("output_values", "retained_values", "fallbacks", "narrow_cases"):
            bad = data | {"comparisons": [rows[0] | {field: 0}, *rows[1:]]}
            with self.assertRaisesRegex(ValueError, "incomplete Fermi"):
                verify.report_counts("fermi", bad)
