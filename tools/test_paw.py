"""Check the records, limits and completeness of the PAW one-center comparison."""
from collections import Counter
from itertools import pairwise
import math
from pathlib import Path
import re
import unittest

import oracle
from reference_inventory import inventory
import validate_paw as paw
import verify


def record(words):
    return " ".join(f"{word:016x}" for word in words)


class PawOneCenter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = list(paw.corpus(17, 3))
        cls.case = next(case for case in cls.cases if case[1] == "state-2")
        cls.ones = [oracle.float_bits(1.0)] * sum(paw.STATE.values())

    def judge(self, candidate):
        return paw.compare([self.case], [self.ones], [candidate])

    def test_records_from_atomic_occupations_precede_those_with_noise(self):
        self.assertEqual({category for _, category, _ in self.cases}, set(paw.STAGES))
        self.assertEqual(list(paw.corpus(17, 0)), self.cases[:-3])
        starts = []
        for name, category, words in self.cases:
            with self.subTest(case=name):
                self.assertEqual(len(words), paw.WORDS)
                values = list(map(oracle.bits_float, words))
                task, crystal, nspin, start, seed, npe, irr, nsymq, isymq = map(int, values[:9])
                starts.append(start)
                self.assertEqual(category, f"{paw.TASKS[task]}-{nspin if task else paw.CRYSTALS[crystal]}")
                self.assertIn(seed, paw.SEEDS)
                self.assertTrue(1 <= npe <= paw.NPERTX and 1 <= irr <= paw.MODES)
                self.assertTrue(1 <= nsymq <= paw.NSYM[crystal] and 1 <= isymq <= paw.NSYM[crystal])
                # The second channel of an unpolarized crystal is not used.
                offset = paw.INPUT["header"]
                for field in ("change", "other"):
                    half = paw.INPUT[field] // 2
                    self.assertEqual(any(values[offset + half:offset + 2*half]), nspin == 2)
                    offset += 2*half
        self.assertEqual(starts, sorted(starts, key=bool))
        self.assertEqual(set(starts), {0, 1, 2})

    def test_program_reads_every_word_of_a_record_once(self):
        text = paw.program()
        self.assertNotIn("@", text)
        spans = sorted((int(a), int(b)) for a, b in re.findall(r"\bv\((\d+):(\d+)\)", text))
        self.assertEqual((spans[0][0], spans[-1][1]), (1, paw.WORDS))
        self.assertTrue(all(left[1] + 1 == right[0] for left, right in pairwise(spans)))

    def test_every_record_starts_with_the_default_thresholds(self):
        # Potentials follow the response with two spin channels, which leaves other thresholds behind.
        categories = [category for _, category, _ in self.cases]
        self.assertIn("state", {name.split("-")[0] for name in categories[categories.index("response-2") + 1:]})
        record_start = paw.PROGRAM[paw.PROGRAM.index("read(input_unit"):paw.PROGRAM.index("select case")]
        self.assertIn("call xclib_set_threshold('gga',1.0e-6_dp,1.0e-10_dp)", record_start)

    def test_sources_and_data_are_pinned(self):
        entries = inventory()
        names = [Path(path).name for path in paw.SOURCES]
        self.assertEqual(len(names), len(set(names)))
        self.assertLessEqual({*paw.SOURCES, *paw.UNITS}, entries.keys())
        for path, blob in paw.DATA.values():
            self.assertEqual(entries[path]["oid"], blob)

    def test_every_stage_keeps_its_limit(self):
        offset = 0
        for stage, size in paw.STATE.items():
            limit = math.fsum(paw.LIMITS[stage])
            for change, failed in ((limit/2, 0), (2*limit + paw.EPS, 1)):
                with self.subTest(stage=stage, failed=failed):
                    candidate = self.ones.copy()
                    candidate[offset + size - 1] = oracle.float_bits(1.0 + change)
                    row = self.judge(candidate)
                    self.assertEqual(row["failed_cases"], failed)
                    self.assertEqual(row["stage_values"], paw.STATE)
                    self.assertEqual([item["field"] for item in row["failure_examples"]], [stage]*failed)
            offset += size
        self.assertEqual(offset, len(self.ones))

    def test_sign_of_zero_is_counted_and_nonfinite_values_fail(self):
        zeros = [0] * len(self.ones)
        row = paw.compare([self.case], [zeros], [[oracle.float_bits(-0.0), *zeros[1:]]])
        self.assertEqual((row["failed_cases"], row["exact_bit_matches"]), (0, len(zeros) - 1))
        for value in (math.nan, math.inf):
            self.assertEqual(self.judge([oracle.float_bits(value), *self.ones[1:]])["failed_cases"], 1)

    def test_output_needs_complete_records(self):
        line = record(self.ones)
        self.assertEqual(paw.parse_output(line, [self.case]), [tuple(self.ones)])
        for words in (self.ones[1:], [*self.ones, 0]):
            with self.assertRaises(RuntimeError):
                paw.parse_output(record(words), [self.case])
        with self.assertRaises(ValueError):
            paw.parse_output(line, [self.case]*2)

    def test_evidence_needs_every_category_and_array(self):
        categories = Counter(category for _, category, _ in self.cases)
        stages = Counter()
        for _, category, _ in self.cases:
            stages.update(paw.STAGES[category])
        rows = [dict(rust_profile=profile, fortran_flags=[flag], cases=len(self.cases), failed_cases=0,
                     stage_values=dict(stages), output_values=sum(stages.values()))
                for profile in ("debug", "release") for flag in ("-O0", "-O3")]
        report = dict(reference_commit=verify.REFERENCE_COMMIT, lapack_commit=oracle.LAPACK_COMMIT,
                      routines=paw.ROUTINES, cases=len(self.cases), case_categories=dict(categories),
                      comparisons=rows, passed=True)
        self.assertEqual(verify.report_counts("paw", report)["comparison_records"], 4)
        fewer = dict(categories)
        fewer["state-1"] += fewer.pop("response-1")
        missing = {stage: size for stage, size in stages.items() if stage != "int3"}
        for change in (dict(case_categories=fewer),
                       dict(comparisons=[*rows[:3], dict(rows[3], stage_values=missing)]),
                       dict(comparisons=[*rows[:3], dict(rows[3], output_values=sum(stages.values()) - 1)])):
            with self.assertRaisesRegex(ValueError, "incomplete paw"):
                verify.report_counts("paw", dict(report, **change))


if __name__ == "__main__":
    unittest.main()
