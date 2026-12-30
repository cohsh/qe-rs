"""Keep supplemental BLAS evidence independent of the default comparison."""
import unittest

import validate_w90_localisation as localisation


class ProviderChecks(unittest.TestCase):
    def setUp(self):
        stage = localisation.SIZES
        paired = dict(cases=1, stage_values=stage.copy(), output_values=sum(stage.values()), failed_cases=0)
        sources = localisation.REQUIRED["pinned_blas"]
        self.bundle = dict(required=True, passed=True, added_sources=sources,
                           comparisons=[dict(paired, rust_profile=p, fortran_flags=[f])
                                        for p in ("debug", "release") for f in ("-O0", "-O3")],
                           versus_default={f: paired.copy() for f in ("-O0", "-O3")})
        self.report = dict(reference_variants={"pinned_blas": self.bundle}, cases=1, passed=True,
                           source_sha256=dict.fromkeys(sources, "a"*64))

    def test_complete_or_missing_provider(self):
        self.assertTrue(localisation.coverage(self.report))
        self.assertFalse(localisation.coverage(self.report | {"reference_variants": {}}))
        self.bundle["required"] = False
        self.assertFalse(localisation.coverage(self.report))

    def test_reject_repeated_optimisation_and_incomplete_stages(self):
        rows = self.bundle["comparisons"]
        rows[0]["stage_values"] = {}
        self.assertFalse(localisation.coverage(self.report))
        rows[0] = rows[-1]
        self.assertFalse(localisation.coverage(self.report))

    def test_failed_reference_must_fail_the_suite(self):
        self.bundle["comparisons"][1]["failed_cases"] = 1
        self.assertFalse(localisation.coverage(self.report))
        self.bundle["passed"] = False
        self.assertFalse(localisation.coverage(self.report))
        self.report["passed"] = False
        self.assertTrue(localisation.coverage(self.report))
