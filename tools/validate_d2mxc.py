"""Compare the PHonon second density derivative with the pinned external function."""
from functools import partial
import math
import random
import sys

import oracle as harness
import translation
from port2rust_pin import core


SOURCE = "PHonon/PH/d2mxc.f90"
# Allow for the real exponent, integer power chains and the six-term polynomial.
# A relative bound keeps very small responses distinguishable from zero.
TOL = 64 * sys.float_info.epsilon
RESIDUAL = core.Rule("absolute_relative", atol=TOL, rtol=0.0)


def corpus(seed, random_cases):
    rng = random.Random(seed)
    # Bracket rs = 1 using the rounded constant from the source, including
    # adjacent densities that round to the same radius.
    center = 0.620350490899400 ** 3
    lower = upper = center
    yield center
    for _ in range(12):
        lower = math.nextafter(lower, 0)
        upper = math.nextafter(upper, math.inf)
        yield lower
        yield upper
    yield from (0.5e-30, 1e-30, math.nextafter(1e-30, 1), 1e-6, 0.125, 0.5, 1.0, 64.0, 1e12)
    for _ in range(random_cases):
        yield 10 ** rng.uniform(-30, 12)


def compare(cases, expected, actual):
    maximum = 0.0
    failures = exact = 0
    examples = []
    for density, (left,), (right,) in zip(cases, expected, actual, strict=True):
        a, b = map(harness.bits_float, (left, right))
        exact += left == right
        # The observable is the dimensionless residual. Divide before
        # comparing to zero to preserve rounding at the relative boundary.
        residual = (a - b) / a if a > 0 and math.isfinite(a) else math.inf
        check = core.compare_f64(0, harness.float_bits(residual), rule=RESIDUAL, exact_zero=False)
        error = check.error
        if math.isfinite(error):
            maximum = max(maximum, error)
        if not check.passed:
            failures += 1
            if len(examples) < 8:
                examples.append(dict(rho_bits=density, reference_bits=left, rust_bits=right))
    return dict(cases=len(cases), failed_cases=failures, exact_bit_matches=exact,
                maximum_finite_relative_error=maximum, failure_examples=examples)


def main():
    parser = harness.comparison_parser(__doc__, seed=0x50484432, random_cases=256)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    raw = harness.pinned_blob(source, SOURCE)
    definition = translation.describe(raw, SOURCE, "Fortran", "d2mxc")
    # The external function only reads rho. Its callers apply the sign and cutoff.
    driver = translation.emit(raw, definition, "driver", ["rho"])
    cases = list(map(harness.float_bits, corpus(args.seed, args.random_cases)))
    inputs = "".join(f"{word:016x}\n" for word in cases)
    files = ("src/ph/mod.rs", "src/xc/corr_lda.rs", "tools/d2mxc_probe.rs")
    report = harness.metadata(compiler, env, __file__, files)
    report["comparison_tools_sha256"].update(harness.source_hashes(translation.HELPERS))
    report.update(seed=args.seed, cases=len(cases), comparisons=[], corpus_sha256=harness.sha(inputs.encode()),
                  oracle_driver_sha256=harness.sha(driver.encode()), acceptance={"relative": TOL, "positive": True},
                  scope="Serial positive densities including both sides of rs = 1 and the caller cutoff")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=("Modules/kind.f90", SOURCE), driver=driver, cases=cases, inputs=inputs,
                            parse_output=partial(harness.parse_hex_records, width=1), compare=compare)
    return harness.finish(args, report, values="cases")


if __name__ == "__main__":
    harness.cli(main, "PHonon d2mxc")
