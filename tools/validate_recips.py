#!/usr/bin/env python3
"""Compare Rust recips with unmodified, commit-pinned QE Fortran processes.

No third-party Python packages are required. Default acceptance compares every
f64 bit for non-NaNs, including signed zeros and infinities. NaN pairs may have
different signs/payloads; those differences are counted and reported. Optional
``--nan-policy bitwise`` requires identical NaN bits too, and may fail solely
because compiler optimization changes NaN propagation. Neither policy establishes
compatibility for other platforms, compilers, QE routines, or floating-point
exception flags/trapping modes.
"""

import math
import random
import sys

import oracle as harness
from oracle import float_bits


SOURCE_FILES = ("Modules/kind.f90", "Modules/recips.f90")
FORTRAN_DRIVER = """program recips_oracle
  use kinds, only: DP, i8b
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end
  implicit none
  real(DP) :: a(3,3), b(3,3)
  integer(i8b) :: input_bits(9), output_bits(9)
  integer :: status
  if (storage_size(0.0_DP) /= 64 .or. radix(0.0_DP) /= 2 .or. &
      digits(0.0_DP) /= 53 .or. maxexponent(0.0_DP) /= 1024 .or. &
      minexponent(0.0_DP) /= -1021 .or. bit_size(0_i8b) /= 64) &
      error stop 'Oracle requires IEEE binary64 DP and 64-bit i8b'
  do
    read(input_unit, '(9(Z16,1X))', iostat=status) input_bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'Invalid input bit pattern record'
    a = reshape(transfer(input_bits, [0.0_DP], 9), [3,3])
    call recips(a(:,1), a(:,2), a(:,3), b(:,1), b(:,2), b(:,3))
    output_bits = transfer(b, output_bits)
    write(output_unit, '(9(Z16.16,1X))') output_bits
  end do
end program recips_oracle
"""


def corpus(seed, random_cases):
    """Generate vector-major binary64 inputs, including exceptional values."""
    cases = []

    def add(name, category, values):
        assert len(values) == 9
        cases.append((name, category, tuple(float_bits(x) for x in values)))

    def add_bits(name, values):
        assert len(values) == 9
        cases.append((name, "raw-bits", tuple(values)))

    identity = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    add("identity", "fixed", identity)
    add("skew", "fixed", (2.0, 1.0, -1.0, 0.0, 3.0, 2.0, 1.0, -2.0, 4.0))
    add("left-handed", "fixed", (-2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 8.0))
    add("permuted-left-handed", "fixed", (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    add("all-negative", "fixed", (-2.0, -1.0, -3.0, -4.0, -7.0, -2.0, -1.0, -9.0, -5.0))
    add("zero-cell", "singular", (0.0,) * 9)
    add("negative-zero-cell", "singular", (-0.0,) * 9)
    add("rank-one", "singular", (1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0))
    add("rank-two", "singular", (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    add("duplicate-vectors", "singular", (2.0, -1.0, 3.0, 2.0, -1.0, 3.0, 1.0, 4.0, -7.0))
    add("signed-zero-diagonal", "fixed", (1.0, -0.0, -0.0, -0.0, 1.0, -0.0, -0.0, -0.0, 1.0))
    for index, value in enumerate((math.inf, -math.inf, sys.float_info.max, sys.float_info.min, math.ulp(0.0))):
        diagonal = tuple(value if i in (0, 4, 8) else 0.0 for i in range(9))
        add(f"ieee-diagonal-{index}", "ieee-extreme", diagonal)
        first = (value,) + identity[1:]
        add(f"ieee-first-{index}", "ieee-extreme", first)
    for payload in (0x7FF8000000000001, 0xFFF8000000001234, 0x7FF0000000000001):
        for index in (0, 1, 4, 8):
            values = [float_bits(x) for x in identity]
            values[index] = payload
            add_bits(f"nan-{payload:016x}-at-{index}", values)
    for exponent in (-1074, -1070, -1022, -800, -400, -340, -339, -170, -1, 0, 1, 170, 339, 340, 400, 800, 1000, 1020):
        for sign in (-1.0, 1.0):
            scale = sign * math.ldexp(1.0, exponent)
            add(f"scale-{exponent}-{sign}", "scaled", tuple(x * scale for x in identity))

    rng = random.Random(seed)
    for index in range(random_cases):
        mode = index % 5
        if mode == 0:
            add(f"uniform-{index}", "random-uniform", [rng.uniform(-8.0, 8.0) for _ in range(9)])
        elif mode == 1:
            values = [math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(-300, 300)) for _ in range(9)]
            add(f"dynamic-{index}", "random-dynamic", values)
        elif mode == 2:
            a1 = [float(rng.randint(-16, 16)) for _ in range(3)]
            a2 = [float(rng.randint(-16, 16)) for _ in range(3)]
            a3 = [x + y for x, y in zip(a1, a2)]
            if index % 2:
                position = rng.randrange(3)
                a3[position] = math.nextafter(a3[position], math.inf)
            add(f"near-singular-{index}", "random-near-singular", a1 + a2 + a3)
        elif mode == 3:
            exponent = rng.randint(-1070, 1020)
            values = [math.ldexp(rng.uniform(-1.0, 1.0), exponent) for _ in range(9)]
            add(f"scaled-{index}", "random-scaled", values)
        else:
            add_bits(f"raw-{index}", [rng.getrandbits(64) for _ in range(9)])
    return cases


def main():
    parser = harness.comparison_parser(__doc__, seed=0x51453736, random_cases=4096)
    parser.add_argument("--nan-policy", choices=("bitwise", "classification"), default="classification")
    args, source, compiler, env = harness.prepare(parser)
    cases = corpus(args.seed, args.random_cases)
    report = harness.metadata(compiler, env, __file__, ("src/lattice.rs", "src/cell/mod.rs", "tools/recips_probe.rs"))
    report.update(
        nan_policy_description="All 64 bits, including NaN sign and payload, must agree." if args.nan_policy == "bitwise" else "NaN pairs may differ in sign/payload; every other bit must agree.",
        limits="Local recips evidence only; no guarantee for other platforms, compiler flags, QE routines, exception flags, or trapping modes.",
    )
    return harness.vector_batch(args, source, compiler, env, report, name=harness.probe_name(__file__),
                                sources=SOURCE_FILES, driver=FORTRAN_DRIVER,
                                cases=cases, width=harness.VECTOR_WIDTHS["recips"], nan_policy=args.nan_policy)


if __name__ == "__main__":
    harness.cli(main, "recips")
