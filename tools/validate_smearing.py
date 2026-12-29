#!/usr/bin/env python3
"""Compare QE occupations, PW band weights and serial EPW functions."""
from functools import partial
import math
import random
import sys

import oracle as harness

SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "Modules/wgauss.f90",
           "Modules/w0gauss.f90", "Modules/w1gauss.f90", "PW/src/gweights.f90",
           "EPW/src/ep_constants.f90", "UtilXlib/parallel_include.f90",
           "UtilXlib/util_param.f90", "UtilXlib/mp.f90")
UTILITIES = "EPW/src/utilities/utilities.f90"
RUST_FILES = ("src/constants.rs", "src/math.rs", "src/smearing.rs", "src/pw/gweights.rs",
              "src/fortran/array.rs", "src/epw/utilities.rs", "tools/smearing_probe.rs")
# Allow for the recurrence through order ten, intrinsic functions and four additions.
TOL = 64 * sys.float_info.epsilon
DRIVER = """program smearing_oracle
  use kinds, only: DP, i8b
  use utilities, only: fermi_dirac, dos_ef_seq
  use, intrinsic :: iso_fortran_env, only: iostat_end, input_unit, output_unit
  implicit none
  integer :: n, is, status
  integer(i8b) :: words(13)
  real(DP) :: v(13), et(2,2), wg(2,2), demet, results(13)
  real(DP), external :: wgauss, w0gauss, w1gauss, w2gauss
  do
     read(input_unit, *, iostat=status) n, is
     if (status == iostat_end) exit
     if (status /= 0) error stop 'invalid header'
     read(input_unit, '(13(Z16,1X))') words
     v = transfer(words, v)
     et = reshape(v(6:9), shape(et))
     wg = reshape(v(10:13), shape(wg))
     call gweights_only(2, v(4:5), is, [1,2], 2, 1.0_DP, v(3), n, et, v(2), demet, wg)
     results = [wgauss(v(1), n), w0gauss(v(1), n), w1gauss(v(1), n), w2gauss(v(1), n), demet, wg, &
                fermi_dirac(v(1), v(3)), fermi_dirac(v(1), 0.0_DP), dos_ef_seq(n, v(3), v(2), et, v(4:5), 2, 2), &
                fermi_dirac(v(1), 1.0_DP)]
     write(output_unit, '(13(Z16.16,1X))') transfer(results, words, 13)
  end do
end program smearing_oracle

subroutine errore(routine, message, code)
  implicit none
  character(*), intent(in) :: routine, message
  integer, intent(in) :: code
  print *, routine, message, code
  error stop 'unexpected QE diagnostic'
end subroutine errore
"""


def reference_driver(source, report):
    """Keep the pinned function bodies verbatim, omitting unrelated module procedures."""
    raw = harness.pinned_blob(source, UTILITIES)
    report["source_sha256"][UTILITIES] = harness.sha(raw)
    lines = raw.decode("utf-8").splitlines(keepends=True)
    spans = report["epw_lines"] = {}

    def selected(start, end):
        first, = (i for i, line in enumerate(lines) if line.strip().startswith(start))
        last, = (i for i, line in enumerate(lines) if line.strip() == end)
        if first >= last:
            raise ValueError(f"invalid EPW function span for {end}")
        spans[end.split()[-1]] = [first + 1, last + 1]
        return "".join(lines[first:last + 1])

    return ("module utilities\n  implicit none\ncontains\n"
            + selected("FUNCTION dos_ef_seq(", "END FUNCTION dos_ef_seq")
            + selected("PURE FUNCTION fermi_dirac(", "END FUNCTION fermi_dirac")
            + "end module utilities\n" + DRIVER)


def corpus(seed, random_cases):
    rng = random.Random(seed)
    points = [-0.0, 0.0, -1.0, 1.0, 1 / math.sqrt(2)]
    for threshold in (math.sqrt(200), 36.0, 200.0):
        for edge in (-threshold, threshold):
            points.extend([math.nextafter(edge, -math.inf), edge, math.nextafter(edge, math.inf)])
    for n in (-99, -1, *range(11)):
        for x in points + [rng.uniform(-8, 8) for _ in range(random_cases)]:
            width = rng.choice([0.001, 0.02, 0.125])
            ef = rng.uniform(-1, 1)
            et = [ef - x * width, ef, ef + width, ef - 0.375 * width]
            values = [x, ef, width, 0.25, 0.75, *et, -0.0, 3.0, -7.0, 11.0]
            for spin in (0, 1, 2):
                yield n, spin, tuple(map(harness.float_bits, values))


def compare(cases, expected, actual):
    errors = []
    maximum = 0.0
    retained = failed = 0
    # 0:4 QE scalars, 4 demet, 5:9 wg, 9:11 EPW occupations,
    # 11 DOS, 12 EPW occupation at unit T to exercise the exact cutoffs.
    for (n, spin, words), ref, result in zip(cases, expected, actual, strict=True):
        bad = False
        for i, (left, right) in enumerate(zip(ref, result, strict=True)):
            a, b = map(harness.bits_float, (left, right))
            if 5 <= i < 9 and spin and (i - 5) // 2 + 1 != spin:
                retained += 1
                ok = left == right == words[i + 4]
            elif i == 10:
                ok = left == right and a in (0.0, 0.5, 1.0)
            else:
                error = abs(a - b)
                maximum = max(maximum, error) if math.isfinite(error) else maximum
                ok = math.isfinite(error) and error <= TOL * (1 + abs(a))
                if (n == -99 and i < 4) or (n == 0 and i == 0) or i in (9, 12):
                    ok = ok and (a == 0.0) == (b == 0.0)
            if not ok:
                bad = True
                if len(errors) < 8:
                    errors.append(dict(order=n, spin=spin, x_bits=words[0], field=i,
                                       reference_bits=left, rust_bits=right))
        failed += bad
    return dict(cases=len(cases), failed_cases=failed, retained_values=retained,
                maximum_finite_absolute_error=maximum, failure_examples=errors)


def main():
    parser = harness.comparison_parser(__doc__, seed=0x51455747, random_cases=32)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    cases = list(corpus(args.seed, args.random_cases))
    inputs = "".join(f"{n} {spin}\n" + " ".join(f"{word:016x}" for word in words) + "\n"
                     for n, spin, words in cases)
    report = dict(harness.metadata(compiler, env, __file__, RUST_FILES),
                  seed=args.seed, cases=len(cases), comparisons=[],
                  corpus_sha256=harness.sha(inputs.encode()),
                  acceptance={"absolute": TOL, "relative": TOL, "inactive": "exact input bits",
                              "cutoffs": "same zero classification for FD scalars and Gaussian occupation",
                              "zero_temperature": "exact bits"},
                  scope="Serial CPU, finite inputs, two bands and two weighted k points at fixed ef in Ry")
    driver = reference_driver(source, report)
    report["oracle_driver_sha256"] = harness.sha(driver.encode())
    # Discard uncalled gweights wrappers that depend on the separate Fermi energy solver.
    harness.compare_batches(
        args, source, compiler, env, report, name="smearing-probe", sources=SOURCES,
        driver=driver, cases=cases, inputs=inputs,
        parse_output=partial(harness.parse_hex_records, width=13), compare=compare,
        flags=("-cpp", *harness.FORTRAN_FLAGS, *harness.SECTION_FLAGS),
    )
    return harness.finish(args, report)


if __name__ == "__main__":
    harness.cli(main, "smearing")
