#!/usr/bin/env python3
"""Compare pz (both selectors), pz_polarized and pzKZK with pinned QE 7.6."""

from collections import Counter
import math
import re
import sys

import oracle as harness


SOURCES = ("XClib/qe_kind.f90", "XClib/qe_funct_corr_lda_lsda.f90")
RUST_FILES = ("Cargo.toml", "Cargo.lock", "src/xc/corr_lda.rs", "tools/xc_corr_lda_probe.rs")
ROUTINES = {1: "pz", 2: "pzKZK", 10: "pz_polarized"}
# Allow rounding in the short log/sqrt expressions. KZK adds fractional powers
# and cancellation in the interpolating polynomial, including near its zero.
TOL = {op: (128 if op == 2 else 16) * sys.float_info.epsilon for op in ROUTINES}

DRIVER = """program pz_oracle
  use kind_l, only: DP
  use corr_lda, only: pz, pzKZK, pz_polarized
  use, intrinsic :: iso_fortran_env, only: int64, input_unit, output_unit, iostat_end
  implicit none
  integer :: count, step, op, iflag, status
  integer(int64) :: bits
  real(DP) :: rs, vol, ec, vc
  character(64) :: line
  character(16) :: word, volume_word
  read(input_unit, *) count
  write(output_unit, '(A,3(1X,I0))') '@@CONFIG CORR_LDA', storage_size(rs), bit_size(0), storage_size(1.0)
  do step = 0, count - 1
    read(input_unit, '(A)') line
    read(line, *) op, word
    read(word, '(Z16)') bits
    rs = transfer(bits, rs)
    select case (op)
    case (1)
      read(line, *) op, word, iflag
      if (iflag < 1 .or. iflag > 2) error stop 'invalid pz selector'
      call snapshot('@@CALL')
      call pz(rs, iflag, ec, vc)
    case (2)
      read(line, *) op, word, volume_word
      read(volume_word, '(Z16)') bits
      vol = transfer(bits, vol)
      call snapshot('@@CALL')
      call pzKZK(rs, ec, vc, vol)
    case (10)
      call snapshot('@@CALL')
      call pz_polarized(rs, ec, vc)
    case default
      error stop 'invalid operation'
    end select
    write(output_unit, '(A,3(1X,I0),2(1X,Z16.16))') '@@RESULT', step, op, 2, transfer(ec,bits), transfer(vc,bits)
    call snapshot('@@INPUT')
    write(output_unit, '(A,1X,I0)') '@@RETURNED', step
  end do
  read(input_unit, '(A)', iostat=status) line
  if (status /= iostat_end) error stop 'trailing input'
  write(output_unit, '(A,1X,I0)') '@@COMPLETE', count
contains
  subroutine snapshot(label)
    character(*), intent(in) :: label
    character(17) :: extra
    extra = ''
    if (op == 1) write(extra, '(1X,Z8.8)') iflag
    if (op == 2) write(extra, '(1X,Z16.16)') transfer(vol,bits)
    write(output_unit, '(A,3(1X,I0),1X,Z16.16,A)') label, step, op, merge(1,2,op==10), transfer(rs,bits), trim(extra)
  end subroutine snapshot
end program pz_oracle
"""


def corpus():
    # Adjacent binary64 radii straddle the unit-radius split. The volume grid
    # exercises the finite-size correction, interpolation and zero regions.
    for rs in (2**-20, 0.01, 0.125, 0.25, 0.3, 0.5, 0.75, 0.8,
               math.nextafter(1.0, 0.0), 1.0, math.nextafter(1.0, math.inf),
               1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 256.0):
        radius = harness.float_bits(rs)
        for flag in (1, 2):
            yield 1, radius, flag
        yield 10, radius, None
        for volume in (1.0, 8.0, 12.5, 27.0, 64.0, 512.0, 4096.0):
            yield 2, radius, harness.float_bits(volume)


def arguments(case, *, echo=False):
    op, radius, extra = case
    words = [f"{radius:016X}"]
    if op == 1:
        words.append(f"{extra:08X}" if echo else str(extra))
    elif op == 2:
        words.append(f"{extra:016X}")
    return " ".join(([str(len(words))] if echo else []) + words)


def parse_output(text, cases):
    lines = text.split("\n")
    count = len(cases)
    if (len(lines) != 4 * count + 3 or lines[0] != "@@CONFIG CORR_LDA 64 32 32"
            or lines[-2:] != [f"@@COMPLETE {count}", ""]):
        raise RuntimeError("invalid CORR_LDA configuration, record count or completion")
    records = []
    for step, case in enumerate(cases):
        call, result, retained, returned = lines[1 + 4 * step:5 + 4 * step]
        identity = f"{step} {case[0]}"
        echo = f"{identity} {arguments(case, echo=True)}"
        if (call != f"@@CALL {echo}" or retained != f"@@INPUT {echo}"
                or returned != f"@@RETURNED {step}"):
            raise RuntimeError(f"unexpected call, retained arguments or return at {identity}")
        match = re.fullmatch(f"@@RESULT {identity} 2 " + r"([0-9A-F]{16}) ([0-9A-F]{16})", result)
        if not match:
            raise RuntimeError(f"invalid ec/vc record at {identity}")
        records.append(tuple(int(word, 16) for word in match.groups()))
    return records


def compare(cases, expected, actual):
    failed = exact = 0
    maximum = 0.0
    examples = []
    for case, ref, got in zip(cases, expected, actual, strict=True):
        op = case[0]
        bad = False
        for field, left, right in zip(("ec", "vc"), ref, got, strict=True):
            ok, error = harness.finite_match(left, right, TOL[op], exact_zero=True)
            exact += left == right
            if math.isfinite(error):
                maximum = max(maximum, error)
            if ok:
                continue
            bad = True
            if len(examples) < 8:
                examples.append(dict(routine=ROUTINES[op], inputs=arguments(case), field=field,
                                     fortran=f"{left:016X}", rust=f"{right:016X}"))
        failed += bad
    return dict(cases=len(cases), failed_cases=failed, output_values=2 * len(cases),
                exact_bit_matches=exact, maximum_finite_absolute_error=maximum,
                failure_examples=examples)


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__), serial=True)
    cases = list(corpus())
    inputs = f"{len(cases)}\n" + "".join(f"{case[0]} {arguments(case)}\n" for case in cases)
    report = dict(harness.metadata(compiler, env, __file__, RUST_FILES),
                  oracle_driver_sha256=harness.sha(DRIVER.encode()),
                  corpus_sha256=harness.sha(inputs.encode("ascii")), cases=len(cases), comparisons=[],
                  cases_by_routine=dict(Counter(ROUTINES[op] for op, _, _ in cases)),
                  scope="Serial CPU, positive finite radii and volumes, defined selectors only",
                  acceptance={"metadata_and_retained_arguments": "exact", "zero": "exact bits",
                              "ec_vc": "finite, absolute error <= tol * (1 + abs(reference))",
                              "tol": {ROUTINES[op]: tol for op, tol in TOL.items()}})
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=SOURCES, driver=DRIVER, cases=cases, inputs=inputs,
                            parse_output=parse_output, compare=compare)
    return harness.finish(args, report, values="output_values")


if __name__ == "__main__":
    harness.cli(main, "PZ correlation")
