#!/usr/bin/env python3
"""Compare the linear EPW mixing branch and Padé coefficients and evaluation."""
from collections import Counter
import math
import random
import sys

import oracle as harness
from validate_smearing import encode, utility_module

SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "Modules/io_global.f90",
           "EPW/src/ep_constants.f90")
RUST_FILES = ("src/epw/utilities.rs", "src/fortran/mod.rs", "src/fortran/array.rs",
              "src/precision.rs", "src/lapack/complex_division.rs", "src/lapack/lu.rs",
              "tools/epw_probe.rs")
# Allow for successive complex divisions and cancellation up to order twelve.
TOL = 4096 * sys.float_info.epsilon
WARNING = "One or more Pade coefficients are NaN"
ROUTINES = ("mix_linear", "mix_wrap", "pade_coeff", "pade_eval")

# Only the original input module's integer selector is needed here.
INPUT = """module input
  implicit none
  integer :: icoulomb
end module input
"""
DRIVER = """program epw_oracle
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use utilities
  use input, only: icoulomb
  implicit none
  integer :: n,iter,status
  integer(i8b),allocatable :: words(:)
  real(dp),allocatable :: v(:),linear(:),deltain(:),deltaout(:),df(:,:),dv(:,:)
  complex(dp),allocatable :: z(:),u(:),a(:)
  complex(dp) :: w,padapp
  do
    read(input_unit,*,iostat=status) n,iter
    if (status == iostat_end) exit
    if (status /= 0 .or. n < 1) error stop 'invalid EPW header'
    allocate(words(6*n+4),v(6*n+4),linear(n),deltain(n),deltaout(n),df(n,1),dv(n,1),z(n),u(n),a(n))
    read(input_unit,'(*(Z16,1X))') words
    v=transfer(words,v)
    icoulomb=int(v(2))
    w=transfer(v(3:4),w)
    deltaout=v(5:4+n)
    deltain=v(5+n:4+2*n)
    linear=deltain
    z=transfer(v(5+2*n:4+4*n),z)
    u=transfer(v(5+4*n:),u)
    df=1.0_dp
    dv=-1.0_dp
    call mix_linear(n,deltaout,linear,-v(1))
    call mix_wrap(n,deltaout,deltain,v(1),iter,1,.false.,df,dv)
    if (any(df/=1.0_dp) .or. any(dv/=-1.0_dp) .or. any(deltaout/=v(5:4+n))) error stop 'modified history'
    call pade_coeff(n,z,u,a)
    call pade_eval(n,z,a,w,padapp)
    write(output_unit,'(*(Z16.16,1X))') transfer(linear,words),transfer(deltain,words), &
        transfer(a,words),transfer(padapp,words)
    deallocate(words,v,linear,deltain,deltaout,df,dv,z,u,a)
  enddo
end program epw_oracle

subroutine mix_broyden(n,x,y,alpha,iter,k,conv,df,dv)
  use kinds, only: dp
  implicit none
  integer :: n,iter,k
  logical :: conv
  real(dp) :: x(n),y(n),alpha,df(n,k),dv(n,k)
  error stop 'unexpected Broyden branch in linear comparison'
end subroutine mix_broyden
"""


ORDERS = (1, 2, 3, 4, 6, 8, 12)


def output_width(order):
    return 4 * order + 2


def corpus(seed):
    rng = random.Random(seed)
    for n in ORDERS:
        for icoulomb in (0, 1):
            for iter_no in (1, 3, 4, 5, 6):
                for alphamix in (-1.0, -0.2, math.nextafter(-0.2, -1.0), -0.05):
                    # Use imaginary frequencies and real samples as in the gap continuation.
                    # The second profile also exercises complex input and evaluation points.
                    imag = 0.125 if icoulomb else 0.0
                    data = [alphamix, icoulomb, 0.5, imag]
                    data.extend(rng.uniform(-2, 2) for _ in range(2*n))
                    for i in range(n):
                        data.extend((0.0, (2*i+1)*0.125))
                    for _ in range(n):
                        data.extend((rng.uniform(0.5, 2.0), imag * rng.uniform(-1, 1)))
                    yield n, iter_no, tuple(map(harness.float_bits, data))
    # Repeated or zero samples exercise IEEE diagnostics without stopping the fit.
    for value in (0.0, 1.0):
        data = [-0.5, 0, 1.0, 0.0, *([-0.0, 0.0] * 4)]
        data.extend([0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0])
        data.extend([value, 0.0] * 4)
        yield 4, 6, tuple(map(harness.float_bits, data))


def parse_output(output, cases):
    lines = iter(output.splitlines())
    records = []
    for case in cases:
        line = next(lines, "")
        warnings = 0
        while line.strip() == WARNING:
            warnings += 1
            line = next(lines, "")
        words, = harness.parse_hex_records(line, [case], width=output_width(case[0]))
        records.append((warnings, words))
    if next(lines, None) is not None:
        raise RuntimeError("unexpected EPW output")
    return records


def compare(cases, expected, actual):
    failures = warning_count = exact = total = 0
    maximum = 0.0
    examples = []
    for step, ((n, _, _), (warnings, ref), (got, values)) in enumerate(zip(cases, expected, actual, strict=True)):
        warning_count += warnings
        bad = warnings != got
        if bad and len(examples) < 8:
            examples.append(dict(case=step, reference_warnings=warnings, rust_warnings=got))
        for field, (left, right) in enumerate(zip(ref, values, strict=True)):
            total += 1
            exact += left == right
            if field < 2*n or left == right:
                ok = left == right
            elif harness.is_nan_bits(left) or harness.is_nan_bits(right):
                ok = harness.is_nan_bits(left) and harness.is_nan_bits(right)
            else:
                ok, error = harness.finite_match(left, right, TOL)
                if math.isfinite(error):
                    maximum = max(maximum, error)
                else:
                    ok = left == right
            if not ok:
                bad = True
                if len(examples) < 8:
                    examples.append(dict(case=step, field=field, reference_bits=left, rust_bits=right))
        failures += bad
    return dict(cases=len(cases), failed_cases=failures, warning_count=warning_count,
                exact_bit_matches=exact, output_values=total, maximum_finite_absolute_error=maximum,
                failure_examples=examples)


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__, seed=0x455057), serial=True)
    cases = list(corpus(args.seed))
    inputs = encode(cases)
    report = harness.metadata(compiler, env, __file__, RUST_FILES)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    driver = INPUT + utility_module(source, report, *ROUTINES) + DRIVER
    report.update(cases=len(cases), seed=args.seed, comparisons=[], corpus_sha256=harness.sha(inputs.encode()),
                  oracle_driver_sha256=harness.sha(driver.encode()), cases_by_order=dict(Counter(c[0] for c in cases)),
                  scope="Negative mixing coefficients and serial continuation, no Broyden update",
                  acceptance={"mixing": "bitwise", "warnings": "exact count per input",
                              "coefficient_and_value_components": "finite scaled error, matching NaN and infinity sign",
                              "tol": TOL})
    harness.compare_batches(args, source, compiler, env, report, driver=driver, sources=SOURCES,
                            parse_output=parse_output, compare=compare, name=harness.probe_name(__file__),
                            cases=cases, inputs=inputs)
    return harness.finish(args, report, values="output_values")


if __name__ == "__main__":
    harness.cli(main, "EPW utilities")
