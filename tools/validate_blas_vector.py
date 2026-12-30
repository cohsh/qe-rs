#!/usr/bin/env python3
"""Validate seven real level-one BLAS ports against pinned, unmodified sources.

Acceptance, fixed before evaluation: arithmetic outputs require exact non-NaN
bits and NaN classification. Copy/swap and every unmodified array element
require all bits, including NaN payloads. IDAMAX's integer result is exact.
No tolerance is used. Bounds/index-overflow precondition errors are tested
in Rust, never by invoking undefined Fortran array/index arithmetic.
"""

from collections import Counter
import math
import random

import oracle as harness
from oracle import float_bits as bits, is_nan_bits as is_nan

ROUTINES = ("dasum", "daxpy", "dcopy", "ddot", "dscal", "dswap", "idamax")
FLAGS = (*harness.FP_FLAGS, "-fcheck=bounds")
DRIVER = """program blas_vector_oracle
  use, intrinsic :: iso_fortran_env, only: real64, int64, input_unit, output_unit, iostat_end
  implicit none
  integer :: mode, n, incx, incy, nx, ny, stat, i, integer_result
  integer(int64) :: alpha_bits
  character(16) :: word
  integer(int64), allocatable :: raw(:)
  real(real64), allocatable :: x(:), y(:)
  real(real64) :: alpha, result
  real(real64), external :: dasum, ddot
  integer, external :: idamax
  if (storage_size(0.0_real64) /= 64 .or. radix(0.0_real64) /= 2 .or. &
      digits(0.0_real64) /= 53 .or. maxexponent(0.0_real64) /= 1024 .or. &
      minexponent(0.0_real64) /= -1021 .or. bit_size(0_int64) /= 64 .or. bit_size(0) /= 32) &
      error stop 'Oracle requires binary64/default integer32'
  do
    read(input_unit, *, iostat=stat) mode, n, incx, incy, nx, ny, word
    if (stat == iostat_end) exit
    if (stat /= 0) error stop 'Invalid header'
    read(word, '(Z16)') alpha_bits
    alpha = transfer(alpha_bits, alpha)
    allocate(x(nx), y(ny), raw(nx))
    read(input_unit, '(*(Z16,1X))') raw
    x = transfer(raw, x, nx)
    deallocate(raw)
    allocate(raw(ny))
    read(input_unit, '(*(Z16,1X))') raw
    y = transfer(raw, y, ny)
    deallocate(raw)
    result = 0.0_real64
    integer_result = 0
    select case(mode)
    case(0)
      result = dasum(n,x,incx)
    case(1)
      call daxpy(n,alpha,x,incx,y,incy)
    case(2)
      call dcopy(n,x,incx,y,incy)
    case(3)
      result = ddot(n,x,incx,y,incy)
    case(4)
      call dscal(n,alpha,x,incx)
    case(5)
      call dswap(n,x,incx,y,incy)
    case(6)
      integer_result = idamax(n,x,incx)
    case default
      error stop 'Invalid mode'
    end select
    write(output_unit, '(A,1X,Z16.16,1X,I0)', advance='no') 'ok', transfer(result,0_int64), integer_result
    do i=1,nx
      write(output_unit, '(1X,Z16.16)', advance='no') transfer(x(i),0_int64)
    end do
    do i=1,ny
      write(output_unit, '(1X,Z16.16)', advance='no') transfer(y(i),0_int64)
    end do
    write(output_unit,'(A)') ''
    deallocate(x,y)
  end do
end program blas_vector_oracle
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    cases = []
    specials = [bits(v) for v in (0.0, -0.0, 1.0, -1.0, math.inf, -math.inf)] + [
        1, 0x8000000000000001, 0x0010000000000000, 0x7fefffffffffffff,
        0x7ff8000000000123, 0xfff8000000000456, 0x7ff0000000000001,
        0xfff0000000001234, bits(1e16), bits(-1e16), bits(1e-250), bits(1e250)]

    def add(name, category, mode, n, ix, iy, alpha, x, y):
        cases.append(dict(name=name, category=category, mode=mode, n=n, incx=ix,
                          incy=iy, alpha=alpha, x=list(x), y=list(y)))

    for mode in range(7):
        for n in (-(2**31), -3, 0):
            for ix, iy in ((1, 1), (0, 0), (-(2**31), 2**31-1)):
                add(f"early-{mode}-{n}-{ix}-{iy}", "early-return", mode, n, ix, iy,
                    bits(math.nan), specials[:3], specials[-3:])
        if mode in (0, 4, 6):
            for ix in (-(2**31), -2, 0):
                add(f"nonpositive-{mode}-{ix}", "early-return", mode, 2**31-1, ix, 1,
                    bits(math.nan), specials[:3], [])
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 29, 30, 31):
            strides = ((ix, iy) for ix in (-3, -1, 0, 1, 2, 4) for iy in (-2, 0, 1, 3))
            for ix, iy in strides:
                nx = 1+(n-1)*abs(ix)+3
                ny = 1+(n-1)*abs(iy)+2
                x = [bits((i % 9 - 4)/3) for i in range(nx)]
                y = [bits((i % 7 - 3)*0.25) for i in range(ny)]
                add(f"stride-{mode}-{n}-{ix}-{iy}", "stride-and-unroll", mode, n, ix, iy, bits(0.75), x, y)
        for ix, iy in ((1, 1), (-2, 3), (0, 0), (2, -1)):
            for index, special in enumerate(specials):
                n = 8
                x = [bits(0.5)]*(1+(n-1)*abs(ix)+2)
                y = [bits(-2.0)]*(1+(n-1)*abs(iy)+3)
                x[0] = special
                x[(n-1)*abs(ix)] = specials[(index+7) % len(specials)]
                y[0] = specials[(index+3) % len(specials)]
                add(f"ieee-{mode}-{ix}-{iy}-{index}", "ieee-special", mode, n, ix, iy, special, x, y)
        for index in range(random_cases):
            n = rng.randrange(1, 65)
            ix, iy = rng.randrange(-4, 5), rng.randrange(-4, 5)
            if index % 4 == 0:
                ix = iy = 1
            nx, ny = 1+(n-1)*abs(ix)+rng.randrange(5), 1+(n-1)*abs(iy)+rng.randrange(5)
            def value():
                if index % 3 == 0:
                    return rng.choice(specials)
                if index % 3 == 1:
                    return rng.getrandbits(64)
                return bits(math.ldexp(rng.uniform(-1, 1), rng.randrange(-200, 201)))
            add(f"random-{mode}-{index}", "random", mode, n, ix, iy, value(),
                [value() for _ in range(nx)], [value() for _ in range(ny)])
    # Explicit source early returns with nominally enormous unused dimensions.
    for a in (bits(0.0), bits(-0.0)):
        add(f"alpha-zero-{a:x}", "early-return", 1, 2**31-1, -(2**31), 2**31-1, a, [], [])
    add("idamax-one-no-read", "early-return", 6, 1, 2**31-1, 1, bits(1.0), [], [])
    for mode in (0, 3):
        for n in range(1, 33):
            x = [bits(v) for v in ([1e16, 1.0, -1e16, 1.0, 1e-250]*7)[:n]]
            add(f"cancellation-{mode}-{n}", "cancellation", mode, n, 1, 1, bits(1.0), x, [bits(1.0)]*n)
    return cases


def serialize(cases):
    records = []
    for c in cases:
        records.extend([f"{c['mode']} {c['n']} {c['incx']} {c['incy']} {len(c['x'])} {len(c['y'])} {c['alpha']:016x}",
                        " ".join(f"{w:016x}" for w in c['x']), " ".join(f"{w:016x}" for w in c['y'])])
    return "\n".join(records)+"\n"


def parse_output(text, cases):
    lines = text.splitlines()
    if len(lines) != len(cases):
        raise RuntimeError(f"Expected {len(cases)} records, got {len(lines)}")
    records = []
    for c, line in zip(cases, lines):
        words = line.split()
        if len(words) != 3+len(c['x'])+len(c['y']) or words[0] != "ok":
            raise RuntimeError(f"Invalid output for {c['name']}: {line[:300]}")
        records.append((int(words[1],16),int(words[2]),[int(w,16) for w in words[3:]]))
    return records


def modified(c, array):
    mode, n = c['mode'], c['n']
    if n <= 0 or mode == 1 and c['alpha'] & 0x7fffffffffffffff == 0:
        return set()
    if array == 'x':
        if mode not in (4,5) or mode == 4 and c['incx'] <= 0:
            return set()
        inc = c['incx']
    else:
        if mode not in (1,2,5):
            return set()
        inc = c['incy']
    start = (1-n)*inc if inc < 0 else 0
    return {start+i*inc for i in range(n)}


def compare(cases, expected, actual):
    counts = Counter()
    examples = []
    for c, left, right in zip(cases, expected, actual):
        failed = False
        counts['cases'] += 1
        if left[1] != right[1]:
            counts['integer_mismatches'] += 1
            failed = True
        counts['integer_values'] += 1
        touched = modified(c,'x') | {len(c['x'])+i for i in modified(c,'y')}
        pairs = [(left[0],right[0],False)]
        pairs += [(a,b,c['mode'] in (2,5) or i not in touched)
                  for i,(a,b) in enumerate(zip(left[2],right[2]))]
        # Verify the oracle as well as Rust did not modify any untouched bits.
        for i,(a,b,original) in enumerate(zip(left[2],right[2],c['x']+c['y'])):
            if i not in touched and (a != original or b != original):
                counts['unchanged_input_mismatches'] += 1
                failed = True
        for i,(a,b,all_bits) in enumerate(pairs):
            counts['float_values'] += 1
            counts['bitwise_equal_values'] += a == b
            counts['all_bits_required_values'] += all_bits
            mismatch = a != b
            if mismatch and not all_bits and is_nan(a) and is_nan(b):
                counts['differing_nan_bits'] += 1
                counts['differing_nan_signs'] += (a ^ b) >> 63
                counts['differing_nan_payloads'] += (a & 0xfffffffffffff) != (b & 0xfffffffffffff)
                mismatch = False
            if mismatch:
                counts['float_mismatches'] += 1
                failed = True
                if len(examples) < 10:
                    examples.append(dict(case=c['name'],routine=ROUTINES[c['mode']],index=i,
                                         fortran=f"{a:016x}",rust=f"{b:016x}",all_bits_required=all_bits))
        counts['failed_cases'] += failed
    return {**dict(counts),'failure_examples':examples}


def main():
    parser = harness.comparison_parser(__doc__, seed=0x5145424c4153, random_cases=320)
    args, source, compiler, env = harness.prepare(parser)
    cases=corpus(args.seed,args.random_cases)
    input_text=serialize(cases)
    rust_files = ("Cargo.toml", "Cargo.lock", "src/blas.rs", "src/precision.rs", "src/dense.rs", "src/blas/vector.rs",
                  "tools/blas_vector_probe.rs", "tests/blas_vector.rs")
    report = dict(harness.metadata(compiler, env, __file__, rust_files),
                lapack_commit=harness.LAPACK_COMMIT,
                oracle_driver_sha256=harness.sha(DRIVER.encode()),
                corpus_sha256=harness.sha(input_text.encode('ascii')),
                seed=args.seed,random_cases_per_routine=args.random_cases,cases=len(cases),
                cases_by_routine=dict(Counter(ROUTINES[c['mode']] for c in cases)),
                case_categories=dict(Counter(c['category'] for c in cases)),
                acceptance='Arithmetic non-NaN bitwise/NaN classification; copies, swaps, untouched buffers all bits; integer results exact',
                bounds_policy='Nonaliasing slices; Rust rejects insufficient storage and default-integer32 index overflow before mutation; oracle cases stay within defined source arithmetic',
                limits='Standalone serial CPU only; no QE executable/MPI/GPU integration or floating-point trap/flag compatibility',comparisons=[])
    harness.compare_batches(
        args, source, compiler, env, report, name=harness.probe_name(__file__),
        sources=[f"external/lapack/BLAS/SRC/{name}.f" for name in ROUTINES], driver=DRIVER, flags=FLAGS,
        cases=cases, inputs=input_text, parse_output=parse_output, compare=compare,
    )
    return harness.finish(args, report)


if __name__ == "__main__":
    harness.cli(main, "BLAS vector")
