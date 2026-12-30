"""Check Level 1 BLAS vectors, mixed precision dots and plane rotations."""
from collections import Counter
from functools import partial
import math
import random

import oracle as harness
import validate_blas_vector as vector

ROUTINES = ("sasum", "saxpy", "scopy", "sdot", "sscal", "sswap", "isamax", "snrm2",
            "dsdot", "sdsdot", "srot", "drot", "csrot", "zdrot", "srotg", "drotg",
            "srotm", "drotm", "srotmg", "drotmg", "crotg", "zrotg")
ROOT = "external/lapack/BLAS/SRC/"
# Each frame holds two vectors of sixteen real components, four scalars,
# five modified rotation parameters and an appended scalar result.
WIDTH = 42
# CABS, complex division and the normalized complex product may round
# differently across the Fortran and Rust math libraries.
TOL = {"crotg": 64 * 2.0**-23, "zrotg": 64 * 2.0**-52}
DRIVER = """program rotations
  use iso_fortran_env, only: real32, real64, int64, input_unit, output_unit, iostat_end
  implicit none
  integer :: n, ix, iy, status
  character(8) :: name
  integer(int64) :: bits(42)
  real(real64) :: v(42), result
  real(real32) :: f(41)
  complex(real32) :: cx(8), cy(8), ca, cb, cs
  complex(real64) :: zx(8), zy(8), za, zb, zs
  real(real32), external :: sasum, sdot, snrm2, sdsdot
  integer, external :: isamax
  real(real64), external :: dsdot
  if (storage_size(1.0) /= 32 .or. storage_size(1.d0) /= 64 .or. bit_size(0) /= 32) &
    error stop 'unsupported BLAS kinds'
  do
    read(input_unit, *, iostat=status) name, n, ix, iy
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid header'
    read(input_unit, '(41(Z16,1X))') bits(1:41)
    v(1:41) = transfer(bits(1:41), v, 41)
    result = 0.0_real64
    select case (name)
    case ('drot')
      call drot(n,v(1:16),ix,v(17:32),iy,v(35),v(36))
    case ('zdrot')
      zx = transfer(v(1:16),zx)
      zy = transfer(v(17:32),zy)
      call zdrot(n,zx,ix,zy,iy,v(35),v(36))
      v(1:16) = transfer(zx,v)
      v(17:32) = transfer(zy,v)
    case ('drotg')
      call drotg(v(33),v(34),v(35),v(36))
    case ('zrotg')
      za = transfer(v(33:34),za)
      zb = transfer(v(35:36),zb)
      call zrotg(za,zb,v(37),zs)
      v(33:34) = transfer(za,v)
      v(35:36) = transfer(zb,v)
      v(38:39) = transfer(zs,v)
    case ('drotm')
      call drotm(n,v(1:16),ix,v(17:32),iy,v(37:41))
    case ('drotmg')
      call drotmg(v(33),v(34),v(35),v(36),v(37:41))
    case default
      f = real(v(1:41),real32)
      select case (name)
      case ('sasum')
        result = sasum(n,f(1:16),ix)
      case ('saxpy')
        call saxpy(n,f(33),f(1:16),ix,f(17:32),iy)
      case ('scopy')
        call scopy(n,f(1:16),ix,f(17:32),iy)
      case ('sdot')
        result = sdot(n,f(1:16),ix,f(17:32),iy)
      case ('sscal')
        call sscal(n,f(33),f(1:16),ix)
      case ('sswap')
        call sswap(n,f(1:16),ix,f(17:32),iy)
      case ('isamax')
        result = isamax(n,f(1:16),ix)
      case ('snrm2')
        result = snrm2(n,f(1:16),ix)
      case ('dsdot')
        result = dsdot(n,f(1:16),ix,f(17:32),iy)
      case ('sdsdot')
        result = sdsdot(n,f(33),f(1:16),ix,f(17:32),iy)
      case ('srot')
        call srot(n,f(1:16),ix,f(17:32),iy,f(35),f(36))
      case ('csrot')
        cx = transfer(f(1:16),cx)
        cy = transfer(f(17:32),cy)
        call csrot(n,cx,ix,cy,iy,f(35),f(36))
        f(1:16) = transfer(cx,f)
        f(17:32) = transfer(cy,f)
      case ('srotg')
        call srotg(f(33),f(34),f(35),f(36))
      case ('crotg')
        ca = transfer(f(33:34),ca)
        cb = transfer(f(35:36),cb)
        call crotg(ca,cb,f(37),cs)
        f(33:34) = transfer(ca,f)
        f(35:36) = transfer(cb,f)
        f(38:39) = transfer(cs,f)
      case ('srotm')
        call srotm(n,f(1:16),ix,f(17:32),iy,f(37:41))
      case ('srotmg')
        call srotmg(f(33),f(34),f(35),f(36),f(37:41))
      case default
        error stop 'unknown operation'
      end select
      v(1:41) = real(f,real64)
    end select
    v(42) = result
    write(output_unit, '(42(Z16.16,1X))') transfer(v,bits)
  end do
end program rotations
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)

    # All single precision inputs are exactly representable on the wire.
    def frame(op, category, n=1, ix=1, iy=1, scalars=(0.25, -2, 0.5, -0.75),
              flag=-1, first=(), second=()):
        values = [rng.randrange(-50, 51) / 16 for _ in range(32)]
        values[:len(first)] = first
        values[16:16 + len(second)] = second
        values.extend((*scalars, flag, -0.75, 0.5, -0.25, 0.125))
        return (op, category, n, ix, iy, tuple(map(harness.float_bits, values)))

    for op in ROUTINES:
        if op.endswith("rotmg"):
            for args in [(-1, 2, 3, 4), (1, 2, 3, 0), (1, 0, 3, 4), (4, 1, 3, 1),
                         (1, 2, 3, 4), (1, -2, 1, 3), (1, -1, 4, 1), (1, 1, 1, 1)]:
                yield frame(op, "modified-flags", scalars=args)
            for power in (-76, -24, 24, 76):
                scale = 2.0**power
                for a, b in ((scale, 1), (1, scale), (scale, scale)):
                    yield frame(op, "rescaling", scalars=(a, b, 1, 2))
        elif op.endswith("rotg"):
            for args in [(0, 0, 1, -2), (-0.0, -0.0, 0, 0), (3, -4, 0, 0),
                         (-4, 3, 1, -2), (2, -2, 3, 4), (0, 2, -1, 1), (-2, 0, 1, 0)]:
                yield frame(op, "zero-tie-sign", scalars=args)
        else:
            flags = (-2, -1, 0, 1) if op.endswith("rotm") else (-1,)
            for flag in flags:
                for n in (-2, 0, 1, 3):
                    for ix in (-2, 0, 1, 2):
                        for iy in (-2, 0, 1, 2):
                            yield frame(op, "stride", n, ix, iy, flag=flag)
            if op in ROUTINES[:10]:
                for n in range(4, 17):
                    yield frame(op, "unrolled", n)
                yield frame(op, "cancellation", 3, first=(2**24, 1, -2**24), second=(1, 1, 1))
                yield frame(op, "ieee", 6, first=(-0.0, 2**-149, 2**70, math.inf, -math.inf, math.nan))
            if op == "saxpy":
                yield frame(op, "zero-alpha", 4, scalars=(-0.0, 1, 2, 3), first=(math.inf,))
        for _ in range(random_cases):
            args = tuple(rng.randint(1, 63) / 8 for _ in range(4))
            yield frame(op, "seeded", 4, rng.randrange(-2, 3), rng.randrange(-2, 3), args)


def updated_fields(name, n, ix, iy, initial, ref):
    """Track the two vector spans and the flag-dependent scalar stores."""
    if name.endswith("rotmg"):
        flag = harness.bits_float(ref[36])
        if flag == -2:
            return {36}
        entries = {-1: (37, 38, 39, 40), 0: (38, 39), 1: (37, 40)}
        return {32, 33, 34, 36, *entries[flag]}
    if name.endswith("rotg"):
        return {32, 33, 36, 37, 38} if name in TOL else {32, 33, 34, 35}
    if name.endswith("rotm") and initial[36] == harness.float_bits(-2.0):
        return set()
    # A rotation visits both vectors exactly as a swap does.
    if name.endswith(("rot", "rotm")):
        role = "dswap"
    elif name in ("saxpy", "sscal", "sswap", "scopy"):
        role = "d" + name[1:]
    else:
        return set()
    controls = dict(mode=vector.ROUTINES.index(role), n=n, incx=ix, incy=iy, alpha=initial[32])
    width = 2 if name in ("csrot", "zdrot") else 1
    return {offset + width * i + part for array, offset in (("x", 0), ("y", 16))
            for i in vector.modified(controls, array) for part in range(width)}


def compare(cases, expected, actual):
    exact = failures = retained = 0
    examples = []
    accepted = Counter()
    diagnostics = []
    max_error = 0.0
    for i, ((name, _, n, ix, iy, initial), ref, got) in enumerate(zip(cases, expected, actual, strict=True)):
        failed = False
        written = updated_fields(name, n, ix, iy, initial, ref)
        for j, (left, right) in enumerate(zip(ref, got, strict=True)):
            exact += left == right
            if j < len(initial) and j not in written:
                retained += 1
                ok = left == right == initial[j]
            elif name in TOL and j in written:
                ok, error = harness.finite_match(left, right, TOL[name])
                if math.isfinite(error):
                    max_error = max(max_error, error)
            else:
                ok = left == right
                if not ok and name not in ("sswap", "scopy"):
                    ok = harness.is_nan_bits(left) and harness.is_nan_bits(right)
            if not ok or left != right:
                if not ok:
                    failed = True
                    samples = examples
                else:
                    if harness.is_nan_bits(left):
                        kind = "nan_encoding"
                    elif harness.bits_float(left) == harness.bits_float(right) == 0.0:
                        kind = "zero_sign"
                    else:
                        kind = "finite_rounding"
                    accepted[kind] += 1
                    samples = diagnostics
                if len(samples) < 8:
                    samples.append(dict(case=i, routine=name, field=j, reference=f"{left:016x}", rust=f"{right:016x}"))
        failures += failed
    return dict(cases=len(cases), failed_cases=failures, output_values=WIDTH * len(cases), retained_values=retained,
                accepted_differences=dict(accepted), accepted_examples=diagnostics,
                exact_bit_matches=exact, maximum_complex_absolute_error=max_error, failure_examples=examples)


def main():
    parser = harness.comparison_parser(__doc__, seed=0x524F54, random_cases=32)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    cases = list(corpus(args.seed, args.random_cases))
    inputs = "".join(f"{name} {n} {ix} {iy}\n" + " ".join(f"{w:016x}" for w in words) + "\n"
                     for name, _, n, ix, iy, words in cases)
    sources = ("src/blas.rs", "src/blas/vector.rs", "src/blas/rotations.rs", "src/precision.rs",
               "src/fortran/mod.rs", "src/dense.rs", "tools/rotations_probe.rs")
    report = harness.metadata(compiler, env, __file__, sources)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_blas_vector.py",)))
    report.update(seed=args.seed, lapack_commit=harness.LAPACK_COMMIT, comparisons=[], cases=len(cases),
                  cases_by_routine=dict(Counter(c[0] for c in cases)),
                  case_categories=dict(Counter(c[1] for c in cases)),
                  oracle_driver_sha256=harness.sha(DRIVER.encode()), corpus_sha256=harness.sha(inputs.encode()),
                  acceptance={"complex_generators": TOL, "other": "exact binary64 words, arithmetic NaN classification",
                              "retained": "exact original input bits, including inactive parameters and vector gaps",
                              "complex_rule": "finite absolute error <= tolerance * (1 + abs(reference))"},
                  scope="Serial BLAS on disjoint arrays with signed increments and defined rotation parameters")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=[ROOT + name + ".f" for name in ROUTINES], driver=DRIVER,
                            cases=cases, inputs=inputs, parse_output=partial(harness.parse_hex_records, width=WIDTH),
                            compare=compare, flags=(*harness.FP_FLAGS, "-fcheck=bounds"))
    return harness.finish(args, report, values="output_values")


if __name__ == "__main__":
    harness.cli(main, "BLAS rotations and Level 1 vectors")
