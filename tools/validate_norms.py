#!/usr/bin/env python3
"""Compare pinned LAPACK norms, scaled sums and matrix workspaces."""
import math
import random

import lapack_calls
import oracle as harness


PRECISIONS = (("s", "c", "real32"), ("d", "z", "real64"))
WIDTH = harness.VECTOR_WIDTHS["norms"]
ROUTINES = []
for real, cmplx, _ in PRECISIONS:
    ROUTINES.extend(real + suffix for suffix in ("isnan", "laisnan", "lapy2", "lapy3", "combssq", "lanst"))
    ROUTINES.extend(cmplx + suffix for suffix in ("lanhe", "lanht"))
    for prefix in (real, cmplx):
        ROUTINES.extend(prefix + suffix for suffix in ("lassq", "lange", "lansy", "langt"))
CONTROLS = [(norm, part) for norm in "m1OiFe" for part in "Ul"]


def matrix_calls(matrices, offset=1, workspace=4):
    calls = []
    guards = ", ".join(str(-i) for i in range(1, workspace + 1))
    for i, expression in enumerate(matrices):
        first = offset + (workspace + 1) * i
        calls.extend((f"    work = [{guards}]", f"    out({first}) = {expression}",
                      f"    out({first + 1}:{first + workspace}) = work"))
    return "\n".join(calls)


def observe(r, c, kind):
    """Emit a native caller for one pair of real and complex precisions."""
    matrices = (f"{r}lange(norm,m,n,a,4,work)", f"{c}lange(norm,m,n,b,4,work)",
                f"{r}lansy(norm,uplo,n,a,4,work)", f"{c}lansy(norm,uplo,n,b,4,work)",
                f"{c}lanhe(norm,uplo,n,b,4,work)")
    return f"""
  subroutine observe_{r}(v,out)
    integer, parameter :: rp = {kind}
    real(real64), intent(in) :: v(36)
    real(real64), intent(out) :: out(39)
    integer :: m,n,incx
    character :: norm,uplo
    real(rp) :: x,y,z,initial(2),pair(2),other(2),work(4),a(4,3)
    complex(rp) :: b(4,3)
    logical, external :: {r}isnan, {r}laisnan
    real(rp), external :: {r}lapy2,{r}lapy3,{r}lange,{c}lange,{r}lansy,{c}lansy,{c}lanhe
    real(rp), external :: {r}langt,{c}langt,{r}lanst,{c}lanht
    m = int(v(1))
    n = int(v(2))
    incx = int(v(3))
    norm = achar(int(v(4)))
    uplo = achar(int(v(5)))
    x = v(6)
    y = v(7)
    z = v(8)
    initial = v(9:10)
    other = v(11:12)
    b = reshape(cmplx(v(13:35:2),v(14:36:2),kind=rp),shape(b))
    a = real(b,kind=rp)
    out(1) = merge(1,0,{r}isnan(x))
    out(2) = merge(1,0,{r}laisnan(x,y))
    out(3) = {r}lapy2(x,y)
    out(4) = {r}lapy3(x,y,z)
    pair = initial
    call {r}combssq(pair,other)
    out(5:6) = pair
    pair = initial
    call {r}lassq(n,a,incx,pair(1),pair(2))
    out(7:8) = pair
    pair = initial
    call {c}lassq(n,b,incx,pair(1),pair(2))
    out(9:10) = pair
{matrix_calls(matrices, 11)}
    out(36) = {r}langt(norm,n,a(1,2),a(1,1),a(1,3))
    out(37) = {c}langt(norm,n,b(1,2),b(1,1),b(1,3))
    out(38) = {r}lanst(norm,n,a(1,1),a(1,2))
    out(39) = {c}lanht(norm,n,a(1,1),b(1,2))
  end subroutine
"""


def norm_driver(observe, inputs, width):
    split = width // 2
    return f"""program lapack_norms
  use iso_fortran_env, only: real32, real64, int64, input_unit, output_unit, iostat_end
  implicit none
  integer :: status
  integer(int64) :: bits({inputs})
  real(real64) :: values({inputs}), results({width})
  do
    read(input_unit, '({inputs}(Z16,1X))', iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid norm record'
    values = transfer(bits, values)
    call observe_s(values,results(1:{split}))
    call observe_d(values,results({split+1}:{width}))
    write(output_unit, '({width}(Z16.16,1X))') transfer(results,bits,{width})
  end do
contains
""" + "".join(observe(*modes) for modes in PRECISIONS) + "end program\n"


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(name, group, m, n, incx, opts, xyz, pairs, data):
        norm, part = opts
        values = (m, n, incx, ord(norm), ord(part), *xyz, *pairs, *data)
        return name, group, tuple(map(harness.float_bits, values))

    base = tuple(float(i - 11) for i in range(24))
    # Each complex element occupies two consecutive words in column-major order.
    for norm, part in CONTROLS:
        for m, n in ((0, 0), (0, 2), (1, 1), (2, 3), (3, 2), (3, 3)):
            label = f"{norm}-{part}-{m}-{n}"
            yield row(label, "extent", m, n, 2, (norm, part), (3, 4, 12), (0, 1, 2, 3), base)
        for k, (x, y, z) in enumerate((
                (0.0, -0.0, 0.0), (math.nan, 0, 0), (0, math.nan, 0),
                (math.inf, -math.inf, 0), (1e30, 1e-30, -1e30), (1e250, 1e-255, 1e245),
                (2**-149, -2**-146, 2**-147), (2**-1074, 2**-1070, 0))):
            data = [x, y, z, -0.0, y, z, math.nan, math.inf] * 3
            yield row(f"scale-{norm}-{part}-{k}", "scale", 3, 3, 5, (norm, part),
                      (x, y, z), (0, 1, 0, 1), data)
        for k in range(6):
            data = list(base)
            # Poison upper, lower, diagonal or inactive padding independently.
            data[(1, 2, 8, 11, 14, 22)[k]] = math.nan
            yield row(f"nan-{norm}-{part}-{k}", "nan", 3, 3, 1, (norm, part),
                      (k, k, k), (3, 2, 1, 4), data)
    for i in range(random_cases):
        data = [math.ldexp(rng.uniform(-1, 1), rng.randrange(-108, 110)) for _ in range(24)]
        yield row(f"random-{i}", "random", 3, 3, rng.choice([1, 2, 3, 5]), rng.choice(CONTROLS),
                  data[:3], (abs(v) for v in data[3:7]), data)


def check_norms(description, file, seed, routines, cases, driver, extra=(), dependencies=(), helpers=(),
                install=(), blas=(), batch=harness.vector_batch, scope="Serial binary32 and binary64, positive increments, initialized storage and finite work guards"):
    args, source, compiler, env = harness.prepare(
        harness.comparison_parser(description, seed=seed, random_cases=192), serial=True)
    files = ("src/lapack/norms.rs", "src/lapack/aux_matrix.rs", "src/lapack.rs",
             "src/blas/matrix.rs", "src/precision.rs", "src/fortran/mod.rs", "tools/norm_workspace.rs",
             "tools/" + harness.probe_name(file).replace("-", "_") + ".rs", *extra)
    report = harness.metadata(compiler, env, file, files)
    report["comparison_tools_sha256"].update(harness.source_hashes(lapack_calls.HELPERS))
    if file != __file__:
        report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_norms.py", *helpers)))
    sources = [*("external/lapack/BLAS/SRC/" + name + ".f" for name in ("lsame", *blas)),
               *("external/lapack/INSTALL/" + name + ".f" for name in install),
               *("external/lapack/SRC/" + name + ".f" for name in (*routines, *dependencies))]
    report.update(lapack_commit=harness.LAPACK_COMMIT, routines=routines,
                  acceptance="Exact non-NaN words and NaN classification, including all workspace entries",
                  scope=scope)
    return batch(args, source, compiler, env, report, validator=file,
                 sources=sources, driver=driver, cases=list(cases(args.seed, args.random_cases)),
                 nan_policy="classification", flags=("-ffree-line-length-none", *harness.FP_FLAGS, "-fcheck=bounds"),
                 audit=lambda code, read: lapack_calls.check_driver(code, routines, read))


def main():
    return check_norms(__doc__, __file__, 0x4E4F524D, ROUTINES, corpus, norm_driver(observe, 36, WIDTH))


if __name__ == "__main__":
    harness.cli(main, "LAPACK norms")
