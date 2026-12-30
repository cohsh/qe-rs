"""Check complex Level 1 reductions, products and updates with the pinned BLAS."""
from itertools import product
import random

import oracle as harness
from validate_norms import norm_driver


SINGLE = ("scabs1", "scasum", "icamax", "scnrm2", "cdotc", "cdotu", "ccopy", "cswap",
          "caxpy", "cscal", "csscal")
DOUBLE = ("dcabs1", "dzasum", "izamax", "dznrm2", "zdotc", "zdotu", "zcopy", "zswap",
          "zaxpy", "zscal", "zdscal")
ROUTINES = SINGLE + DOUBLE
WIDTH = harness.VECTOR_WIDTHS["complex_vector"]


def observe(r, c, kind):
    abs1, asum, iamax, nrm2, *_, real_scale = SINGLE if r == "s" else DOUBLE
    offset = 0 if r == "s" else 54
    return f"""
  subroutine observe_{r}(values,out)
    integer, parameter :: rp = {kind}
    real(real64), intent(in) :: values(108)
    real(real64), intent(out) :: out(203)
    real(rp), external :: {abs1}, {asum}, {nrm2}
    complex(rp), external :: {c}dotc, {c}dotu
    integer, external :: {iamax}
    integer :: n, incx, incy
    real(real64) :: v(54)
    real(rp) :: da, reductions(4)
    complex(rp) :: za, x(12), y(12), dots(2)
    complex(rp) :: copied(12), swap_x(12), swap_y(12), axpy(12), scaled(12), real_scaled(12)
    if (storage_size(za) /= 2*storage_size(da) .or. bit_size(n) /= 32) error stop 'unsupported complex BLAS profile'
    v = values({offset+1}:{offset+54})
    n = int(v(1))
    incx = int(v(2))
    incy = int(v(3))
    da = v(4)
    za = cmplx(v(5),v(6),kind=rp)
    x = cmplx(v(7:29:2),v(8:30:2),kind=rp)
    y = cmplx(v(31:53:2),v(32:54:2),kind=rp)
    reductions(1) = {abs1}(x(2))
    reductions(2) = {asum}(n,x(2),incx)
    reductions(3) = real({iamax}(n,x(2),incx),rp)
    reductions(4) = {nrm2}(n,x(2),incx)
    dots(1) = {c}dotc(n,x(2),incx,y(2),incy)
    dots(2) = {c}dotu(n,x(2),incx,y(2),incy)
    copied = y
    swap_x = x
    swap_y = y
    axpy = y
    scaled = x
    real_scaled = x
    call {c}copy(n,x(2),incx,copied(2),incy)
    call {c}swap(n,swap_x(2),incx,swap_y(2),incy)
    call {c}axpy(n,za,x(2),incx,axpy(2),incy)
    call {c}scal(n,za,scaled(2),incx)
    call {real_scale}(n,da,real_scaled(2),incx)
    out(1:4) = reductions
    out(5:8) = transfer(cmplx(dots,kind=real64),out,4)
    out(9) = da
    out(10:203) = transfer(cmplx([za,x,y,copied,swap_x,swap_y,axpy,scaled,real_scaled],kind=real64),out,194)
  end subroutine
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    increments = (-3, -1, 0, 1, 2, 3)

    def case(label, index, n, ix, iy, factors, prefix=(), single=None):
        vectors = [rng.uniform(-8.0, 8.0) for _ in range(48)]
        # The first and last elements in both vectors remain outside each
        # operation. Keep signed zeros among the guards.
        vectors[0], vectors[23], vectors[25], vectors[46] = -0.0, 0.0, 0.0, -0.0
        vectors[2:2 + len(prefix)] = prefix
        words = (n, ix, iy, *factors, *vectors)
        if single is not None:
            vectors[2:2 + len(single)] = single
        row = (n, ix, iy, *factors, *vectors, *words)
        return f"{label}-{index}", label, tuple(map(harness.float_bits, row))

    for i, (n, ix, iy) in enumerate(product((-3, 0, 1, 2, 4), increments, increments)):
        yield case("stride", i, n, ix, iy, (0.75, -0.625, 0.125))
    for n in range(5, 11):
        yield case("unit", n, n, 1, 1, (-2.0, 1.25, 0.75))
        yield case("reverse", n, n, -1, 1, (0.5, -1.5, 2.5))
    scales = (None, None, (2.0**-149, -2.0**-126, 2.0**-120, -2.0**-101),
              (2.0**77, -2.0**-77, -2.0**78, 2.0**74))
    for i, values in enumerate(((3.0, -4.0, -6.0, 1.0), (0.0, -0.0, -0.0, 0.0),
                                (2.0**-1074, -2.0**-1022, 2.0**-960, -2.0**-842),
                                (2.0**750, -2.0**-750, -2.0**751, 2.0**747))):
        for j, factors in enumerate(((1.0, 0.0, -0.0), (-0.0, 1.0, 0.0), (2.0, -1.0, 1.5))):
            yield case("scale", 3*i+j, 2, 1, 1, factors, values, scales[i])
    for i in range(random_cases):
        factors = [rng.uniform(-2, 2) for _ in range(3)]
        ix, iy = rng.choices(increments, k=2)
        n = rng.randint(1, 1 + 9 // max(1, abs(ix), abs(iy)))
        yield case("seeded", i, n, ix, iy, factors)


def main():
    parser = harness.comparison_parser(__doc__, seed=0x5A424C41, random_cases=128)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    files = ("src/blas.rs", "src/blas/access.rs", "src/blas/complex_dot.rs",
             "src/blas/complex_update.rs", "src/blas/complex_vector.rs", "src/fortran/mod.rs",
             "src/precision.rs", "tools/complex_level1_probe.rs")
    report = harness.metadata(compiler, env, __file__, files)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_norms.py",)))
    report.update(lapack_commit=harness.LAPACK_COMMIT, routines=ROUTINES,
                  acceptance="Exact binary64 words after widening native reductions, coefficients and full vector storage",
                  scope="Serial complex Level 1 BLAS, finite inputs and disjoint padded vectors")
    return harness.vector_batch(
        args, source, compiler, env, report, validator=__file__,
        sources=[f"external/lapack/BLAS/SRC/{name}.f" for name in ROUTINES],
        cases=list(corpus(args.seed, args.random_cases)), driver=norm_driver(observe, 108, WIDTH),
        flags=("-ffree-line-length-none", *harness.FP_FLAGS, "-fcheck=bounds"))


if __name__ == "__main__":
    harness.cli(main, "Complex BLAS vectors")
