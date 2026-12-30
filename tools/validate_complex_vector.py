"""Check complex Level 1 reductions, products and updates with the pinned BLAS."""
from itertools import product
import random

import oracle as harness


ROUTINES = ("dcabs1", "dzasum", "izamax", "dznrm2", "zdotc", "zdotu", "zcopy", "zswap",
            "zaxpy", "zscal", "zdscal")
WIDTH = harness.VECTOR_WIDTHS["complex_vector"]
DRIVER = f"""program level_one
  use iso_fortran_env, only: real64, int64, input_unit, output_unit, iostat_end
  implicit none
  real(real64), external :: dcabs1, dzasum, dznrm2
  complex(real64), external :: zdotc, zdotu
  integer, external :: izamax
  integer :: status, n, incx, incy
  integer(int64) :: bits(54)
  real(real64) :: v(54), da, reductions(4)
  complex(real64) :: za, x(12), y(12), dots(2)
  complex(real64) :: copied(12), swap_x(12), swap_y(12), axpy(12), scaled(12), real_scaled(12)
  if (storage_size(za) /= 128 .or. bit_size(n) /= 32) error stop 'unsupported complex BLAS profile'
  do
    read(input_unit,'(54(Z16,1X))',iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid complex vector input'
    v = transfer(bits,v)
    n = int(v(1))
    incx = int(v(2))
    incy = int(v(3))
    da = v(4)
    za = transfer(v(5:6),za)
    x = transfer(v(7:30),x)
    y = transfer(v(31:54),y)
    reductions(1) = dcabs1(x(2))
    reductions(2) = dzasum(n,x(2),incx)
    reductions(3) = real(izamax(n,x(2),incx),real64)
    reductions(4) = dznrm2(n,x(2),incx)
    dots(1) = zdotc(n,x(2),incx,y(2),incy)
    dots(2) = zdotu(n,x(2),incx,y(2),incy)
    copied = y
    swap_x = x
    swap_y = y
    axpy = y
    scaled = x
    real_scaled = x
    call zcopy(n,x(2),incx,copied(2),incy)
    call zswap(n,swap_x(2),incx,swap_y(2),incy)
    call zaxpy(n,za,x(2),incx,axpy(2),incy)
    call zscal(n,za,scaled(2),incx)
    call zdscal(n,da,real_scaled(2),incx)
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer(reductions,bits), transfer(dots,bits), &
        transfer(da,0_int64), transfer(za,bits), &
        transfer([x,y,copied,swap_x,swap_y,axpy,scaled,real_scaled],bits)
  end do
end program level_one
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    increments = (-3, -1, 0, 1, 2, 3)

    def case(label, index, n, ix, iy, factors, prefix=()):
        vectors = [rng.uniform(-8.0, 8.0) for _ in range(48)]
        # The first and last elements in both vectors remain outside each
        # operation. Keep signed zeros among the guards.
        vectors[0], vectors[23], vectors[25], vectors[46] = -0.0, 0.0, 0.0, -0.0
        vectors[2:2 + len(prefix)] = prefix
        words = (n, ix, iy, *factors, *vectors)
        return f"{label}-{index}", label, tuple(map(harness.float_bits, words))

    for i, (n, ix, iy) in enumerate(product((-3, 0, 1, 2, 4), increments, increments)):
        yield case("stride", i, n, ix, iy, (0.75, -0.625, 0.125))
    for n in range(5, 11):
        yield case("unit", n, n, 1, 1, (-2.0, 1.25, 0.75))
        yield case("reverse", n, n, -1, 1, (0.5, -1.5, 2.5))
    for i, values in enumerate(((3.0, -4.0, -6.0, 1.0), (0.0, -0.0, -0.0, 0.0),
                                (2.0**-1074, -2.0**-1022, 2.0**-960, -2.0**-842),
                                (2.0**750, -2.0**-750, -2.0**751, 2.0**747))):
        for j, factors in enumerate(((1.0, 0.0, -0.0), (-0.0, 1.0, 0.0), (2.0, -1.0, 1.5))):
            yield case("scale", 3*i+j, 2, 1, 1, factors, values)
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
    report.update(lapack_commit=harness.LAPACK_COMMIT, routines=ROUTINES,
                  acceptance="Exact binary64 words for all reductions, coefficients and full vector storage",
                  scope="Serial complex Level 1 BLAS, finite inputs and disjoint padded vectors")
    return harness.vector_batch(
        args, source, compiler, env, report, validator=__file__,
        sources=[f"external/lapack/BLAS/SRC/{name}.f" for name in ROUTINES],
        cases=list(corpus(args.seed, args.random_cases)), driver=DRIVER,
        flags=("-ffree-line-length-none", *harness.FP_FLAGS, "-fcheck=bounds"))


if __name__ == "__main__":
    harness.cli(main, "Complex BLAS vectors")
