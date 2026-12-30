#!/usr/bin/env python3
"""Compare band, trapezoidal and packed triangular LAPACK norms with the pinned sources."""

import math
import random

import oracle as harness
from validate_norms import CONTROLS, check_norms, matrix_calls, norm_driver


WIDTH = harness.VECTOR_WIDTHS["storage_norms"]
ROUTINES = [prefix + suffix for prefix in "sdcz" for suffix in ("langb", "lantr", "lantb", "lantp")]
DEPENDENCIES = [r + name for r in "sd" for name in ("isnan", "laisnan", "combssq")]
DEPENDENCIES.extend(r + "lassq" for r in "sdcz")


def observe(r, c, kind):
    matrices = []
    for prefix, array in ((r, "a"), (c, "b")):
        matrices.extend((f"{prefix}langb(norm,n,kl,ku,{array},6,work)",
                         f"{prefix}lantr(norm,uplo,diag,m,n,{array},6,work)",
                         f"{prefix}lantb(norm,uplo,diag,n,k,{array},6,work)",
                         f"{prefix}lantp(norm,uplo,diag,n,{array}(1,1),work)"))
    return f"""
  subroutine observe_{r}(v,out)
    integer, parameter :: rp = {kind}
    real(real64), intent(in) :: v(56)
    real(real64), intent(out) :: out(40)
    integer :: m,n,kl,ku,k
    character :: norm,uplo,diag
    real(rp) :: work(4),a(6,4)
    complex(rp) :: b(6,4)
    real(rp), external :: {r}langb,{r}lantr,{r}lantb,{r}lantp,{c}langb,{c}lantr,{c}lantb,{c}lantp
    m = int(v(1))
    n = int(v(2))
    kl = int(v(3))
    ku = int(v(4))
    k = int(v(5))
    norm = achar(int(v(6)))
    uplo = achar(int(v(7)))
    diag = achar(int(v(8)))
    b = reshape(cmplx(v(9:55:2),v(10:56:2),kind=rp),shape(b))
    a = real(b,kind=rp)
{matrix_calls(matrices)}
  end subroutine
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def case(name, category, opts, diag, dims, data):
        norm, uplo = opts
        small, large, kl, ku, k = dims
        m, n = (small, large) if uplo == "U" else (large, small)
        frame = (m, n, kl, ku, k, ord(norm), ord(uplo), ord(diag), *data)
        return name, category, tuple(map(harness.float_bits, frame))

    fixed = [float(i - 26) for i in range(48)]
    for opts in CONTROLS:
        for diag in "nU":
            label = "".join(opts) + diag
            for index, dims in enumerate(((0, 0, 0, 0, 0), (0, 4, 1, 0, 0), (1, 1, 0, 0, 0),
                                          (2, 4, 0, 2, 1), (3, 4, 2, 0, 2), (4, 4, 3, 2, 3))):
                yield case(f"fixed-{label}-{index}", "layout", opts, diag, dims, fixed)
            for poison in (0, 1, 4, 7, 10, 17, 22, 34, 42, 47):
                data = fixed.copy()
                data[poison] = math.nan
                yield case(f"nan-{label}-{poison}", "nan", opts, diag, (4, 4, 1, 2, 2), data)
            values = [-0.0, 0.0, math.inf, 2**-149, 1e30, -1e-30, 2**-1074, -1e240] * 6
            yield case(f"scaled-{label}", "scale", opts, diag, (3, 4, 2, 1, 0), values)
    for index in range(random_cases):
        data = [math.ldexp(rng.gauss(0, 1), rng.randrange(-80, 80)) for _ in range(48)]
        dims = (rng.randrange(1, 5), 4, rng.randrange(3), rng.randrange(4), rng.randrange(4))
        yield case(f"random-{index}", "random", rng.choice(CONTROLS), rng.choice("nU"), dims, data)


def main():
    return check_norms(__doc__, __file__, 0x4C414E54, ROUTINES, corpus, norm_driver(observe, 56, WIDTH),
                       extra=("src/lapack/storage_norms.rs",),
                       dependencies=DEPENDENCIES)


if __name__ == "__main__":
    harness.cli(main, "LAPACK storage norms")
