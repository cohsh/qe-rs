#!/usr/bin/env python3
"""Check Hessenberg, symmetric and Hermitian norms in band, packed and RFP storage."""

import math
import random

import oracle as harness
from validate_norms import CONTROLS, PRECISIONS, check_norms, matrix_calls, norm_driver
from validate_storage_norms import DEPENDENCIES


WIDTH = harness.VECTOR_WIDTHS["other_norms"]


def matrix_arguments(r, c):
    for prefix, array in ((r, "a"), (c, "b")):
        yield prefix + "lanhs", f"norm,n,{array},9,work"
        yield prefix + "lansb", f"norm,uplo,n,k,{array},9,work"
        yield prefix + "lansp", f"norm,uplo,n,{array}(1,1),work"
    yield c + "lanhb", "norm,uplo,n,k,b,9,work"
    yield c + "lanhp", "norm,uplo,n,b(1,1),work"
    yield r + "lansf", "norm,tr,uplo,n,a(1,1),work"
    yield c + "lanhf", "norm,tc,uplo,n,b(1,1),work"


ROUTINES = [name for r, c, _ in PRECISIONS for name, _args in matrix_arguments(r, c)]


def observe(r, c, kind):
    entries = dict(matrix_arguments(r, c))
    calls = [f"{name}({args})" for name, args in entries.items()]
    return f"""
  subroutine observe_{r}(v,out)
    integer, parameter :: rp = {kind}
    real(real64), intent(in) :: v(150)
    real(real64), intent(out) :: out(90)
    integer :: n,k
    character :: norm,uplo,tr,tc
    real(rp) :: work(8),a(9,8)
    complex(rp) :: b(9,8)
    real(rp), external :: {','.join(entries)}
    n = int(v(1))
    k = int(v(2))
    norm = achar(int(v(3)))
    uplo = achar(int(v(4)))
    tr = achar(int(v(5)))
    tc = achar(int(v(6)))
    b = reshape(cmplx(v(7:149:2),v(8:150:2),kind=rp),shape(b))
    a = real(b,kind=rp)
{matrix_calls(calls, workspace=8)}
  end subroutine
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    layouts = [(*controls, *form) for controls in CONTROLS for form in ("NN", "tc")]

    def case(category, i, flags, n, k, values):
        row = (n, k, *map(ord, flags), *values)
        return f"{category}-{''.join(flags)}-{i}", category, tuple(map(harness.float_bits, row))

    data = [(2 * i - 61) / 8 for i in range(144)]
    for flags in layouts:
        for n in range(9):
            yield case("order", n, flags, n, max(n-1, 0), data)
        for k in (0, 1, 3):
            yield case("narrow", k, flags, 8, k, data)
        for poison in (0, 1, 3, 6, 15, 24, 37, 51, 69, 71, 127, 143):
            damaged = data.copy()
            damaged[poison] = math.nan
            yield case("nan", poison, flags, 8, 2, damaged)
        # With zero off-diagonals LANHF compares the signed real diagonal
        # against an initially zero scale, including negative entries.
        for i in (0, 2, 4):
            diagonal = [0.0] * 144
            diagonal[i] = -3.0
            yield case("signed", i, flags, 2, 0, diagonal)
        values = [-0.0, 0.0, math.inf, 2**-149, 1e30, -1e-30, 2**-1074, -1e240] * 18
        yield case("range", 0, flags, 7, 2, values)
    for i in range(random_cases):
        n = rng.randrange(2, 9)
        values = [math.ldexp(rng.uniform(-1, 1), rng.randrange(-90, 90)) for _ in data]
        yield case("random", i, rng.choice(layouts), n, rng.randrange(n), values)


def main():
    return check_norms(__doc__, __file__, 0x524650, ROUTINES, corpus, norm_driver(observe, 150, WIDTH),
                       extra=("src/lapack/storage_norms.rs", "src/lapack/other_norms.rs"),
                       dependencies=DEPENDENCIES, helpers=("tools/validate_storage_norms.py",))


if __name__ == "__main__":
    harness.cli(main, "LAPACK Hessenberg and stored matrix norms")
