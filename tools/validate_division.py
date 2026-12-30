#!/usr/bin/env python3
"""Exercise all precision variants of the LAPACK scaled quotient and its two helpers."""
import math
import random

import oracle as harness
from validate_norms import check_norms, norm_driver


ROUTINES = [p + "ladiv" for p in "sdcz"]
WIDTH = harness.VECTOR_WIDTHS["division"]


def observe(r, c, kind):
    start = 1 if r == "s" else 7
    return f"""
  subroutine observe_{r}(v,out)
    integer,parameter :: rp={kind}
    real(real64) :: v(12),out(8)
    real(rp) :: a,b,cc,d,t(6),p,q,u,w,s
    complex(rp) :: z
    real(rp),external :: {r}ladiv2
    complex(rp),external :: {c}ladiv
    t = real(v({start}:{start+5}),rp)
    a=t(1)
    b=t(2)
    cc=t(3)
    d=t(4)
    call {r}ladiv(a,b,cc,d,p,q)
    z={c}ladiv(cmplx(a,b,rp),cmplx(cc,d,rp))
    s={r}ladiv2(a,b,cc,d,t(5),t(6))
    call {r}ladiv1(a,b,cc,d,u,w)
    out=[p,q,real(z,rp),aimag(z),s,a,u,w]
  end subroutine
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def edges(lo, hi):
        return [(6,8,2,-2,0.5,0.25), (0,-0.0,2,-0.0,-0.0,0.5), (3,-4,1,3,2,0.5),
                (hi,hi,hi,hi,1,lo), (lo,lo,lo,lo,1,1), (lo,0,1,lo,lo,1),
                (0,lo,2,1,0.5,hi), (0,hi,hi,lo,0,hi), (1,0,lo,2*lo,2,hi)]

    for i, (s, d) in enumerate(zip(edges(2.**-149, 2.**127), edges(2.**-1074, 2.**1023), strict=True)):
        yield f"scale-{i}", "scaling", tuple(map(harness.float_bits, s+d))
    for i in range(random_cases):
        values = [math.ldexp(rng.uniform(-1, 1), rng.randrange(-bound, bound))
                  for bound in (50, 450) for _ in range(6)]
        yield f"random-{i}", "random", tuple(map(harness.float_bits, values))


def main():
    return check_norms(__doc__, __file__, 0x444956, ROUTINES, corpus, norm_driver(observe, 12, WIDTH),
                       extra=("src/lapack/complex_division.rs","src/lapack/lu.rs"),
                       install=("slamch", "dlamch"), scope="Serial division, nonzero denominators and independent scalar inputs")


if __name__ == "__main__":
    harness.cli(main, "LAPACK division")
