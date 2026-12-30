#!/usr/bin/env python3
"""Compare reciprocal scaling, dependent vectors, shift vectors and two-pole updates."""
from itertools import product
import random

import oracle as harness
from validate_linear import uniform_block, check_linear, expanded, native_data, variants


ROUTINES = (*variants("lapll", "laqr1"), *variants("labad", "rscl", "laed5", "lasd5", "laneg", prefixes="sd"),
            *variants("lacrt", prefixes="cz"), "csrscl", "zdrscl")
WIDTH = harness.VECTOR_WIDTHS["auxiliary"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    count = 129 if complex_type else 52
    data = native_data(complex_type, 17, 38)
    if complex_type:
        declaration = f"{scalar}(rp) :: cx(12),cy(12)"
        scale = "csrscl" if p == "c" else "zdrscl"
        steps = f"""      cx=data(1:12)
      cy=data(13:24)
      call {p}lacrt(n,cx,step*ix,cy,iy,data(37),data(38))
      call {p}laqr1(order,h,4,data(37),data(38),shift)"""
        output = expanded(True, "[x,y,sx,shift,cx,cy]", 64)
    else:
        declaration = f"""real(rp) :: small,large,d(2),z(2),rho,delta(2,2),sigma,lambda,work(2),diag(132),lld(131)
      integer,external :: {p}laneg
      integer :: negative"""
        scale = p + "rscl"
        steps = f"""      d=v(8:9)
      z=v(10:11)
      rho=v(12)
      small=v(15)
      large=v(16)
      diag=v(93:224)
      lld=v(225:355)
      call {p}labad(small,large)
      call {p}laed5(which,d,z,delta(:,1),rho,lambda)
      call {p}lasd5(which,d,z,delta(:,2),rho,sigma,work)
      negative={p}laneg(132,diag,lld,real(v(13),rp),small,twist)
      call {p}laqr1(order,h,4,real(v(89),rp),real(v(90),rp),real(v(91),rp),real(v(92),rp),shift)"""
        output = "real([x,y,sx,shift,small,large,delta,lambda,sigma,work],real64),real(negative,real64)"
    return f"""      integer :: n,ix,iy,step,order,which,twist
      real(real64) :: result({count})
      real(rp) :: ssmin
      {scalar}(rp) :: data(38),x(12),y(12),sx(12),shift(4),h(4,3)
      {declaration}
      n=int(v(1))
      ix=int(v(2))
      iy=int(v(3))
      step=int(v(4))
      order=int(v(5))
      which=int(v(6))
      twist=int(v(7))
      data={data}
      x=data(1:12)
      y=data(13:24)
      sx=x
      h=reshape(data(25:36),shape(h))
      shift=-13
      call {scale}(n,real(v(14),rp),sx,ix)
      call {p}lapll(n,x,ix,y,iy,ssmin)
{steps}
      result=[real(ssmin,real64),{output}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(i, n, ix, iy, step, order, which, twist, mode):
        values = uniform_block(rng, 76)
        d = [rng.uniform(0.5, 1.5), rng.uniform(2., 3.)]
        z = (0.8, -0.6) if i % 2 else (0.6, 0.8)
        diag = uniform_block(rng, 132, -0.5, 1.5)
        lld = uniform_block(rng, 131, 0., 0.5)
        sigma = 0.25
        if mode == "zero":
            values[48:] = [0.] * 28
            diag[128] = sigma = 0.
            lld[:] = [0.] * 131
        scale = (0.125, 1.75, 1.e-35, 1.e35)[i % 4]
        words = (n, ix, iy, step, order, which, twist, *d, *z, 0.625, sigma, scale, 1.e-35, 1.e35,
                 *values, *diag, *lld)
        return f"{mode}-{i}", mode, tuple(map(harness.float_bits, words))

    index = 0
    for n, order, step in product(range(6), (1, 2, 3), (-1, 0, 1)):
        yield row(index, n, 1 + index % 2, 2, step, order, 1 + index % 2, 132, "zero")
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 5), rng.randint(1, 2), rng.randint(1, 2),
                  rng.choice((-1, 1)), rng.randint(2, 3), rng.randint(1, 2), rng.randint(1, 132), "seeded")


def main():
    dependencies = (*variants("larfg", "ladiv"), *variants("las2", "lapy2", "lapy3", "isnan", "laisnan", prefixes="sd"))
    blas = (*variants("scal", "axpy"), *variants("dot", "nrm2", prefixes="sd"), *variants("dotc", prefixes="cz"),
            "csscal", "zdscal", "scnrm2", "dznrm2", "scabs1", "dcabs1")
    extra = ("src/lapack/auxiliary.rs", "src/lapack/triangle_solve.rs", "src/lapack/positive_tridiagonal.rs",
             "src/lapack/reflector.rs", "src/lapack/lu.rs", "src/lapack/orthogonal.rs",
             "src/lapack/complex_division.rs", "src/blas/complex_dot.rs", "src/blas/complex_update.rs",
             "src/blas/vector.rs", "src/blas/rotations.rs", "src/blas.rs")
    return check_linear(__doc__, __file__, 0x415558, ROUTINES, corpus, observe, 355, WIDTH, extra=extra,
                        dependencies=dependencies, install=("slamch", "dlamch"), blas=blas,
                        scope="Signed rotation strides, QR shifts of orders two and three and 132-entry inertia counts")


if __name__ == "__main__":
    harness.cli(main, "LAPACK auxiliary operations")
