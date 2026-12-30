#!/usr/bin/env python3
"""Compare LAPACK equilibration factors, INFO, EQUED and scaled storage."""
from itertools import product
import random

import oracle as harness
from validate_linear import check_linear, expanded, native_data, variants


ROUTINES = (*variants("poequ", "poequb", "ppequ", "pbequ", "geequ", "geequb", "gbequ", "gbequb",
                      "laqge", "laqgb", "laqsy", "laqsp", "laqsb"),
            *variants("laqhe", "laqhp", "laqhb", prefixes="cz"))
WIDTH = harness.VECTOR_WIDTHS["equilibration"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    copies = 8 if complex_type else 5
    count = 88 + copies * (41 if complex_type else 21)
    data = native_data(complex_type, 18, 20)
    output = expanded(complex_type, "x", copies * 20)
    hermitian = f"""      call {p}laqhe(u,n,x(:,:,6),5,r,rc,amax,eq(6))
      call {p}laqhp(u,n,x(1,1,7),r,rc,amax,eq(7))
      call {p}laqhb(u,n,kd,x(:,:,8),5,r,rc,amax,eq(8))""" if complex_type else ""
    return f"""      integer :: m,n,kl,ku,kd,info(8)
      character :: u,eq({copies})
      real(real64) :: result({count})
      real(rp) :: rc,cc,amax,r(4),c(4),s(5,4),sc(4),pm(4)
      real(rp) :: rows(5,4),cols(5,4),rowc(4),colc(4),gm(4)
      {scalar}(rp) :: a(5,4),x(5,4,{copies})
      m=int(v(1))
      n=int(v(2))
      kl=int(v(3))
      ku=int(v(4))
      kd=int(v(5))
      u=achar(int(v(6)))
      rc=v(7)
      cc=v(8)
      amax=v(9)
      r=v(10:13)
      c=v(14:17)
      a=reshape({data},shape(a))
      s=-11
      sc=-12
      pm=-13
      rows=-14
      cols=-15
      rowc=-16
      colc=-17
      gm=-18
      call {p}poequ(n,a,5,s(:,1),sc(1),pm(1),info(1))
      call {p}poequb(n,a,5,s(:,2),sc(2),pm(2),info(2))
      call {p}ppequ(u,n,a(1,1),s(:,3),sc(3),pm(3),info(3))
      call {p}pbequ(u,n,kd,a,5,s(:,4),sc(4),pm(4),info(4))
      call {p}geequ(m,n,a,5,rows(:,1),cols(:,1),rowc(1),colc(1),gm(1),info(5))
      call {p}geequb(m,n,a,5,rows(:,2),cols(:,2),rowc(2),colc(2),gm(2),info(6))
      call {p}gbequ(m,n,kl,ku,a,5,rows(:,3),cols(:,3),rowc(3),colc(3),gm(3),info(7))
      call {p}gbequb(m,n,kl,ku,a,5,rows(:,4),cols(:,4),rowc(4),colc(4),gm(4),info(8))
      x=spread(a,dim=3,ncopies={copies})
      call {p}laqge(m,n,x(:,:,1),5,r,c,rc,cc,amax,eq(1))
      call {p}laqgb(m,n,kl,ku,x(:,:,2),5,r,c,rc,cc,amax,eq(2))
      call {p}laqsy(u,n,x(:,:,3),5,r,rc,amax,eq(3))
      call {p}laqsp(u,n,x(1,1,4),r,rc,amax,eq(4))
      call {p}laqsb(u,n,kd,x(:,:,5),5,r,rc,amax,eq(5))
{hermitian}
      result=[real(info,real64),real([s,sc,pm,rows,cols,rowc,colc,gm],real64),real(iachar(eq),real64),{output}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)
    thresholds = ((0.1, 0.1, 1.), (1., 0.01, 2.), (0.01, 1., 2.),
                  (0.01, 0.01, 1.), (1., 1., 0.), (1., 1., 1.e35))

    def row(index, m, n, kl, ku, kd, part, mode):
        values = [rng.uniform(0.05, 12.) for _ in range(40)]
        if mode == "row":
            for i in range(0, 40, 10):
                values[i:i+2] = [0., 0.]
        elif mode == "column":
            values[10:20] = [0.] * 10
        elif mode == "negative":
            values[0] = -3.
        elif mode == "radix":
            values = [2.**(i % 15-7) for i in range(40)]
        bounds = thresholds[index % len(thresholds)]
        factors = [rng.uniform(0.1, 2.) for _ in range(8)]
        words = (m, n, kl, ku, kd, ord(part), *bounds, *factors, *values)
        return f"{mode}-{index}", mode, tuple(map(harness.float_bits, words))

    shapes = ((0, 3, 0, 0), (3, 0, 1, 2), (1, 1, 0, 0), (4, 3, 2, 1), (3, 4, 0, 2), (4, 4, 1, 1))
    controls = product(shapes, "Ul", ("regular", "row", "column", "negative", "radix"))
    index = 0
    for shape, part, mode in controls:
        yield row(index, *shape, index % 4, part, mode)
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 4), rng.randint(1, 4), rng.randrange(3), rng.randrange(3),
                  rng.randrange(4), rng.choice("uL"), "seeded")


def main():
    return check_linear(__doc__, __file__, 0x455155, ROUTINES, corpus, observe, 57, WIDTH,
                        extra=("src/lapack/equilibration.rs", "src/lapack/lu.rs"),
                        install=("slamch", "dlamch"),
                        scope="Dense, band and packed factors through order four, failed pivots and threshold decisions")


if __name__ == "__main__":
    harness.cli(main, "LAPACK equilibration")
