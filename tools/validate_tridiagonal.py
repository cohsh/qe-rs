#!/usr/bin/env python3
"""Compare general tridiagonal multiplication, pivoting and solves."""
from itertools import product
import random

import oracle as harness
from validate_linear import check_linear, expanded, native_data, variants


ROUTINES = variants("lagtm", "gttrf", "gttrs", "gtts2", "gtsv")
WIDTH = harness.VECTOR_WIDTHS["tridiagonal"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    count = 9 + (228 if complex_type else 114)
    data = native_data(complex_type, 6, 54)
    output = expanded(complex_type, "[dl,d,du,du2,l0,d0,u0,b]", 114)
    return f"""      integer :: n,nrhs,info(3),ipiv(6),itrans
      character :: trans
      real(rp) :: alpha,beta
      real(real64) :: result({count})
      {scalar}(rp) :: dl(6),d(6),du(6),du2(6),l0(6),d0(6),u0(6),data(54)
      {scalar}(rp) :: x(6,3),b(6,3,4)
      n=int(v(1))
      nrhs=int(v(2))
      itrans=int(v(3))
      trans='NTC'(itrans+1:itrans+1)
      alpha=v(4)
      beta=v(5)
      data={data}
      dl=data(1:6)
      d=data(7:12)
      du=data(13:18)
      du2=-14
      l0=dl
      d0=d
      u0=du
      ipiv=-15
      info=-16
      x=reshape(data(19:36),shape(x))
      b=spread(reshape(data(37:54),[6,3]),dim=3,ncopies=4)
      call {p}lagtm(trans,n,nrhs,alpha,dl,d,du,x,6,beta,b(:,:,1),6)
      call {p}gttrf(n,dl,d,du,du2,ipiv,info(1))
      if (info(1)==0) then
        call {p}gttrs(trans,n,nrhs,dl,d,du,du2,ipiv,b(:,:,2),6,info(2))
        call {p}gtts2(itrans,n,nrhs,dl,d,du,du2,ipiv,b(:,:,3),6)
      endif
      call {p}gtsv(n,nrhs,l0,d0,u0,b(:,:,4),6,info(3))
      result=[real([info,ipiv],real64),{output}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, nrhs, itrans, alpha, beta, mode):
        v = [rng.uniform(-2., 2.) for _ in range(108)]
        if mode == "pivot":
            v[:4] = [4., -2., 3., 1.]
            v[12:16] = [0.5, -0.25, 1., 0.]
        elif mode == "singular":
            v[:2] = [0., 0.]
            v[12:14] = [0., 0.]
        elif mode == "zero-subdiagonal":
            v[:10] = [0., -0.] * 5
        elif mode == "tie":
            v[0:2] = v[12:14]
        return f"{mode}-{index}", mode, tuple(map(harness.float_bits, (n, nrhs, itrans, alpha, beta, *v)))

    dims = [(0, 2), (1, 1), (2, 0), (3, 3), (5, 1), (5, 2)]
    factors = [(1., 0.), (-1., 1.), (1., -1.), (0., 0.), (2., 2.)]
    modes = ("pivot", "singular", "zero-subdiagonal", "tie")
    index = 0
    for (n, nrhs), itrans, mode in product(dims, range(3), modes):
        yield row(index, n, nrhs, itrans, *factors[index % len(factors)], mode)
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 5), rng.randint(1, 3), rng.randrange(3),
                  *rng.choice(factors), "seeded")


def main():
    return check_linear(__doc__, __file__, 0x47545356, ROUTINES, corpus, observe, 113, WIDTH,
                        extra=("src/lapack/tridiagonal.rs", "src/lapack/complex_division.rs"),
                        dependencies=("ilaenv", "iparmq", "ieeeck"),
                        scope="N/T/C, up to five rows and three right-hand sides, pivot ties and singular exits")


if __name__ == "__main__":
    harness.cli(main, "LAPACK tridiagonal systems")
