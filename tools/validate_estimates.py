#!/usr/bin/env python3
"""Check LAPACK reverse communication and complex modulus reductions."""
from itertools import product
import random

import oracle as harness
from validate_linear import check_linear, expanded, native_data, variants


ROUTINES = (*variants("lacon", "lacn2"), "icmax1", "izmax1", "scsum1", "dzsum1")
WIDTH = harness.VECTOR_WIDTHS["estimates"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    count = 79 if complex_type else 65
    arg = "" if complex_type else "isgn(:,j),"
    output = expanded(complex_type, "[x,y]", 24)
    extra = "real(isgn,real64)"
    decl = ""
    init = ""
    if complex_type:
        max1, sum1 = ("icmax1", "scsum1") if p == "c" else ("izmax1", "dzsum1")
        decl = f"complex(rp) :: z(10)\n      integer,external :: {max1}\n      real(rp),external :: {sum1}"
        init = f"z={native_data(True, 8, 10)}"
        extra = f"real({max1}(n,z,inc),real64),real({sum1}(n,z,inc),real64)"
    return f"""      integer :: isgn(6,2),isave(3),kase,history(12,2),i,j,n,inc
      {scalar}(rp) :: x(6,2),y(6,2)
      real(rp) :: est(2),d(5)
      real(real64) :: result({count})
      {decl}
      n=int(v(1))
      inc=int(v(2))
      d=v(3:7)
      {init}
      est=-11
      x=-12
      y=-13
      isgn=-14
      isave=-15
      history=-16
      do j=1,2
        kase=0
        do i=1,size(history,1)
          if (j==1) then
            call {p}lacon(n,y(:,j),x(:,j),{arg}est(j),kase)
          else
            call {p}lacn2(n,y(:,j),x(:,j),{arg}est(j),kase,isave)
          endif
          history(i,j)=kase
          if (kase==0) exit
          x(1:n,j)=x(1:n,j)*d(1:n)
        enddo
        if (kase/=0) error stop 'unexpected estimator state'
      enddo
      result=[real([history,isave],real64),real(est,real64),{output},{extra}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(i, n, stride, d):
        z = [rng.uniform(-2., 2.) for _ in range(20)]
        z[:2] = [3., 4.]
        z[2*stride:2*stride+2] = [6., 0.]
        return f"norm-{i}", f"n{n}", tuple(map(harness.float_bits, (n, stride, *d, *z)))

    index = 0
    for n, stride, d in product(range(1, 6), (1, 2), ((1.,)*5, (0.,)*5, (1., 3., 2., 9., 4.))):
        yield row(index, n, stride, d)
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 5), rng.randint(1, 2), [rng.uniform(0.2, 4.) for _ in range(5)])


def main():
    return check_linear(__doc__, __file__, 0x4C41434E, ROUTINES, corpus, observe, 27, WIDTH,
                        extra=("src/lapack/estimates.rs", "src/lapack/positive_tridiagonal.rs",
                               "src/lapack/lu.rs", "src/blas/vector.rs", "src/blas/rotations.rs"),
                        install=("slamch", "dlamch"), blas=(*variants("copy"), "isamax", "idamax", "sasum", "dasum"),
                        scope="Diagonal operators through order five, request histories, final states and padded vectors")


if __name__ == "__main__":
    harness.cli(main, "LAPACK norm estimation")
