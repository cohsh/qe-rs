#!/usr/bin/env python3
"""Observe positive definite tridiagonal factors, solves, refinement and estimates."""
from itertools import product
import random

import oracle as harness
from validate_linear import uniform_block, check_linear, expanded, native_data, variants


ROUTINES = variants("ptsv", "pttrf", "pttrs", "ptts2", "ptrfs", "ptsvx")
WIDTH = harness.VECTOR_WIDTHS["positive_tridiagonal"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    slots = 7 if complex_type else 14
    count = 337 if complex_type else 197
    data = native_data(complex_type, 11, 28)
    output = expanded(complex_type, "[ef,x,w]", 126+2*slots)
    extra = ",real(rw,real64)" if complex_type else ""
    uplo = "u," if complex_type else ""
    iuplo = "iu," if complex_type else ""
    rw1 = ",rw(:,1)" if complex_type else ""
    rw2 = ",rw(:,2)" if complex_type else ""
    return f"""      integer :: n,nrhs,iu,info(5)
      character :: u,fact
      real(real64) :: result({count})
      real(rp) :: d(7),df(7,3),ferr(4,2),berr(4,2),rcond,rw(7,2)
      {scalar}(rp) :: data(28),e(7),ef(7,3),b(7,3),x(7,3,5),w({slots},2)
      n=int(v(1))
      nrhs=int(v(2))
      iu=int(v(3))
      u=merge('U','l',iu==1)
      d=v(4:10)
      data={data}
      e=data(1:7)
      b=reshape(data(8:28),shape(b))
      df=spread(d,dim=2,ncopies=3)
      ef=spread(e,dim=2,ncopies=3)
      x=spread(b,dim=3,ncopies=5)
      x(:,:,4:5)=0
      info=-11
      ferr=-12
      berr=-13
      rcond=-14
      w=-15
      rw=-16
      call {p}pttrf(n,df(:,1),ef(:,1),info(1))
      if (info(1)==0) then
        call {p}pttrs({uplo}n,nrhs,df(:,1),ef(:,1),x(:,:,1),7,info(2))
        call {p}ptts2({iuplo}n,nrhs,df(:,1),ef(:,1),x(:,:,2),7)
        call {p}ptrfs({uplo}n,nrhs,d,e,df(:,1),ef(:,1),b,7,x(:,:,4),7,ferr(:,1),berr(:,1),w(:,1){rw1},info(4))
      endif
      call {p}ptsv(n,nrhs,df(:,2),ef(:,2),x(:,:,3),7,info(3))
      fact='N'
      if (iu==1 .and. info(1)==0) then
        fact='F'
        df(:,3)=df(:,1)
        ef(:,3)=ef(:,1)
      endif
      call {p}ptsvx(fact,n,nrhs,d,e,df(:,3),ef(:,3),b,7,x(:,:,5),7,rcond,ferr(:,2),berr(:,2),w(:,2){rw2},info(5))
      result=[real(info,real64),real([df,ferr,berr,rcond],real64),{output}{extra}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(i, n, nrhs, upper, mode):
        d = uniform_block(rng, 7, 3., 6.)
        data = uniform_block(rng, 56, -0.5, 0.5)
        if mode == "failure" and n:
            d[n-1] = -0.5
        elif mode == "small" and n:
            d[0] = 2.**-64
            data[:2] = [0., 0.]
        words = (n, nrhs, upper, *d, *data)
        return f"{mode}-{i}", mode, tuple(map(harness.float_bits, words))

    fixed = product(range(7), range(4), range(2), ("regular", "failure", "small"))
    index = 0
    for args in fixed:
        yield row(index, *args)
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 6), rng.randint(1, 3), rng.randrange(2), "seeded")


def main():
    dependencies = (*variants("ptcon", "lassq"), *variants("lanst", "isnan", "laisnan", prefixes="sd"),
                    *variants("lanht", prefixes="cz"), "ilaenv", "iparmq", "ieeeck")
    blas = (*variants("axpy", "copy"), *variants("scal", prefixes="sd"), "csscal", "zdscal",
            "isamax", "idamax", "scabs1", "dcabs1")
    extra = ("src/lapack/positive_tridiagonal.rs", "src/lapack/triangle_solve.rs",
             "src/lapack/factor_ops.rs", "src/lapack/lu.rs", "src/blas/vector.rs",
             "src/blas/complex_update.rs", "src/blas/rotations.rs")
    return check_linear(__doc__, __file__, 0x50545356, ROUTINES, corpus, observe, 66, WIDTH,
                        extra=extra, dependencies=(*dependencies, *variants("lacpy")),
                        install=("slamch", "dlamch"), blas=blas,
                        scope="Hermitian upper and lower solves through order six, supplied factors and failed final pivots")


if __name__ == "__main__":
    harness.cli(main, "LAPACK positive tridiagonal systems")
