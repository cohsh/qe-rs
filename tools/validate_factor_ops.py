#!/usr/bin/env python3
"""Compare packed inverses, tridiagonal condition estimates and solves from LU factors."""
from itertools import product
import random

import oracle as harness
from validate_linear import check_linear, expanded, native_data, variants


ROUTINES = variants("tptri", "pptri", "ptcon", "getrs")
WIDTH = harness.VECTOR_WIDTHS["factor_ops"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    count = 11 + (104 if complex_type else 52)
    data = native_data(complex_type, 19, 54)
    output = expanded(complex_type, "[tri,inv,b]", 52)
    return f"""      integer :: n,nrhs,info(4),ipiv(6)
      character :: uplo,diag,trans
      real(real64) :: result({count})
      real(rp) :: d(6),anorm,rcond,work(6)
      {scalar}(rp) :: data(54),a(6,5),tri(17),inv(17),e(6),b(6,3)
      n=int(v(1))
      nrhs=int(v(2))
      uplo=achar(int(v(3)))
      diag=achar(int(v(4)))
      trans=achar(int(v(5)))
      ipiv=int(v(6:11))
      anorm=v(12)
      d=v(13:18)
      data={data}
      a=reshape(data(1:30),shape(a))
      tri=data(1:17)
      if (d(1)==0) tri(1)=0
      inv=tri
      e=data(31:36)
      b=reshape(data(37:54),shape(b))
      work=-17
      rcond=-19
      call {p}tptri(uplo,diag,n,tri,info(1))
      call {p}pptri(uplo,n,inv,info(2))
      call {p}ptcon(n,d,e,anorm,rcond,work,info(3))
      call {p}getrs(trans,n,nrhs,a,6,ipiv,b,6,info(4))
      result=[real(info,real64),real([rcond,work],real64),{output}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(i, n, nrhs, uplo, diag, trans, mode):
        ipiv = [rng.randint(j+1, n) for j in range(n)] + [-1] * (6-n)
        d = [rng.uniform(0.5, 3.) for _ in range(6)]
        if mode == "singular":
            d[0] = 0.
        elif mode == "negative":
            d[0] = -1.
        anorm = 0. if mode == "zero-norm" else 4.
        data = [rng.uniform(0.75, 2.5) for _ in range(108)]
        for j in range(n):
            pos = j*(j+3)//2 if uplo == "U" else j*n-j*(j-1)//2
            data[2*pos+1] = 0.
        words = (n, nrhs, ord(uplo), ord(diag), ord(trans), *ipiv, anorm, *d, *data)
        return f"{mode}-{i}", mode, tuple(map(harness.float_bits, words))

    flags = list(product("Ul", "uN", "nTC"))
    index = 0
    for controls in flags:
        for n, nrhs, mode in ((0, 2, "empty"), (1, 0, "zero-norm"), (4, 2, "singular"),
                              (5, 1, "negative"), (3, 3, "regular")):
            yield row(index, n, nrhs, *controls, mode)
            index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 5), rng.randint(1, 3), *rng.choice(flags), "seeded")


def main():
    blas = (*variants("trsm", "tpmv", "scal"), *variants("dot", "spr", prefixes="sd"),
            *variants("dotc", "hpr", prefixes="cz"), "csscal", "zdscal", "isamax", "idamax")
    extra = ("src/lapack/factor_ops.rs", "src/lapack/triangle_solve.rs", "src/lapack/lu.rs",
             "src/lapack/complex_division.rs", "src/dense.rs",
             *(f"src/blas/{name}.rs" for name in
               ("vector", "triangular", "complex_triangular_mv", "triangular_packed_mv",
                "complex_triangular_packed_mv", "complex_dot", "complex_update", "symmetric_packed_rank",
                "symmetric_rank", "complex_hermitian_rank", "complex_hermitian_packed_rank")))
    return check_linear(__doc__, __file__, 0x504956, ROUTINES, corpus, observe, 126, WIDTH, extra=extra,
                        blas=blas, dependencies=variants("laswp"),
                        scope="Packed triangles and padded LU factors through order five, singular and empty cases")


if __name__ == "__main__":
    harness.cli(main, "LAPACK factor operations")
