#!/usr/bin/env python3
"""Observe LAPACK triangular solves, packed Cholesky factors and right-hand sides."""
from itertools import product
import random

import oracle as harness
from validate_linear import check_linear, expanded, native_data, variants


ROUTINES = variants("trtrs", "tptrs", "tbtrs", "potrs", "pptrs", "pbtrs", "pptrf", "ppsv")
WIDTH = harness.VECTOR_WIDTHS["triangle_solve"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    count = 8 + (258 if complex_type else 129)
    data = native_data(complex_type, 8, 47)
    output = expanded(complex_type, "[rhs,factors]", 129)
    return f"""      integer :: n,nrhs,kd,info(8)
      character :: uplo,trans,diag
      real(real64) :: result({count})
      {scalar}(rp) :: data(47),a(5,4),ap(12),rhs(5,3,7),factors(12,2),tri(5,4),packed(12)
      n=int(v(1))
      nrhs=int(v(2))
      kd=int(v(3))
      uplo=achar(int(v(4)))
      trans=achar(int(v(5)))
      diag=achar(int(v(6)))
      data={data}
      a=reshape(data(1:20),shape(a))
      ap=data(21:32)
      rhs=spread(reshape(data(33:47),[5,3]),dim=3,ncopies=7)
      factors=spread(ap,dim=2,ncopies=2)
      tri=a
      packed=ap
      if (int(v(7))==1) then
        tri=0
        packed=0
      else if (int(v(7))==2) then
        factors(3,:)=-1
      endif
      call {p}trtrs(uplo,trans,diag,n,nrhs,tri,5,rhs(:,:,1),5,info(1))
      call {p}tptrs(uplo,trans,diag,n,nrhs,packed,rhs(:,:,2),5,info(2))
      call {p}tbtrs(uplo,trans,diag,n,kd,nrhs,tri,5,rhs(:,:,3),5,info(3))
      call {p}potrs(uplo,n,nrhs,a,5,rhs(:,:,4),5,info(4))
      call {p}pptrs(uplo,n,nrhs,ap,rhs(:,:,5),5,info(5))
      call {p}pbtrs(uplo,n,kd,nrhs,a,5,rhs(:,:,6),5,info(6))
      call {p}pptrf(uplo,n,factors(:,1),info(7))
      call {p}ppsv(uplo,n,nrhs,factors(:,2),rhs(:,:,7),5,info(8))
      result=[real(info,real64),{output}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, rhs, kd, uplo, trans, diag, mode):
        label = ("regular", "singular", "indefinite")[mode]
        full = [rng.choice((-2., -1., 0.5, 1., 2.)) for _ in range(40)]
        packed = [rng.uniform(-0.25, 0.25) for _ in range(24)]
        pos = 0
        for j in range(n):
            diagonal = pos + j if uplo == "U" else pos
            packed[2*diagonal:2*diagonal+2] = [4., 0.]
            pos += j + 1 if uplo == "U" else n - j
        b = [rng.uniform(-2, 2) for _ in range(30)]
        words = (n, rhs, kd, ord(uplo), ord(trans), ord(diag), mode, *full, *packed, *b)
        return f"triangular-{index}", label, tuple(map(harness.float_bits, words))

    controls = list(product("Ul", "nTC", "Un"))
    index = 0
    for flags in controls:
        for dims in ((0, 2, 1), (1, 1, 0), (4, 0, 3), (3, 3, 1), (4, 2, 2)):
            for mode in range(3):
                yield row(index, *dims, *flags, mode)
                index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randrange(1, 5), rng.randrange(1, 4), rng.randrange(4),
                  *rng.choice(controls), 0)


def main():
    blas = (*variants("trsm", "tpsv", "tbsv"), *variants("dot", "scal", "spr", prefixes="sd"),
            *variants("dotc", "hpr", prefixes="cz"), "csscal", "zdscal")
    extra = ("src/lapack/triangle_solve.rs", "src/lapack/complex_division.rs",
             *(f"src/blas/{module}.rs" for module in
               ("vector", "triangular", "complex_triangular_mv", "triangular_band_solve_mv",
                "triangular_packed_solve_mv", "complex_dot", "complex_update", "symmetric_packed_rank",
                "symmetric_rank", "complex_hermitian_rank", "complex_hermitian_packed_rank")))
    return check_linear(__doc__, __file__, 0x50505356, ROUTINES, corpus, observe, 101, WIDTH,
                        extra=extra, blas=blas,
                        scope="Full, packed and band storage through order four, singular diagonals and partial factors")


if __name__ == "__main__":
    harness.cli(main, "LAPACK triangular systems")
