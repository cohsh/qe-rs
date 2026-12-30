#!/usr/bin/env python3
"""Check symmetric and Hermitian Bunch-Kaufman factors, inverses and solves."""
from itertools import product
import random

import oracle as harness
from validate_linear import uniform_block, check_linear, expanded, native_data, variants


def family(dense, packed, prefixes):
    return variants(*(dense+s for s in ("tf2", "trf", "tri", "trs")),
                    *(packed+s for s in ("trf", "tri", "trs", "sv")), prefixes=prefixes)


ROUTINES = (*family("sy", "sp", "sd"), *family("he", "hp", "cz"))
WIDTH = harness.VECTOR_WIDTHS["indefinite"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    full, packed = (p + "he", p + "hp") if complex_type else (p + "sy", p + "sp")
    count = 33 + (438 if complex_type else 219)
    data = native_data(complex_type, 4, 65)
    output = expanded(complex_type, "[a,ap,b,w]", 219)
    return f"""      integer :: n,nrhs,info(9),ipiv(6,4)
      character :: u
      real(real64) :: result({count})
      {scalar}(rp) :: data(65),a(6,5,3),ap(17,3),b(6,3,3),w(6,4)
      n=int(v(1))
      nrhs=int(v(2))
      u=achar(int(v(3)))
      data={data}
      a=spread(reshape(data(1:30),[6,5]),dim=3,ncopies=3)
      ap=spread(data(31:47),dim=2,ncopies=3)
      b=spread(reshape(data(48:65),[6,3]),dim=3,ncopies=3)
      w=-11
      info=-12
      ipiv=-13
      call {full}trf(u,n,a(:,:,2),6,ipiv(:,2),w(:,1),-1,info(1))
      call {full}tf2(u,n,a(:,:,1),6,ipiv(:,1),info(2))
      call {full}trf(u,n,a(:,:,2),6,ipiv(:,2),w(:,2),1,info(3))
      a(:,:,3)=a(:,:,2)
      call {full}tri(u,n,a(:,:,3),6,ipiv(:,2),w(:,3),info(4))
      if (info(3)==0) call {full}trs(u,n,nrhs,a(:,:,2),6,ipiv(:,2),b(:,:,1),6,info(5))
      call {packed}trf(u,n,ap(:,1),ipiv(:,3),info(6))
      ap(:,2)=ap(:,1)
      call {packed}tri(u,n,ap(:,2),ipiv(:,3),w(:,4),info(7))
      if (info(6)==0) call {packed}trs(u,n,nrhs,ap(:,1),ipiv(:,3),b(:,:,2),6,info(8))
      call {packed}sv(u,n,nrhs,ap(:,3),ipiv(:,4),b(:,:,3),6,info(9))
      result=[real([info,ipiv],real64),{output}]""", count


def pack_triangle(a, n, ld, part):
    result = [-18.] * (ld * (ld-1) + 4)
    cursor = 0
    for j in range(n):
        for i in range(j+1) if part == "U" else range(j, n):
            offset = 2*(i+ld*j)
            result[cursor:cursor+2] = a[offset:offset+2]
            cursor += 2
    return result


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, nrhs, part, mode):
        a = uniform_block(rng, 60)
        for j in range(n):
            if mode == "diagonal":
                a[14*j] = (1 if j % 2 else -1) * (n+5)
            if mode in ("zero", "paired"):
                a[14*j] = 0.
            if mode == "zero":
                for i in range(n):
                    a[2*(i+6*j):2*(i+6*j)+2] = [0., 0.]
        ap = pack_triangle(a, n, 6, part)
        words = (n, nrhs, ord(part), *a, *ap, *(rng.uniform(-2., 2.) for _ in range(36)))
        return f"{mode}-{index}", mode, tuple(map(harness.float_bits, words))

    index = 0
    for n, part, mode in product(range(6), "Ul", ("diagonal", "paired", "zero")):
        yield row(index, n, index % 4, part, mode)
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 5), rng.randint(1, 3), rng.choice("Ul"), "seeded")


def dependencies_for_factors():
    blas = (*variants("swap", "copy", "gemv", "gemm"), *variants("scal", "dot", "ger", "syr", "symv", "spr", "spmv", prefixes="sd"),
            *variants("dotc", "geru", "her", "hemv", "hpr", "hpmv", prefixes="cz"),
            "isamax", "idamax", "icamax", "izamax", "scabs1", "dcabs1", "csscal", "zdscal")
    dependencies = (*variants("lasyf", "lapy2", "isnan", "laisnan", prefixes="sd"),
                    *variants("lahef", "lacgv", prefixes="cz"), "ilaenv", "iparmq", "ieeeck")
    extra = ("src/lapack/indefinite.rs", "src/lapack/triangle_solve.rs", "src/lapack/complex_division.rs",
             *(f"src/blas/{mod}.rs" for mod in ("vector", "symmetric_mv", "symmetric_rank", "symmetric_packed_rank",
                 "complex_dot", "complex_rank1", "complex_update", "complex_hermitian_rank", "complex_mv", "rotations")))
    return blas, dependencies, extra


def main():
    blas, dependencies, extra = dependencies_for_factors()
    return check_linear(__doc__, __file__, 0x53595446, ROUTINES, corpus, observe, 133, WIDTH,
                        extra=extra, dependencies=dependencies, blas=blas,
                        scope="Unblocked dense and packed factors through order five, both triangles, workspace query and singular exits")


if __name__ == "__main__":
    harness.cli(main, "LAPACK indefinite systems")
