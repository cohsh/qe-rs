#!/usr/bin/env python3
"""Compare LAPACK general refinement and triangular error estimation."""
from itertools import product
import random

import oracle as harness
from validate_indefinite import pack_triangle
from validate_linear import check_linear, expanded, native_data, uniform_block, variants


ROUTINES = variants("gerfs", "gbrfs", "trrfs", "tprfs", "tbrfs")
WIDTH = harness.VECTOR_WIDTHS["general_refine"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    slots = 9 if complex_type else 13
    count = 250 if complex_type else 180
    data = native_data(complex_type, 9, 150)
    output = expanded(complex_type, "[x,w]", 45+5*slots)
    aux = "real(rp)" if complex_type else "integer"
    return f"""      integer :: n,nrhs,kl,ku,kd,ipiv(4),info(5)
      character :: u,t,d
      real(real64) :: result({count})
      real(rp) :: ferr(4,5),berr(4,5)
      {aux} :: aux(5,5)
      {scalar}(rp) :: data(150),a(5,4),af(5,4),ab(5,4),afb(7,4),ap(12),atb(5,4),b(5,3),x(5,3,3),w({slots},5)
      n=int(v(1))
      nrhs=int(v(2))
      kl=int(v(3))
      ku=int(v(4))
      kd=int(v(5))
      u=achar(int(v(6)))
      t=achar(int(v(7)))
      d=achar(int(v(8)))
      data={data}
      a=reshape(data(1:20),shape(a))
      af=reshape(data(21:40),shape(af))
      ab=reshape(data(41:60),shape(ab))
      afb=reshape(data(61:88),shape(afb))
      ap=data(89:100)
      atb=reshape(data(101:120),shape(atb))
      b=reshape(data(121:135),shape(b))
      x=spread(reshape(data(136:150),[5,3]),dim=3,ncopies=3)
      ipiv=[1,2,3,4]
      ferr=-11
      berr=-12
      aux=-13
      w=-14
      call {p}gerfs(t,n,nrhs,a,5,af,5,ipiv,b,5,x(:,:,1),5,ferr(:,1),berr(:,1),w(:,1),aux(:,1),info(1))
      call {p}gbrfs(t,n,kl,ku,nrhs,ab,5,afb,7,ipiv,b,5,x(:,:,2),5,ferr(:,2),berr(:,2),w(:,2),aux(:,2),info(2))
      call {p}trrfs(u,t,d,n,nrhs,a,5,b,5,x(:,:,3),5,ferr(:,3),berr(:,3),w(:,3),aux(:,3),info(3))
      call {p}tprfs(u,t,d,n,nrhs,ap,b,5,x(:,:,3),5,ferr(:,4),berr(:,4),w(:,4),aux(:,4),info(4))
      call {p}tbrfs(u,t,d,n,kd,nrhs,atb,5,b,5,x(:,:,3),5,ferr(:,5),berr(:,5),w(:,5),aux(:,5),info(5))
      result=[real(info,real64),real([ferr,berr],real64),real(aux,real64),{output}]""", count


def layouts(n, kl, ku, kd, part):
    # A bidiagonal real L and a complex U give exact binary factors for
    # both the full matrix and its real projection. No row exchange is needed.
    diagonal = [complex(2+j/4, 0.125) for j in range(n)]
    lower = -0.125 if kl else 0.
    upper = complex(0.25, -0.125) if ku else 0.
    a, af, ab, atb = ([0.] * 40 for _ in range(4))
    afb = [0.] * 56

    def store(array, index, value):
        array[2*index:2*index+2] = (value.real, value.imag)

    for j in range(n):
        for i in range(max(0, j-ku), min(n, j+kl+1)):
            if i == j:
                factor = diagonal[j]
                value = factor + (lower*upper if j else 0.)
            elif i == j+1:
                factor, value = lower, lower*diagonal[j]
            elif i+1 == j:
                factor = value = upper
            else:
                factor = value = 0.
            store(a, i+5*j, value)
            store(af, i+5*j, factor)
            store(ab, ku+i-j+5*j, value)
            store(afb, kl+ku+i-j+7*j, factor)
            if part == "U" and 0 <= j-i <= kd:
                store(atb, kd+i-j+5*j, value)
            elif part == "l" and 0 <= i-j <= kd:
                store(atb, i-j+5*j, value)
    return (*a, *af, *ab, *afb, *pack_triangle(a, n, 5, part), *atb)


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, nrhs, kl, ku, kd, part, trans, diag):
        b = uniform_block(rng, 30)
        x = uniform_block(rng, 30, -0.25, 0.25)
        if index % 5 == 0:
            x[:] = [0.] * 30
        words = (n, nrhs, kl, ku, kd, ord(part), ord(trans), ord(diag),
                 *layouts(n, kl, ku, kd, part), *b, *x)
        return f"refine-{index}", trans+part+diag, tuple(map(harness.float_bits, words))

    flags = list(product("Ul", "nTC", "Nu"))
    index = 0
    for controls in flags:
        for shape in ((0, 2, 0, 0, 0), (3, 0, 1, 2, 1), (1, 1, 0, 0, 0),
                      (4, 3, 1, 1, 1), (3, 2, 2, 0, 2)):
            yield row(index, *shape, *controls)
            index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 4), rng.randint(1, 3), rng.randrange(3), rng.randrange(3),
                  rng.randrange(4), *rng.choice(flags))


def main():
    blas = (*variants("swap", "copy", "axpy", "gemv", "gbmv", "trsm", "trmv", "trsv", "tpmv", "tpsv", "tbmv", "tbsv"),
            *variants("asum", "ger", prefixes="sd"), *variants("geru", prefixes="cz"),
            "isamax", "idamax", "scabs1", "dcabs1")
    dependencies = (*variants("lacn2", "laswp", "getrs", "gbtrs"),
                    *variants("lacgv", prefixes="cz"), "scsum1", "dzsum1", "icmax1", "izmax1")
    extra = (*(f"src/lapack/{name}.rs" for name in
               ("general_refine", "structured_refine", "gt_refine", "positive_tridiagonal", "estimates",
                "triangle_solve", "factor_ops", "band_lu", "lu", "indefinite", "equilibration",
                "complex_division", "reflector")),
             "src/dense.rs", *(f"src/blas/{name}.rs" for name in
              ("matrix_in", "vector", "complex_mv", "complex_update", "complex_rank1", "triangular",
               "complex_triangular_mv", "triangular_solve_mv", "triangular_band_solve_mv", "triangular_packed_solve_mv")))
    return check_linear(__doc__, __file__, 0x524653, ROUTINES, corpus, observe, 308, WIDTH, extra=extra,
                        dependencies=dependencies, install=("slamch", "dlamch"), blas=blas,
                        helpers=("tools/validate_indefinite.py",),
                        scope="Full and band LU refinement, dense and packed and band triangular bounds through order four")


if __name__ == "__main__":
    harness.cli(main, "General and triangular refinement")
