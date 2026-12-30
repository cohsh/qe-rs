#!/usr/bin/env python3
"""Compare dense and general band LU in both blocked and unblocked regimes."""
import random

import oracle as harness
from validate_linear import check_native, expanded, native_data, shape_coverage, variants, variable_batch, variable_driver


ROUTINES = variants("getf2", "getrf2", "getrf", "gesv", "gbtf2", "gbtrf", "gbtrs", "gbsv")
SHAPES = ((0, 3, 0, 0, 1, "N"), (3, 0, 0, 0, 2, "T"), (1, 1, 0, 0, 0, "C"),
          (5, 3, 1, 1, 2, "T"), (2, 5, 1, 2, 3, "C"), (4, 4, 3, 0, 1, "N"),
          (68, 68, 2, 3, 2, "N"), (102, 103, 33, 65, 1, "C"))


def key(shape):
    return ",".join(map(str, shape))


def output_width(shape):
    m, n, kl, ku, nrhs, trans = shape.split(",")
    m, n, kl, ku, nrhs = map(int, (m, n, kl, ku, nrhs))
    if min(m, n, kl, ku) < 0 or not 0 <= nrhs <= 3 or trans not in ("N", "T", "C"):
        raise ValueError("invalid LU shape")
    ld, ldband = max(m, n) + 2, 2*kl + ku + 3
    elements = (4*ld + 3*ldband)*max(n, 1) + 9*ld
    return 4*(8+7*ld) + 6*elements


def coverage(report):
    return shape_coverage(report, set(map(key, SHAPES)), output_width)


def native(p, kind, complex_type):
    scalar = "complex" if complex_type else "real"
    data = native_data(complex_type, 1, None)
    output = expanded(complex_type, "[a,ab,b]", "elements")
    return f"""
  subroutine observe_{p}(v,out)
    integer, parameter :: rp={kind}
    real(real64), intent(in) :: v(:)
    real(real64), intent(out) :: out(:)
    integer :: info(8),ipiv(ld,7)
    {scalar}(rp) :: raw(size(v)/2),a(ld,cols,4),ab(ldab,cols,3),b(ld,3,3)
    raw={data}
    a=spread(reshape(raw(1:na),[ld,cols]),dim=3,ncopies=4)
    ab=spread(reshape(raw(na+1:na+nband),[ldab,cols]),dim=3,ncopies=3)
    b=spread(reshape(raw(na+nband+1:),[ld,3]),dim=3,ncopies=3)
    ipiv=-19
    info=-20
    call {p}getf2(m,n,a(:,:,1),ld,ipiv(:,1),info(1))
    call {p}getrf2(m,n,a(:,:,2),ld,ipiv(:,2),info(2))
    call {p}getrf(m,n,a(:,:,3),ld,ipiv(:,3),info(3))
    call {p}gesv(n,nrhs,a(:,:,4),ld,ipiv(:,4),b(:,:,1),ld,info(4))
    call {p}gbtf2(m,n,kl,ku,ab(:,:,1),ldab,ipiv(:,5),info(5))
    call {p}gbtrf(m,n,kl,ku,ab(:,:,2),ldab,ipiv(:,6),info(6))
    call {p}gbsv(n,kl,ku,nrhs,ab(:,:,3),ldab,ipiv(:,7),b(:,:,2),ld,info(7))
    if (info(7)==0) call {p}gbtrs(trans,n,kl,ku,nrhs,ab(:,:,3),ldab,ipiv(:,7),b(:,:,3),ld,info(8))
    out=[real([info,ipiv],real64),{output}]
  end subroutine
"""


def driver():
    declarations = """integer :: m,n,kl,ku,nrhs,ld,ldab,cols,na,nband
  character :: trans"""
    setup = """    m=int(controls(1))
    n=int(controls(2))
    kl=int(controls(3))
    ku=int(controls(4))
    nrhs=int(controls(5))
    trans=achar(int(controls(6)))
    ld=max(m,n)+2
    ldab=2*kl+ku+3
    cols=max(n,1)
    na=ld*cols
    nband=ldab*cols
    elements=4*na+3*nband+9*ld"""
    return variable_driver(native, 6, declarations, setup, "na+nband+3*ld", "8+7*ld", label="LU")


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, shape, singular=False):
        m, n, kl, ku, nrhs, trans = shape
        ld = max(m, n) + 2
        ldab = 2*kl + ku + 3
        dense = [rng.uniform(-1., 1.) for _ in range(2*ld*max(n, 1))]
        band = [rng.uniform(-0.03, 0.03) for _ in range(2*ldab*max(n, 1))]
        for j in range(n):
            dense[2*(j*ld+j)] += 3.
            band[2*(j*ldab+kl+ku)] = 4.
            if j+kl < n and kl and j < 8:
                # Carry a pivot into the temporary lower corner.
                band[2*(j*ldab+2*kl+ku)] = 7.
        if singular:
            dense[:2*ld] = [0.]*(2*ld)
            band[:2*ldab] = [0.]*(2*ldab)
        b = [rng.uniform(-0.5, 0.5) for _ in range(6*ld)]
        words = (m, n, kl, ku, nrhs, ord(trans), *dense, *band, *b)
        return f"lu-{index}", key(shape), tuple(map(harness.float_bits, words))

    for i, shape in enumerate(SHAPES):
        yield row(i, shape)
    for i in range(random_cases):
        shape = (rng.randrange(1, 8), rng.randrange(1, 8), rng.randrange(5), rng.randrange(5),
                 rng.randrange(4), rng.choice("NTC"))
        yield row(i+len(SHAPES), shape, i % 8 == 0)


def main():
    blas = (*variants("swap", "copy", "gemv", "gemm", "trsm", "tbsv", "scal"),
            *variants("ger", prefixes="sd"), *variants("geru", prefixes="cz"),
            "isamax", "idamax", "icamax", "izamax", "scabs1", "dcabs1")
    dependencies = (*variants("getrs", "laswp"), *variants("lacgv", prefixes="cz"),
                    "ilaenv", "iparmq", "ieeeck")
    extra = ("src/lapack/lu.rs", "src/lapack/band_lu.rs", "src/lapack/indefinite.rs",
             "src/lapack/triangle_solve.rs", "src/lapack/factor_ops.rs", "src/lapack/complex_division.rs",
             "src/dense.rs", *(f"src/blas/{module}.rs" for module in
             ("matrix_in", "vector", "complex_matrix", "complex_rank1", "complex_update", "complex_mv",
              "triangular", "complex_triangular_mv", "triangular_band_solve_mv")))
    return check_native(__doc__, __file__, 0x4C55504E, ROUTINES, corpus, driver(), extra=extra,
                        install=("slamch", "dlamch"), blas=blas, dependencies=dependencies,
                        batch=variable_batch(output_width),
                        scope="Dense and band LU, rectangular panels, singular columns, large blocks and band fill")


if __name__ == "__main__":
    harness.cli(main, "LU panels")
