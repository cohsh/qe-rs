#!/usr/bin/env python3
"""Compare all Cholesky and band factorization paths, including the blocked cases."""
import random

import oracle as harness
from validate_linear import check_native, expanded, native_data, variants
from validate_linear import shape_coverage, variable_batch, variable_driver


ROUTINES = variants("potf2", "potrf2", "potrf", "posv", "pbtf2", "pbtrf", "pbsv")
# The pinned ILAENV selects dense blocks above order 64 and band blocks
# when KD exceeds 64. The last block here is deliberately short.
SHAPES = ((0, 0, 2), (1, 0, 0), (3, 1, 3), (5, 2, 1), (68, 65, 2))


def shape_key(n, kd, nrhs, part):
    return f"{n},{kd},{nrhs},{part}"


def output_width(key):
    order, band, count, part = key.split(",")
    n, kd, nrhs = map(int, (order, band, count))
    if not (n >= 0 and 0 <= kd <= max(0, n-1) and 0 <= nrhs <= 3 and part in ("U", "l")):
        raise ValueError("invalid Cholesky shape")
    ld = n + 2
    return 4 * 7 + 6 * (7 * ld * max(n, 1) + 2 * ld * 3)


def coverage(report):
    required = {shape_key(*dims, part) for dims in SHAPES for part in "Ul"}
    return shape_coverage(report, required, output_width)


def native(p, kind, complex_type):
    scalar = "complex" if complex_type else "real"
    data = native_data(complex_type, 1, None)
    emit = expanded(complex_type, "[a,b]", "elements")
    return f"""
  subroutine observe_{p}(v,out)
    integer, parameter :: rp={kind}
    real(real64), intent(in) :: v(:)
    real(real64), intent(out) :: out(:)
    integer :: info(7)
    {scalar}(rp) :: raw(size(v)/2),a(ld,columns,7),b(ld,3,2)
    raw={data}
    a(:,:,1:4)=spread(reshape(raw(1:slots),[ld,columns]),dim=3,ncopies=4)
    a(:,:,5:7)=spread(reshape(raw(slots+1:2*slots),[ld,columns]),dim=3,ncopies=3)
    b=spread(reshape(raw(2*slots+1:),[ld,3]),dim=3,ncopies=2)
    call {p}potf2(uplo,n,a(:,:,1),ld,info(1))
    call {p}potrf2(uplo,n,a(:,:,2),ld,info(2))
    call {p}potrf(uplo,n,a(:,:,3),ld,info(3))
    call {p}posv(uplo,n,nrhs,a(:,:,4),ld,b(:,:,1),ld,info(4))
    call {p}pbtf2(uplo,n,kd,a(:,:,5),ld,info(5))
    call {p}pbtrf(uplo,n,kd,a(:,:,6),ld,info(6))
    call {p}pbsv(uplo,n,kd,nrhs,a(:,:,7),ld,b(:,:,2),ld,info(7))
    out=[real(info,real64),{emit}]
  end subroutine
"""


def driver():
    declarations = """integer :: n,kd,nrhs,ld,columns,slots
  character :: uplo"""
    setup = """    n=int(controls(1))
    kd=int(controls(2))
    nrhs=int(controls(3))
    uplo=achar(int(controls(4)))
    ld=n+2
    columns=max(n,1)
    slots=ld*columns
    elements=7*slots+6*ld"""
    return variable_driver(native, 4, declarations, setup, "2*slots+3*ld", "7", label="Cholesky")


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, kd, nrhs, part, fail=False):
        ld = n + 2
        columns = max(n, 1)
        full = [rng.uniform(-0.02, 0.02) for _ in range(2*ld*columns)]
        band = full.copy()
        for j in range(n):
            diag = -1.0 if fail and j+1 == n else rng.uniform(4., 8.)
            full[2*(j+j*ld)] = diag
            band[2*((kd if part == "U" else 0)+j*ld)] = diag
        rhs = [rng.uniform(-1., 1.) for _ in range(6*ld)]
        words = (n, kd, nrhs, ord(part), *full, *band, *rhs)
        return f"factor-{index}", shape_key(n, kd, nrhs, part), tuple(map(harness.float_bits, words))

    index = 0
    for dims in SHAPES:
        for part in "Ul":
            for fail in (False, True) if dims[0] > 0 else (False,):
                yield row(index, *dims, part, fail)
                index += 1
    for i in range(random_cases):
        n = rng.randint(2, 8)
        yield row(index+i, n, rng.randrange(n), rng.randrange(4), rng.choice("Ul"), i % 4 == 0)


def main():
    blas = (*variants("gemv", "gemm", "trsm", "tbsv"), *variants("scal", "dot", "syr", "syrk", prefixes="sd"),
            *variants("dotc", "her", "herk", prefixes="cz"), "csscal", "zdscal")
    dependencies = (*variants("potrs", "pbtrs"), *variants("lacgv", prefixes="cz"),
                    *variants("isnan", "laisnan", prefixes="sd"), "ilaenv", "iparmq", "ieeeck")
    extra = ("src/lapack/cholesky.rs", "src/lapack/triangle_solve.rs", "src/lapack/complex_division.rs",
             "src/dense.rs", *(f"src/blas/{name}.rs" for name in
                              ("vector", "matrix_in", "complex_matrix", "complex_mv", "symmetric_rank",
                               "symmetric_rankk", "complex_hermitian_rank", "complex_hermitian_rankk",
                               "complex_dot", "complex_update", "triangular", "complex_triangular_mv",
                               "triangular_band_solve_mv")))
    return check_native(__doc__, __file__, 0x504F5452, ROUTINES, corpus, driver(), extra=extra,
                        dependencies=dependencies, blas=blas, batch=variable_batch(output_width),
                        scope="Orders zero through eight and blocked order 68 with bandwidth 65, partial and successful factors")


if __name__ == "__main__":
    harness.cli(main, "Cholesky")
