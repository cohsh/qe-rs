#!/usr/bin/env python3
"""Compare triangular inverses, triangular products and LU inverses."""
from itertools import product
import random

import oracle as harness
from validate_linear import check_native, expanded, native_data, shape_coverage, variants, variable_batch, variable_driver


ROUTINES = variants("trti2", "trtri", "lauu2", "lauum", "potri", "getri")
SHAPES = ((0, 1), (1, 1), (5, 5), (68, 68), (68, 4352))


def key(n, work, part, diag):
    return f"{n},{work},{part},{diag}"


def output_width(shape):
    order, work, part, diag = shape.split(",")
    n, work = int(order), int(work)
    if n < 0 or work < max(1, n) or part not in ("U", "l") or diag not in ("N", "u"):
        raise ValueError("invalid inverse shape")
    return 28 + 6 * (6*(n+2)*max(n, 1) + work + 2)


def coverage(report):
    required = {key(n, w, part, diag) for (n, w), part, diag in product(SHAPES, "Ul", "Nu")}
    return shape_coverage(report, required, output_width)


def native(p, kind, complex_type):
    scalar = "complex" if complex_type else "real"
    data = native_data(complex_type, 1, None)
    output = expanded(complex_type, "[a,query,w]", "elements")
    return f"""
  subroutine observe_{p}(v,out)
    integer, parameter :: rp={kind}
    real(real64), intent(in) :: v(:)
    real(real64), intent(out) :: out(:)
    integer :: info(7),ipiv(cols)
    {scalar}(rp) :: raw(size(v)/2),a(ld,cols,6),query(1),w(lwork+1)
    raw={data}
    ipiv=int(real(raw(1:cols),rp))
    a=spread(reshape(raw(cols+1:),[ld,cols]),dim=3,ncopies=6)
    w=-11
    info=-12
    call {p}getri(n,a(:,:,1),ld,ipiv,query,-1,info(1))
    call {p}getri(n,a(:,:,1),ld,ipiv,w,lwork,info(2))
    if (a(1,1,2)/=0) call {p}trti2(uplo,diag,n,a(:,:,2),ld,info(3))
    call {p}trtri(uplo,diag,n,a(:,:,3),ld,info(4))
    call {p}lauu2(uplo,n,a(:,:,4),ld,info(5))
    call {p}lauum(uplo,n,a(:,:,5),ld,info(6))
    call {p}potri(uplo,n,a(:,:,6),ld,info(7))
    out=[real(info,real64),{output}]
  end subroutine
"""


def driver():
    declarations = """integer :: n,lwork,ld,cols
  character :: uplo,diag"""
    setup = """    n=int(controls(1))
    lwork=int(controls(2))
    uplo=achar(int(controls(3)))
    diag=achar(int(controls(4)))
    ld=n+2
    cols=max(1,n)
    elements=6*ld*cols+lwork+2"""
    return variable_driver(native, 4, declarations, setup, "cols+ld*cols", "7", label="inverse")


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, lwork, uplo, diag, singular):
        ld = n + 2
        cols = max(1, n)
        pivots = [value for j in range(cols) for value in (rng.randint(j+1, cols), 0.)]
        a = [rng.uniform(-0.05, 0.05) for _ in range(2*ld*cols)]
        for i in range(n):
            pos = 2*i*(ld+1)
            a[pos:pos+2] = [rng.uniform(1.5, 2.5), 0.]
        if singular and n:
            a[0:2] = [0., 0.]
        words = (n, lwork, ord(uplo), ord(diag), *pivots, *a)
        return f"inverse-{index}", key(n, lwork, uplo, diag), tuple(map(harness.float_bits, words))

    index = 0
    for (n, w), part, diag in product(SHAPES, "Ul", "Nu"):
        yield row(index, n, w, part, diag, False)
        index += 1
    for i in range(random_cases):
        n = rng.randrange(1, 9)
        yield row(index+i, n, n, rng.choice("Ul"), rng.choice("Nu"), i % 9 == 0)


def main():
    blas = (*variants("swap", "gemm", "gemv", "scal", "trmm", "trmv", "trsm"),
            *variants("syrk", "dot", prefixes="sd"), *variants("herk", "dotc", prefixes="cz"),
            "csscal", "zdscal")
    extra = (*(f"src/lapack/{name}.rs" for name in
               ("inverse", "cholesky", "factor_ops", "reflector", "triangle_solve", "complex_division", "indefinite")),
             "src/dense.rs", *(f"src/blas/{name}.rs" for name in
               ("matrix_in", "vector", "complex_matrix", "complex_dot", "complex_update", "triangular",
                "complex_triangular_mm", "complex_triangular_mv", "complex_mv", "complex_hermitian_rankk",
                "symmetric_rankk")))
    dependencies = (*variants("lacgv", prefixes="cz"), "ilaenv", "iparmq", "ieeeck")
    return check_native(__doc__, __file__, 0x545249, ROUTINES, corpus, driver(), extra=extra, blas=blas,
                        dependencies=dependencies, batch=variable_batch(output_width),
                        scope="Both triangles through order 68, minimal and blocked workspaces, singular and unit diagonals")


if __name__ == "__main__":
    harness.cli(main, "LAPACK inverse panels")
