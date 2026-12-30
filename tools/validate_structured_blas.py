#!/usr/bin/env python3
"""Compare real and complex single and double precision BLAS matrix operations."""
from itertools import product
import random

import oracle as harness
from validate_norms import norm_driver


SHARED = ("gemm", "trmm", "trsm", "gemv", "gbmv", "trmv", "trsv", "tpmv", "tpsv", "tbmv", "tbsv")
COMPLEX = ("hemm", "symm", "her", "her2", "herk", "her2k", "syrk", "syr2k", "hpr", "hpr2",
           "geru", "gerc", "hemv", "hpmv", "hbmv")
ROUTINES = tuple(p + name for p in "cz" for name in SHARED + COMPLEX)
WIDTH = harness.VECTOR_WIDTHS["structured_blas"]


def matrix_observer(r, kind, prefix, scalar, matrices, updates):
    """Keep both precisions on their native BLAS interfaces until output."""
    real = scalar == "real"
    data = "real(v(13:111:2),rp)" if real else "cmplx(v(13:111:2),v(14:112:2),kind=rp)"
    outputs = "[full,packed,vectors]"
    emit = (f"real({outputs},real64)" if real else
            f"transfer(cmplx({outputs},kind=real64),out,size(out))")
    width = 12 * matrices + 2 * 7 + 11 * 6
    if not real:
        width *= 2
    storage = "s" if real else "h"
    dense_mv = "symv" if real else "hemv"
    return f"""
  subroutine observe_{r}(v,out)
    integer, parameter :: rp = {kind}
    real(real64), intent(in) :: v(112)
    real(real64), intent(out) :: out({width})
    integer :: m,n,k,incx,incy,i
    character :: side,uplo,ta,tb,th,ts,diag
    {scalar}(rp) :: z(50),alpha,beta,a(4,3),b(4,3),x(6),y(6)
    {scalar}(rp) :: full(4,3,{matrices}),packed(7,2),vectors(6,11)
    m = int(v(1))
    n = int(v(2))
    k = int(v(3))
    side = achar(int(v(4)))
    uplo = achar(int(v(5)))
    ta = achar(int(v(6)))
    tb = achar(int(v(7)))
    diag = achar(int(v(8)))
    incx = int(v(9))
    incy = int(v(10))
    th = achar(int(v(11)))
    ts = achar(int(v(12)))
    z = {data}
    alpha = z(1)
    beta = z(2)
    a = reshape(z(3:14),shape(a))
    b = reshape(z(15:26),shape(b))
    do i = 1,{matrices}
      full(:,:,i) = reshape(z(27:38),[4,3])
    end do
    packed = spread(z(27:33),dim=2,ncopies=2)
    x = z(39:44)
    y = z(45:50)
    vectors(:,1:4) = spread(y,dim=2,ncopies=4)
    vectors(:,5:10) = spread(x,dim=2,ncopies=6)
    vectors(:,11) = y
    call {prefix}gemm(ta,tb,m,n,k,alpha,a,4,b,4,beta,full(:,:,1),4)
{updates}
    call {prefix}trmm(side,uplo,ta,diag,m,n,alpha,a,4,full(:,:,{matrices-1}),4)
    call {prefix}trsm(side,uplo,ta,diag,m,n,alpha,a,4,full(:,:,{matrices}),4)
    call {prefix}gemv(ta,m,n,alpha,a,4,x,incx,beta,vectors(:,1),incy)
    call {prefix}{dense_mv}(uplo,n,alpha,a,4,x,incx,beta,vectors(:,2),incy)
    call {prefix}{storage}pmv(uplo,n,alpha,a(1,1),x,incx,beta,vectors(:,3),incy)
    call {prefix}{storage}bmv(uplo,n,k,alpha,a,4,x,incx,beta,vectors(:,4),incy)
    call {prefix}trmv(uplo,ta,diag,n,a,4,vectors(:,5),incx)
    call {prefix}trsv(uplo,ta,diag,n,a,4,vectors(:,6),incx)
    call {prefix}tpmv(uplo,ta,diag,n,a(1,1),vectors(:,7),incx)
    call {prefix}tpsv(uplo,ta,diag,n,a(1,1),vectors(:,8),incx)
    call {prefix}tbmv(uplo,ta,diag,n,k,a,4,vectors(:,9),incx)
    call {prefix}tbsv(uplo,ta,diag,n,k,a,4,vectors(:,10),incx)
    call {prefix}gbmv(ta,m,n,k,3-k,alpha,a,4,x,incx,beta,vectors(:,11),incy)
    out = {emit}
  end subroutine
"""


def observe(r, c, kind):
    updates = f"""    call {c}hemm(side,uplo,m,n,alpha,a,4,b,4,beta,full(:,:,2),4)
    call {c}symm(side,uplo,m,n,alpha,a,4,b,4,beta,full(:,:,3),4)
    call {c}her(uplo,n,real(alpha,rp),x,incx,full(:,:,4),4)
    call {c}her2(uplo,n,alpha,x,incx,y,incy,full(:,:,5),4)
    call {c}herk(uplo,th,n,k,real(alpha,rp),a,4,real(beta,rp),full(:,:,6),4)
    call {c}her2k(uplo,th,n,k,alpha,a,4,b,4,real(beta,rp),full(:,:,7),4)
    call {c}syrk(uplo,ts,n,k,alpha,a,4,beta,full(:,:,8),4)
    call {c}syr2k(uplo,ts,n,k,alpha,a,4,b,4,beta,full(:,:,9),4)
    call {c}hpr(uplo,n,real(alpha,rp),x,incx,packed(:,1))
    call {c}hpr2(uplo,n,alpha,x,incx,y,incy,packed(:,2))
    call {c}geru(m,n,alpha,x,incx,y,incy,full(:,:,10),4)
    call {c}gerc(m,n,alpha,x,incx,y,incy,full(:,:,11),4)"""
    return matrix_observer(r, kind, c, "complex", 13, updates)


def matrix_samples(seed, random_cases):
    """Generate the same controls, factors and storage for real and complex BLAS."""
    rng = random.Random(seed)
    flags = list(product("Lr", "Ul", "NtC", "nTc"))
    strides = [(1, 1), (2, 1), (1, -1), (-2, 1), (1, 2), (-1, -2)]
    regular = (1.25, -0.5, -0.75, 0.375)
    edges = [("zero-alpha", (2, 3, 2), (0.0, 0.0, -1.5, 0.25)),
             ("quick", (3, 3, 3), (-0.0, 0.0, 1.0, 0.0)),
             ("zero-beta", (3, 3, 2), (1.0, -0.25, 0.0, -0.0)),
             ("empty-inner", (3, 2, 0), regular),
             ("empty-rows", (0, 3, 1), regular),
             ("empty-columns", (2, 0, 2), regular)]

    def case(label, index, dims, options, increments, factors, data):
        return label, index, (*dims, *map(ord, options)), increments, (*factors, *data)

    # The Hermitian and symmetric callers see the same nonsymmetric A,
    # including nonzero imaginary diagonals and distinct padding words.
    initial = [(2 * i - 79) / 16.0 for i in range(96)]
    initial[70:72] = [-0.0, 0.0]
    index = 0
    for options in flags:
        for j, increments in enumerate(strides):
            data = initial.copy()
            # A zero X column projects only the diagonal for rank one.
            # Rank two skips its off-diagonal stores only if Y is also zero.
            data[72 + 2 * abs(increments[0]):74 + 2 * abs(increments[0])] = [0.0, -0.0]
            if j % 2 == 0:
                data[84 + 2 * abs(increments[1]):86 + 2 * abs(increments[1])] = [-0.0, 0.0]
            yield case("strided", index, (2, 3, 3), options, increments, regular, data)
            index += 1
        for label, dims, factors in edges:
            yield case(label, index, dims, options, (1, 1), factors, initial)
            index += 1
    for i in range(random_cases):
        data = [rng.uniform(-8, 8) for _ in range(96)]
        dims = tuple(rng.randrange(1, 4) for _ in range(3))
        factors = [rng.uniform(-1, 1) for _ in range(4)]
        yield case("random", i, dims, rng.choice(flags), rng.choice(strides), factors, data)


def corpus(seed, random_cases):
    for label, index, controls, increments, values in matrix_samples(seed, random_cases):
        # Each full, band and packed interpretation can reach a different diagonal.
        if 0.0 in values[4:28:2]:
            raise ValueError("zero in triangular solve input")
        trans = ("c", "T") if index % 2 else ("N", "n")
        for diag in "nU":
            row = (*controls, ord(diag), *increments, *map(ord, trans), *values)
            yield f"{label}-{index}-{diag}", label, tuple(map(harness.float_bits, row))


def check_matrices(description, validator, seed, routines, observe, width, modules):
    parser = harness.comparison_parser(description, seed=seed, random_cases=192)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    sources = ("external/lapack/SRC/xerbla.f",
               *(f"external/lapack/BLAS/SRC/{name}.f" for name in ("lsame", *routines)))
    driver = norm_driver(observe, 112, width)
    files = ("tools/matrix_batch.rs", "src/blas.rs", "src/dense.rs", "src/precision.rs", "src/fortran/mod.rs",
             *(f"src/blas/{name}.rs" for name in ("access", "matrix", "complex_mv", "symmetric_mv",
                                                 "symmetric_rankk", "triangular", "complex_triangular_mv",
                                                 "triangular_solve_mv", "triangular_packed_solve_mv",
                                                 "triangular_band_solve_mv", *modules)),
             "tools/" + harness.probe_name(validator).replace("-", "_") + ".rs")
    report = harness.metadata(compiler, env, validator, files)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_norms.py",)))
    if validator != __file__:
        report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_structured_blas.py",)))
    cases = list(corpus(args.seed, args.random_cases))
    report.update(lapack_commit=harness.LAPACK_COMMIT, routines=routines,
                  acceptance="Exact binary64 words after widening native results, including all padding and untouched triangles",
                  scope="Finite serial inputs, three rows and columns at most, positive and negative vector strides")
    return harness.vector_batch(args, source, compiler, env, report, validator=validator,
                                sources=sources, driver=driver, cases=cases,
                                flags=("-ffree-line-length-none", *harness.FP_FLAGS, "-fcheck=bounds"))


def main():
    modules = ("matrix", "hermitian_mm", "symmetric_mm", "hermitian_rank",
               "hermitian_packed_rank", "hermitian_rankk", "hermitian_rank2k",
               "symmetric_rankk", "symmetric_rank2k", "rank1", "hermitian_mv", "hermitian_band_mv",
               "hermitian_packed_mv", "triangular_mm", "triangular_packed_mv", "triangular_band_mv")
    return check_matrices(__doc__, __file__, 0x5A424C41, ROUTINES, observe, WIDTH,
                          tuple("complex_" + name for name in modules))


if __name__ == "__main__":
    harness.cli(main, "Structured complex BLAS")
