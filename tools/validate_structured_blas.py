#!/usr/bin/env python3
"""Compare double complex BLAS updates, including the entire destination storage."""
from itertools import product
import random

import oracle as harness


ROUTINES = ("zgemm", "zhemm", "zsymm", "zher", "zher2", "zherk", "zher2k",
            "zsyrk", "zsyr2k", "zhpr", "zhpr2")


def matrix_header(program, words, scalar, options, extra=""):
    """Declare one Fortran record and read its shared matrix controls."""
    return f"""program {program}
  use, intrinsic :: iso_fortran_env, only: real64, int64, input_unit, output_unit, iostat_end
  implicit none
  integer :: m,n,k,incx,incy,status,i
  character :: side,uplo,ta,tb,{options}
  integer(int64) :: bits({words})
  real(real64) :: v({words})
  {scalar}(real64) :: z(50),alpha,beta,a(4,3),b(4,3),x(6),y(6),full(4,3,9),packed(7,2){extra}
  do
    read(input_unit,'({words}(Z16,1X))',iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid update record'
    v = transfer(bits,v)
    m = int(v(1))
    n = int(v(2))
    k = int(v(3))
    side = achar(int(v(4)))
    uplo = achar(int(v(5)))
    ta = achar(int(v(6)))
    tb = achar(int(v(7)))"""


INITIALIZE = """    alpha = z(1)
    beta = z(2)
    a = reshape(z(3:14),shape(a))
    b = reshape(z(15:26),shape(b))
    do i = 1,9
      full(:,:,i) = reshape(z(27:38),[4,3])
    end do
    packed = spread(z(27:33),dim=2,ncopies=2)
    x = z(39:44)
    y = z(45:50)"""


WIDTH = harness.VECTOR_WIDTHS["structured_blas"]
DRIVER = f"""{matrix_header("structured_blas", 111, "complex", "th,ts")}
    th = achar(int(v(8)))
    ts = achar(int(v(9)))
    incx = int(v(10))
    incy = int(v(11))
    z = cmplx(v(12:110:2),v(13:111:2),kind=real64)
{INITIALIZE}
    call zgemm(ta,tb,m,n,k,alpha,a,4,b,4,beta,full(:,:,1),4)
    call zhemm(side,uplo,m,n,alpha,a,4,b,4,beta,full(:,:,2),4)
    call zsymm(side,uplo,m,n,alpha,a,4,b,4,beta,full(:,:,3),4)
    call zher(uplo,n,real(alpha,real64),x,incx,full(:,:,4),4)
    call zher2(uplo,n,alpha,x,incx,y,incy,full(:,:,5),4)
    call zherk(uplo,th,n,k,real(alpha,real64),a,4,real(beta,real64),full(:,:,6),4)
    call zher2k(uplo,th,n,k,alpha,a,4,b,4,real(beta,real64),full(:,:,7),4)
    call zsyrk(uplo,ts,n,k,alpha,a,4,beta,full(:,:,8),4)
    call zsyr2k(uplo,ts,n,k,alpha,a,4,b,4,beta,full(:,:,9),4)
    call zhpr(uplo,n,real(alpha,real64),x,incx,packed(:,1))
    call zhpr2(uplo,n,alpha,x,incx,y,incy,packed(:,2))
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer([full,packed],bits,{WIDTH})
  end do
end program structured_blas
"""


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
        trans = ("c", "T") if index % 2 else ("N", "n")
        row = (*controls, *map(ord, trans), *increments, *values)
        yield f"{label}-{index}", label, tuple(map(harness.float_bits, row))


def check_matrices(description, validator, seed, routines, generate, driver, modules):
    parser = harness.comparison_parser(description, seed=seed, random_cases=192)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    sources = ("external/lapack/SRC/xerbla.f",
               *(f"external/lapack/BLAS/SRC/{name}.f" for name in ("lsame", *routines)))
    files = ("src/blas.rs", "src/dense.rs", "src/precision.rs", "src/fortran/mod.rs",
             *(f"src/blas/{name}.rs" for name in ("access", "matrix", *modules)),
             "tools/" + harness.probe_name(validator).replace("-", "_") + ".rs")
    report = harness.metadata(compiler, env, validator, files)
    if validator != __file__:
        report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_structured_blas.py",)))
    cases = list(generate(args.seed, args.random_cases))
    report.update(lapack_commit=harness.LAPACK_COMMIT, routines=routines,
                  acceptance="Exact binary64 words for all outputs including opposite triangles, padding and packed tails",
                  scope="Finite serial inputs, three rows and columns at most, positive and negative vector strides")
    return harness.vector_batch(args, source, compiler, env, report, validator=validator,
                                sources=sources, driver=driver, cases=cases,
                                flags=("-ffree-line-length-none", *harness.FP_FLAGS, "-fcheck=bounds"))


def main():
    modules = ("matrix", "hermitian_mm", "symmetric_mm", "hermitian_rank",
               "hermitian_packed_rank", "hermitian_rankk", "hermitian_rank2k",
               "symmetric_rankk", "symmetric_rank2k")
    return check_matrices(__doc__, __file__, 0x5A424C41, ROUTINES, corpus, DRIVER,
                          tuple("complex_" + name for name in modules))


if __name__ == "__main__":
    harness.cli(main, "Structured complex BLAS")
