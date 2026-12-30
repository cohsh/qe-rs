#!/usr/bin/env python3
"""Compare LAPACK matrix auxiliaries and single-precision machine parameters."""
from collections import Counter
import random

import oracle as harness


WIDTH = harness.VECTOR_WIDTHS["aux_matrix"]
PREFIXES = "sdcz"
# Destination precision for each mixed-precision copy.
TARGET = dict(s="d", d="s", c="z", z="c")
STORAGE = 198
SCALARS = 28
COUNT = SCALARS + 2 * STORAGE


def calls():
    """Use one layout for each family of original single/double and real/complex calls."""
    for kind, p in enumerate(PREFIXES, 1):
        r = "s" if p in "sc" else "d"
        a, b = p + "a", p + "b"
        alpha, beta = p + "alpha", p + "beta"
        entries = {
            1: ("laset", f"uplo,m,n,{alpha},{beta},{a},lda", a),
            2: ("lacpy", f"uplo,m,n,{a},lda,{b},ldb", b),
            3: ("lascl2", f"m,n,{r}diag,{a},lda", a),
            4: ("laswp", f"n,{a},lda,k1,k2,ipiv,incx", a),
            6: ("lascl", f"uplo,k1,k2,{r}alpha,{r}beta,m,n,{a},lda,info", a),
            7: ("lag2" + TARGET[p], f"m,n,{a},lda,{TARGET[p]}b,ldb,info", TARGET[p] + "b"),
        }
        if p in "cz":
            entries[5] = ("lacgv", f"n,{a},incx", a)
        for op, (suffix, args, dest) in entries.items():
            words = (f"transfer(cmplx({dest},kind=real64),result,{STORAGE})" if dest[0] in "cz"
                     else f"real({dest},real64)")
            yield 10 * op + kind, p + suffix, args, words


CALLS = {code: (routine, args, words) for code, routine, args, words in calls()}
ROUTINES = tuple(r for r, _, _ in CALLS.values())
SOURCES = tuple("external/lapack/" + path for path in (
    "BLAS/SRC/lsame.f", "INSTALL/slamch.f", "INSTALL/dlamch.f", "SRC/xerbla.f",
    "SRC/sisnan.f", "SRC/slaisnan.f", "SRC/disnan.f", "SRC/dlaisnan.f",
    *(f"SRC/{name}.f" for name in ROUTINES)))
DISPATCH = "\n".join(f"    case ({code})\n      call {routine}({args})\n      result = {words}"
                     for code, (routine, args, words) in CALLS.items())
DRIVER = f"""program aux_matrix
  use, intrinsic :: iso_fortran_env, only: real32,real64,int64,input_unit,output_unit,iostat_end
  implicit none
  integer :: op,kind,m,n,lda,ldb,k1,k2,incx,ipiv(8),info,status,i
  character(1) :: uplo
  character(*), parameter :: options = 'ESBPNRMULO'
  integer(int64) :: bits({COUNT})
  real(real64) :: v({COUNT}), result({STORAGE}), machine(11)
  real(real64) :: da({STORAGE}),db({STORAGE}),dalpha,dbeta,ddiag(6)
  real(real32) :: sa({STORAGE}),sb({STORAGE}),salpha,sbeta,sdiag(6)
  complex(real64) :: za({STORAGE//2}),zb({STORAGE//2}),zalpha,zbeta
  complex(real32) :: ca({STORAGE//2}),cb({STORAGE//2}),calpha,cbeta
  real(real32), external :: slamch, slamc3
  do i=1,len(options)
    machine(i)=real(slamch(options(i:i)),real64)
  enddo
  machine(11)=real(slamc3(1.0_real32,epsilon(1.0_real32)),real64)
  do
    read(input_unit,'({COUNT}(Z16,1X))',iostat=status) bits
    if(status == iostat_end) exit
    if(status /= 0) error stop 'invalid matrix input'
    v=transfer(bits,v)
    op=int(v(1))
    kind=int(v(2))
    uplo=achar(int(v(3)))
    m=int(v(4))
    n=int(v(5))
    lda=int(v(6))
    ldb=int(v(7))
    k1=int(v(8))
    k2=int(v(9))
    incx=int(v(10))
    dalpha=v(11)
    dbeta=v(13)
    ddiag=v(15:20)
    ipiv=int(v(21:28))
    da=v(29:226)
    db=v(227:424)
    if (kind == 1 .or. kind == 3) then
      salpha=real(dalpha,real32)
      sbeta=real(dbeta,real32)
      sdiag=real(ddiag,real32)
      if (kind == 1) sa=real(da,real32)
      if (kind == 1 .or. op == 7) sb=real(db,real32)
    endif
    if (kind == 2 .and. op == 7) sb=real(db,real32)
    if (kind >= 3) then
      zalpha=cmplx(dalpha,v(12),real64)
      zbeta=cmplx(dbeta,v(14),real64)
      za=transfer(da,za)
      zb=transfer(db,zb)
      if (kind == 3) then
        calpha=cmplx(zalpha,kind=real32)
        cbeta=cmplx(zbeta,kind=real32)
        ca=cmplx(za,kind=real32)
      endif
      if (kind == 3 .or. op == 7) cb=cmplx(zb,kind=real32)
    endif
    info=0
    select case(10*op+kind)
{DISPATCH}
    case default
      error stop 'unknown routine'
    end select
    if (info /= 0) error stop 'unexpected LAPACK status'
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer([real(info,real64),result,machine],bits,{WIDTH})
  enddo
end program aux_matrix
"""


def corpus(seed):
    rng = random.Random(seed)

    def case(op, m=4, n=3, *, uplo="A", lda=6, ldb=5, k1=1, k2=2, inc=1,
             alpha=-1.25, beta=3.75, magnitude=1.0):
        routine = CALLS[10 * op + kind][0]
        pivot = [3, 1, 2, 3, 1, 2, 3, 1]
        header = [op, kind, ord(uplo), m, n, lda, ldb, k1, k2, inc, alpha, 2.5, beta, -0.125,
                  0.75, -1.25, 0.0, -0.0, 8.0, -1.0, *pivot]
        a = [rng.uniform(-1, 1) * magnitude for _ in range(STORAGE)]
        a[0:4] = [-0.0, magnitude, -magnitude, 0.0]
        b = [-(j + 1.25) for j in range(STORAGE)]
        bits = tuple(map(harness.float_bits, header + a + b))
        label = f"{routine}-{uplo}-{m}-{n}-{k1}-{k2}-{inc}-{alpha}-{beta}"
        return label, routine, bits

    for kind in range(1, 5):
        for m, n in ((0, 3), (3, 0), (4, 2), (2, 5), (4, 4)):
            for uplo in "uLA":
                yield case(1, m, n, uplo=uplo)
                yield case(2, m, n, uplo=uplo)
            yield case(3, m, n)
            yield case(7, m, n)
        for n in (0, 1, 31, 32, 33, *((64, 65) if kind <= 2 else ())):
            for inc in (-2, -1, 0, 1, 2):
                yield case(4, 3, n, lda=3, inc=inc)
        yield case(4, 4, 9, k1=2, k2=4, inc=-2)
        if kind >= 3:
            for inc in (-3, -1, 0, 1, 2):
                for n in (0, 1, 4, 7):
                    yield case(5, n=n, inc=inc)
        for uplo in "GlUHBQZ":
            for m, n in ((4, 4), (2, 5), (4, 2)):
                if uplo in "BQ" and m != n:
                    continue
                yield case(6, m, n, uplo=uplo, k1=1, k2=1)
        yield case(6, 5, 3, uplo="Z", lda=7, k1=2, k2=1)
        yield case(6, 0, 3, uplo="G")
        yield case(6, uplo="G", beta=-0.0)
        # Exercise both additional scaling passes without overflowing the result.
        exponent = 126 if kind in (1, 3) else 1022
        yield case(6, uplo="G", alpha=2.0**-exponent, beta=2.0, magnitude=2.0**-exponent)
        yield case(6, uplo="G", alpha=2.0**exponent, beta=0.5, magnitude=2.0**(exponent-4))


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__, seed=0x4C4150), serial=True)
    cases = list(corpus(args.seed))
    counts = Counter(name for _, name, _ in cases)
    if not harness.core.case_coverage(ROUTINES, counts.keys())["complete"]:
        raise ValueError("missing matrix routine")
    files = ("src/dense.rs", "src/precision.rs", "src/fortran/mod.rs", "src/blas/matrix.rs",
             "src/lapack.rs", "src/lapack/lu.rs", "src/lapack/aux_matrix.rs", "tools/aux_matrix_probe.rs")
    report = harness.metadata(compiler, env, __file__, files)
    report.update(lapack_commit=harness.LAPACK_COMMIT, cases_by_routine=dict(counts),
                  acceptance="Exact words for INFO, storage including padding and single precision machine values",
                  scope="Serial, finite inputs, valid extents and conversions with defined output")
    return harness.vector_batch(args, source, compiler, env, report, validator=__file__,
                                sources=SOURCES, driver=DRIVER, cases=cases,
                                flags=("-std=legacy", "-ffree-line-length-none", "-fcheck=bounds", *harness.FP_FLAGS))


if __name__ == "__main__":
    harness.cli(main, "LAPACK matrix auxiliaries")
