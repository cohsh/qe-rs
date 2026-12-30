#!/usr/bin/env python3
"""Compare all Cholesky and band factorization paths, including the blocked cases."""
from collections import Counter
import random

import oracle as harness
from validate_linear import check_native, expanded, native_data, variants
from validate_norms import PRECISIONS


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
    counts = report["cases_by_shape"]
    required = {shape_key(*dims, part) for dims in SHAPES for part in "Ul"}
    if not required.issubset(counts) or not all(type(n) is int and n > 0 for n in counts.values()):
        return False
    expected = sum(output_width(key) * count for key, count in counts.items())
    return (counts == report["case_categories"] and sum(counts.values()) == report["cases"]
            and expected == report["expected_output_values"]
            and bool(report["comparisons"])
            and all(row["output_values"] == expected for row in report["comparisons"]))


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
    calls, bodies = [], []
    for r, c, kind in PRECISIONS:
        for p in (r, c):
            words = "7+elements" if p == r else "7+2*elements"
            calls.append(f"    call observe_{p}(values,results(first:first+{words}-1))")
            calls.append(f"    first=first+{words}")
            bodies.append(native(p, kind, p == c))
    return """program factorization
  use iso_fortran_env, only: real32,real64,int64,input_unit,output_unit,iostat_end
  implicit none
  integer :: n,kd,nrhs,ld,columns,slots,elements,status,first
  character :: uplo
  integer(int64) :: header(4)
  integer(int64), allocatable :: bits(:)
  real(real64) :: controls(4)
  real(real64), allocatable :: values(:),results(:)
  do
    read(input_unit,'(4(Z16,1X))',iostat=status,advance='no') header
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid Cholesky header'
    controls=transfer(header,controls)
    n=int(controls(1))
    kd=int(controls(2))
    nrhs=int(controls(3))
    uplo=achar(int(controls(4)))
    ld=n+2
    columns=max(n,1)
    slots=ld*columns
    elements=7*slots+6*ld
    allocate(bits(2*(2*slots+3*ld)),results(28+6*elements))
    read(input_unit,'(*(Z16,1X))') bits
    values=transfer(bits,controls,size(bits))
    first=1
""" + "\n".join(calls) + """
    if (first/=size(results)+1) error stop 'incomplete Cholesky record'
    write(output_unit,'(*(Z16.16,1X))') transfer(results,bits,size(results))
    deallocate(bits,values,results)
  end do
contains
""" + "".join(bodies) + "end program\n"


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


def parse(output, cases):
    records = []
    for line, case in zip(output.splitlines(), cases, strict=True):
        record, = harness.parse_hex_records(line, [case], width=output_width(case[1]))
        records.append(record)
    return records


def batch(args, source, compiler, env, report, *, cases, **kwargs):
    counts = Counter(shape for _, shape, _ in cases)
    report.update(cases_by_shape=dict(counts),
                  expected_output_values=sum(output_width(key)*n for key, n in counts.items()))
    return harness.vector_batch(args, source, compiler, env, report, cases=cases, parse_output=parse, **kwargs)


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
                        dependencies=dependencies, blas=blas, batch=batch,
                        scope="Orders zero through eight and blocked order 68 with bandwidth 65, partial and successful factors")


if __name__ == "__main__":
    harness.cli(main, "Cholesky")
