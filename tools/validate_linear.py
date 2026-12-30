#!/usr/bin/env python3
"""Compare full, packed and rectangular full packed conversions and permutations."""
from collections import Counter
from itertools import product
import random

import oracle as harness
from validate_norms import PRECISIONS, check_norms, norm_driver


def uniform_block(rng, count, lo=-2., hi=2.):
    return [rng.uniform(lo, hi) for _ in range(count)]


def variants(*suffixes, prefixes="sdcz"):
    return tuple(p + suffix for p in prefixes for suffix in suffixes)


ROUTINES = variants("trttp", "tpttr", "trttf", "tfttr", "tpttf", "tfttp", "lapmt", "lapmr")
WIDTH = harness.VECTOR_WIDTHS["linear"]


def native_data(complex_type, start, count):
    """Take native real values or complex pairs from a shared binary64 input."""
    stop = start + 2 * count - 2 if count is not None else None
    re = f"v({start}:{stop if stop is not None else ''}:2)"
    im = f"v({start+1}:{stop+1 if stop is not None else ''}:2)"
    return f"cmplx({re},{im},kind=rp)" if complex_type else f"real({re},rp)"


def expanded(complex_type, array, count):
    """Widen only completed native results, preserving component order."""
    if complex_type:
        return f"transfer(cmplx({array},kind=real64),out,2*({count}))"
    return f"real({array},real64)"


def shape_coverage(report, required, output_width):
    counts = report["cases_by_shape"]
    if not required.issubset(counts) or not all(type(n) is int and n > 0 for n in counts.values()):
        return False
    expected = sum(output_width(key) * count for key, count in counts.items())
    return (counts == report["case_categories"] and sum(counts.values()) == report["cases"]
            and expected == report["expected_output_values"]
            and bool(report["comparisons"])
            and all(row["output_values"] == expected for row in report["comparisons"]))


def variable_batch(output_width):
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

    return batch


def variable_driver(native, header, declarations, setup, inputs, common, *, label):
    """Frame variable-size matrix observations in the same four precision order."""
    calls, bodies = [], []
    for r, c, kind in PRECISIONS:
        for p in (r, c):
            words = f"{common}+elements" if p == r else f"{common}+2*elements"
            calls.append(f"    call observe_{p}(values,results(first:first+{words}-1))")
            calls.append(f"    first=first+{words}")
            bodies.append(native(p, kind, p == c))
    # Keep the original declaration order and diagnostics for existing
    # drivers so a new generator can be checked against saved builds.
    variables, rest = declarations.split("\n",1)
    fixed = str(4*int(common)) if common.isdecimal() else f"4*({common})"
    return f"""program factorization
  use iso_fortran_env, only: real32,real64,int64,input_unit,output_unit,iostat_end
  implicit none
  {variables},elements,status,first
{rest}
  integer(int64) :: header({header})
  integer(int64), allocatable :: bits(:)
  real(real64) :: controls({header})
  real(real64), allocatable :: values(:),results(:)
  do
    read(input_unit,'({header}(Z16,1X))',iostat=status,advance='no') header
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid {label} header'
    controls=transfer(header,controls)
{setup}
    allocate(bits(2*({inputs})),results({fixed}+6*elements))
    read(input_unit,'(*(Z16,1X))') bits
    values=transfer(bits,controls,size(bits))
    first=1
""" + "\n".join(calls) + f"""
    if (first/=size(results)+1) error stop 'incomplete {label} record'
    write(output_unit,'(*(Z16.16,1X))') transfer(results,bits,size(results))
    deallocate(bits,values,results)
  end do
contains
""" + "".join(bodies) + "end program\n"


def check_linear(description, file, seed, routines, cases, observe, inputs, width,
                 extra=(), dependencies=(), install=(), blas=(), helpers=(), scope="", batch=harness.vector_batch):
    def pair(r, c, kind):
        steps = []
        first = 1
        for p, scalar in ((r, "real"), (c, "complex")):
            body, count = observe(p, scalar)
            steps.append(f"    block\n{body}\n      out({first}:{first+count-1}) = result\n    end block")
            first += count
        if first != width // 2 + 1:
            raise ValueError("inconsistent LAPACK output size")
        return f"""
  subroutine observe_{r}(v,out)
    integer, parameter :: rp={kind}
    real(real64), intent(in) :: v({inputs})
    real(real64), intent(out) :: out({width // 2})
""" + "\n".join(steps) + "\n  end subroutine\n"

    return check_native(description, file, seed, routines, cases, norm_driver(pair, inputs, width),
                        extra=extra, dependencies=dependencies, install=install, blas=blas, helpers=helpers,
                        scope=scope, batch=batch)


def check_native(description, file, seed, routines, cases, driver, *, extra=(), dependencies=(),
                 install=(), blas=(), helpers=(), scope="", batch=harness.vector_batch):
    shared = ("src/lapack/linear.rs", "src/lapack/storage_norms.rs", "src/blas/access.rs",
              "src/blas/complex_vector.rs", "tools/paired_probe.rs")
    return check_norms(description, file, seed, routines, cases, driver,
                       extra=(*shared, *extra), dependencies=("xerbla", *dependencies),
                       helpers=helpers if file == __file__ else ("tools/validate_linear.py", *helpers),
                       install=install, blas=blas, scope=scope, batch=batch)


def observe(p, scalar):
    complex_type = scalar == "complex"
    count = 18 + (520 if complex_type else 260)
    data = native_data(complex_type, 18, 42)
    output = expanded(complex_type, "[ap,packed,rect,arf,dense,from_rfp,rows,cols]", 260)
    trans = "C" if complex_type else "T"
    return f"""      integer :: m,n,info(6),kr(6),kc(6)
      character :: uplo,transr
      logical :: forward
      real(real64) :: result({count})
      {scalar}(rp) :: a(7,6),ap(23),packed(23),rect(23),arf(23)
      {scalar}(rp) :: dense(7,6),from_rfp(7,6),rows(7,6),cols(7,6)
      m=int(v(1))
      n=int(v(2))
      uplo=achar(int(v(3)))
      transr=merge('{trans}','n',v(4)>0)
      forward=v(5)>0
      kr=int(v(6:11))
      kc=int(v(12:17))
      a=reshape({data},shape(a))
      rows=a
      cols=a
      ap=-19
      packed=-21
      rect=-23
      arf=-25
      dense=-27
      from_rfp=-29
      call {p}trttp(uplo,n,a,7,ap,info(1))
      call {p}tpttr(uplo,n,a(1,1),dense,7,info(2))
      call {p}trttf(transr,uplo,n,a,7,rect,info(3))
      call {p}tfttr(transr,uplo,n,a(1,1),from_rfp,7,info(4))
      call {p}tpttf(transr,uplo,n,a(1,1),arf,info(5))
      call {p}tfttp(transr,uplo,n,a(1,1),packed,info(6))
      call {p}lapmr(forward,m,n,rows,7,kr)
      call {p}lapmt(forward,m,n,cols,7,kc)
      result=[real([info,kr,kc],real64),{output}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def permutation(n):
        return rng.sample(range(1, n+1), n) + [-17] * (6-n)

    def row(index, label, m, n, part, trans, forward):
        data = uniform_block(rng, 84, -4, 4)
        data[0:2] = [0.0, -0.0]
        words = [m, n, ord(part), trans, forward, *permutation(m), *permutation(n), *data]
        return f"{label}-{index}", label, tuple(map(harness.float_bits, words))

    for i, (n, part, trans, forward) in enumerate(product(range(7), "uL", range(2), range(2))):
        yield row(i, "parity", 6-n, n, part, trans, forward)
    for i in range(random_cases):
        yield row(i, "permutation", rng.randrange(7), rng.randrange(7), rng.choice("Ul"),
                  rng.randrange(2), rng.randrange(2))


def main():
    return check_linear(__doc__, __file__, 0x524650, ROUTINES, corpus, observe, 101, WIDTH,
                        scope="Both triangles and RFP orientations through order six, padding and restored permutations")


if __name__ == "__main__":
    harness.cli(main, "LAPACK storage conversions")
