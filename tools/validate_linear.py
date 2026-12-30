#!/usr/bin/env python3
"""Compare full, packed and rectangular full packed conversions and permutations."""
from itertools import product
import random

import oracle as harness
from validate_norms import check_norms, norm_driver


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


def check_linear(description, file, seed, routines, cases, observe, inputs, width,
                 extra=(), dependencies=(), install=(), blas=(), scope=""):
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
                        extra=extra, dependencies=dependencies, install=install, blas=blas, scope=scope)


def check_native(description, file, seed, routines, cases, driver, *, extra=(), dependencies=(),
                 install=(), blas=(), scope="", batch=harness.vector_batch):
    shared = ("src/lapack/linear.rs", "src/lapack/storage_norms.rs", "src/blas/access.rs",
              "src/blas/complex_vector.rs", "tools/paired_probe.rs")
    return check_norms(description, file, seed, routines, cases, driver,
                       extra=(*shared, *extra), dependencies=("xerbla", *dependencies),
                       helpers=() if file == __file__ else ("tools/validate_linear.py",),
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
        data = [rng.uniform(-4, 4) for _ in range(84)]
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
