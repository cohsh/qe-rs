#!/usr/bin/env python3
"""Compare elementary reflectors and the four unblocked Householder decompositions."""
from itertools import product
import random

import oracle as harness
from validate_linear import check_linear, expanded, native_data, variants


FORMS = (("qr", "2r"), ("ql", "2l"), ("lq", "l2"), ("rq", "r2"))
INPUTS = 146
WIDTH = harness.VECTOR_WIDTHS["reflector"]
SCANS = tuple(f"ila{p}l{axis}" for p in "sdcz" for axis in "cr")


def triple(p, form, blocked=False):
    op, suffix = form
    prefix = p + ("or" if p in "sd" else "un")
    direction = op if blocked else suffix
    return p + "ge" + op + ("f" if blocked else "2"), prefix + "g" + direction, prefix + "m" + direction


ROUTINES = (*SCANS, *variants("larf", "gehd2", "gebd2"),
            *(name for p in "sdcz" for form in FORMS for name in triple(p, form)))
DEPENDENCIES = (*variants("larfg", "ladiv"), *variants("lacgv", prefixes="cz"),
                *variants("lapy2", "lapy3", "isnan", "laisnan", prefixes="sd"))
BLAS = (*variants("scal", "gemv"), *variants("ger", "nrm2", prefixes="sd"),
        "cgerc", "zgerc", "csscal", "zdscal", "scnrm2", "dznrm2")
INSTALL = ("slamch", "dlamch")
RUST = ("tools/reflector_case.rs", "src/lapack/reflector.rs", "src/lapack/orthogonal.rs", "src/lapack/triangle_solve.rs",
        "src/lapack/complex_division.rs", "src/lapack/lu.rs", "src/dense.rs", "src/blas.rs",
        *(f"src/blas/{mod}.rs" for mod in ("vector", "matrix_in", "complex_mv", "complex_rank1", "complex_update")))


def layout(p, width="k"):
    adjoint = "C" if p in "cz" else "T"
    return f"""      form=int(v(1))
      nq=int(v(2))
      k=int(v(3))
      side=achar(int(v(4)))
      trans=merge('{adjoint}','n',v(5)/=0)
      incv=int(v(6))
      m=merge(nq,k,form<=2)
      n=merge(k,nq,form<=2)
      mc=merge(nq,{width},side=='L')
      nc=merge({width},nq,side=='L')"""


def observe(p, scalar):
    z = scalar == "complex"
    data = native_data(z, 7, 70)
    size = 17 + (472 if z else 236)
    calls = []
    for i, form in enumerate(FORMS, 1):
        factor, generate, apply = triple(p, form)
        calls.append(f"""      case({i})
        call {factor}(m,n,a,6,tau,w(1,1),info(3))
        q=a
        call {generate}(m,n,k,q,6,tau,w(1,2),info(4))
        call {apply}(side,trans,mc,nc,k,a,6,tau,c,6,w(1,3),info(5))""")
    branches = "\n".join(calls)
    values = expanded(z, "[a,q,c,trial,h,b,tau,th,tq,tp,w]", 236)
    return f"""      integer :: m,n,k,mc,nc,form,nq,incv,info(7)
      integer, external :: ila{p}lc,ila{p}lr
      character :: side,trans
      real(real64) :: result({size})
      real(rp) :: d(5),e(5)
      {scalar}(rp) :: data(70),a(6,5),q(6,5),c(6,5),trial(6,5),h(6,5),b(6,5)
      {scalar}(rp) :: tau(5),th(5),tq(5),tp(5),w(6,6)
{layout(p)}
      data={data}
      a=reshape(data(1:30),shape(a))
      c=reshape(data(31:60),shape(c))
      trial=c
      h=a
      b=a
      w=-19
      tau=-17
      th=tau
      tq=tau
      tp=tau
      d=-13
      e=-14
      info(1)=ila{p}lc(nq,nq,a,6)
      info(2)=ila{p}lr(nq,nq,a,6)
      select case(form)
{branches}
      end select
      call {p}larf(side,nq,nq,data(61),incv,data(70),trial,6,w(1,4))
      call {p}gehd2(nq,1,nq,h,6,th,w(1,5),info(6))
      call {p}gebd2(m,n,b,6,d,e,tq,tp,w(1,6),info(7))
      result=[real(info,real64),real(d,real64),real(e,real64),{values}]""", size


def corpus(seed, random_cases):
    rng = random.Random(seed)
    controls = list(product(range(1, 5), ((1, 1), (3, 0), (4, 2), (5, 5)), "LR", (0, 1)))
    for i in range(2*len(controls) + random_cases):
        form, (nq, k), side, trans = controls[i % len(controls)]
        if i >= 2*len(controls):
            nq = rng.randint(1, 5)
            k = rng.randint(1, nq)
        values = [rng.uniform(-1, 1) for _ in range(140)]
        if i < len(controls):
            # Force trailing zero rows and columns while preserving the leading-dimension guards.
            for j in range(nq):
                for r in range(nq):
                    if max(j, r) >= nq-1:
                        offset = 2*(j*6+r)
                        values[offset:offset+2] = [0., 0.]
            values[138:140] = [0., 0.]
        inc = (-2, -1, 1, 2)[(i//2) % 4]
        row = (form, nq, k, ord(side), trans, inc, *values)
        yield f"reflector-{i}", FORMS[form-1][0], tuple(map(harness.float_bits, row))


def main():
    return check_linear(__doc__, __file__, 0x4C415246, ROUTINES, corpus, observe, INPUTS, WIDTH,
                        extra=RUST, dependencies=DEPENDENCIES, install=INSTALL, blas=BLAS,
                        scope="Serial QR, QL, LQ, RQ, Hessenberg and bidiagonal reduction with padding and scratch storage")


if __name__ == "__main__":
    harness.cli(main, "LAPACK Householder operations")
