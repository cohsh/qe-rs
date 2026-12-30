#!/usr/bin/env python3
"""Compare LAPACK blocked QR family drivers, workspace queries and compact block applications."""
import oracle as harness
import validate_reflector as basic
from validate_linear import check_linear, expanded, native_data, variants


ROUTINES = (*variants("larft", "larfb"),
            *(name for p in "sdcz" for form in basic.FORMS for name in basic.triple(p, form, blocked=True)))
WIDTH = harness.VECTOR_WIDTHS["unitary"]


def observe(p, scalar):
    z = scalar == "complex"
    count = 6 + (412 if z else 206)
    actions = []
    for i, form in enumerate(basic.FORMS, 1):
        factor, generate, apply = basic.triple(p, form, blocked=True)
        actions.append(f"""      case({i})
        call {factor}(m,n,a,6,tau,query(1),-1,info(1))
        call {generate}(m,n,k,a,6,tau,query(2),-1,info(2))
        call {apply}(side,trans,mc,nc,k,a,6,tau,c,6,query(3),-1,info(3))
        call {factor}(m,n,a,6,tau,w(1,1),6,info(4))
        q=a
        call {generate}(m,n,k,q,6,tau,w(1,2),6,info(5))
        call {apply}(side,trans,mc,nc,k,a,6,tau,c,6,w(1,3),6,info(6))""")
    calls = "\n".join(actions)
    data = native_data(z, 7, 60)
    arrays = expanded(z, "[a,q,c,trial,t,blockwork,tau,w,query]", 206)
    return f"""      integer :: m,n,k,mc,nc,form,nq,incv,info(6)
      character :: side,trans,direct,storev
      real(real64) :: result({count})
      {scalar}(rp) :: data(60),a(6,5),q(6,5),c(6,5),trial(6,5),t(6,5),blockwork(6,5)
      {scalar}(rp) :: tau(5),w(6,3),query(3)
{basic.layout(p)}
      direct=merge('F','B',mod(form,2)==1)
      storev=merge('C','R',form<=2)
      data={data}
      a=reshape(data(1:30),shape(a))
      c=reshape(data(31:60),shape(c))
      trial=c
      t=-31
      blockwork=-29
      tau=-17
      w=-19
      select case(form)
{calls}
      end select
      call {p}larft(direct,storev,nq,k,a,6,tau,t,6)
      call {p}larfb(side,trans,direct,storev,mc,nc,k,a,6,t,6,trial,6,blockwork,6)
      result=[real(info,real64),{arrays}]""", count


def check_unitary(description, file, seed, routines, observe_case, width, scope, *, extra=()):
    base = (*basic.ROUTINES, *basic.DEPENDENCIES, "ilaenv", "ieeeck", "iparmq")
    dependencies = base if file == __file__ else (*ROUTINES, *base)
    helpers = ("tools/validate_reflector.py",)
    if file != __file__:
        helpers += ("tools/validate_unitary.py",)
    files = (*basic.RUST, "src/lapack/unitary.rs", "src/lapack/block_reflector.rs",
             "src/blas/triangular.rs", "src/blas/complex_triangular_mm.rs", "src/blas/complex_triangular_mv.rs",
             "src/blas/complex_matrix.rs", *extra)
    return check_linear(description, file, seed, routines, basic.corpus, observe_case, basic.INPUTS, width,
                        extra=files, dependencies=dependencies, install=basic.INSTALL,
                        blas=(*basic.BLAS, *variants("copy", "gemm", "trmm", "trmv")),
                        helpers=helpers, scope=scope)


def main():
    return check_unitary(__doc__, __file__, 0x554E4954, ROUTINES, observe, WIDTH,
                         "Native workspace queries, small QR family panels and explicit block factors on both sides")


if __name__ == "__main__":
    harness.cli(main, "LAPACK block reflectors")
