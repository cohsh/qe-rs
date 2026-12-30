#!/usr/bin/env python3
"""Compare transformations of the orthogonal and unitary factors from three reductions."""
import oracle as harness
from validate_linear import expanded, native_data
from validate_reflector import layout
from validate_unitary import check_unitary


def family(p):
    prefix = p + ("un" if p in "cz" else "or")
    return tuple(prefix + operation + form for operation in "gm" for form in ("hr", "tr", "br"))


ROUTINES = tuple(routine for p in "sdcz" for routine in family(p))
WIDTH = harness.VECTOR_WIDTHS["reduction_q"]


def observe(p, scalar):
    z = scalar == "complex"
    count = 12 + (444 if z else 222)
    arguments = ("nq,ilo,ihi,q(:,:,1),6,tau", "uplo,nq,q(:,:,2),6,tau", "vect,nq,nq,kb,q(:,:,3),6,tau",
                 "side,trans,mc,nc,ilo,ihi,a,6,tau,c(:,:,1),6", "side,uplo,trans,mc,nc,a,6,tau,c(:,:,2),6",
                 "vect,side,trans,mc,nc,kb,a,6,tau,c(:,:,3),6")
    calls = []
    for i, (name, args) in enumerate(zip(family(p), arguments, strict=True), 1):
        calls.append(f"      call {name}({args},query({i}),-1,info({i}))")
        calls.append(f"      call {name}({args},work(1,{i}),6,info({6+i}))")
    code = "\n".join(calls)
    data = native_data(z, 7, 65)
    arrays = expanded(z, "[q,c,work,query]", 222)
    return f"""      integer :: m,n,k,mc,nc,form,nq,incv,ilo,ihi,kb,info(12)
      character :: side,trans,uplo,vect
      real(real64) :: result({count})
      {scalar}(rp) :: data(65),a(6,5),q(6,5,3),c(6,5,3),tau(5),work(6,6),query(6)
{layout(p)}
      ilo=merge(2,1,incv<0.and.nq>2)
      ihi=merge(nq-1,nq,abs(incv)==2.and.nq>ilo)
      uplo=merge('U','l',mod(form,2)==1)
      vect=merge('Q','p',form<=2)
      kb=merge(k,nq+1,mod(form,2)==1)
      data={data}
      a=reshape(data(1:30),shape(a))
      q=spread(a,dim=3,ncopies=3)
      c=spread(reshape(data(31:60),[6,5]),dim=3,ncopies=3)
      tau=data(61:65)
      work=-19
{code}
      result=[real(info,real64),{arrays}]""", count


def main():
    return check_unitary(__doc__, __file__, 0x52454451, ROUTINES, observe, WIDTH,
                         "Hessenberg active intervals, upper/lower tridiagonal and Q/P bidiagonal storage",
                         extra=("src/lapack/reduction_q.rs",))


if __name__ == "__main__":
    harness.cli(main, "LAPACK reduction factors")
