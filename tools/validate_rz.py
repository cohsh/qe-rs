#!/usr/bin/env python3
"""Compare scalar and compact Householder products for right trapezoidal reductions."""
from itertools import product
import random

import oracle
from validate_linear import expanded, native_data, uniform_block, variants
from validate_unitary import AXPY, check_unitary

DIRECT = (*variants("larz","latrz","larzt","larzb"),
          *variants("ormr3",prefixes="sd"),*variants("unmr3",prefixes="cz"))
PANELS = (*variants("tzrzf"),*variants("ormrz",prefixes="sd"),*variants("unmrz",prefixes="cz"))
ROUTINES = (*DIRECT,*PANELS)


def observe(p,scalar,panels=False):
    z = scalar=="complex"
    prefix = p+("un" if z else "or")
    if panels:
        na,nc,nt,lw,lda,ldc,native,infos = 17160,396,129,4256,130,"mc",21943,4
        aux_decl=aux_body=extra=""
    else:
        na,nc,nt,lw,lda,ldc,native,infos = 36,42,5,6,6,"7",342,5
        aux_decl=f"{scalar}(rp) :: b(36),d(42,3),bt(5),w(6,4),t(6,5),wb(6,5)"
        aux_body=f"""
      b=data(1:36)
      d=spread(data(37:78),dim=2,ncopies=3)
      bt=-21
      w=-23
      t=-25
      wb=-27
      call {p}latrz(k,n,l,b,6,bt,w(:,1))
      call {p}larz(side,mc,nc,l,a(1+k*6),6,tau(1),d(:,1),7,w(:,2))
      call {p}larzt('B','R',l,k,a(1+k*6),6,tau,t,6)
      call {p}larzb(side,trans,'B','R',mc,nc,k,l,a(1+k*6),6,t,6,d(:,2),7,wb,6)
      call {prefix}mr3(side,trans,mc,nc,k,l,a,6,tau,d(:,3),7,w(:,3),info(5))"""
        extra=",b,d,bt,w,t,wb"
    output = expanded(z,"[a,c,tau,work,query"+extra+"]",native)
    count=infos+native*(2 if z else 1)
    return f"""      integer :: k,n,l,mc,nc,nrhs,info({infos})
      character :: side,trans
      real(real64) :: result({count})
      {scalar}(rp) :: a({na}),c({nc}),tau({nt}),work({lw}),query(2),data({na+nc})
      {aux_decl}
      k=int(v(1))
      n=int(v(2))
      nrhs=int(v(3))
      l=n-k
      side=achar(int(v(4)))
      trans=merge('{"C" if z else "T"}','n',v(5)/=0)
      mc=merge(n,nrhs,side=='L')
      nc=merge(nrhs,n,side=='L')
      data={native_data(z,6,na+nc)}
      a=data(1:{na})
      c=data({na+1}:)
      tau=-17
      work=-19
      call {p}tzrzf(k,n,a,{lda},tau,query(1),-1,info(1))
      call {prefix}mrz(side,trans,mc,nc,k,l,a,{lda},tau,c,{ldc},query(2),-1,info(2))
      call {p}tzrzf(k,n,a,{lda},tau,work,{lw},info(3))
      call {prefix}mrz(side,trans,mc,nc,k,l,a,{lda},tau,c,{ldc},work,{lw},info(4))
      {aux_body}
      if (any(info/=0)) error stop 'RZ call failed'
      result=[real(info,real64),{output}]""",count


def corpus(seed,random_cases,panels=False):
    rng=random.Random(seed)
    def case(i,k,n,nrhs,side,trans,kind):
        lda,na,nc = (130,17160,396) if panels else (6,36,42)
        a=uniform_block(rng,2*na,-.125,.125)
        for j in range(k):
            a[2*j*(lda+1)] += 2. if j%2==0 else -2.
            for row in range(j+1,k):
                start=2*(row+j*lda)
                a[start:start+2]=[0.,0.]
        c=uniform_block(rng,2*nc)
        values=(k,n,nrhs,ord(side),trans,*a,*c)
        return f"{kind}-{i}",kind,tuple(map(oracle.float_bits,values))

    if panels:
        for i,(side,trans) in enumerate(product("LR",range(2))):
            yield case(i,129,132,3,side,trans,"blocked")
        return
    i=0
    for (k,n),side,trans in product(((1,1),(1,6),(3,5),(4,4),(5,6)),"LR",range(2)):
        yield case(i,k,n,3,side,trans,"trapezoid")
        i+=1
    for j in range(random_cases):
        k=rng.randint(1,5)
        yield case(i+j,k,rng.randint(k,6),rng.randint(1,3),rng.choice("LR"),rng.randrange(2),"random")


def validate(doc,file,panels):
    routines=PANELS if panels else ROUTINES
    return check_unitary(doc,file,0x525A,routines,lambda p,t:observe(p,t,panels),
                         oracle.VECTOR_WIDTHS[oracle.driver_id(file)],
                         "RZ query and full work arrays above crossover" if panels else
                         "Left, right, adjoint and normal products with explicit and blocked tails",
                         extra=("src/lapack/rz.rs","src/lapack/positive_tridiagonal.rs",
                                "src/lapack/generalized_qr.rs","src/lapack/reduction_q.rs","tools/rz_case.rs"),
                         cases=lambda seed,n:corpus(seed,n,panels),inputs=35117 if panels else 161,
                         extra_blas=(*AXPY,"cgeru","zgeru"),
                         extra_dependencies=DIRECT if panels else (),
                         extra_helpers=("tools/validate_rz.py",) if panels else ())


def main():
    return validate(__doc__,__file__,False)


if __name__=="__main__":
    oracle.cli(main,"RZ")
