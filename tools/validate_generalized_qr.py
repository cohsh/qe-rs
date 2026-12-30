#!/usr/bin/env python3
"""Compare generalized QR/RQ, constrained least squares and Gauss-Markov solves."""

import random

import oracle
from validate_linear import expanded, native_data, uniform_block, variants
from validate_unitary import AXPY, check_unitary

ROUTINES = variants("ggqrf","ggrqf","ggglm","gglse")
WIDTH = oracle.VECTOR_WIDTHS["generalized_qr"]


def observe(p, scalar):
    z = scalar=="complex"
    count = 8 + (748 if z else 374)
    calls = []
    for i,(op,arguments) in enumerate((
        ("ggqrf","n,m,p,a(:,:,1),6,ta(:,1),b(:,:,1),6,tb(:,1)"),
        ("ggrqf","r,s,n,a(:,:,2),6,ta(:,2),b(:,:,2),6,tb(:,2)"),
        ("ggglm","n,m,p,a(:,:,3),6,b(:,:,3),6,d(:,1),x(:,1),y"),
        ("gglse","s,n,r,a(:,:,4),6,b(:,:,4),6,c,d(:,2),x(:,2)"),
    ),1):
        calls += [f"      call {p}{op}({arguments},query({i}),-1,info({i}))",
                  f"      call {p}{op}({arguments},work(1,{i}),20,info({i+4}))"]
    results=expanded(z,"[a,b,ta,tb,d,x,c,y,work,query]",374)
    return f"""      integer :: n,m,p,s,r,info(8)
      real(real64) :: result({count})
      {scalar}(rp) :: a(6,5,4),b(6,5,4),ta(5,2),tb(5,2),d(5,2),x(5,2),c(5),y(5)
      {scalar}(rp) :: work(20,4),query(4),data(75)
      n=int(v(1))
      m=int(v(2))
      p=int(v(3))
      s=int(v(4))
      r=int(v(5))
      data={native_data(z,6,75)}
      a=spread(reshape(data(1:30),[6,5]),dim=3,ncopies=4)
      b=spread(reshape(data(31:60),[6,5]),dim=3,ncopies=4)
      d=reshape(data(61:70),[5,2])
      c=data(71:75)
      ta=-31
      tb=-32
      x=-33
      y=-34
      work=-35
      query=-36
{chr(10).join(calls)}
      result=[real(info,real64),{results}]""",count


def corpus(seed,random_cases):
    rng=random.Random(seed)
    def row(index,shape,mode):
        data=uniform_block(rng,150)
        if mode=="zero-a":
            data[:60]=[0.]*60
        elif mode=="zero-b":
            data[60:120]=[0.]*60
        return f"{mode}-{index}",mode,tuple(map(oracle.float_bits,(*shape,*data)))

    i=0
    for shape in [(0,0,0,0,0),(1,0,1,0,1),(2,2,0,3,0),(3,1,2,2,2),(4,2,5,5,3),(5,3,4,3,3)]:
        for mode in ("regular","zero-a","zero-b"):
            yield row(i,shape,mode)
            i+=1
    for j in range(random_cases):
        n=rng.randrange(1,6)
        m,r=rng.randint(0,n),rng.randint(0,n)
        yield row(i+j,(n,m,rng.randint(n-m,5),rng.randint(n-r,5),r),"random")


def main():
    return check_unitary(__doc__,__file__,0x474751,ROUTINES,observe,WIDTH,
                         "Padded real and complex rectangular pairs, rank failures and workspace queries",
                         extra=("src/lapack/generalized_qr.rs","src/lapack/reduction_q.rs",
                                "src/lapack/positive_tridiagonal.rs"),
                         cases=corpus,inputs=155,extra_blas=(*AXPY,*variants("trsm")),
                         extra_dependencies=variants("trtrs"))


if __name__=="__main__":
    oracle.cli(main,"Generalized QR")
