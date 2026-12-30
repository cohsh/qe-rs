#!/usr/bin/env python3
"""Compare complete pivots, reciprocal growth, corrections and balancing transforms."""

from itertools import product
import random

import oracle
from validate_linear import check_linear, expanded, native_data, uniform_block, variants

ROUTINES = (*variants("la_wwaddw","larscl2","la_gerpvgrw","la_gbrpvgrw","la_porpvgrw",
                      "la_lin_berr","syswapr","gebak","ggbak","getc2","gesc2"), "cheswapr","zheswapr")
WIDTH = oracle.VECTOR_WIDTHS["growth"]


def observe(p, scalar):
    z = scalar == "complex"
    length = 195 if z else 165
    count = 30 + length*(2 if z else 1)
    he = f"call {p}heswapr(uplo,n,h,6,i1,i2)" if z else ""
    values = "[x,y,scaled,sym,back,gen,lu,rhs" + (",h]" if z else "]")
    output = expanded(z,values,length)
    return f"""      integer :: n,cols,kl,ku,i1,i2,ilo,ihi,info(3),ipiv(5),jpiv(5)
      character :: uplo,job,side
      real(real64) :: result({count})
      real(rp) :: d(5),ls(5),rs(5),ayb(15),berr(3),work(10),growth(3),scale
      real(rp),external :: {p}la_gerpvgrw,{p}la_gbrpvgrw,{p}la_porpvgrw
      {scalar}(rp) :: data(65),x(5),y(5),rhs(5),a(6,5),af(6,5),lu(6,5),scaled(6,5)
      {scalar}(rp) :: sym(6,5),back(6,5),gen(6,5),h(6,5)
      n=int(v(1))
      cols=int(v(2))
      kl=int(v(3))
      ku=int(v(4))
      uplo=achar(int(v(5)))
      i1=int(v(6))
      i2=int(v(7))
      ilo=int(v(8))
      ihi=int(v(9))
      job=achar(int(v(10)))
      side=achar(int(v(11)))
      ls=v(12:16)
      rs=v(17:21)
      d=v(22:26)
      ayb=v(27:41)
      data={native_data(z,42,65)}
      a=reshape(data(1:30),shape(a))
      af=reshape(data(31:60),shape(af))
      rhs=data(61:65)
      x=a(1:5,1)
      y=af(1:5,1)
      scaled=a
      sym=a
      h=a
      back=a
      gen=a
      lu=a
      work=-41
      berr=-43
      ipiv=-45
      jpiv=-47
      call {p}la_wwaddw(n,x,y,rhs)
      call {p}larscl2(n,cols,d,scaled,6)
      growth(1)={p}la_gerpvgrw(n,cols,a,6,af,6)
      growth(2)={p}la_gbrpvgrw(n,kl,ku,cols,a,6,af,6)
      growth(3)={p}la_porpvgrw(uplo,cols,a,6,af,6,work)
      call {p}la_lin_berr(n,n+1,3,af,ayb,berr)
      call {p}syswapr(uplo,n,sym,6,i1,i2)
      {he}
      call {p}gebak(job,side,n,ilo,ihi,ls,cols,back,6,info(1))
      call {p}ggbak(job,side,n,ilo,ihi,ls,rs,cols,gen,6,info(2))
      call {p}getc2(n,lu,6,ipiv,jpiv,info(3))
      call {p}gesc2(n,lu,6,rhs,ipiv,jpiv,scale)
      result=[real([info,ipiv,jpiv],real64),real([scale,growth,work,berr],real64),{output}]""",count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, uplo, job, side, mode):
        cols = rng.randrange(n+1)
        kl, ku = rng.randrange(3), rng.randrange(3)
        i1, i2 = sorted(rng.sample(range(1,n+1),2)) if n>1 else (1,1)
        ilo, ihi = (2,n-1) if n>2 else (1,n)
        scales = [(rng.randint(1,n) if i<ilo or i>ihi else rng.uniform(.25,4.))
                  for _ in range(2) for i in range(1,6)]
        d = uniform_block(rng,5,.25,4.)
        ayb = uniform_block(rng,15,.01,2.)
        ayb[0] = 0.
        a = uniform_block(rng,60)
        af = uniform_block(rng,60)
        rhs = uniform_block(rng,10)
        if mode == "zero":
            a = [0.]*60
            af = [0.]*60
        elif mode == "tie":
            a = [0.]*60
            for i in range(n):
                a[14*i] = 1.
        elif mode == "small":
            a = [x*1e-34 for x in a]
            rhs = [x*1e8 for x in rhs]
        elif mode == "correction":
            rhs = [x*1e-20 for x in rhs]
        values = (n,cols,kl,ku,ord(uplo),i1,i2,ilo,ihi,ord(job),ord(side),
                  *scales,*d,*ayb,*a,*af,*rhs)
        return f"{mode}-{index}",mode,tuple(map(oracle.float_bits,values))

    index = 0
    for spec in product((1,2,5),"Ul","NpSB","lR",("zero","tie","small","correction")):
        yield row(index,*spec)
        index += 1
    for i in range(random_cases):
        yield row(index+i,rng.randrange(1,6),rng.choice("Ul"),rng.choice("NpSB"),rng.choice("lR"),"random")


def main():
    extra = ("src/lapack/growth.rs", "src/lapack/indefinite.rs", "src/lapack/lu.rs",
             "src/lapack/auxiliary.rs", "src/lapack/triangle_solve.rs", "src/dense.rs",
             "src/blas/vector.rs", "src/blas/complex_update.rs", "src/blas/complex_rank1.rs")
    blas = (*variants("scal","swap"),"csscal","zdscal","sger","dger","cgeru","zgeru",
            "isamax","idamax","icamax","izamax","scabs1","dcabs1")
    return check_linear(__doc__,__file__,0x525056,ROUTINES,corpus,observe,171,WIDTH,
                        extra=extra,dependencies=(*variants("laswp"),"slabad","dlabad"),
                        install=("slamch","dlamch"),blas=blas,
                        scope="Complete pivots through order five, all balance jobs, both triangles and retained storage")


if __name__=="__main__":
    oracle.cli(main,"Pivot growth")
