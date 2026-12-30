#!/usr/bin/env python3
"""Check the integer BLAS options and guarded absolute matrix-vector products."""
from itertools import product
import random

import oracle
from validate_linear import check_linear, native_data, variants, uniform_block

ROUTINES = (*variants("la_geamv","la_gbamv","la_syamv"),"cla_heamv","zla_heamv",
            "ilaprec","ilatrans","ilauplo","iladiag","chla_transtype")
WIDTH = oracle.VECTOR_WIDTHS["amv"]
INPUTS = 111


def observe(p, scalar):
    z = scalar=="complex"
    cols = 4 if z else 3
    count = 5+cols*13
    he = f"call {p}la_heamv(uplo,n,alpha,a,6,x,incx,beta,y(1,4),incy)" if z else ""
    return f"""      integer :: m,n,kl,ku,trans,uplo,incx,incy,codes(5)
      integer,external :: ilaprec,ilatrans,ilauplo,iladiag
      character,external :: chla_transtype
      character :: flag
      real(real64) :: result({count})
      real(rp) :: alpha,beta,y(13,{cols})
      {scalar}(rp) :: data(43),a(6,5),x(13)
      m=int(v(1))
      n=int(v(2))
      kl=int(v(3))
      ku=int(v(4))
      trans=int(v(5))
      uplo=int(v(6))
      incx=int(v(7))
      incy=int(v(8))
      flag=achar(int(v(9)))
      codes=[ilatrans(flag),ilauplo(flag),iladiag(flag),ilaprec(flag),ichar(chla_transtype(int(v(10))))]
      alpha=v(11)
      beta=v(12)
      y=spread(real(v(13:25),rp),dim=2,ncopies={cols})
      data={native_data(z,26,43)}
      a=reshape(data(1:30),shape(a))
      x=data(31:43)
      call {p}la_geamv(trans,m,n,alpha,a,6,x,incx,beta,y(1,1),incy)
      call {p}la_gbamv(trans,m,n,kl,ku,alpha,a,6,x,incx,beta,y(1,2),incy)
      call {p}la_syamv(uplo,n,alpha,a,6,x,incx,beta,y(1,3),incy)
      {he}
      result=[real(codes,real64),real(y,real64)]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)
    flags = "NTcuLsDieX?"
    def row(index,trans,uplo,incx,incy,mode):
        m,n = rng.randint(1,5),rng.randint(1,5)
        kl,ku = rng.randrange(min(m,3)),rng.randrange(min(n,3))
        a = uniform_block(rng,60)
        x = uniform_block(rng,26)
        y = uniform_block(rng,13)
        alpha,beta = rng.uniform(-2.,2.),rng.uniform(-2.,2.)
        if mode == "identity":
            alpha,beta = 0.,1.
        elif mode == "structural":
            a[0::4] = [0.]*15
            a[1::4] = [0.]*15
            x = [0.]*26
            beta = 0.
        elif mode == "underflow":
            a = [2.**-80]*60
            x = [2.**-80]*26
            beta = 0.
        elif mode == "cancellation":
            m,n,kl,ku = 4,4,0,0
            a,x,y = [1.,0.]*30,[1.,0.]*13,[-4.]*13
            alpha,beta = 1.,-1.
        data = (m,n,kl,ku,trans,uplo,incx,incy,ord(flags[index%len(flags)]),110+index%5,
                alpha,beta,*y,*a,*x)
        return f"{mode}-{index}",mode,tuple(map(oracle.float_bits,data))

    i=0
    for spec in product((111,112,113),(121,122),(-2,1,3),(-3,1,2),
                        ("identity","structural","underflow","cancellation")):
        yield row(i,*spec)
        i+=1
    for j in range(random_cases):
        yield row(i+j,rng.randint(111,113),rng.randint(121,122),rng.choice((-2,1,3)),rng.choice((-3,1,2)),"random")


def main():
    return check_linear(__doc__,__file__,0x414D56,ROUTINES,corpus,observe,INPUTS,WIDTH,
                        extra=("src/lapack/amv.rs","src/lapack/lu.rs","src/dense.rs"),
                        install=("slamch","dlamch"),
                        scope="All integer selectors, signed vector pitches, exact cancellation and structural zeros")


if __name__=="__main__":
    oracle.cli(main,"Absolute matrix products")
