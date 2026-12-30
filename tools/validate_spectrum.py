#!/usr/bin/env python3
"""Check LAPACK tridiagonal Sturm counts, rank intervals, separation and merge trees."""

from itertools import product
import random

import oracle
from validate_linear import variants, uniform_block
from validate_norms import check_norms, norm_driver

ROUTINES = variants("lamrg","lasdt","lasrt","disna","larra","larrr","larrc","larrk",prefixes="sd")
WIDTH = oracle.VECTOR_WIDTHS["spectrum"]
INPUTS = 70


def observe(r, c, kind):
    return f"""
  subroutine observe_{r}(v,out)
    integer, parameter :: rp={kind}
    real(real64),intent(in) :: v({INPUTS})
    real(real64),intent(out) :: out({WIDTH//2})
    integer :: n,iw,m1,inc1,inc2,length,msub,count,info(6),isplit(6),idx(6)
    integer :: node(15),nl(15),nr(15),nsplit,lc,rc,eig,lvl,nd
    character :: jobt,job,dir
    real(rp) :: limits(8),d(6),e(6),e2(6),a(6),sd(6),sep(6),sorted(27),w,we
    n=int(v(1))
    iw=int(v(2))
    jobt=achar(int(v(3)))
    job=achar(int(v(4)))
    dir=achar(int(v(5)))
    m1=int(v(6))
    inc1=int(v(7))
    inc2=int(v(8))
    length=int(v(9))
    msub=int(v(10))
    count=int(v(11))
    limits=v(12:19)
    d=v(20:25)
    e=v(26:31)
    e2=e*e
    sd=v(32:37)
    sorted=v(38:64)
    a=v(65:70)
    node=-11
    nl=-12
    nr=-13
    isplit=-14
    idx=-15
    sep=-16
    nsplit=-17
    lc=-18
    rc=-19
    eig=-20
    w=-21
    we=-22
    call {r}lamrg(m1,n-m1,a,inc1,inc2,idx)
    call {r}lasdt(length,lvl,nd,node,nl,nr,msub)
    call {r}lasrt(dir,count,sorted,info(1))
    call {r}disna(job,n+merge(1,0,job=='L'),n+merge(1,0,job=='R'),sd,sep,info(2))
    call {r}larrr(n,d,e,info(3))
    call {r}larrc(jobt,n,limits(5),limits(6),d,e,limits(3),eig,lc,rc,info(4))
    call {r}larrk(n,iw,limits(7),limits(8),d,e2,limits(3),limits(4),w,we,info(5))
    call {r}larra(n,d,e,e2,limits(1),limits(2),nsplit,isplit,info(6))
    out=[real([info,idx,isplit,node,nl,nr,nsplit,lc,rc,eig,lvl,nd],real64),real([sorted,sep,e,e2,w,we],real64)]
  end subroutine
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(i, n, jobt, job, direction, split, mode):
        n1 = rng.randint(0,n)
        inc1, inc2 = rng.choice([-1,1]), rng.choice([-1,1])
        lhs = sorted(rng.choices(range(5),k=n1),reverse=inc1<0)
        rhs = sorted(rng.choices(range(5),k=n-n1),reverse=inc2<0)
        msub = rng.randrange(3,7)
        tree = rng.randrange(msub+1,16*(msub+1))
        count = (0,1,20,21,22,27)[i%6]
        order = [rng.choice((-0.,0.,-1.,1.,2.,.5)) for _ in range(27)]
        d = uniform_block(rng,6,-2.,2.)
        e = uniform_block(rng,6,-.5,.5)
        if mode == "split":
            d = [0.,-1.,1.,2.,-2.,3.]
            e = [0.,.125,-.125,1.e-20,0.,.5]
        elif mode == "diagonal":
            d = [1.]*6
            e = [0.]*6
        sd = sorted(rng.choices(range(9),k=6),reverse=direction=="d")
        limits = (split,4.,2.**-90,2.**-19,-.625,.875,-4.,4.)
        words = (n, rng.randint(1,max(n,1)), ord(jobt), ord(job), ord(direction), n1, inc1, inc2,
                 tree,msub,count,*limits,*d,*e,*sd,*order,*lhs,*rhs,*([-8.]*(6-n)))
        return f"{mode}-{i}", mode, tuple(map(oracle.float_bits,words))

    index = 0
    for spec in product((0,1,3,6),"Tl","ELR","Id",(-.0625,.125),("split","diagonal")):
        yield row(index,*spec)
        index += 1
    for i in range(random_cases):
        yield row(index+i,rng.randint(1,6),rng.choice("Tl"),rng.choice("ELR"),rng.choice("Id"),
                  rng.uniform(-.1,.1),"random")


def main():
    return check_norms(__doc__,__file__,0x53564A,ROUTINES,corpus,norm_driver(observe,INPUTS,WIDTH),
                       extra=("src/lapack/spectrum.rs","src/lapack/linear.rs","src/lapack/lu.rs"),
                       dependencies=("xerbla",),install=("slamch","dlamch"),helpers=("tools/validate_linear.py",),
                       scope="Real tridiagonals through order six, merge trees to 15 nodes, both sorting branches")


if __name__=="__main__":
    oracle.cli(main,"Spectral auxiliaries")
