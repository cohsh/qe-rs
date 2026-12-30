"""Common LAPACKE system fixtures. Every entry receives fresh caller storage."""

from itertools import product
import random

import lapacke
import oracle
from validate_linear import variants

CONTROLS = """
    int layout=v[0], n=v[1], m=v[2], nrhs=v[3], kd=v[4], kl=v[5], ku=v[6];
    char uplo=v[7], trans=v[8], diag=v[9];
    int middle=v[10], ldb=layout==101 ? 4 : 6;
    LAPACKE_set_nancheck(v[11]);
"""
BASE = ("ilaenv", "iparmq", "ieeeck", "xerbla", "clacgv", "zlacgv")
INPUTS = 12+2*(4*35+20)


def names(calls):
    return [p + key + level for p in lapacke.PREFIXES for key in calls for level in ("", "_work")]


def observer(p, calls, *, factors):
    blocks = []
    if not factors and p == "s":
        blocks.append("    put(LAPACKE_get_nancheck());")
    for op, (slot, args) in calls.items():
        routine = f"LAPACKE_{p}{op}"
        before = after = ""
        if factors:
            before = """
        lapack_int ipiv[5]={1,2,3,4,5};
        real r[5], c[5], row=-21, col=-23, amax=-25;
        if(n>1) ipiv[0]=n;
        for(int i=0;i<5;++i){ r[i]=-31; c[i]=-33; }"""
            after = """
        for(int i=0;i<5;++i) put(ipiv[i]);
        for(int i=0;i<5;++i) put(r[i]);
        for(int i=0;i<5;++i) put(c[i]);
        put(row); put(col); put(amax);"""
        blocks.append(f"""
    {{
        scalar a[35], b[20];{before}
        LOAD(a,{12+70*slot},35);
        LOAD(b,292,20);
        put(middle ? {routine}_work(layout,{args}) : {routine}(layout,{args}));{after}
        SAVE(a,35);
        SAVE(b,20);
    }}""")
    return "".join(blocks)


def corpus(seed, random_cases):
    rng = random.Random(seed)
    index = 0

    def row(layout, n, m, nrhs, kd, kl, ku, uplo, trans, diag, middle, mode):
        nonlocal index
        index += 1
        def pos(i,j):
            return 2*(7*i+j if layout==101 else 7*j+i)
        def panel():
            return [rng.uniform(-.15,.15) for _ in range(70)]
        a, ab, ap, gb = (panel() for _ in range(4))
        b = [rng.uniform(-2., 2.) for _ in range(40)]
        for j in range(n):
            # Use the same diagonal in all four storage schemes. Distinct
            # off-diagonals avoid accidentally accepting a transposed input.
            d = rng.uniform(3., 4.)
            if mode == "indefinite" and j == n//2:
                d = -d
            if mode == "nan-a" and j == 0:
                d = float("nan")
            packed = (j+1)*(j+2)//2-1 if (layout==102)==(uplo=="U") else j*(2*n-j+1)//2
            for values, offset in ((a,pos(j,j)), (ab,pos(kd if uplo=="U" else 0,j)),
                                   (ap,2*packed), (gb,pos(kl+ku,j))):
                values[offset:offset+2] = [d,0.]
            if mode == "pivot" and j+1<n:
                a[pos(j+1,j)] = 7.
                if kl:
                    gb[pos(kl+ku+1,j)] = 7.
        if mode == "nan-b":
            b[0] = float("nan")
        values = (layout,n,m,nrhs,kd,kl,ku,ord(uplo),ord(trans),ord(diag),
                  middle,int(mode!="disabled"),*a,*ab,*ap,*gb,*b)
        return f"{mode}-{index}", mode, tuple(map(oracle.float_bits,values))

    for layout,n,uplo,diag,middle in product((101,102),range(6),"Ul","nU",range(2)):
        yield row(layout,n,5-n,n%4,n//2,1,1,uplo,"NtC"[n%3],diag,middle,"shape")
    for layout,uplo,mode in product((101,102),"Ul",("indefinite","nan-a","nan-b","disabled","pivot")):
        yield row(layout,5,5,3,3,1,1,uplo,"N","N",0,mode)
    for _ in range(random_cases):
        n = rng.randrange(1,6)
        yield row(rng.choice((101,102)),n,rng.randrange(1,6),rng.randrange(1,4),rng.randrange(n),
                  rng.randrange(2),rng.randrange(2),rng.choice("Ul"),rng.choice("NtC"),
                  rng.choice("nU"),rng.randrange(2),"random")


def validate(doc, file, seed, calls, formats, blas, deps, *, factors=False, install=()):
    entry = names(calls)
    utils = [p + key + suffix for p in lapacke.PREFIXES for key in formats
             for suffix in ("_trans", "_nancheck")]
    core = variants(*calls, prefixes=lapacke.PREFIXES)
    routines = entry if factors else [*entry, "get_nancheck", "set_nancheck"]
    return lapacke.check(doc, file, seed, routines, corpus, INPUTS, CONTROLS,
                         lambda p: observer(p, calls, factors=factors),
                         utils=("xerbla", *variants("_nancheck"), *utils), entry=("nancheck", *entry),
                         blas=blas, deps=(*BASE, *core, *deps), install=install,
                         helpers=("tools/lapacke_system.py", "tools/validate_linear.py",
                                  *(("tools/validate_lu_panel.py",) if factors else ())),
                         probe_sources=("tools/lapacke_cases.rs",))
