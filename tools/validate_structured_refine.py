#!/usr/bin/env python3
"""Compare full, packed and band refinement with original LAPACK factors and solves."""
from itertools import product
import random

import oracle as harness
from validate_indefinite import dependencies_for_factors, pack_triangle
from validate_linear import check_linear, expanded, native_data, variants


def symmetric(*names):
    return (*variants(*("sy"+s for s in names), *("sp"+s for s in names), prefixes="sd"),
            *variants(*("he"+s for s in names), *("hp"+s for s in names), prefixes="cz"))


ROUTINES = (*symmetric("con", "rfs", "svx"), *variants("porfs", "pprfs", "pbrfs"))
WIDTH = harness.VECTOR_WIDTHS["structured_refine"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    dense = p + ("he" if complex_type else "sy")
    packed = p + ("hp" if complex_type else "sp")
    aux = "real(rp)" if complex_type else "integer"
    slots = 9 if complex_type else 13
    size = 167 + 12*slots
    count = 160 + (2*size if complex_type else size)
    data = native_data(complex_type, 5, 151)
    output = expanded(complex_type, "[af,apf,x,work]", size)
    first = "" if complex_type else ",extra(:,4)"
    second = "" if complex_type else ",extra(:,8)"

    def driver(fact, index, column):
        full = index < 6
        op = dense if full else packed
        arg = "a,5,af,5,piv(:,1)" if full else "ap,apf,piv(:,2)"
        size_arg = ("-1," if index == 1 else f"{slots},") if full else ""
        cond = column if full else column+1
        return (f"call {op}svx('{fact}',u,n,nrhs,{arg},b,5,x(:,:,{column}),5,rc({cond}),"
                f"ferr(:,{column}),berr(:,{column}),work(:,{index}),{size_arg}extra(:,{index}),info({index}))")

    return f"""      integer :: n,nrhs,kd,piv(5,2),info(12)
      character :: u
      {aux} :: extra(5,12)
      real(real64) :: result({count})
      real(rp) :: rc(6),ferr(4,9),berr(4,9)
      {scalar}(rp) :: raw(151),a(5,4),ap(12),af(5,4),apf(12),b(5,3),x(5,3,9),work({slots},12)
      {scalar}(rp) :: pos(5,4),pf(5,4),pp(12),ppf(12),band(5,4),bf(5,4)
      n=int(v(1))
      nrhs=int(v(2))
      kd=int(v(3))
      u=achar(int(v(4)))
      raw={data}
      a=reshape(raw(1:20),shape(a))
      ap=raw(21:32)
      b=reshape(raw(33:47),shape(b))
      pos=reshape(raw(48:67),shape(pos))
      pf=reshape(raw(68:87),shape(pf))
      pp=raw(88:99)
      ppf=raw(100:111)
      band=reshape(raw(112:131),shape(band))
      bf=reshape(raw(132:151),shape(bf))
      info=-11
      piv=-12
      rc=-13
      ferr=-14
      berr=-15
      work=-16
      extra=-17
      af=-18
      apf=-19
      x=0
      {driver("N", 1, 1)}
      {driver("N", 2, 1)}
      if (info(2)==0.or.info(2)==n+1) then
        {driver("F", 3, 2)}
        call {dense}rfs(u,n,nrhs,a,5,af,5,piv(:,1),b,5,x(:,:,3),5,ferr(:,3),berr(:,3),work(:,5),extra(:,5),info(5))
      endif
      call {dense}con(u,n,af,5,piv(:,1),8._rp,rc(3),work(:,4){first},info(4))
      {driver("N", 6, 4)}
      if (info(6)==0.or.info(6)==n+1) then
        {driver("F", 7, 5)}
        call {packed}rfs(u,n,nrhs,ap,apf,piv(:,2),b,5,x(:,:,6),5,ferr(:,6),berr(:,6),work(:,9),extra(:,9),info(9))
      endif
      call {packed}con(u,n,apf,piv(:,2),8._rp,rc(4),work(:,8){second},info(8))
      call {p}porfs(u,n,nrhs,pos,5,pf,5,b,5,x(:,:,7),5,ferr(:,7),berr(:,7),work(:,10),extra(:,10),info(10))
      call {p}pprfs(u,n,nrhs,pp,ppf,b,5,x(:,:,8),5,ferr(:,8),berr(:,8),work(:,11),extra(:,11),info(11))
      call {p}pbrfs(u,n,kd,nrhs,band,5,bf,5,b,5,x(:,:,9),5,ferr(:,9),berr(:,9),work(:,12),extra(:,12),info(12))
      result=[real([info,piv],real64),real([rc,ferr,berr],real64),real(extra,real64),{output}]""", count


def positive(n, kd, part):
    # The factors are bidiagonal with exact binary entries.
    a, f, band, bf = ([0.] * 40 for _ in range(4))
    du = 0.125 if kd else 0.
    for j in range(n):
        d = 2. + j/4.
        value = d*d + (du*du if j else 0.)
        diag = 2*(j + 5*j)
        diagonal = 2*((kd if part == "U" else 0) + 5*j)
        a[diag] = band[diagonal] = value
        f[diag] = bf[diagonal] = d
        if j+1 < n and kd:
            i, k = (j, j+1) if part == "U" else (j+1, j)
            index = 2*(i+5*k)
            pos = 2*((kd if part == "U" else 0)+i-k+5*k)
            a[index] = band[pos] = du*d
            f[index] = bf[pos] = du
    return (*a, *f, *pack_triangle(a, n, 5, part), *pack_triangle(f, n, 5, part), *band, *bf)


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, nrhs, kd, part, mode):
        a = [rng.uniform(-1., 1.) for _ in range(40)]
        for j in range(n):
            a[12*j] += 4. if j % 2 else -4.
        if mode == "paired":
            for j in range(n):
                a[12*j] = 0.
        if mode == "singular":
            a[:] = [0.] * 40
        b = [rng.uniform(-1., 1.) for _ in range(30)]
        words = (n, nrhs, kd, ord(part), *a, *pack_triangle(a, n, 5, part), *b, *positive(n, kd, part))
        return f"{mode}-{index}", mode, tuple(map(harness.float_bits, words))

    index = 0
    for n, part, mode in product(range(5), "Ul", ("regular", "paired", "singular")):
        yield row(index, n, index % 4, index % 3, part, mode)
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 4), rng.randint(1, 3), rng.randrange(4), rng.choice("Ul"), "seeded")


def main():
    base, deps, files = dependencies_for_factors()
    blas = (*base, *variants("axpy", "trsm", "tpsv", "tbsv"),
            *variants("asum", "sbmv", prefixes="sd"), *variants("hbmv", prefixes="cz"))
    dependencies = (*deps, *symmetric("trf", "trs"), *variants("lacpy", "lassq", "lacn2", "potrs", "pptrs", "pbtrs"),
                    *variants("sytf2", "lansy", "lansp", "combssq", prefixes="sd"),
                    *variants("hetf2", "lanhe", "lanhp", prefixes="cz"), "scsum1", "dzsum1", "icmax1", "izmax1")
    extra = (*files, *(f"src/lapack/{name}.rs" for name in
              ("structured_refine", "positive_tridiagonal", "gt_refine", "estimates", "lu")),
             "src/blas/triangular.rs", "src/blas/complex_triangular_mv.rs")
    return check_linear(__doc__, __file__, 0x53595658, ROUTINES, corpus, observe, 306, WIDTH,
                        extra=extra, dependencies=dependencies, blas=blas, install=("slamch", "dlamch"),
                        helpers=("tools/validate_indefinite.py",),
                        scope="Dense and packed indefinite estimates and solves through order four, positive band factors")


if __name__ == "__main__":
    harness.cli(main, "LAPACK structured refinement")
