#!/usr/bin/env python3
"""Check general tridiagonal expert solves, error bounds and condition work arrays."""
from itertools import product
import random

import oracle as harness
from validate_linear import uniform_block, check_linear, expanded, native_data, variants


ROUTINES = variants("gtcon", "gtrfs", "gtsvx")
WIDTH = harness.VECTOR_WIDTHS["gt_refine"]


def observe(p, scalar):
    complex_type = scalar == "complex"
    slots = 12 if complex_type else 18
    size = 78 + 4*slots
    count = 61 + (2*size if complex_type else size)
    data = native_data(complex_type, 5, 36)
    output = expanded(complex_type, "[f,x,w]", size)
    aux = "real(rp)" if complex_type else "integer"
    con = "" if complex_type else ",aux(:,2)"

    def expert(fact, col, i):
        return (f"call {p}gtsvx('{fact}',t,n,nrhs,l,d,u,f(:,1),f(:,2),f(:,3),f(:,4),ipiv,b,6,"
                f"x(:,:,{col}),6,rcond({col}),ferr(:,{col}),berr(:,{col}),w(:,{i}),aux(:,{i}),info({i}))")

    return f"""      integer :: n,nrhs,info(4),ipiv(6)
      character :: t,norm
      real(real64) :: result({count})
      real(rp) :: rcond(3),ferr(4,3),berr(4,3)
      {aux} :: aux(6,4)
      {scalar}(rp) :: raw(36),l(6),d(6),u(6),f(6,4),x(6,3,3),b(6,3),w({slots},4)
      n=int(v(1))
      nrhs=int(v(2))
      t=achar(int(v(3)))
      norm=achar(int(v(4)))
      raw={data}
      l=raw(1:6)
      d=raw(7:12)
      u=raw(13:18)
      b=reshape(raw(19:36),shape(b))
      info=-11
      ipiv=-12
      rcond=-13
      ferr=-14
      berr=-15
      f=-16
      aux=-17
      w=-18
      x=0
      {expert("N", 1, 1)}
      if (info(1)==0 .or. info(1)==n+1) then
        call {p}gtcon(norm,n,f(:,1),f(:,2),f(:,3),f(:,4),ipiv,5._rp,rcond(2),w(:,2){con},info(2))
        call {p}gtrfs(t,n,nrhs,l,d,u,f(:,1),f(:,2),f(:,3),f(:,4),ipiv,b,6,x(:,:,2),6,ferr(:,2),berr(:,2),w(:,3),aux(:,3),info(3))
        {expert("F", 3, 4)}
      endif
      result=[real([info,ipiv],real64),real([rcond,ferr,berr],real64),real(aux,real64),{output}]""", count


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(index, n, nrhs, trans, norm, mode):
        data = uniform_block(rng, 72, -0.5, 0.5)
        for j in range(n):
            data[12+2*j] += 3.
        if mode == "singular":
            data[:2] = data[12:14] = [0., 0.]
        elif mode == "swap":
            data[:2] = [6., -1.]
        words = (n, nrhs, ord(trans), ord(norm), *data)
        return f"{mode}-{index}", mode, tuple(map(harness.float_bits, words))

    index = 0
    for (n, nrhs), trans, norm, mode in product(((0, 2), (1, 0), (2, 1), (5, 3)),
                                              "nTC", "1oI", ("regular", "swap", "singular")):
        yield row(index, n, nrhs, trans, norm, mode)
        index += 1
    for i in range(random_cases):
        yield row(index+i, rng.randint(1, 5), rng.randint(1, 3), rng.choice("nTC"), rng.choice("1oI"), "seeded")


def main():
    dependencies = (*variants("gttrf", "gttrs", "gtts2", "lagtm", "langt", "lacpy", "lassq", "lacn2"),
                    *variants("isnan", "laisnan", prefixes="sd"), "scsum1", "dzsum1", "icmax1", "izmax1",
                    "ilaenv", "iparmq", "ieeeck")
    blas = (*variants("axpy", "copy"), "isamax", "idamax", "sasum", "dasum", "dcabs1", "scabs1")
    extra = ("src/lapack/gt_refine.rs", "src/lapack/estimates.rs", "src/lapack/tridiagonal.rs",
             "src/lapack/positive_tridiagonal.rs", "src/lapack/triangle_solve.rs", "src/lapack/lu.rs",
             "src/lapack/complex_division.rs", "src/blas/vector.rs", "src/blas/complex_update.rs")
    return check_linear(__doc__, __file__, 0x47545246, ROUTINES, corpus, observe, 76, WIDTH,
                        extra=extra, dependencies=dependencies, blas=blas, install=("slamch", "dlamch"),
                        scope="N/T/C and both condition norms with new and supplied factors, including singular exits")


if __name__ == "__main__":
    harness.cli(main, "General tridiagonal refinement")
