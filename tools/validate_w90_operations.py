#!/usr/bin/env python3
"""Compare Wannier90 products, rotations and smearing with the pinned utility module and reference BLAS."""
from itertools import product
import math
import random

import oracle as harness
from validate_w90_utility import check_utility

WIDTH = harness.VECTOR_WIDTHS["w90_operations"]
DRIVER = f"""program wannier_operations
  use iso_fortran_env, only: int64, input_unit, output_unit, iostat_end
  use w90_constants, only: dp
  use w90_utility, only: utility_zgemm, utility_zgemm_new, utility_zgemmm, utility_rotate, &
      utility_rotate_new, utility_rotate_diag, utility_wgauss, utility_w0gauss, utility_w0gauss_vec
  implicit none
  integer(int64) :: bits(62)
  integer :: status,n,ma,mb
  character :: ta,tb,tc
  real(dp) :: v(62),x,eigval(3),out({WIDTH})
  complex(dp) :: z(27),a(3,3),b(3,3),c(3,3),square(3,3),rect(2,2),prod1(3,3),prod2(3,3)
  complex(dp) :: rotated(3,3),direct(3,3),reverse(3,3),diag(3)
  complex(dp), allocatable :: left(:,:),right(:,:)
  do
    read(input_unit,'(62(Z16,1X))',iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid operation record'
    v = transfer(bits,v)
    z = cmplx(v(1:53:2),v(2:54:2),kind=dp)
    a = reshape(z(1:9),shape(a))
    b = reshape(z(10:18),shape(b))
    c = reshape(z(19:27),shape(c))
    eigval = v(55:57)
    ta = achar(int(v(58)))
    tb = achar(int(v(59)))
    tc = achar(int(v(60)))
    x = v(61)
    n = int(v(62))
    call utility_zgemm(square,a,ta,b,tb,3)
    ma = merge(2,3,ta == 'N')
    mb = merge(3,2,tb == 'N')
    left = reshape(z(1:6),[ma,5-ma])
    right = reshape(z(10:15),[mb,5-mb])
    if (ta == 'N' .and. tb == 'N') then
      call utility_zgemm_new(left,right,rect)
    else
      call utility_zgemm_new(left,right,rect,ta,tb)
    end if
    call utility_zgemmm(right,tb,left,ta,c,tc,prod1,eigval(:2),prod2)
    rotated = utility_rotate(a,b,3)
    direct = a
    reverse = a
    call utility_rotate_new(direct,b,3)
    call utility_rotate_new(reverse,b,3,reverse=.true.)
    diag = utility_rotate_diag(a,b,3)
    out(1:122) = transfer([square,rect,prod1,prod2,rotated,direct,reverse,diag],v,122)
    out(123) = utility_wgauss(x,n)
    out(124) = utility_w0gauss(x,n)
    out(125:127) = utility_w0gauss_vec(eigval,0)
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer(out,bits,{WIDTH})
  end do
end program wannier_operations
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    modes = list(product("NTC", repeat=3))
    orders = (-99, -1, *range(11))
    shift = 1.0 / math.sqrt(2.0)
    intervals = [0.0, 0.47, 4.0, 6.0, 26.0, 36.0, 200.0, math.sqrt(200.0)]
    points = [sign * edge for sign in (-1, 1) for edge in intervals]
    points.extend(shift + sign * edge for sign in (-1, 1) for edge in intervals[1:4])
    near = [y for x in points for y in (math.nextafter(x, -math.inf), x, math.nextafter(x, math.inf))]
    fixed = list(product(near, orders))
    for i in range(len(fixed) + random_cases):
        if i < len(fixed):
            label = "threshold"
            x, n = fixed[i]
        else:
            label = "random"
            x, n = rng.uniform(-10, 10), rng.choice(orders)
        values = [rng.uniform(-3.0, 3.0) for _ in range(57)]
        values[56] = x
        flags = modes[i % len(modes)]
        record = (*values, *map(ord, flags), x, n)
        yield f"{label}-{i}", label, tuple(map(harness.float_bits, record))


def main():
    files = ("src/w90_operations.rs", "src/w90_matrix.rs", "src/smearing.rs", "src/precision.rs",
             "src/blas.rs", "src/blas/matrix.rs", "src/blas/access.rs", "src/blas/complex_dot.rs",
             "src/blas/complex_matrix.rs", "src/fortran/array.rs", "tools/w90_operations_probe.rs")
    return check_utility(__doc__, __file__, 0x57394F50, 192, corpus, DRIVER, files,
                         "Exact binary64 words for all real and complex outputs",
                         "Serial square and rectangular products, both rotation directions and supported smearing orders",
                         diagnose_vectorization=True, lapack=("BLAS/SRC/lsame.f", "SRC/xerbla.f", "BLAS/SRC/zgemm.f"))


if __name__ == "__main__":
    harness.cli(main, "Wannier90 matrix operations and smearing")
