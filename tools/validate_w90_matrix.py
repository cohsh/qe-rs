#!/usr/bin/env python3
"""Compare small adjugates, signed vector matches and complex matrix operations with pinned Wannier90."""
import math
import random

import oracle as harness
from validate_w90_utility import check_utility


WIDTH = harness.VECTOR_WIDTHS["w90_matrix"]
DRIVER = f"""program matrix_utilities
  use iso_fortran_env, only: int64, input_unit, output_unit, iostat_end
  use w90_constants, only: dp
  use w90_utility, only: utility_inv2, utility_inv3, utility_compar, utility_zdotu, &
       utility_matmul_diag, utility_commutator_diag, utility_re_tr, utility_im_tr, &
       utility_re_tr_prod, utility_im_tr_prod
  implicit none
  integer :: status, ifpos, ifneg, m, n
  integer(int64) :: bits(53)
  real(dp) :: v(53), a(3,3), b(3,3), b2(2,2), det, det2, results({WIDTH})
  complex(dp) :: mat1(3,3), mat2(3,3), z, diag(3), comm(3)
  do
    read(input_unit, '(53(Z16,1X))', iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid matrix record'
    v = transfer(bits,v)
    a = transpose(reshape(v(1:9),shape(a)))
    call utility_inv3(a,b,det)
    call utility_inv2(a(1:2,1:2),b2,det2)
    call utility_compar(v(10:12),v(13:15),ifpos,ifneg)
    mat1 = reshape(cmplx(v(16:32:2),v(17:33:2),kind=dp),shape(mat1))
    mat2 = reshape(cmplx(v(34:50:2),v(35:51:2),kind=dp),shape(mat2))
    z = utility_zdotu(mat1(:,1),mat2(:,2))
    diag = utility_matmul_diag(mat1,mat2,3)
    comm = utility_commutator_diag(mat1,mat2,3)
    m = int(v(52))
    n = int(v(53))
    results = [transpose(b),det,transpose(b2),det2,real(ifpos,dp),real(ifneg,dp), &
               transfer([z,diag,comm],v,14), utility_re_tr(mat1), utility_im_tr(mat1), &
               utility_re_tr_prod(mat1(:,:m),mat2(:,:n)), utility_im_tr_prod(mat1(:,:m),mat2(:,:n))]
    write(output_unit, '({WIDTH}(Z16.16,1X))') transfer(results,bits,{WIDTH})
  end do
end program matrix_utilities
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    matrices = [
        ("singular", (1, 2, 3, 2, 4, 6, -0.0, 0, 1)),
        ("skew", (1, 2, 3, 0, 1, 4, 5, 6, 0)),
        ("cancellation", (0.1, 0.2, 0.3, 0, 0.3, 1.2, 3.5, 4.2, 0)),
    ]
    vectors = [(0.0, -0.0), (1.0, 1.0), (1.0, -1.0)]
    for edge in (math.nextafter(1e-4, 0.0), 1e-4, math.nextafter(1e-4, math.inf)):
        vectors.extend(((edge, 0.0), (0.0, -edge)))
    for i in range(len(matrices) * len(vectors) + random_cases):
        if i < len(matrices) * len(vectors):
            category, a = matrices[i // len(vectors)]
            x, y = vectors[i % len(vectors)]
            pair = (x, 0.0, 0.0, y, 0.0, -0.0)
        else:
            category = "random"
            a = [rng.uniform(-3.0, 3.0) for _ in range(9)]
            left = [rng.uniform(-1.0, 1.0) for _ in range(3)]
            sign = rng.choice((-1, 1))
            pair = [*left, *(sign * x + rng.uniform(-1e-4, 1e-4) for x in left)]
        values = [*a, *pair, *(rng.uniform(-8.0, 8.0) for _ in range(36)), i % 4, (i // 4) % 4]
        yield f"{category}-{i}", category, tuple(map(harness.float_bits, values))


def main():
    files = ("src/w90_matrix.rs", "src/precision.rs", "src/blas/complex_dot.rs", "src/blas/access.rs",
             "src/fortran/array.rs", "tools/w90_matrix_probe.rs")
    return check_utility(__doc__, __file__, 0x574D4154, 256, corpus, DRIVER, files,
                         "Exact binary64 outputs and vector comparison flags, including signed zero",
                         "Serial finite matrices, singular adjugates and zero to three columns for product traces")


if __name__ == "__main__":
    harness.cli(main, "Wannier90 matrix utilities")
