#!/usr/bin/env python3
"""Compare double precision BLAS matrix updates, products and triangular solves."""

import oracle as harness
from validate_structured_blas import INITIALIZE, check_matrices, matrix_header, matrix_samples


# Storage order is nine full matrices, two packed arrays and ten vectors.
ROUTINES = ("dgemm", "dger", "dsymm", "dsyrk", "dsyr2k", "dsyr", "dsyr2", "dtrmm", "dtrsm",
            "dspr", "dspr2", "dgemv", "dsymv", "dspmv", "dsbmv",
            "dtrmv", "dtrsv", "dtpmv", "dtpsv", "dtbmv", "dtbsv")
WIDTH = harness.VECTOR_WIDTHS["real_matrix"]
DRIVER = f"""{matrix_header("real_matrix", 60, "real", "diag", ",vectors(6,10)")}
    diag = achar(int(v(8)))
    incx = int(v(9))
    incy = int(v(10))
    z = v(11:60)
{INITIALIZE}
    vectors(:,1:4) = spread(y,dim=2,ncopies=4)
    vectors(:,5:10) = spread(x,dim=2,ncopies=6)
    call dgemm(ta,tb,m,n,k,alpha,a,4,b,4,beta,full(:,:,1),4)
    call dger(m,n,alpha,x,incx,y,incy,full(:,:,2),4)
    call dsymm(side,uplo,m,n,alpha,a,4,b,4,beta,full(:,:,3),4)
    call dsyrk(uplo,ta,n,k,alpha,a,4,beta,full(:,:,4),4)
    call dsyr2k(uplo,ta,n,k,alpha,a,4,b,4,beta,full(:,:,5),4)
    call dsyr(uplo,n,alpha,x,incx,full(:,:,6),4)
    call dsyr2(uplo,n,alpha,x,incx,y,incy,full(:,:,7),4)
    call dtrmm(side,uplo,ta,diag,m,n,alpha,a,4,full(:,:,8),4)
    call dtrsm(side,uplo,ta,diag,m,n,alpha,a,4,full(:,:,9),4)
    call dspr(uplo,n,alpha,x,incx,packed(:,1))
    call dspr2(uplo,n,alpha,x,incx,y,incy,packed(:,2))
    call dgemv(ta,m,n,alpha,a,4,x,incx,beta,vectors(:,1),incy)
    call dsymv(uplo,n,alpha,a,4,x,incx,beta,vectors(:,2),incy)
    call dspmv(uplo,n,alpha,a(1,1),x,incx,beta,vectors(:,3),incy)
    call dsbmv(uplo,n,k,alpha,a,4,x,incx,beta,vectors(:,4),incy)
    call dtrmv(uplo,ta,diag,n,a,4,vectors(:,5),incx)
    call dtrsv(uplo,ta,diag,n,a,4,vectors(:,6),incx)
    call dtpmv(uplo,ta,diag,n,a(1,1),vectors(:,7),incx)
    call dtpsv(uplo,ta,diag,n,a(1,1),vectors(:,8),incx)
    call dtbmv(uplo,ta,diag,n,k,a,4,vectors(:,9),incx)
    call dtbsv(uplo,ta,diag,n,k,a,4,vectors(:,10),incx)
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer([full,packed,vectors],bits,{WIDTH})
  end do
end program real_matrix
"""


def corpus(seed, random_cases):
    for label, index, controls, increments, values in matrix_samples(seed, random_cases):
        # Take real components before encoding. Each layout reinterprets A,
        # so every entry must be safe as a divisor for a nonunit diagonal.
        real = values[::2]
        if 0.0 in real[2:14]:
            raise ValueError("zero in triangular solve input")
        for diag in "nU":
            row = (*controls, ord(diag), *increments, *real)
            yield f"{label}-{index}-{diag}", label, tuple(map(harness.float_bits, row))


def main():
    modules = ("matrix_in", "symmetric_mm", "symmetric_mv", "symmetric_storage_mv",
               "symmetric_rank", "symmetric_packed_rank", "symmetric_rankk", "symmetric_rank2k",
               "triangular", "complex_triangular_mv", "triangular_solve_mv", "triangular_packed_mv",
               "triangular_packed_solve_mv", "triangular_band_mv", "triangular_band_solve_mv")
    return check_matrices(__doc__, __file__, 0x44424C41, ROUTINES, corpus, DRIVER, modules)


if __name__ == "__main__":
    harness.cli(main, "Real BLAS matrices")
