#!/usr/bin/env python3
"""Compare real BLAS matrix updates, products and triangular solves in both precisions."""

import oracle as harness
from validate_structured_blas import SHARED, check_matrices, matrix_observer


REAL = ("ger", "symm", "syrk", "syr2k", "syr", "syr2", "spr", "spr2", "symv", "spmv", "sbmv")
ROUTINES = tuple(p + name for p in "sd" for name in SHARED + REAL)
WIDTH = harness.VECTOR_WIDTHS["real_matrix"]


def observe(r, _c, kind):
    updates = f"""    call {r}ger(m,n,alpha,x,incx,y,incy,full(:,:,2),4)
    call {r}symm(side,uplo,m,n,alpha,a,4,b,4,beta,full(:,:,3),4)
    call {r}syrk(uplo,ta,n,k,alpha,a,4,beta,full(:,:,4),4)
    call {r}syr2k(uplo,ta,n,k,alpha,a,4,b,4,beta,full(:,:,5),4)
    call {r}syr(uplo,n,alpha,x,incx,full(:,:,6),4)
    call {r}syr2(uplo,n,alpha,x,incx,y,incy,full(:,:,7),4)
    call {r}spr(uplo,n,alpha,x,incx,packed(:,1))
    call {r}spr2(uplo,n,alpha,x,incx,y,incy,packed(:,2))"""
    return matrix_observer(r, kind, r, "real", 9, updates)


def main():
    modules = ("matrix_in", "symmetric_mm", "symmetric_storage_mv", "symmetric_rank",
               "symmetric_packed_rank", "symmetric_rank2k", "triangular_packed_mv", "triangular_band_mv")
    return check_matrices(__doc__, __file__, 0x44424C41, ROUTINES, observe, WIDTH, modules)


if __name__ == "__main__":
    harness.cli(main, "Real BLAS matrices")
