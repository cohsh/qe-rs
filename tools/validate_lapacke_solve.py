#!/usr/bin/env python3
"""Cross-check LAPACKE high and middle positive-definite and triangular solves."""

import lapacke_system as system
import oracle
from validate_linear import variants

CALLS = {
    "potrf": (0,"uplo,n,a,7"),
    "potrf2": (0,"uplo,n,a,7"),
    "potri": (0,"uplo,n,a,7"),
    "potrs": (0,"uplo,n,nrhs,a,7,b,ldb"),
    "posv": (0,"uplo,n,nrhs,a,7,b,ldb"),
    "pptrf": (2,"uplo,n,a"),
    "pptri": (2,"uplo,n,a"),
    "pptrs": (2,"uplo,n,nrhs,a,b,ldb"),
    "ppsv": (2,"uplo,n,nrhs,a,b,ldb"),
    "pbtrf": (1,"uplo,n,kd,a,7"),
    "pbtrs": (1,"uplo,n,kd,nrhs,a,7,b,ldb"),
    "pbsv": (1,"uplo,n,kd,nrhs,a,7,b,ldb"),
    "lauum": (0,"uplo,n,a,7"),
    "trtri": (0,"uplo,diag,n,a,7"),
    "tptri": (2,"uplo,diag,n,a"),
    "trtrs": (0,"uplo,trans,diag,n,nrhs,a,7,b,ldb"),
    "tptrs": (2,"uplo,trans,diag,n,nrhs,a,b,ldb"),
    "tbtrs": (1,"uplo,trans,diag,n,kd,nrhs,a,7,b,ldb"),
}
ROUTINES = [*system.names(CALLS), "get_nancheck", "set_nancheck"]


def main():
    blas = (*variants("gemv","gemm","trmm","trmv","trsm","tpmv","tpsv","tbsv","scal"),
            *variants("syr","syrk","dot","spr",prefixes="sd"),
            *variants("her","herk","dotc","hpr",prefixes="cz"), "csscal","zdscal")
    deps = (*variants("trti2","lauu2","pbtf2","potf2"),*variants("isnan","laisnan",prefixes="sd"))
    return system.validate(__doc__, __file__, 0x504F53, CALLS, ("po","pp","pb","sy","tr","tp","tb","ge","gb"),
                           blas, deps)


if __name__ == "__main__":
    oracle.cli(main, "LAPACKE solves")
