#!/usr/bin/env python3
"""Verify LAPACKE dense and band LU, pivots, equilibration, and subsequent solves."""

import lapacke_system as system
import oracle
from validate_linear import variants
from validate_lu_panel import BLAS

CALLS = {
    "getrf": (0,"m,n,a,7,ipiv"),
    "getrf2": (0,"m,n,a,7,ipiv"),
    "getrs": (0,"trans,n,nrhs,a,7,ipiv,b,ldb"),
    "gesv": (0,"n,nrhs,a,7,ipiv,b,ldb"),
    "gbsv": (3,"n,kl,ku,nrhs,a,7,ipiv,b,ldb"),
    "gbtrf": (3,"m,n,kl,ku,a,7,ipiv"),
    "gbtrs": (3,"trans,n,kl,ku,nrhs,a,7,ipiv,b,ldb"),
    "geequ": (0,"m,n,a,7,r,c,&row,&col,&amax"),
    "geequb": (0,"m,n,a,7,r,c,&row,&col,&amax"),
    "gbequ": (3,"m,n,kl,ku,a,7,r,c,&row,&col,&amax"),
    "gbequb": (3,"m,n,kl,ku,a,7,r,c,&row,&col,&amax"),
    "poequ": (0,"n,a,7,r,&row,&amax"),
    "poequb": (0,"n,a,7,r,&row,&amax"),
    "pbequ": (1,"uplo,n,kd,a,7,r,&row,&amax"),
    "ppequ": (2,"uplo,n,a,r,&row,&amax"),
}
ROUTINES = system.names(CALLS)


def main():
    return system.validate(__doc__, __file__, 0x474253, CALLS, ("ge","gb","pp","pb","tp"),
                           BLAS, variants("laswp","gbtf2"), factors=True, install=("slamch","dlamch"))


if __name__ == "__main__":
    oracle.cli(main, "LAPACKE LU")
