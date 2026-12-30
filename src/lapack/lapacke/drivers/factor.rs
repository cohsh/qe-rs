// LAPACKE, external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 2014, 2015 Intel Corp.
// All rights reserved. See licenses/lapacke-LICENSE.txt.
// Rust translation, 2026-12-30.

use super::*;
use crate::lapack::{band_lu, equilibration, factor_ops, lu};

bindings! {
    fn LAPACKE_sgetrf, fn LAPACKE_sgetrf_work => SGETRF "lapacke_sgetrf"
    fn LAPACKE_cgetrf, fn LAPACKE_cgetrf_work => CGETRF "lapacke_cgetrf"
    fn LAPACKE_dgetrf, fn LAPACKE_dgetrf_work => DGETRF "lapacke_dgetrf"
    fn LAPACKE_zgetrf, fn LAPACKE_zgetrf_work => ZGETRF "lapacke_zgetrf"
    (matrix_layout,m,n,a:out,lda,ipiv:pivots) {
        "getrf", lu, [(4,out,a,a_t,[lda],General(m,n))]
    }
}

bindings! {
    fn LAPACKE_sgetrf2, fn LAPACKE_sgetrf2_work => SGETRF2 "lapacke_sgetrf2"
    fn LAPACKE_cgetrf2, fn LAPACKE_cgetrf2_work => CGETRF2 "lapacke_cgetrf2"
    fn LAPACKE_dgetrf2, fn LAPACKE_dgetrf2_work => DGETRF2 "lapacke_dgetrf2"
    fn LAPACKE_zgetrf2, fn LAPACKE_zgetrf2_work => ZGETRF2 "lapacke_zgetrf2"
    (matrix_layout,m,n,a:out,lda,ipiv:pivots) {
        "getrf2", lu, [(4,out,a,a_t,[lda],General(m,n))]
    }
}

bindings! {
    fn LAPACKE_sgetrs, fn LAPACKE_sgetrs_work => SGETRS "lapacke_sgetrs"
    fn LAPACKE_cgetrs, fn LAPACKE_cgetrs_work => CGETRS "lapacke_cgetrs"
    fn LAPACKE_dgetrs, fn LAPACKE_dgetrs_work => DGETRS "lapacke_dgetrs"
    fn LAPACKE_zgetrs, fn LAPACKE_zgetrs_work => ZGETRS "lapacke_zgetrs"
    (matrix_layout,trans:ch,n,nrhs,a:read,lda,ipiv:indices,b:out,ldb) {
        "getrs", factor_ops, [(5,read,a,a_t,[lda],General(n,n)), rhs(8,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_sgesv, fn LAPACKE_sgesv_work => SGESV "lapacke_sgesv"
    fn LAPACKE_cgesv, fn LAPACKE_cgesv_work => CGESV "lapacke_cgesv"
    fn LAPACKE_dgesv, fn LAPACKE_dgesv_work => DGESV "lapacke_dgesv"
    fn LAPACKE_zgesv, fn LAPACKE_zgesv_work => ZGESV "lapacke_zgesv"
    (matrix_layout,n,nrhs,a:out,lda,ipiv:pivots,b:out,ldb) {
        "gesv", lu, [(4,out,a,a_t,[lda],General(n,n)), rhs(7,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_sgbsv, fn LAPACKE_sgbsv_work => SGBSV "lapacke_sgbsv"
    fn LAPACKE_cgbsv, fn LAPACKE_cgbsv_work => CGBSV "lapacke_cgbsv"
    fn LAPACKE_dgbsv, fn LAPACKE_dgbsv_work => DGBSV "lapacke_dgbsv"
    fn LAPACKE_zgbsv, fn LAPACKE_zgbsv_work => ZGBSV "lapacke_zgbsv"
    (matrix_layout,n,kl,ku,nrhs,ab:out,ldab,ipiv:pivots,b:out,ldb) {
        "gbsv", band_lu, [(6,out,ab,ab_t,[ldab],Band(n,n,kl,band_fill(kl,ku)?)), rhs(9,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_sgbtrf, fn LAPACKE_sgbtrf_work => SGBTRF "lapacke_sgbtrf"
    fn LAPACKE_cgbtrf, fn LAPACKE_cgbtrf_work => CGBTRF "lapacke_cgbtrf"
    fn LAPACKE_dgbtrf, fn LAPACKE_dgbtrf_work => DGBTRF "lapacke_dgbtrf"
    fn LAPACKE_zgbtrf, fn LAPACKE_zgbtrf_work => ZGBTRF "lapacke_zgbtrf"
    (matrix_layout,m,n,kl,ku,ab:out,ldab,ipiv:pivots) {
        "gbtrf", band_lu, [(6,out,ab,ab_t,[ldab],Band(m,n,kl,band_fill(kl,ku)?))]
    }
}

bindings! {
    fn LAPACKE_sgbtrs, fn LAPACKE_sgbtrs_work => SGBTRS "lapacke_sgbtrs"
    fn LAPACKE_cgbtrs, fn LAPACKE_cgbtrs_work => CGBTRS "lapacke_cgbtrs"
    fn LAPACKE_dgbtrs, fn LAPACKE_dgbtrs_work => DGBTRS "lapacke_dgbtrs"
    fn LAPACKE_zgbtrs, fn LAPACKE_zgbtrs_work => ZGBTRS "lapacke_zgbtrs"
    (matrix_layout,trans:ch,n,kl,ku,nrhs,ab:read,ldab,ipiv:indices,b:out,ldb) {
        "gbtrs", band_lu, [(7,read,ab,ab_t,[ldab],Band(n,n,kl,band_fill(kl,ku)?)), rhs(10,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_sgeequ, fn LAPACKE_sgeequ_work => SGEEQU "lapacke_sgeequ"
    fn LAPACKE_cgeequ, fn LAPACKE_cgeequ_work => CGEEQU "lapacke_cgeequ"
    fn LAPACKE_dgeequ, fn LAPACKE_dgeequ_work => DGEEQU "lapacke_dgeequ"
    fn LAPACKE_zgeequ, fn LAPACKE_zgeequ_work => ZGEEQU "lapacke_zgeequ"
    (matrix_layout,m,n,a:read,lda,r:scales,c:scales,rowcnd:value,colcnd:value,amax:value) {
        "geequ", equilibration, [(4,read,a,a_t,[lda],General(m,n))]
    }
}

bindings! {
    fn LAPACKE_sgeequb, fn LAPACKE_sgeequb_work => SGEEQUB "lapacke_sgeequb"
    fn LAPACKE_cgeequb, fn LAPACKE_cgeequb_work => CGEEQUB "lapacke_cgeequb"
    fn LAPACKE_dgeequb, fn LAPACKE_dgeequb_work => DGEEQUB "lapacke_dgeequb"
    fn LAPACKE_zgeequb, fn LAPACKE_zgeequb_work => ZGEEQUB "lapacke_zgeequb"
    (matrix_layout,m,n,a:read,lda,r:scales,c:scales,rowcnd:value,colcnd:value,amax:value) {
        "geequb", equilibration, [(4,read,a,a_t,[lda],General(m,n))]
    }
}

bindings! {
    fn LAPACKE_sgbequ, fn LAPACKE_sgbequ_work => SGBEQU "lapacke_sgbequ"
    fn LAPACKE_cgbequ, fn LAPACKE_cgbequ_work => CGBEQU "lapacke_cgbequ"
    fn LAPACKE_dgbequ, fn LAPACKE_dgbequ_work => DGBEQU "lapacke_dgbequ"
    fn LAPACKE_zgbequ, fn LAPACKE_zgbequ_work => ZGBEQU "lapacke_zgbequ"
    (matrix_layout,m,n,kl,ku,ab:read,ldab,r:scales,c:scales,rowcnd:value,colcnd:value,amax:value) {
        "gbequ", equilibration, [(6,read,ab,ab_t,[ldab],Band(m,n,kl,ku))]
    }
}

bindings! {
    fn LAPACKE_sgbequb, fn LAPACKE_sgbequb_work => SGBEQUB "lapacke_sgbequb"
    fn LAPACKE_cgbequb, fn LAPACKE_cgbequb_work => CGBEQUB "lapacke_cgbequb"
    fn LAPACKE_dgbequb, fn LAPACKE_dgbequb_work => DGBEQUB "lapacke_dgbequb"
    fn LAPACKE_zgbequb, fn LAPACKE_zgbequb_work => ZGBEQUB "lapacke_zgbequb"
    (matrix_layout,m,n,kl,ku,ab:read,ldab,r:scales,c:scales,rowcnd:value,colcnd:value,amax:value) {
        "gbequb", equilibration, [(6,read,ab,ab_t,[ldab],Band(m,n,kl,ku))]
    }
}

bindings! {
    fn LAPACKE_spoequ, fn LAPACKE_spoequ_work => SPOEQU "lapacke_spoequ"
    fn LAPACKE_cpoequ, fn LAPACKE_cpoequ_work => CPOEQU "lapacke_cpoequ"
    fn LAPACKE_dpoequ, fn LAPACKE_dpoequ_work => DPOEQU "lapacke_dpoequ"
    fn LAPACKE_zpoequ, fn LAPACKE_zpoequ_work => ZPOEQU "lapacke_zpoequ"
    (matrix_layout,n,a:read,lda,s:scales,scond:value,amax:value) {
        "poequ", equilibration, [(3,read,a,a_t,[lda],General(n,n))]
    }
}

bindings! {
    fn LAPACKE_spoequb, fn LAPACKE_spoequb_work => SPOEQUB "lapacke_spoequb"
    fn LAPACKE_cpoequb, fn LAPACKE_cpoequb_work => CPOEQUB "lapacke_cpoequb"
    fn LAPACKE_dpoequb, fn LAPACKE_dpoequb_work => DPOEQUB "lapacke_dpoequb"
    fn LAPACKE_zpoequb, fn LAPACKE_zpoequb_work => ZPOEQUB "lapacke_zpoequb"
    (matrix_layout,n,a:read,lda,s:scales,scond:value,amax:value) {
        "poequb", equilibration, [(3,read,a,a_t,[lda],General(n,n))]
    }
}

bindings! {
    fn LAPACKE_spbequ, fn LAPACKE_spbequ_work => SPBEQU "lapacke_spbequ"
    fn LAPACKE_cpbequ, fn LAPACKE_cpbequ_work => CPBEQU "lapacke_cpbequ"
    fn LAPACKE_dpbequ, fn LAPACKE_dpbequ_work => DPBEQU "lapacke_dpbequ"
    fn LAPACKE_zpbequ, fn LAPACKE_zpbequ_work => ZPBEQU "lapacke_zpbequ"
    (matrix_layout,uplo:ch,n,kd,ab:read,ldab,s:scales,scond:value,amax:value) {
        "pbequ", equilibration, [(5,read,ab,ab_t,[ldab],TriBand(uplo,b'N',n,kd))]
    }
}

bindings! {
    fn LAPACKE_sppequ, fn LAPACKE_sppequ_work => SPPEQU "lapacke_sppequ"
    fn LAPACKE_cppequ, fn LAPACKE_cppequ_work => CPPEQU "lapacke_cppequ"
    fn LAPACKE_dppequ, fn LAPACKE_dppequ_work => DPPEQU "lapacke_dppequ"
    fn LAPACKE_zppequ, fn LAPACKE_zppequ_work => ZPPEQU "lapacke_zppequ"
    (matrix_layout,uplo:ch,n,ap:read,s:scales,scond:value,amax:value) {
        "ppequ", equilibration, [(4,read,ap,ap_t,[],PositivePacked(uplo,n))]
    }
}
