// LAPACKE, external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 2014, 2015 Intel Corp.
// All rights reserved. See licenses/lapacke-LICENSE.txt.
// Rust translation, 2026-12-30.

use super::*;
use crate::lapack::{cholesky, factor_ops, inverse, triangle_solve};

bindings! {
    fn LAPACKE_spotrf, fn LAPACKE_spotrf_work => SPOTRF "lapacke_spotrf"
    fn LAPACKE_cpotrf, fn LAPACKE_cpotrf_work => CPOTRF "lapacke_cpotrf"
    fn LAPACKE_dpotrf, fn LAPACKE_dpotrf_work => DPOTRF "lapacke_dpotrf"
    fn LAPACKE_zpotrf, fn LAPACKE_zpotrf_work => ZPOTRF "lapacke_zpotrf"
    (matrix_layout,uplo:ch,n,a:out,lda) {
        "potrf", cholesky, [(4,out,a,a_t,[lda],Triangular(uplo,b'N',n))]
    }
}

bindings! {
    fn LAPACKE_spotrf2, fn LAPACKE_spotrf2_work => SPOTRF2 "lapacke_spotrf2"
    fn LAPACKE_cpotrf2, fn LAPACKE_cpotrf2_work => CPOTRF2 "lapacke_cpotrf2"
    fn LAPACKE_dpotrf2, fn LAPACKE_dpotrf2_work => DPOTRF2 "lapacke_dpotrf2"
    fn LAPACKE_zpotrf2, fn LAPACKE_zpotrf2_work => ZPOTRF2 "lapacke_zpotrf2"
    (matrix_layout,uplo:ch,n,a:out,lda) {
        "potrf2", cholesky, [(4,out,a,a_t,[lda],Triangular(uplo,b'N',n))]
    }
}

bindings! {
    fn LAPACKE_spotri, fn LAPACKE_spotri_work => SPOTRI "lapacke_spotri"
    fn LAPACKE_cpotri, fn LAPACKE_cpotri_work => CPOTRI "lapacke_cpotri"
    fn LAPACKE_dpotri, fn LAPACKE_dpotri_work => DPOTRI "lapacke_dpotri"
    fn LAPACKE_zpotri, fn LAPACKE_zpotri_work => ZPOTRI "lapacke_zpotri"
    (matrix_layout,uplo:ch,n,a:out,lda) {
        "potri", inverse, [(4,out,a,a_t,[lda],Triangular(uplo,b'N',n))]
    }
}

bindings! {
    fn LAPACKE_spotrs, fn LAPACKE_spotrs_work => SPOTRS "lapacke_spotrs"
    fn LAPACKE_cpotrs, fn LAPACKE_cpotrs_work => CPOTRS "lapacke_cpotrs"
    fn LAPACKE_dpotrs, fn LAPACKE_dpotrs_work => DPOTRS "lapacke_dpotrs"
    fn LAPACKE_zpotrs, fn LAPACKE_zpotrs_work => ZPOTRS "lapacke_zpotrs"
    (matrix_layout,uplo:ch,n,nrhs,a:read,lda,b:out,ldb) {
        "potrs", triangle_solve, [(5,read,a,a_t,[lda],Triangular(uplo,b'N',n)), rhs(7,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_sposv, fn LAPACKE_sposv_work => SPOSV "lapacke_sposv"
    fn LAPACKE_cposv, fn LAPACKE_cposv_work => CPOSV "lapacke_cposv"
    fn LAPACKE_dposv, fn LAPACKE_dposv_work => DPOSV "lapacke_dposv"
    fn LAPACKE_zposv, fn LAPACKE_zposv_work => ZPOSV "lapacke_zposv"
    (matrix_layout,uplo:ch,n,nrhs,a:out,lda,b:out,ldb) {
        "posv", cholesky, [(5,out,a,a_t,[lda],Triangular(uplo,b'N',n)), rhs(7,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_spptrf, fn LAPACKE_spptrf_work => SPPTRF "lapacke_spptrf"
    fn LAPACKE_cpptrf, fn LAPACKE_cpptrf_work => CPPTRF "lapacke_cpptrf"
    fn LAPACKE_dpptrf, fn LAPACKE_dpptrf_work => DPPTRF "lapacke_dpptrf"
    fn LAPACKE_zpptrf, fn LAPACKE_zpptrf_work => ZPPTRF "lapacke_zpptrf"
    (matrix_layout,uplo:ch,n,ap:out) {
        "pptrf", triangle_solve, [(4,out,ap,ap_t,[],PositivePacked(uplo,n))]
    }
}

bindings! {
    fn LAPACKE_spptri, fn LAPACKE_spptri_work => SPPTRI "lapacke_spptri"
    fn LAPACKE_cpptri, fn LAPACKE_cpptri_work => CPPTRI "lapacke_cpptri"
    fn LAPACKE_dpptri, fn LAPACKE_dpptri_work => DPPTRI "lapacke_dpptri"
    fn LAPACKE_zpptri, fn LAPACKE_zpptri_work => ZPPTRI "lapacke_zpptri"
    (matrix_layout,uplo:ch,n,ap:out) {
        "pptri", factor_ops, [(4,out,ap,ap_t,[],PositivePacked(uplo,n))]
    }
}

bindings! {
    fn LAPACKE_spptrs, fn LAPACKE_spptrs_work => SPPTRS "lapacke_spptrs"
    fn LAPACKE_cpptrs, fn LAPACKE_cpptrs_work => CPPTRS "lapacke_cpptrs"
    fn LAPACKE_dpptrs, fn LAPACKE_dpptrs_work => DPPTRS "lapacke_dpptrs"
    fn LAPACKE_zpptrs, fn LAPACKE_zpptrs_work => ZPPTRS "lapacke_zpptrs"
    (matrix_layout,uplo:ch,n,nrhs,ap:read,b:out,ldb) {
        "pptrs", triangle_solve, [(5,read,ap,ap_t,[],PositivePacked(uplo,n)), rhs(6,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_sppsv, fn LAPACKE_sppsv_work => SPPSV "lapacke_sppsv"
    fn LAPACKE_cppsv, fn LAPACKE_cppsv_work => CPPSV "lapacke_cppsv"
    fn LAPACKE_dppsv, fn LAPACKE_dppsv_work => DPPSV "lapacke_dppsv"
    fn LAPACKE_zppsv, fn LAPACKE_zppsv_work => ZPPSV "lapacke_zppsv"
    (matrix_layout,uplo:ch,n,nrhs,ap:out,b:out,ldb) {
        "ppsv", triangle_solve, [(5,out,ap,ap_t,[],PositivePacked(uplo,n)), rhs(6,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_spbtrf, fn LAPACKE_spbtrf_work => SPBTRF "lapacke_spbtrf"
    fn LAPACKE_cpbtrf, fn LAPACKE_cpbtrf_work => CPBTRF "lapacke_cpbtrf"
    fn LAPACKE_dpbtrf, fn LAPACKE_dpbtrf_work => DPBTRF "lapacke_dpbtrf"
    fn LAPACKE_zpbtrf, fn LAPACKE_zpbtrf_work => ZPBTRF "lapacke_zpbtrf"
    (matrix_layout,uplo:ch,n,kd,ab:out,ldab) {
        "pbtrf", cholesky, [(5,out,ab,ab_t,[ldab],TriBand(uplo,b'N',n,kd))]
    }
}

bindings! {
    fn LAPACKE_spbtrs, fn LAPACKE_spbtrs_work => SPBTRS "lapacke_spbtrs"
    fn LAPACKE_cpbtrs, fn LAPACKE_cpbtrs_work => CPBTRS "lapacke_cpbtrs"
    fn LAPACKE_dpbtrs, fn LAPACKE_dpbtrs_work => DPBTRS "lapacke_dpbtrs"
    fn LAPACKE_zpbtrs, fn LAPACKE_zpbtrs_work => ZPBTRS "lapacke_zpbtrs"
    (matrix_layout,uplo:ch,n,kd,nrhs,ab:read,ldab,b:out,ldb) {
        "pbtrs", triangle_solve, [(6,read,ab,ab_t,[ldab],TriBand(uplo,b'N',n,kd)), rhs(8,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_spbsv, fn LAPACKE_spbsv_work => SPBSV "lapacke_spbsv"
    fn LAPACKE_cpbsv, fn LAPACKE_cpbsv_work => CPBSV "lapacke_cpbsv"
    fn LAPACKE_dpbsv, fn LAPACKE_dpbsv_work => DPBSV "lapacke_dpbsv"
    fn LAPACKE_zpbsv, fn LAPACKE_zpbsv_work => ZPBSV "lapacke_zpbsv"
    (matrix_layout,uplo:ch,n,kd,nrhs,ab:out,ldab,b:out,ldb) {
        "pbsv", cholesky, [(6,out,ab,ab_t,[ldab],TriBand(uplo,b'N',n,kd)), rhs(8,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_slauum, fn LAPACKE_slauum_work => SLAUUM "lapacke_slauum"
    fn LAPACKE_clauum, fn LAPACKE_clauum_work => CLAUUM "lapacke_clauum"
    fn LAPACKE_dlauum, fn LAPACKE_dlauum_work => DLAUUM "lapacke_dlauum"
    fn LAPACKE_zlauum, fn LAPACKE_zlauum_work => ZLAUUM "lapacke_zlauum"
    (matrix_layout,uplo:ch,n,a:out,lda) {
        "lauum", inverse, [(4,out,a,a_t,[lda],Triangular(uplo,b'N',n))]
    }
}

bindings! {
    fn LAPACKE_strtri, fn LAPACKE_strtri_work => STRTRI "lapacke_strtri"
    fn LAPACKE_ctrtri, fn LAPACKE_ctrtri_work => CTRTRI "lapacke_ctrtri"
    fn LAPACKE_dtrtri, fn LAPACKE_dtrtri_work => DTRTRI "lapacke_dtrtri"
    fn LAPACKE_ztrtri, fn LAPACKE_ztrtri_work => ZTRTRI "lapacke_ztrtri"
    (matrix_layout,uplo:ch,diag:ch,n,a:out,lda) {
        "trtri", inverse, [(5,out,a,a_t,[lda],Triangular(uplo,diag,n))]
    }
}

bindings! {
    fn LAPACKE_stptri, fn LAPACKE_stptri_work => STPTRI "lapacke_stptri"
    fn LAPACKE_ctptri, fn LAPACKE_ctptri_work => CTPTRI "lapacke_ctptri"
    fn LAPACKE_dtptri, fn LAPACKE_dtptri_work => DTPTRI "lapacke_dtptri"
    fn LAPACKE_ztptri, fn LAPACKE_ztptri_work => ZTPTRI "lapacke_ztptri"
    (matrix_layout,uplo:ch,diag:ch,n,ap:out) {
        "tptri", factor_ops, [(5,out,ap,ap_t,[],Packed(uplo,diag,n))]
    }
}

bindings! {
    fn LAPACKE_strtrs, fn LAPACKE_strtrs_work => STRTRS "lapacke_strtrs"
    fn LAPACKE_ctrtrs, fn LAPACKE_ctrtrs_work => CTRTRS "lapacke_ctrtrs"
    fn LAPACKE_dtrtrs, fn LAPACKE_dtrtrs_work => DTRTRS "lapacke_dtrtrs"
    fn LAPACKE_ztrtrs, fn LAPACKE_ztrtrs_work => ZTRTRS "lapacke_ztrtrs"
    (matrix_layout,uplo:ch,trans:ch,diag:ch,n,nrhs,a:read,lda,b:out,ldb) {
        "trtrs", triangle_solve, [(7,read,a,a_t,[lda],Triangular(uplo,diag,n)), rhs(9,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_stptrs, fn LAPACKE_stptrs_work => STPTRS "lapacke_stptrs"
    fn LAPACKE_ctptrs, fn LAPACKE_ctptrs_work => CTPTRS "lapacke_ctptrs"
    fn LAPACKE_dtptrs, fn LAPACKE_dtptrs_work => DTPTRS "lapacke_dtptrs"
    fn LAPACKE_ztptrs, fn LAPACKE_ztptrs_work => ZTPTRS "lapacke_ztptrs"
    (matrix_layout,uplo:ch,trans:ch,diag:ch,n,nrhs,ap:read,b:out,ldb) {
        "tptrs", triangle_solve, [(7,read,ap,ap_t,[],Packed(uplo,diag,n)), rhs(8,b,ldb,n,nrhs)]
    }
}

bindings! {
    fn LAPACKE_stbtrs, fn LAPACKE_stbtrs_work => STBTRS "lapacke_stbtrs"
    fn LAPACKE_ctbtrs, fn LAPACKE_ctbtrs_work => CTBTRS "lapacke_ctbtrs"
    fn LAPACKE_dtbtrs, fn LAPACKE_dtbtrs_work => DTBTRS "lapacke_dtbtrs"
    fn LAPACKE_ztbtrs, fn LAPACKE_ztbtrs_work => ZTBTRS "lapacke_ztbtrs"
    (matrix_layout,uplo:ch,trans:ch,diag:ch,n,kd,nrhs,ab:read,ldab,b:out,ldb) {
        "tbtrs", triangle_solve, [(8,read,ab,ab_t,[ldab],TriBand(uplo,diag,n,kd)), rhs(10,b,ldb,n,nrhs)]
    }
}
