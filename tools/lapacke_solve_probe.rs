//! Pinned high and middle LAPACKE solve inputs under both storage orders.
pub mod lapacke_cases;
pub mod paired_probe;
pub mod probe_values;
use lapacke_cases::Case;
use paired_probe::Native;
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::lapacke::*;

fn main() -> probe_values::ProbeResult {
    lapacke_cases::systems(false, |spec, result| {
        let Case {
            uplo,
            trans,
            diag,
            n,
            nrhs,
            kd,
            ldb,
            ..
        } = spec;
        system_cases!(spec,result,(a,b),
            "potrf" 0 [uplo, n, &mut a, 7]
                LAPACKE_spotrf LAPACKE_spotrf_work LAPACKE_cpotrf LAPACKE_cpotrf_work
                LAPACKE_dpotrf LAPACKE_dpotrf_work LAPACKE_zpotrf LAPACKE_zpotrf_work
            "potrf2" 0 [uplo, n, &mut a, 7]
                LAPACKE_spotrf2 LAPACKE_spotrf2_work LAPACKE_cpotrf2 LAPACKE_cpotrf2_work
                LAPACKE_dpotrf2 LAPACKE_dpotrf2_work LAPACKE_zpotrf2 LAPACKE_zpotrf2_work
            "potri" 0 [uplo, n, &mut a, 7]
                LAPACKE_spotri LAPACKE_spotri_work LAPACKE_cpotri LAPACKE_cpotri_work
                LAPACKE_dpotri LAPACKE_dpotri_work LAPACKE_zpotri LAPACKE_zpotri_work
            "potrs" 0 [uplo, n, nrhs, &a, 7, &mut b, ldb]
                LAPACKE_spotrs LAPACKE_spotrs_work LAPACKE_cpotrs LAPACKE_cpotrs_work
                LAPACKE_dpotrs LAPACKE_dpotrs_work LAPACKE_zpotrs LAPACKE_zpotrs_work
            "posv" 0 [uplo, n, nrhs, &mut a, 7, &mut b, ldb]
                LAPACKE_sposv LAPACKE_sposv_work LAPACKE_cposv LAPACKE_cposv_work
                LAPACKE_dposv LAPACKE_dposv_work LAPACKE_zposv LAPACKE_zposv_work
            "pptrf" 2 [uplo, n, &mut a]
                LAPACKE_spptrf LAPACKE_spptrf_work LAPACKE_cpptrf LAPACKE_cpptrf_work
                LAPACKE_dpptrf LAPACKE_dpptrf_work LAPACKE_zpptrf LAPACKE_zpptrf_work
            "pptri" 2 [uplo, n, &mut a]
                LAPACKE_spptri LAPACKE_spptri_work LAPACKE_cpptri LAPACKE_cpptri_work
                LAPACKE_dpptri LAPACKE_dpptri_work LAPACKE_zpptri LAPACKE_zpptri_work
            "pptrs" 2 [uplo, n, nrhs, &a, &mut b, ldb]
                LAPACKE_spptrs LAPACKE_spptrs_work LAPACKE_cpptrs LAPACKE_cpptrs_work
                LAPACKE_dpptrs LAPACKE_dpptrs_work LAPACKE_zpptrs LAPACKE_zpptrs_work
            "ppsv" 2 [uplo, n, nrhs, &mut a, &mut b, ldb]
                LAPACKE_sppsv LAPACKE_sppsv_work LAPACKE_cppsv LAPACKE_cppsv_work
                LAPACKE_dppsv LAPACKE_dppsv_work LAPACKE_zppsv LAPACKE_zppsv_work
            "pbtrf" 1 [uplo, n, kd, &mut a, 7]
                LAPACKE_spbtrf LAPACKE_spbtrf_work LAPACKE_cpbtrf LAPACKE_cpbtrf_work
                LAPACKE_dpbtrf LAPACKE_dpbtrf_work LAPACKE_zpbtrf LAPACKE_zpbtrf_work
            "pbtrs" 1 [uplo, n, kd, nrhs, &a, 7, &mut b, ldb]
                LAPACKE_spbtrs LAPACKE_spbtrs_work LAPACKE_cpbtrs LAPACKE_cpbtrs_work
                LAPACKE_dpbtrs LAPACKE_dpbtrs_work LAPACKE_zpbtrs LAPACKE_zpbtrs_work
            "pbsv" 1 [uplo, n, kd, nrhs, &mut a, 7, &mut b, ldb]
                LAPACKE_spbsv LAPACKE_spbsv_work LAPACKE_cpbsv LAPACKE_cpbsv_work
                LAPACKE_dpbsv LAPACKE_dpbsv_work LAPACKE_zpbsv LAPACKE_zpbsv_work
            "lauum" 0 [uplo, n, &mut a, 7]
                LAPACKE_slauum LAPACKE_slauum_work LAPACKE_clauum LAPACKE_clauum_work
                LAPACKE_dlauum LAPACKE_dlauum_work LAPACKE_zlauum LAPACKE_zlauum_work
            "trtri" 0 [uplo, diag, n, &mut a, 7]
                LAPACKE_strtri LAPACKE_strtri_work LAPACKE_ctrtri LAPACKE_ctrtri_work
                LAPACKE_dtrtri LAPACKE_dtrtri_work LAPACKE_ztrtri LAPACKE_ztrtri_work
            "tptri" 2 [uplo, diag, n, &mut a]
                LAPACKE_stptri LAPACKE_stptri_work LAPACKE_ctptri LAPACKE_ctptri_work
                LAPACKE_dtptri LAPACKE_dtptri_work LAPACKE_ztptri LAPACKE_ztptri_work
            "trtrs" 0 [uplo, trans, diag, n, nrhs, &a, 7, &mut b, ldb]
                LAPACKE_strtrs LAPACKE_strtrs_work LAPACKE_ctrtrs LAPACKE_ctrtrs_work
                LAPACKE_dtrtrs LAPACKE_dtrtrs_work LAPACKE_ztrtrs LAPACKE_ztrtrs_work
            "tptrs" 2 [uplo, trans, diag, n, nrhs, &a, &mut b, ldb]
                LAPACKE_stptrs LAPACKE_stptrs_work LAPACKE_ctptrs LAPACKE_ctptrs_work
                LAPACKE_dtptrs LAPACKE_dtptrs_work LAPACKE_ztptrs LAPACKE_ztptrs_work
            "tbtrs" 1 [uplo, trans, diag, n, kd, nrhs, &a, 7, &mut b, ldb]
                LAPACKE_stbtrs LAPACKE_stbtrs_work LAPACKE_ctbtrs LAPACKE_ctbtrs_work
                LAPACKE_dtbtrs LAPACKE_dtbtrs_work LAPACKE_ztbtrs LAPACKE_ztbtrs_work
        );
        Ok(())
    })
}
