//! Pinned high and middle LAPACKE factor inputs under both storage orders.
pub mod lapacke_cases;
pub mod paired_probe;
pub mod probe_values;
use lapacke_cases::Case;
use paired_probe::Native;
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::lapacke::*;

fn main() -> probe_values::ProbeResult {
    lapacke_cases::systems(true, |spec, result| {
        let Case {
            uplo,
            trans,
            n,
            m,
            kl,
            ku,
            kd,
            nrhs,
            ldb,
            ..
        } = spec;
        system_cases!(spec,result,(a,b,z),
            "getrf" 0 [m, n, &mut a, 7, &mut z.ipiv]
                LAPACKE_sgetrf LAPACKE_sgetrf_work LAPACKE_cgetrf LAPACKE_cgetrf_work
                LAPACKE_dgetrf LAPACKE_dgetrf_work LAPACKE_zgetrf LAPACKE_zgetrf_work
            "getrf2" 0 [m, n, &mut a, 7, &mut z.ipiv]
                LAPACKE_sgetrf2 LAPACKE_sgetrf2_work LAPACKE_cgetrf2 LAPACKE_cgetrf2_work
                LAPACKE_dgetrf2 LAPACKE_dgetrf2_work LAPACKE_zgetrf2 LAPACKE_zgetrf2_work
            "getrs" 0 [trans, n, nrhs, &a, 7, &z.ipiv, &mut b, ldb]
                LAPACKE_sgetrs LAPACKE_sgetrs_work LAPACKE_cgetrs LAPACKE_cgetrs_work
                LAPACKE_dgetrs LAPACKE_dgetrs_work LAPACKE_zgetrs LAPACKE_zgetrs_work
            "gesv" 0 [n, nrhs, &mut a, 7, &mut z.ipiv, &mut b, ldb]
                LAPACKE_sgesv LAPACKE_sgesv_work LAPACKE_cgesv LAPACKE_cgesv_work
                LAPACKE_dgesv LAPACKE_dgesv_work LAPACKE_zgesv LAPACKE_zgesv_work
            "gbsv" 3 [n, kl, ku, nrhs, &mut a, 7, &mut z.ipiv, &mut b, ldb]
                LAPACKE_sgbsv LAPACKE_sgbsv_work LAPACKE_cgbsv LAPACKE_cgbsv_work
                LAPACKE_dgbsv LAPACKE_dgbsv_work LAPACKE_zgbsv LAPACKE_zgbsv_work
            "gbtrf" 3 [m, n, kl, ku, &mut a, 7, &mut z.ipiv]
                LAPACKE_sgbtrf LAPACKE_sgbtrf_work LAPACKE_cgbtrf LAPACKE_cgbtrf_work
                LAPACKE_dgbtrf LAPACKE_dgbtrf_work LAPACKE_zgbtrf LAPACKE_zgbtrf_work
            "gbtrs" 3 [trans, n, kl, ku, nrhs, &a, 7, &z.ipiv, &mut b, ldb]
                LAPACKE_sgbtrs LAPACKE_sgbtrs_work LAPACKE_cgbtrs LAPACKE_cgbtrs_work
                LAPACKE_dgbtrs LAPACKE_dgbtrs_work LAPACKE_zgbtrs LAPACKE_zgbtrs_work
            "geequ" 0 [m, n, &a, 7, z]
                LAPACKE_sgeequ LAPACKE_sgeequ_work LAPACKE_cgeequ LAPACKE_cgeequ_work
                LAPACKE_dgeequ LAPACKE_dgeequ_work LAPACKE_zgeequ LAPACKE_zgeequ_work
            "geequb" 0 [m, n, &a, 7, z]
                LAPACKE_sgeequb LAPACKE_sgeequb_work LAPACKE_cgeequb LAPACKE_cgeequb_work
                LAPACKE_dgeequb LAPACKE_dgeequb_work LAPACKE_zgeequb LAPACKE_zgeequb_work
            "gbequ" 3 [m, n, kl, ku, &a, 7, z]
                LAPACKE_sgbequ LAPACKE_sgbequ_work LAPACKE_cgbequ LAPACKE_cgbequ_work
                LAPACKE_dgbequ LAPACKE_dgbequ_work LAPACKE_zgbequ LAPACKE_zgbequ_work
            "gbequb" 3 [m, n, kl, ku, &a, 7, z]
                LAPACKE_sgbequb LAPACKE_sgbequb_work LAPACKE_cgbequb LAPACKE_cgbequb_work
                LAPACKE_dgbequb LAPACKE_dgbequb_work LAPACKE_zgbequb LAPACKE_zgbequb_work
            "poequ" 0 [n, &a, 7, &mut z.r, &mut z.row, &mut z.amax]
                LAPACKE_spoequ LAPACKE_spoequ_work LAPACKE_cpoequ LAPACKE_cpoequ_work
                LAPACKE_dpoequ LAPACKE_dpoequ_work LAPACKE_zpoequ LAPACKE_zpoequ_work
            "poequb" 0 [n, &a, 7, &mut z.r, &mut z.row, &mut z.amax]
                LAPACKE_spoequb LAPACKE_spoequb_work LAPACKE_cpoequb LAPACKE_cpoequb_work
                LAPACKE_dpoequb LAPACKE_dpoequb_work LAPACKE_zpoequb LAPACKE_zpoequb_work
            "pbequ" 1 [uplo, n, kd, &a, 7, &mut z.r, &mut z.row, &mut z.amax]
                LAPACKE_spbequ LAPACKE_spbequ_work LAPACKE_cpbequ LAPACKE_cpbequ_work
                LAPACKE_dpbequ LAPACKE_dpbequ_work LAPACKE_zpbequ LAPACKE_zpbequ_work
            "ppequ" 2 [uplo, n, &a, &mut z.r, &mut z.row, &mut z.amax]
                LAPACKE_sppequ LAPACKE_sppequ_work LAPACKE_cppequ LAPACKE_cppequ_work
                LAPACKE_dppequ LAPACKE_dppequ_work LAPACKE_zppequ LAPACKE_zppequ_work
        );
        Ok(())
    })
}
