//! PHonon routines from QE 7.6, GPL-2.0-or-later.
//! - `PHonon/PH/d2mxc.f90`, Copyright (C) 2001 PWSCF group. Rust translation, 2026-12-29.
//! - `PHonon/PH/elphon.f90`, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//!   Rust translation of `dos_ef`, 2026-12-30.

#[allow(non_snake_case, reason = "Preserve the original routine name")]
mod a2Fdos;
mod apply_dpot_mod;
pub mod dfpt;
pub mod dfpt_kernels;
pub mod dfpt_type;
mod dgradcorr;
mod displacement;
pub mod do_q2r;
pub mod dv_of_drho_lr;
pub mod dynamical;
mod dynamicalq;
pub mod dynamics;
mod dynmat0;
pub mod dynmatrix;
mod efermi_shift;
pub mod epa;
pub mod find_mode_sym;
pub mod fqha;
pub mod geometry;
pub mod ifconstants;
mod incdrhoscf_mod;
mod init_representations;
pub mod io_dyn_mat;
mod io_dyn_mat_old;
pub mod irreps;
pub mod lambda;
mod localdos_mod;
pub mod matdyn;
pub mod phescf;
pub mod phonon;
mod phq_readin;
pub mod prepare_sym_analysis;
mod q_points;
mod readfc;
pub mod response;
pub mod response_kernels;
pub mod response_operators;
mod rgd_blk;
pub mod rigid;
mod run_nscf;
mod set_small_group_of_q;
pub mod setup_dgc;
mod setup_nscf;
mod setupmat;
pub mod sternheimer;
pub mod symmetry;
mod write_eigenvectors;
mod write_epsilon_and_zeu;

use crate::epw::utilities::{DosError, dos_ef_seq};
use crate::fortran::FArray;
use crate::xc::corr_lda;

/// Serial density of states at `ef` in states per Ry per unit cell.
/// Supply every k point. The original `mp_sum` over `inter_pool_comm` is
/// a no-op in a serial build, leaving the same band sum as EPW.
pub fn dos_ef(
    ngauss: i32,
    degauss: f64,
    ef: f64,
    et: &FArray<f64, 2>,
    wk: &FArray<f64, 1>,
    nks: i32,
    nbnd: i32,
) -> Result<f64, DosError> {
    dos_ef_seq(ngauss, degauss, ef, et, wk, nks, nbnd)
}

/// Second density derivative of the exchange-correlation potential (Ry bohr⁶ per electron²),
/// using the Perdew–Zunger parametrization of Ceperley–Alder data.
/// The input is a positive local density in electrons per bohr³. The PHonon
/// callers handle the small-density cutoff and the sign of the input.
#[must_use]
#[allow(
    non_upper_case_globals,
    clippy::approx_constant,
    clippy::excessive_precision,
    reason = "Preserve PHonon parameter names and decimal precision"
)]
pub fn d2mxc(rho: f64) -> f64 {
    #[allow(
        unused_variables,
        reason = "The constant b drops out of the derivative"
    )]
    let corr_lda::PzParameters {
        a,
        b,
        c,
        d,
        gc,
        b1,
        b2,
    } = corr_lda::PZ;
    #[allow(dead_code, reason = "Retain the unused PHonon parameter")]
    const pi: f64 = 3.14159265358979;
    const fpioth_3: f64 = corr_lda::pi43;
    const thofpi_3: f64 = corr_lda::pi34;
    const thopi_3: f64 = 0.98474502184270;
    const tm1: f64 = 36.85150;
    const tm2: f64 = 105.59107916;
    const tm3: f64 = 122.996139546115;
    const tm4: f64 = 71.30831794516;
    const tm5: f64 = 20.4812455967;
    const tm6: f64 = 2.371792877056;

    let mut rs = thofpi_3 * (1.0 / rho).powf(0.3333333333333333);
    let mut d2mxc = if rs >= 1.0 {
        let x = rs.sqrt();
        let den = 1.0 + x * b1 + b2 * x.powi(2);
        -gc * (tm1 * x
            + tm2 * x.powi(2)
            + tm3 * x.powi(3)
            + tm4 * x.powi(4)
            + tm5 * x.powi(5)
            + tm6 * x.powi(6))
            / (rho.powi(2) * den.powi(4) * 216.0)
    } else {
        (9.0 * a + (6.0 * c + 8.0 * d) * rs + 8.0 * c * rs * rs.ln()) / rho.powi(2) / 27.0
    };
    rs *= fpioth_3;
    d2mxc += 2.0 / 9.0 * thopi_3 * rs.powi(5);
    2.0 * d2mxc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xc::dft_setting_params::DftSettingParams;
    use crate::xc::qe_drivers_d_lda_lsda::dmxc_lda;

    #[test]
    fn serial_dos_uses_one_weight_per_k_point() {
        // One, two and zero bands at ef, each contributing twice its weight.
        let et = FArray::from_vec([2, 3], [0, -1], vec![1.0, 64.0, 1.0, 1.0, 64.0, 64.0]).unwrap();
        let wk = FArray::from_vec([3], [0], vec![0.25, 0.5, 0.25]).unwrap();
        assert_eq!(dos_ef(-99, 0.125, 1.0, &et, &wk, 3, 2), Ok(2.5));
    }

    #[test]
    fn both_branches_follow_the_slope_of_the_lda_potential_derivative() {
        let mut params = DftSettingParams {
            iexch: 1,
            icorr: 1,
            ..Default::default()
        };
        // Stay away from the join of the two fits for the centered stencil.
        for rho in [1.0e-6, 0.125, 0.5, 64.0] {
            let h = rho * 1.0e-5;
            let mut dmuxc = [0.0; 2];
            dmxc_lda(&mut params, 2, &[rho - h, rho + h], &mut dmuxc).unwrap();
            let slope = (dmuxc[1] - dmuxc[0]) / (2.0 * h);
            assert!((d2mxc(rho) - slope).abs() < 3.0e-8 * slope.abs());
        }
    }

    #[test]
    fn dilute_densities_retain_the_response_below_the_caller_cutoff() {
        let dilute = d2mxc(0.5e-30);
        assert!(dilute.is_finite());
        assert!(dilute > d2mxc(2.0e-30));
    }
}
