// Derived from QE 7.6 XClib/xc_wrapper_d_lda_lsda.f90, pinned commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Copyright (C) 2020 Quantum ESPRESSO group.
// GNU General Public License; see License and the reference distribution.

//! Native CPU/no-Libxc wrapper for the derivative of the LDA/LSDA potential.
//! Rust translation, 2026-12-31.
//!
//! `rho_in` uses Fortran column-major `(length, srd)` storage and `dmuxc`
//! uses `(length, srd, srd)`, in the units of the native drivers. The GPU
//! argument selects the same CPU path. Libxc branches are not implemented.

use super::dft_setting_params::DftSettingParams;
use super::qe_drivers_d_lda_lsda::{XcDerivativeError, dmxc_lda, dmxc_lsda, dmxc_nc, extents};

/// Original optional-argument wrapper, native CPU/no-Libxc configuration.
pub fn dmxc(
    params: &mut DftSettingParams,
    length: i32,
    srd: i32,
    rho_in: &[f64],
    dmuxc: &mut [f64],
    gpu_args_: Option<bool>,
) -> Result<(), XcDerivativeError> {
    // Both original branches call dmxc_ once. Their data directives have
    // no effect in this CPU configuration.
    let _ = gpu_args_;
    dmxc_(params, length, srd, rho_in, dmuxc)
}

/// Direct native wrapper in original dummy-argument order. The declared
/// extents are checked before the output is cleared or settings change.
pub fn dmxc_(
    params: &mut DftSettingParams,
    length: i32,
    srd: i32,
    rho_in: &[f64],
    dmuxc: &mut [f64],
) -> Result<(), XcDerivativeError> {
    const small: f64 = 1.0e-10;
    let (n, outputs) = extents("dmxc", length, srd.max(0) as usize, rho_in, dmuxc)?;
    dmuxc[..outputs].fill(0.0);
    // Without Libxc fkind_is_XC stays false and no external term is added.
    if !params.is_libxc[0] || !params.is_libxc[1] {
        params.rho_threshold_lda = small;
        if srd == 1 {
            dmxc_lda(params, length, &rho_in[..n], &mut dmuxc[..n])?;
        }
        if srd == 2 {
            dmxc_lsda(params, length, rho_in, dmuxc)?;
        }
        if srd == 4 {
            dmxc_nc(params, length, rho_in, dmuxc)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpolarized_wrapper_clears_the_output_and_sets_the_driver_threshold() {
        let mut params = DftSettingParams {
            iexch: 1,
            icorr: 1,
            rho_threshold_lda: 1.0,
            ..Default::default()
        };
        let rho = [0.25, 0.0, 2.0];
        let mut wrapped = [f64::NAN; 3];
        dmxc(&mut params, 3, 1, &rho, &mut wrapped, Some(true)).unwrap();
        assert_eq!(params.rho_threshold_lda, 1.0e-10);
        let mut direct = [f64::NAN; 3];
        dmxc_lda(&mut params, 3, &rho, &mut direct).unwrap();
        assert_eq!(wrapped, direct);
        assert_eq!(wrapped[1], 0.0);
        assert!(wrapped[0] < 0.0 && wrapped[2] < 0.0);
        let mut short = [0.0; 2];
        assert!(dmxc_(&mut params, 3, 1, &rho, &mut short).is_err());
    }
}
