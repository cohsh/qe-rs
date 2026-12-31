//! Local density of states at the Fermi energy, QE 7.6.
//! LR_Modules/localdos.f90, Copyright (C) 2001-2026 Quantum ESPRESSO
//! Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel, one spinor component and norm-conserving projectors
//! on a single FFT grid, with smeared occupations. Tetrahedra, the
//! noncollinear branch, the augmentation of addusldos and the reductions
//! over pools are not included.

#![allow(
    clippy::needless_range_loop,
    reason = "Keep the original indices and loop order"
)]

use super::dfpt_type::dfpt_ldos_type;
use super::sternheimer::GroundState;
use crate::fortran::Complex64 as Z;
use crate::pw::electrons::Result;
use crate::pw::fft_scalar_FFTW::storage;
use crate::pw::nonlocal::dimension;
use crate::pw::read_namelists_module::Smearing;
use crate::smearing::w0gauss;

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// Compute the local and total density of states at the energy ef, in Ry,
/// from the bands firstband (one-based, the first when absent) to
/// nbnd_occ(ik).
pub fn localdos_new(
    ground: &GroundState<'_>,
    ldos_data: &mut dfpt_ldos_type,
    ef: f64,
    firstband: Option<usize>,
) -> Result<()> {
    let ions = ground.ions;
    let Some(Smearing { ngauss, degauss }) = ions.smearing else {
        return Err("localdos: the density of states at Ef needs smeared occupations".into());
    };
    let v_siz = ions.basis.nnr();
    storage(ldos_data.ldoss.len(), v_siz)?;
    storage(ldos_data.ldos.len(), v_siz)?;
    let npwx = ground.npwx();
    let mut dos_ef = 0.0;
    let nb1 = match firstband {
        Some(0) => return Err("localdos: bands are counted from one".into()),
        Some(firstband) => firstband,
        None => 1,
    };
    ldos_data.ldos.fill(ZERO);
    ldos_data.ldoss.fill(ZERO);
    ldos_data.dos_ef = 0.0;
    let mut psic = vec![ZERO; v_siz];
    for ik in 0..ground.nksq() {
        let ikk = ground.ikks(ik);
        let npw = ground.ngk(ikk);
        let weight = ground.wk(ikk)?;
        let evc = ground.evc_k(ikk);
        let et = ground.et_k(ikk);
        // init_us_2 and calbec only feed the augmentation charge.
        let h = ions.basis.at_k(dimension(ikk + 1)?, ions.tpiba2)?;
        for ibnd in nb1 - 1..ground.nbnd_occ[ikk] {
            let wdelta = w0gauss((ef - et[ibnd]) / degauss, ngauss)? / degauss;
            let w1 = weight * wdelta / ions.omega;
            // The unperturbed orbital goes to real space with the Rho
            // transform of the whole grid.
            psic.fill(ZERO);
            let column = &evc[ibnd * npwx..ibnd * npwx + npw];
            for (index, &value) in h.wave().grid_indices().zip(column) {
                psic[index - 1] = value;
            }
            ions.basis.fft().cfft3d(&mut psic, 1)?;
            for (ldoss, psic) in ldos_data.ldoss.iter_mut().zip(&psic) {
                // The imaginary part receives the zero of the real term.
                ldoss.re += w1 * (psic.re * psic.re + psic.im * psic.im);
            }
            dos_ef += weight * wdelta;
        }
    }
    // Without a double grid both densities share the wave grid.
    ldos_data.ldos.copy_from_slice(&ldos_data.ldoss);
    ldos_data.dos_ef = dos_ef;
    Ok(())
}
