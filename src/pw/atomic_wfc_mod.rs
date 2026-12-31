//! QE 7.6 Modules/atomic_wfc_mod.f90. Copyright (C) 2023-2024 Quantum
//! ESPRESSO Foundation. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Atomic orbitals in the plane-wave basis of one k point, for the
//! nonmagnetic and collinear cases. The noncollinear and spin-orbit
//! routines atomic_wfc_so2, atomic_wfc_so, atomic_wfc_so_mag,
//! atomic_wfc_nc and spinor_components are not included.

use super::atwfc_mod::AtwfcTable;
use super::nonlocal::{
    ProjectorError, ProjectorSetupError, dimension, eigts, imaginary_power, k_plus_g, phase,
    product,
};
use crate::cell::dot;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64, FArray, extent, maxval_i32, workspace};
use crate::precision::{complex_product, complex_real_product};
use crate::upf::pseudo_types::pseudo_upf;
use crate::upf::spherical::ylmr2;
use crate::upf::upf_const::tpi;
use crate::upf::upf_to_internal::{array, need};

/// Module variables used by the original routine. Each species comes with
/// its orbital table. The reciprocal vectors g and bg are in units of
/// tpiba.
#[derive(Clone, Copy)]
pub struct AtomicWfcContext<'a> {
    pub species: &'a [(&'a pseudo_upf, &'a AtwfcTable)],
    pub g: &'a FArray<f64, 2>,
    pub mill: &'a FArray<i32, 2>,
    pub bg: &'a [[f64; 3]; 3],
    pub tpiba: f64,
}

/// Nonorthogonal orbitals wfcatom(npwx,natomwfc) of all atoms, in the
/// order atom, orbital, m. igk_k lists the active one-based G indices,
/// ityp the zero-based species and tau the positions in units of alat.
/// Rows beyond the active plane waves are zero.
pub fn atomic_wfc_acc(
    xk: [f64; 3],
    igk_k: &[i32],
    ityp: &[usize],
    tau: &[[f64; 3]],
    npwx: usize,
    natomwfc: usize,
    context: AtomicWfcContext<'_>,
) -> Result<Vec<Complex64>, ProjectorSetupError> {
    let AtomicWfcContext {
        species,
        g,
        mill,
        bg,
        tpiba,
    } = context;
    let npw = igk_k.len();
    if npw > npwx || ityp.len() != tau.len() {
        return Err(ProjectorError::Input("atomic orbital dimensions").into());
    }
    let mut lmax_wfc = 0;
    for (upf, _) in species {
        let largest = maxval_i32(need(upf.nwfc, "nwfc")?, |nb| {
            Ok::<_, ProjectorSetupError>(*array(&upf.lchi, "lchi")?.get([nb])?)
        })?;
        lmax_wfc = lmax_wfc.max(largest);
    }
    if lmax_wfc > 20 {
        return Err(ProjectorError::Input("unsupported orbital angular momentum").into());
    }
    let (gk, mut qg) = k_plus_g(xk, igk_k, g)?;
    let lmax2 = (lmax_wfc + 1).pow(2);
    let mut ylm = workspace(product(npw, extent(lmax2))?, ArrayError::AllocationFailure)?;
    ylmr2(lmax2, dimension(npw)?, &gk, &qg, &mut ylm).map_err(ProjectorError::from)?;
    for q in &mut qg {
        *q = q.sqrt() * tpiba;
    }
    let chiq = species
        .iter()
        .map(|(_, table)| table.interp_atwfc(&qg))
        .collect::<Result<Vec<_>, _>>()?;
    let mut wfcatom = workspace(product(npwx, natomwfc)?, ArrayError::AllocationFailure)?;
    let mut sk = workspace(npw, ArrayError::AllocationFailure)?;
    let mut n_starting_wfc = 0;
    for (&nt, &tau) in ityp.iter().zip(tau) {
        let (upf, _) = species
            .get(nt)
            .ok_or(ProjectorError::Input("unknown species index"))?;
        let kphase = phase(dot(xk, tau) * tpi);
        let bgtau = bg.map(|column| dot(column, tau));
        for (s, &iig) in sk.iter_mut().zip(igk_k) {
            // The k phase is the first factor, unlike in init_us_2_acc.
            *s = eigts(bgtau, mill, iig)?
                .into_iter()
                .fold(kphase, complex_product);
        }
        for nb in 1..=need(upf.nwfc, "nwfc")? {
            if *array(&upf.oc, "oc")?.get([nb])? >= 0.0 {
                let radial = chiq[nt]
                    .get(npw * extent(nb - 1)..npw * extent(nb))
                    .ok_or(ProjectorError::Input("orbital table of another species"))?;
                atomic_wfc_lsda(
                    *array(&upf.lchi, "lchi")?.get([nb])?,
                    npwx,
                    &ylm,
                    radial,
                    &sk,
                    &mut n_starting_wfc,
                    &mut wfcatom,
                )?;
            }
        }
    }
    if n_starting_wfc != natomwfc {
        return Err(internal_error(
            "atomic_wfc",
            "internal error: some wfcs were lost ",
        ));
    }
    Ok(wfcatom)
}

fn internal_error(routine: &'static str, message: &'static str) -> ProjectorSetupError {
    ProjectorError::from(QeError {
        routine,
        message,
        code: 1,
    })
    .into()
}

/// The 2l+1 columns of one orbital in the LSDA or nonmagnetic case. The
/// factor i^l makes the orbitals of k=0 real in real space.
fn atomic_wfc_lsda(
    l: i32,
    npwx: usize,
    ylm: &[f64],
    chiq: &[f64],
    sk: &[Complex64],
    n_starting_wfc: &mut usize,
    wfcatom: &mut [Complex64],
) -> Result<(), ProjectorSetupError> {
    let npw = sk.len();
    let lphase = imaginary_power(1.0, l);
    for m in 1..=2 * l + 1 {
        let lm = extent(l * l + m);
        let start = npwx * *n_starting_wfc;
        *n_starting_wfc += 1;
        let column = wfcatom
            .get_mut(start..start + npwx)
            .ok_or_else(|| internal_error("atomic_wfc_lsda", "internal error: too many wfcs"))?;
        let harmonic = &ylm[npw * (lm - 1)..npw * lm];
        for (ig, z) in column[..npw].iter_mut().enumerate() {
            let radial = harmonic[ig] * chiq[ig];
            *z = complex_real_product(complex_product(lphase, sk[ig]), radial);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::precision::{complex_sum, scale_parts};
    use crate::pw::atwfc_mod::tests::{gaussian, transform};
    use crate::upf::upf_const::fpi;

    const ALAT: f64 = 8.0;
    const BG: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const XK: [f64; 3] = [0.25, 0.125, -0.0625];

    /// All Miller indices up to n of a simple cubic cell, and the indices
    /// of the list in reverse order.
    struct Sphere {
        mill: FArray<i32, 2>,
        g: FArray<f64, 2>,
        igk: Vec<i32>,
    }

    fn cube(n: i32) -> Sphere {
        let side = 2 * n + 1;
        let count = side.pow(3);
        let mill: Vec<i32> = (0..count)
            .flat_map(|i| [i / side / side - n, i / side % side - n, i % side - n])
            .collect();
        let g = mill.iter().map(|&m| f64::from(m)).collect();
        let shape = [3, mill.len() / 3];
        Sphere {
            mill: FArray::from_vec(shape, [1, 1], mill).unwrap(),
            g: FArray::from_vec(shape, [1, 1], g).unwrap(),
            igk: (1..=count).rev().collect(),
        }
    }

    impl Sphere {
        fn orbitals(
            &self,
            species: &[(&pseudo_upf, &AtwfcTable)],
            ityp: &[usize],
            tau: &[[f64; 3]],
            npwx: usize,
            natomwfc: usize,
        ) -> Result<Vec<Complex64>, ProjectorSetupError> {
            let context = AtomicWfcContext {
                species,
                g: &self.g,
                mill: &self.mill,
                bg: &BG,
                tpiba: tpi / ALAT,
            };
            atomic_wfc_acc(XK, &self.igk, ityp, tau, npwx, natomwfc, context)
        }
    }

    fn tabulated(a: f64, lchi: &[i32], oc: &[f64], qmax: f64) -> (pseudo_upf, AtwfcTable) {
        let (upf, rgrid) = gaussian(a, lchi, oc);
        let mut table = AtwfcTable::default();
        table
            .init_tab_atwfc(qmax * tpi / ALAT, ALAT.powi(3), &upf, &rgrid)
            .unwrap();
        (upf, table)
    }

    #[test]
    fn orbitals_of_one_atom_are_orthonormal_and_skip_negative_occupations() {
        // Overlaps with the periodic images are below 1e-8 for this width.
        let (upf, table) = tabulated(1.5, &[0, 0, 1], &[2.0, -1.0, 0.0], 13.0);
        let sphere = cube(7);
        let npw = sphere.igk.len();
        let npwx = npw + 2;
        let psi = sphere
            .orbitals(&[(&upf, &table)], &[0], &[[0.1, 0.2, 0.3]], npwx, 4)
            .unwrap();
        assert_eq!(psi.len(), 4 * npwx);
        for (i, left) in psi.chunks_exact(npwx).enumerate() {
            assert_eq!(left[npw..], [Complex64::default(); 2]);
            for (j, right) in psi.chunks_exact(npwx).enumerate() {
                let overlap = left
                    .iter()
                    .zip(right)
                    .fold(Complex64::default(), |sum, (&x, &y)| {
                        complex_sum(sum, complex_product(x.conj(), y))
                    });
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((overlap.re - expected).abs() < 1.0e-7, "{i} {j}");
                assert!(overlap.im.abs() < 1.0e-7, "{i} {j}");
            }
        }
    }

    #[test]
    fn columns_follow_the_atoms_with_the_harmonics_in_the_order_of_ylmr2() {
        let (s, s_table) = tabulated(1.5, &[0], &[2.0], 5.0);
        let (p, p_table) = tabulated(1.2, &[1], &[0.0], 5.0);
        let sphere = cube(2);
        let npw = sphere.igk.len();
        let tau = [[0.1, -0.2, 0.3], [0.45, 0.05, -0.15]];
        let psi = sphere
            .orbitals(&[(&s, &s_table), (&p, &p_table)], &[1, 0], &tau, npw, 4)
            .unwrap();
        for (ig, &iig) in sphere.igk.iter().enumerate() {
            let q: [f64; 3] =
                std::array::from_fn(|i| XK[i] + sphere.g.get([i as i32 + 1, iig]).unwrap());
            let modulus = dot(q, q).sqrt();
            let radial = |a, l| transform(a, l, modulus * tpi / ALAT, ALAT.powi(3));
            let [p_phase, s_phase] = tau.map(|tau| phase(tpi * dot(q, tau)));
            // The three p harmonics are z, -x and -y, multiplied by i.
            let p_phase = Complex64 {
                re: -p_phase.im,
                im: p_phase.re,
            };
            let p_scale = (3.0 / fpi).sqrt() * radial(1.2, 1) / modulus;
            let expected = [
                scale_parts(p_phase, p_scale * q[2]),
                scale_parts(p_phase, -p_scale * q[0]),
                scale_parts(p_phase, -p_scale * q[1]),
                scale_parts(s_phase, radial(1.5, 0) / fpi.sqrt()),
            ];
            for (column, z) in psi.chunks_exact(npw).zip(expected) {
                let x = column[ig];
                assert!((x.re - z.re).abs() + (x.im - z.im).abs() < 1.0e-8, "{ig}");
            }
        }
    }

    #[test]
    fn a_wrong_number_of_orbitals_is_an_internal_error() {
        let (upf, table) = tabulated(1.5, &[1], &[1.0], 5.0);
        let sphere = cube(1);
        let count = |natomwfc| {
            let species = [(&upf, &table)];
            sphere.orbitals(&species, &[0], &[[0.0; 3]], sphere.igk.len(), natomwfc)
        };
        assert!(count(3).is_ok());
        for (natomwfc, name) in [(2, "atomic_wfc_lsda"), (4, "atomic_wfc")] {
            let error = count(natomwfc).unwrap_err();
            assert!(matches!(
                error,
                ProjectorSetupError::Projector(ProjectorError::Qe(QeError { routine, .. }))
                    if routine == name
            ));
        }
        let (upf, table) = tabulated(1.5, &[], &[], 5.0);
        let empty = sphere.orbitals(&[(&upf, &table)], &[0], &[[0.0; 3]], 27, 0);
        assert!(empty.unwrap().is_empty());
        let outside = sphere.orbitals(&[], &[0], &[[0.0; 3]], 27, 0);
        assert!(outside.is_err());
    }
}
