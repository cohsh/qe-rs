//! Guiding orbitals from QE 7.6 EPW/src/pw2wan.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2016-2019 Samuel Ponce', Roxana Margine, Feliciano Giustino
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2007-2009 Jesse Noffsinger, Brad Malone, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::low_lvl::*;
use crate::cell::{cross_row, dot};
use crate::constants::{eps6, eps8, pi};
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64, FArray};
use crate::precision::{complex_product, real_complex_product};

fn error(routine: &'static str, message: &'static str) -> QeError {
    QeError {
        routine,
        message,
        code: 1,
    }
}

/// Return the local x, y, z axes as rows.
pub fn set_u_matrix(x: [f64; 3], z: [f64; 3]) -> Result<[[f64; 3]; 3], QeError> {
    let xx = dot(x, x).sqrt();
    if xx < eps6 {
        return Err(error("set_u_matrix", "|xaxis| < eps"));
    }
    let zz = dot(z, z).sqrt();
    if zz < eps6 {
        return Err(error("set_u_matrix", "|zaxis| < eps"));
    }
    let coseno = dot(x, z) / xx / zz;
    if coseno.abs() > eps6 {
        return Err(error("set_u_matrix", "xaxis and zaxis are not orthogonal!"));
    }
    let y = cross_row(z, x, true).map(|v| v / xx / zz);
    Ok([x.map(|v| v / xx), y, z.map(|v| v / zz)])
}

/// A single point from the original r(3,nr) array. Negative l indexes
/// the hybrid orbitals sp, sp2, sp3, sp3d and sp3d2 in that order.
pub fn ylm_wannier(l: i32, mr: i32, r: [f64; 3]) -> Result<f64, QeError> {
    if !(-5..=3).contains(&l) {
        return Err(error("ylm_wannier", "l out of range "));
    }
    let count = if l >= 0 { 2 * l + 1 } else { l.abs() + 1 };
    if !(1..=count).contains(&mr) {
        return Err(error("ylm_wannier", "mr out of range"));
    }
    let rr = dot(r, r).sqrt();
    if rr < eps8 {
        return Err(error("ylm_wannier", "rr too small"));
    }
    let cost = r[2] / rr;
    let phi = if r[0] > eps8 {
        (r[1] / r[0]).atan()
    } else if r[0] < -eps8 {
        (r[1] / r[0]).atan() + pi
    } else {
        (pi / 2.).copysign(r[1])
    };
    let [bs2, bs3, bs6, bs12] = [2f64, 3., 6., 12.].map(|x| 1. / x.sqrt());
    let ylm = match (l, mr) {
        (0, 1) => s(),
        (1, 1) => p_z(cost),
        (1, 2) => px(cost, phi),
        (1, 3) => py(cost, phi),
        (2, 1) => dz2(cost),
        (2, 2) => dxz(cost, phi),
        (2, 3) => dyz(cost, phi),
        (2, 4) => dx2my2(cost, phi),
        (2, 5) => dxy(cost, phi),
        (3, 1) => fz3(cost),
        (3, 2) => fxz2(cost, phi),
        (3, 3) => fyz2(cost, phi),
        (3, 4) => fzx2my2(cost, phi),
        (3, 5) => fxyz(cost, phi),
        (3, 6) => fxx2m3y2(cost, phi),
        (3, 7) => fy3x2my2(cost, phi),
        (-1, 1) => bs2 * (s() + px(cost, phi)),
        (-1, 2) => bs2 * (s() - px(cost, phi)),
        (-2 | -4, 1) => bs3 * s() - bs6 * px(cost, phi) + bs2 * py(cost, phi),
        (-2 | -4, 2) => bs3 * s() - bs6 * px(cost, phi) - bs2 * py(cost, phi),
        (-2 | -4, 3) => bs3 * s() + 2. * bs6 * px(cost, phi),
        (-3, 1) => 0.5 * (s() + px(cost, phi) + py(cost, phi) + p_z(cost)),
        (-3, 2) => 0.5 * (s() + px(cost, phi) - py(cost, phi) - p_z(cost)),
        (-3, 3) => 0.5 * (s() - px(cost, phi) + py(cost, phi) - p_z(cost)),
        (-3, 4) => 0.5 * (s() - px(cost, phi) - py(cost, phi) + p_z(cost)),
        (-4, 4) => bs2 * p_z(cost) + bs2 * dz2(cost),
        (-4, 5) => -bs2 * p_z(cost) + bs2 * dz2(cost),
        (-5, 1) => bs6 * s() - bs2 * px(cost, phi) - bs12 * dz2(cost) + 0.5 * dx2my2(cost, phi),
        (-5, 2) => bs6 * s() + bs2 * px(cost, phi) - bs12 * dz2(cost) + 0.5 * dx2my2(cost, phi),
        (-5, 3) => bs6 * s() - bs2 * py(cost, phi) - bs12 * dz2(cost) - 0.5 * dx2my2(cost, phi),
        (-5, 4) => bs6 * s() + bs2 * py(cost, phi) - bs12 * dz2(cost) - 0.5 * dx2my2(cost, phi),
        (-5, 5) => bs6 * s() - bs2 * p_z(cost) + bs3 * dz2(cost),
        (-5, 6) => bs6 * s() + bs2 * p_z(cost) + bs3 * dz2(cost),
        _ => unreachable!("validated l and mr"),
    };
    Ok(ylm)
}

/// Form two spinor blocks per projector. The negative-spin oblique branch
/// retains the two different denominators in the original expression.
pub fn orient_gf_spinor(
    npw: usize,
    gf: &FArray<Complex64, 2>,
    spin_qaxis: &[[f64; 3]],
    spin_eig: &[i32],
) -> Result<FArray<Complex64, 2>, ArrayError> {
    let [npwx, n_proj] = gf.shape();
    for (expected, actual) in [(n_proj, spin_qaxis.len()), (n_proj, spin_eig.len())] {
        if actual != expected {
            return Err(ArrayError::LengthMismatch { expected, actual });
        }
    }
    if npw > npwx {
        return Err(ArrayError::LengthMismatch {
            expected: npw,
            actual: npwx,
        });
    }
    let width = 2usize.checked_mul(npwx).ok_or(ArrayError::SizeOverflow)?;
    let mut gf_spinor = FArray::uninitialized([width, n_proj], [1; 2])?;
    gf_spinor.fill(Complex64::default());
    for iw in 0..n_proj {
        let [x, y, z] = spin_qaxis[iw];
        let pole = x.abs() < eps6 && y.abs() < eps6;
        let spin_z_pos = pole && (z - 1.).abs() < eps6;
        let spin_z_neg = pole && (z + 1.).abs() < eps6;
        let spin = spin_eig[iw];
        if !matches!(spin, -1 | 1) {
            return Err(ArrayError::IndexOutOfBounds {
                axis: 0,
                index: spin,
                lower: -1,
                extent: 3,
            });
        }
        let fac = if spin_z_pos || spin_z_neg {
            None
        } else {
            let up = 1. / (1. + z).sqrt();
            let (a, b) = if spin == 1 {
                (up * (z + 1.), up)
            } else {
                (up * z, 1. / (1. - z).sqrt())
            };
            Some([
                real_complex_product(a, Complex64::from_real(1.)),
                real_complex_product(b, Complex64 { re: x, im: y }),
            ])
        };
        for ig in 0..npw {
            let value = *gf.get(gf.rebase([ig as i32 + 1, iw as i32 + 1])?)?;
            let start = iw * width + ig;
            if let Some(fac) = fac {
                for (ipol, factor) in fac.into_iter().enumerate() {
                    gf_spinor.set_linear(start + ipol * npwx, complex_product(value, factor))?;
                }
            } else {
                let ipol = if spin_z_pos {
                    (3 - spin) / 2
                } else {
                    (3 + spin) / 2
                };
                gf_spinor.set_linear(start + (ipol as usize - 1) * npwx, value)?;
            }
        }
    }
    Ok(gf_spinor)
}

/// Inputs for EPW's formatted rotation records. For isolated manifolds
/// use an identity subspace matrix at each k point. An external optimal
/// subspace may instead supply more rows than the Wannier dimension.
pub struct BandWindow<'a> {
    pub u_mat_opt: &'a [FArray<Complex64, 2>],
    pub lwindow: &'a [Vec<bool>],
    pub excluded_band: &'a [bool],
    pub ibndkept: &'a [i32],
    pub nbndskip: i32,
    pub lsda: bool,
}

pub fn write_filukk(
    out: &mut impl std::io::Write,
    u_mat: &[FArray<Complex64, 2>],
    wann_centers: &[[f64; 3]],
    window: &mut BandWindow<'_>,
    alat: f64,
) -> crate::basic_algebra_routines::Result<()> {
    use crate::{
        constants::BOHR_RADIUS_SI,
        fortran::{format::Format, stream::record},
        upf::xmltools::r2c,
        w90_matrix::dimension,
        w90_operations::matmul,
    };
    let nbndep = window.ibndkept.len();
    let n = wann_centers.len();
    let nk = u_mat.len();
    if n == 0
        || nk == 0
        || n > nbndep
        || window.u_mat_opt.len() != nk
        || window.lwindow.len() != nk
        || window
            .excluded_band
            .iter()
            .filter(|&&excluded| !excluded)
            .count()
            != nbndep
        || !alat.is_finite()
        || alat <= 0.
    {
        return Err("inconsistent EPW windows".into());
    }
    if window.lsda && window.ibndkept[0] <= window.nbndskip {
        window.nbndskip = window.ibndkept[0]
            .checked_sub(1)
            .ok_or("invalid kept band")?;
    }
    writeln!(out, "{nbndep:12}{:12}", window.nbndskip)?;
    for &index in window.ibndkept {
        writeln!(out, "{index:12}")?;
    }
    for (ik, rotation) in u_mat.iter().enumerate() {
        let ndimwin = window.lwindow[ik].iter().filter(|&&x| x).count();
        let a = &window.u_mat_opt[ik];
        if window.lwindow[ik].len() != nbndep
            || ndimwin < n
            || a.shape()[0] < ndimwin
            || a.shape()[1] != n
        {
            return Err("invalid optimal subspace".into());
        }
        let compact = a
            .as_defined_slice()?
            .chunks_exact(a.shape()[0])
            .flat_map(|column| column[..ndimwin].iter().copied())
            .collect();
        let opt = FArray::from_vec([ndimwin, n], [1; 2], compact)?;
        let u_kc = matmul(&opt, rotation, dimension(n)?, false)?;
        for ibnd in 0..nbndep {
            for iw in 0..n {
                let z = if ibnd < ndimwin {
                    u_kc.data()[ibnd + ndimwin * iw]
                } else {
                    Complex64::default()
                };
                if !z.re.is_finite() || !z.im.is_finite() {
                    return Err("nonfinite EPW rotation".into());
                }
                let field = |x| String::from_utf8(r2c(x));
                writeln!(out, " ({},{})", field(z.re)?, field(z.im)?)?;
            }
        }
    }
    for &value in window.lwindow.iter().flatten().chain(window.excluded_band) {
        writeln!(out, " {}", if value { 'T' } else { 'F' })?;
    }
    let bohr = BOHR_RADIUS_SI * 1e10;
    let format = Format::parse(b"(3E22.12)")?;
    for centre in wann_centers {
        record(out, &format, &centre.map(|x| x / alat / bohr))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn frame_and_hybrid_conventions() {
        let unit = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        assert_eq!(set_u_matrix(unit[0], unit[2]).unwrap(), unit);
        assert!(set_u_matrix(unit[0], unit[0]).is_err());
        assert!(ylm_wannier(-5, 7, unit[0]).is_err());
        let total: f64 = (1..=6)
            .map(|mr| ylm_wannier(-5, mr, unit[0]).unwrap().powi(2))
            .sum();
        assert!((total - 9. / crate::constants::fpi).abs() < 1e-14);
    }
}
