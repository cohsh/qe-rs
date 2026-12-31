//! QE 7.6 serial q-point geometry and lattice response.
//! LR_Modules/{setqmod,sgam_lr}.f90, Copyright (C) 2001-2018 Quantum ESPRESSO group.
//! PW/src/set_kplusq.f90 and LR_Modules/set_kplusq_nc.f90, Copyright (C) 2001
//! PWSCF group.
//! LR_Modules/mode_group.f90, Copyright (C) 2001-2008 Quantum ESPRESSO group.
//! LR_Modules/qdipol_cryst.f90, Copyright (C) 2001-2016 Quantum ESPRESSO group.
//! Modules/cryst_to_car_2d.f90, Copyright (C) 2016 National Institute of Advanced
//! Industrial Science and Technology (AIST). Modules/generate_k_along_lines.f90.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Symmetry operations are column-major. Matrix rows and explicit mode
//! indices in the public interface follow the one-based Fortran indices.
use super::{
    geometry::{
        Cartesian, Image, Tensor, Translations, difference, require, subscript, translation_phase,
    },
    symmetry::{Symmetry, cartesian},
};
use crate::{
    basic_algebra_routines::Result,
    cell::dot,
    diagnostics::QeError,
    fortran::Complex64 as Z,
    precision::{complex_product as mul, complex_sum as add, real_complex_product as scale},
    pw::geometry::trnvecc,
    w90_ws_distance::squared,
};

pub fn generate_k_along_lines(
    xkaux: &[Cartesian],
    wkaux: &[i32],
) -> Result<(Vec<Cartesian>, Vec<f64>)> {
    let mut xk = vec![*xkaux.first().ok_or("empty k path")?];
    let mut wk = vec![0.];
    require(xkaux.len(), &[wkaux.len()])?;
    for (i, pair) in xkaux.windows(2).enumerate() {
        match wkaux[i] {
            n if n > 0 => {
                let delta = 1. / f64::from(n);
                let direction = difference(pair[1], pair[0]);
                for j in 1..=n {
                    let point =
                        std::array::from_fn(|a| pair[0][a] + delta * f64::from(j) * direction[a]);
                    let xkmod = squared(point, xk[xk.len() - 1]).sqrt();
                    xk.push(point);
                    wk.push(wk[wk.len() - 1] + xkmod);
                }
            }
            0 => {
                xk.push(pair[1]);
                wk.push(wk[wk.len() - 1]);
            }
            _ => {
                return Err(QeError {
                    routine: "generate_k_along_lines",
                    message: "wrong number of points",
                    code: i32::try_from(i + 2)?,
                }
                .into());
            }
        }
    }
    Ok((xk, wk))
}

pub fn generate_k_in_plane(
    xkaux: &[Cartesian],
    wkaux: &[i32],
) -> Result<(Vec<Cartesian>, Vec<f64>)> {
    require(3, &[xkaux.len(), wkaux.len()])?;
    let [nx, ny] = [wkaux[1], wkaux[2]];
    if nx < 2 || ny < 2 {
        return Err("plane dimensions must exceed one".into());
    }
    let nkstot = nx.checked_mul(ny).ok_or("plane size overflow")?;
    let increment =
        |axis: usize| difference(xkaux[axis], xkaux[0]).map(|v| v / (f64::from(wkaux[axis]) - 1.));
    let (dkx, dky) = (increment(1), increment(2));
    let mut xk = Vec::new();
    for i in 0..nx {
        for j in 0..ny {
            xk.push(std::array::from_fn(|a| {
                xkaux[0][a] + dkx[a] * f64::from(i) + dky[a] * f64::from(j)
            }));
        }
    }
    Ok((xk, vec![1. / f64::from(nkstot); nkstot as usize]))
}

pub fn cryst_to_cart_2d(vec: &mut [[f64; 2]], trmat: &Tensor, iflag: i32) {
    for v in vec {
        if iflag > 0 {
            *v = std::array::from_fn(|i| trmat[0][i] * v[0] + trmat[1][i] * v[1]);
        } else if iflag < 0 {
            *v = std::array::from_fn(|i| trmat[i][0] * v[0] + trmat[i][1] * v[1]);
        }
    }
}

pub fn setqmod(xq: Cartesian, g: &[Cartesian]) -> (Vec<f64>, Vec<Cartesian>) {
    g.iter()
        .map(|v| {
            let qpg = std::array::from_fn(|a| xq[a] + v[a]);
            (dot(qpg, qpg), qpg)
        })
        .unzip()
}

/// Replace every k point by a group of N points and keep its weight on the
/// first of them. The list grows in place from its last point. The lengths
/// of xk and wk are the maximum number of points npk.
fn spread_k_points<const N: usize>(
    xk: &mut [Cartesian],
    wk: &mut [f64],
    nks: &mut usize,
    points: impl Fn(Cartesian) -> [Cartesian; N],
) -> Result<()> {
    let total = nks.checked_mul(N).ok_or("point count overflow")?;
    if xk.len().min(wk.len()) < total {
        return Err(QeError {
            routine: "set_kplusq",
            message: "too many k points",
            code: i32::try_from(*nks)?,
        }
        .into());
    }
    for ik in (0..*nks).rev() {
        let first = N * ik;
        let group = points(xk[ik]);
        xk[first..first + N].copy_from_slice(&group);
        wk[first] = wk[ik];
        wk[first + 1..first + N].fill(0.);
    }
    *nks = total;
    Ok(())
}

/// The smallest xq that these routines distinguish from the zone center.
fn is_gamma(xq: Cartesian) -> bool {
    xq.iter().all(|x| x.abs() < 1.0e-12)
}

/// Let every k point be followed by k+q with zero weight. At the zone
/// center the list stays as it is.
pub fn set_kplusq(
    xk: &mut [Cartesian],
    wk: &mut [f64],
    xq: Cartesian,
    nks: &mut usize,
) -> Result<()> {
    if is_gamma(xq) {
        return Ok(());
    }
    spread_k_points(xk, wk, nks, |k| [k, std::array::from_fn(|a| k[a] + xq[a])])
}

/// The points k, k+q, -k and -k-q of a noncollinear magnetic crystal, or k
/// and -k at the zone center.
pub fn set_kplusq_nc(
    xk: &mut [Cartesian],
    wk: &mut [f64],
    xq: Cartesian,
    nks: &mut usize,
) -> Result<()> {
    if is_gamma(xq) {
        return spread_k_points(xk, wk, nks, |k| [k, k.map(|x| -x)]);
    }
    spread_k_points(xk, wk, nks, |k| {
        [
            k,
            std::array::from_fn(|a| k[a] + xq[a]),
            k.map(|x| -x),
            std::array::from_fn(|a| -k[a] - xq[a]),
        ]
    })
}

pub fn sgam_lr(
    group: &Symmetry<'_>,
    irt: &[Image],
    tau: &[Cartesian],
) -> Result<Vec<Translations>> {
    require(tau.len(), &[irt.len()])?;
    let nsym = usize::try_from(group.nsym)?;
    require(nsym, &[48])?;
    let xau: Vec<_> = tau.iter().map(|&v| group.bg.map(|b| dot(b, v))).collect();
    let mut rtau = vec![[[0.; 3]; 48]; tau.len()];
    for isym in 0..nsym {
        for na in 0..tau.len() {
            let nb = subscript(irt[na][isym], tau.len())?;
            let ft = std::array::from_fn(|ipol| {
                dot(group.s[isym][ipol].map(f64::from), xau[na]) - xau[nb][ipol]
            });
            rtau[na][isym] = cartesian(group.at, ft);
        }
    }
    Ok(rtau)
}

/// Restrict a candidate group to the little group of a single displacement.
pub fn mode_group(
    modenum: i32,
    xq: Cartesian,
    group: &Symmetry<'_>,
    irt: &[Image],
    minus_q: bool,
    rtau: &[Translations],
    sym: &mut [bool; 48],
) -> Result<()> {
    let nat = irt.len();
    require(nat, &[rtau.len()])?;
    let nrot = usize::try_from(group.nsym)?;
    require(nrot, &[48])?;
    if modenum < 1 || modenum as usize > 3 * nat {
        return Err(QeError {
            routine: "mode_group",
            message: "wrong modenum",
            code: 1,
        }
        .into());
    }
    let mut u = vec![[Z::default(); 3]; nat];
    let mode = modenum as usize - 1;
    u[mode / 3][mode % 3] = Z::from_real(1.);
    for v in &mut u {
        trnvecc(v, group.at, group.bg, -1);
    }
    for isym in 0..nrot {
        if !sym[isym] {
            continue;
        }
        let mut work_u = u.clone();
        let mut work_ru = vec![[Z::default(); 3]; nat];
        for na in 0..nat {
            let sna = subscript(irt[na][isym], nat)?;
            let fase = translation_phase(xq, rtau[na][isym], !(isym + 1 == nrot && minus_q));
            for ipol in 0..3 {
                for jpol in 0..3 {
                    let term = scale(f64::from(group.s[isym][ipol][jpol]), work_u[na][jpol]);
                    work_ru[sna][ipol] = add(work_ru[sna][ipol], mul(term, fase));
                }
            }
        }
        let mut sum = Z::default();
        for na in 0..nat {
            trnvecc(&mut work_ru[na], group.at, group.bg, 1);
            trnvecc(&mut work_u[na], group.at, group.bg, 1);
            for ipol in 0..3 {
                sum = add(sum, mul(work_u[na][ipol].conj(), work_ru[na][ipol]));
            }
        }
        if (sum.re.hypot(sum.im) - 1.).abs() > 1.0e-7 {
            sym[isym] = false;
        }
    }
    Ok(())
}

/// Transform one species' dipole matrices in place. The optional
/// spin-orbit array has dimensions (nhm,nhm,nspin,3).
pub fn qdipol_cryst(
    at: &Tensor,
    nh: usize,
    nhm: usize,
    dpqq: &mut [f64],
    mut dpqq_so: Option<&mut [Z]>,
) -> Result<()> {
    let stride = nhm.checked_mul(nhm).ok_or("dipole matrix overflow")?;
    let length = stride.checked_mul(3).ok_or("dipole table overflow")?;
    if nh > nhm || dpqq.len() != length {
        return Err("invalid dipole matrix".into());
    }
    if length == 0 {
        return Ok(());
    }
    if dpqq_so.as_ref().is_some_and(|v| v.len() % length != 0) {
        return Err("invalid spin dipole matrix".into());
    }
    for ih in 0..nh {
        for jh in 0..nh {
            let p = ih + nhm * jh;
            if let Some(so) = dpqq_so.as_deref_mut() {
                let nspin = so.len() / length;
                for is in 0..nspin {
                    let v: [Z; 3] = std::array::from_fn(|a| so[p + stride * (is + nspin * a)]);
                    let fact_so = at
                        .map(|c| add(add(scale(c[0], v[0]), scale(c[1], v[1])), scale(c[2], v[2])));
                    for a in 0..3 {
                        so[p + stride * (is + nspin * a)] = fact_so[a];
                    }
                }
            }
            let v = std::array::from_fn(|a| dpqq[p + stride * a]);
            let fact = at.map(|c| dot(c, v));
            for a in 0..3 {
                dpqq[p + stride * a] = fact[a];
            }
        }
    }
    Ok(())
}
