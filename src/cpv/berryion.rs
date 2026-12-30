//! Ionic and electronic Berry phases and forces from QE 7.6 CPV/src.
//! berryion.f90 and bforceion.f90, Copyright (C) 2002-2005 Quantum ESPRESSO group.
//! dforceb.f90, Copyright (C) 2002-2008 Quantum ESPRESS0 groups and
//! Copyright (C) 2011 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::{
    cell_base::{Matrix, Vector},
    ions_base::{Atoms, conform},
};
use crate::{
    basic_algebra_routines::Result,
    cell::dot,
    constants::pi,
    fortran::Complex64 as Z,
    ph::geometry::subscript,
    precision::{complex_product as mul, complex_sum as add, scale_parts as scale},
    pw::nonlocal::{phase, product},
};

pub fn g_mes(ipol: i32, at: &Matrix, alat: f64) -> Result<f64> {
    let v = at[subscript(ipol, 3)?];
    let g = 2. * pi / alat / dot(v, v).sqrt();
    if !g.is_finite() || g == 0. {
        return Err("undefined reciprocal spacing".into());
    }
    Ok(g)
}

pub fn enberry(detq: Z, nspin: i32, ipol: i32, at: &Matrix, alat: f64) -> Result<f64> {
    if nspin <= 0 || detq == Z::default() {
        return Err("undefined Berry phase".into());
    }
    Ok(2. / f64::from(nspin) * detq.im.atan2(detq.re) / g_mes(ipol, at, alat)?)
}

/// Matrix inputs in Fortran order. Each atom has nh[ityp] projectors at
/// a zero-based offset. gqq uses its original species and atom dimensions.
pub struct Coupling<'a> {
    pub nh: &'a [usize],
    pub nhm: usize,
    pub nax: usize,
    pub tvanp: &'a [bool],
    pub ofsbeta: &'a [usize],
    pub nkb: usize,
    pub nbsp: usize,
    pub nbspx: usize,
    pub qmatinv: &'a [Z],
    pub bec0: &'a [f64],
    pub becdr: &'a [f64],
    pub gqq: &'a [Z],
}

pub struct Field<'a> {
    pub at: &'a Matrix,
    pub alat: f64,
    pub ipol: i32,
    pub evalue: f64,
    pub tfor: bool,
}
impl Atoms<'_> {
    pub fn berryion(
        &self,
        tau0: &[Vector],
        fion: &mut [Vector],
        zv: &[f64],
        field: &Field<'_>,
    ) -> Result<f64> {
        conform(self.nat(), &[tau0.len(), fion.len()])?;
        conform(self.na.len(), &[zv.len()])?;
        let gmes = g_mes(field.ipol, field.at, field.alat)?;
        let p = subscript(field.ipol, 3)?;
        let mut temp = 0.;
        for (ia, is) in self.species() {
            if field.tfor {
                fion[ia][p] += field.evalue * zv[is];
            }
            temp -= gmes * tau0[ia][p] * zv[is];
        }
        let z = phase(-temp);
        Ok(z.im.atan2(z.re) / gmes)
    }

    pub fn cofcharge(&self, tau: &[Vector], zv: &[f64]) -> Result<Vector> {
        let cdz = self.weighted_sum(tau, zv)?;
        let zmas = self
            .na
            .iter()
            .zip(zv)
            .fold(0., |s, (&na, &z)| s + na as f64 * z);
        if zmas == 0. {
            return Err("zero total ionic charge".into());
        }
        Ok(cdz.map(|x| x / zmas))
    }
    pub fn noforce(&self, fion: &mut [Vector], ipol: i32, zv: &[f64]) -> Result<()> {
        conform(self.nat(), &[fion.len()])?;
        conform(self.na.len(), &[zv.len()])?;
        let p = subscript(ipol, 3)?;
        let mut fcm = 0.;
        let mut tch = 0.;
        for (ia, is) in self.species() {
            fcm += fion[ia][p];
            tch += zv[is];
        }
        if tch == 0. {
            return Err("zero total ionic charge".into());
        }
        fcm /= tch;
        for (ia, is) in self.species() {
            fion[ia][p] -= fcm * zv[is];
        }
        Ok(())
    }

    pub fn bforceion(
        &self,
        fion: &mut [Vector],
        field: &Field<'_>,
        c: &Coupling<'_>,
    ) -> Result<()> {
        if !field.tfor {
            return Ok(());
        }
        let p = subscript(field.ipol, 3)?;
        let gmes = g_mes(field.ipol, field.at, field.alat)?;
        conform(self.nat(), &[fion.len(), c.ofsbeta.len()])?;
        conform(self.na.len(), &[c.nh.len(), c.tvanp.len()])?;
        let matrix = product(c.nkb, c.nbspx)?;
        let block = product(c.nhm, c.nhm)?;
        if c.nbsp > c.nbspx
            || c.bec0.len() < matrix
            || c.becdr.len() < product(3, matrix)?
            || c.qmatinv.len() < product(c.nbspx, c.nbspx)?
            || c.gqq.len() < product(block, product(c.nax, self.na.len())?)?
        {
            return Err("invalid Berry matrix shape".into());
        }
        for (ia, is) in self.species() {
            if !c.tvanp[is] {
                continue;
            }
            let nh = c.nh[is];
            if nh > c.nhm || ia >= c.nax || c.ofsbeta[ia].checked_add(nh).is_none_or(|n| n > c.nkb)
            {
                return Err("invalid augmentation range".into());
            }
            for iv in 0..nh {
                for jv in 0..nh {
                    let inl = c.ofsbeta[ia] + iv;
                    let jnl = c.ofsbeta[ia] + jv;
                    let gqq = c.gqq[iv + c.nhm * jv + block * (ia + c.nax * is)];
                    let first = mul(Z { re: 0., im: gmes }, gqq);
                    let mut temp = Z::default();
                    let mut derivative = [Z::default(); 3];
                    for i in 0..c.nbsp {
                        for j in 0..c.nbsp {
                            let q = c.qmatinv[j + c.nbspx * i];
                            let a = inl + c.nkb * i;
                            let b = jnl + c.nkb * j;
                            temp = add(temp, mul(scale(scale(first, c.bec0[a]), c.bec0[b]), q));
                            for (axis, d) in derivative.iter_mut().enumerate() {
                                let factor = c.becdr[a + matrix * axis] * c.bec0[b]
                                    + c.bec0[a] * c.becdr[b + matrix * axis];
                                *d = add(*d, mul(scale(gqq, factor), q));
                            }
                        }
                    }
                    fion[ia][p] -= 2. * field.evalue * temp.im / gmes;
                    for (f, d) in fion[ia].iter_mut().zip(derivative) {
                        *f -= 2. * field.evalue * d.im / gmes;
                    }
                }
            }
        }
        Ok(())
    }
}
