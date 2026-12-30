//! QE 7.6 Modules/ions_nose.f90, Copyright (C) 2002-2005 FPMD-CPV groups.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::{
    cell_nose::{leapfrog, shift, velocity},
    ions_base::{Atoms, conform},
};
use crate::basic_algebra_routines::Result;

pub struct Assignment {
    pub atm2nhp: Vec<usize>,
    pub nhpdim: usize,
    pub nhpbeg: usize,
}
impl Atoms<'_> {
    /// Number positive group labels in ascending order, then allocate
    /// separate thermostats to zero-labelled atoms in atom order.
    pub fn set_atmnhp(&self, nhgrp: &[i32]) -> Result<Assignment> {
        conform(self.na.len(), &[nhgrp.len()])?;
        let mut groups: Vec<_> = nhgrp.iter().copied().filter(|&i| i > 0).collect();
        groups.sort_unstable();
        groups.dedup();
        let nhpbeg = usize::from(nhgrp.iter().any(|&i| i < 0));
        let mut nhpdim = nhpbeg + groups.len();
        let mut atm2nhp = Vec::new();
        for (_, is) in self.species() {
            atm2nhp.push(match nhgrp[is] {
                0 => {
                    nhpdim += 1;
                    nhpdim
                }
                x if x > 0 => nhpbeg + 1 + groups.binary_search(&x).expect("represented group"),
                _ => 1,
            });
        }
        Ok(Assignment {
            atm2nhp,
            nhpdim,
            nhpbeg,
        })
    }
}

/// Consecutive thermostat links of length nhpcl for each group.
pub struct Chain {
    pub nhpcl: usize,
    pub qnp: Vec<f64>,
    pub xnhpm: Vec<f64>,
    pub xnhp0: Vec<f64>,
    pub vnhp: Vec<f64>,
}

impl Chain {
    fn check(&self) -> Result<usize> {
        let len = self.qnp.len();
        conform(len, &[self.xnhp0.len(), self.xnhpm.len(), self.vnhp.len()])?;
        if self.nhpcl == 0 || len == 0 || len % self.nhpcl != 0 {
            return Err("inconsistent Nose chain length".into());
        }
        Ok(len / self.nhpcl)
    }
    pub fn ions_nosevel(&mut self, delt: f64) -> Result<()> {
        self.check()?;
        if delt == 0. {
            return Err("zero time step".into());
        }
        for (i, v) in self.vnhp.iter_mut().enumerate() {
            *v = velocity(self.xnhp0[i], self.xnhpm[i], delt, *v);
        }
        Ok(())
    }
    pub fn ions_nose_shiftvar(&mut self, xnhpp: &[f64]) -> Result<()> {
        self.check()?;
        conform(self.qnp.len(), &[xnhpp.len()])?;
        for (i, &v) in xnhpp.iter().enumerate() {
            shift(v, &mut self.xnhp0[i], &mut self.xnhpm[i]);
        }
        Ok(())
    }
    pub fn ions_nose_nrg(&self, gkbt2nhp: &[f64], kbt: f64) -> Result<f64> {
        conform(self.check()?, &[gkbt2nhp.len()])?;
        let mut stmp = 0.;
        for i in 0..self.qnp.len() {
            let t = if i % self.nhpcl == 0 {
                gkbt2nhp[i / self.nhpcl]
            } else {
                kbt
            };
            stmp = stmp + 0.5 * self.qnp[i] * self.vnhp[i] * self.vnhp[i] + t * self.xnhp0[i];
        }
        Ok(stmp)
    }
    pub fn ions_noseupd(
        &mut self,
        delt: f64,
        ekin2nhp: &mut [f64],
        gkbt2nhp: &[f64],
        kbt: f64,
        nhpbeg: usize,
        nhpend: usize,
    ) -> Result<Vec<f64>> {
        let nhpdim = self.check()?;
        conform(nhpdim, &[ekin2nhp.len(), gkbt2nhp.len()])?;
        if nhpbeg > nhpdim || nhpend > 1 || delt == 0. {
            return Err("invalid thermostat bounds or step".into());
        }
        let dt2 = delt.powi(2);
        let mut xnhpp = vec![0.; self.qnp.len()];
        let mut vp1dend = if nhpend == 1 {
            0.5 * delt * self.vnhp[(nhpdim - 1) * self.nhpcl]
        } else {
            0.
        };
        let mut ekinend = 0.;
        self.vnhp[..nhpbeg * self.nhpcl].fill(0.);
        for j in nhpbeg..nhpdim {
            let mut zetfrc = dt2 * (2. * ekin2nhp[j] - gkbt2nhp[j]);
            for link in 0..self.nhpcl {
                let i = link + self.nhpcl * j;
                if self.qnp[i] == 0. {
                    return Err("zero active thermostat mass".into());
                }
                let last = link + 1 == self.nhpcl;
                let force = zetfrc / self.qnp[i];
                let (x, v) = if last && nhpend == 0 {
                    leapfrog(self.xnhp0[i], self.xnhpm[i], force, delt)
                } else {
                    let vp1dlt = if last {
                        vp1dend
                    } else {
                        0.5 * delt * self.vnhp[i + 1]
                    };
                    if vp1dlt == -1. {
                        return Err("singular Nose denominator".into());
                    }
                    let x = (2. * self.xnhp0[i] - (1. - vp1dlt) * self.xnhpm[i] + force)
                        / (1. + vp1dlt);
                    (x, (x - self.xnhpm[i]) / (2. * delt))
                };
                self.vnhp[i] = v;
                xnhpp[i] = x;
                if !last {
                    zetfrc = dt2 * (self.qnp[i] * v.powi(2) - kbt);
                } else if nhpend == 1 {
                    ekinend += self.qnp[i] * v.powi(2);
                    if j + 1 == nhpdim - nhpend {
                        ekin2nhp[nhpdim - 1] = 0.5 * ekinend;
                        vp1dend = 0.;
                    }
                }
            }
        }
        Ok(xnhpp)
    }
}
