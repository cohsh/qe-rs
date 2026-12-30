//! QE 7.6 EPW/src/io/io.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::{
    kfold::{Grid, KMap, createkmap2},
    utilities::{Lattice, Point},
};
use crate::{
    basic_algebra_routines::Result,
    fortran::{
        list_read::ListValue::{Complex, Logical},
        stream,
    },
    w90_matrix::Matrix,
    w90_postw90_common::zero_matrix,
};
use std::io::BufRead;

/// Each rotation has nbndep rows and nbndsub columns. The k+q quantities
/// refer to the original matrix and energy-window storage through kmap.
pub struct Rotations {
    pub cu: Vec<Matrix>,
    pub lwin: Vec<Vec<bool>>,
    pub exband: Vec<bool>,
    pub w_centers: Vec<Point>,
    pub map: KMap,
}

impl Rotations {
    pub fn shifted(&self, ik: usize) -> Option<(&Matrix, &[bool])> {
        let jk = self.map.kmap.get(ik.checked_sub(1)?)?.checked_sub(1)?;
        Some((self.cu.get(jk)?, self.lwin.get(jk)?))
    }
}

fn mask(input: &mut impl BufRead, len: usize) -> Result<Vec<bool>> {
    (0..len)
        .map(|_| {
            let mut fields = [Logical(None)];
            if stream::read_list(input, &mut fields)? == 0 {
                if let [Logical(Some(value))] = fields {
                    return Ok(value);
                }
            }
            Err("invalid EPW window record".into())
        })
        .collect()
}

/// Read EPW's formatted rotation file and construct the serial k+q view.
/// Each dimension comes from the calling calculation.
#[allow(
    clippy::too_many_arguments,
    reason = "Explicit band and lattice dimensions"
)]
pub fn loadumat(
    input: &mut impl BufRead,
    nbnd: usize,
    nbndep: usize,
    nbndsub: usize,
    xxq: &mut Point,
    xk_all: &mut [Point],
    mesh: Grid,
    at: &Lattice,
    bg: &Lattice,
) -> Result<Rotations> {
    let [declared, _] = stream::integers(input)?;
    if nbndsub == 0
        || xk_all.is_empty()
        || nbndep < nbndsub
        || nbnd < nbndep
        || usize::try_from(declared)? != nbndep
    {
        return Err("invalid EPW rotation dimensions".into());
    }
    for _ in 0..nbndep {
        let [_] = stream::integers(input)?;
    }
    let mut cu = Vec::new();
    for _ in 0..xk_all.len() {
        let mut u = zero_matrix([nbndep, nbndsub])?;
        for ibnd in 0..nbndep {
            for jbnd in 0..nbndsub {
                let mut field = [Complex(None)];
                if stream::read_list(input, &mut field)? != 0 {
                    return Err("invalid EPW rotation".into());
                }
                let [Complex(Some(z))] = field else {
                    return Err("undefined EPW rotation".into());
                };
                u.set_linear(ibnd + nbndep * jbnd, z)?;
            }
        }
        cu.push(u);
    }
    let lwin = (0..xk_all.len())
        .map(|_| mask(input, nbndep))
        .collect::<Result<_>>()?;
    let exband = mask(input, nbnd)?;
    let w_centers = (0..nbndsub)
        .map(|_| stream::reals(input))
        .collect::<Result<_>>()?;
    let map = createkmap2(xxq, xk_all, mesh, at, bg)?;
    Ok(Rotations {
        cu,
        lwin,
        exband,
        w_centers,
        map,
    })
}
