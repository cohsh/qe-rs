//! QE 7.6 `EPW/src/utilities/bzgrid.f90`.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2016-2019 Samuel Ponce', Roxana Margine, Feliciano Giustino
//! GPL-2.0-or-later. Rust translation, 2026-12-30.

//! On-demand fine-grid coordinates and one-based labels for k ± q.

use super::interpolation::{Result, require};
use super::kfold::{Grid, Point, backtoBZ, grid_size};
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, integer_conversion};
use crate::pw::geometry::position;
use crate::w90_matrix::dimension;

fn fine_point(i: i32, mesh: Grid) -> Result<Point> {
    let size = grid_size(mesh)?;
    require((1..=size).contains(&i), "mesh index")?;
    let [_, n2, n3] = mesh;
    let i1 = (i - 1) / (n2 * n3);
    let i2 = (i - 1) / n3 - i1 * n2;
    let i3 = (i - 1) - i1 * n2 * n3 - i2 * n3;
    let index = [i1, i2, i3];
    Ok(std::array::from_fn(|j| {
        f64::from(index[j]) / f64::from(mesh[j])
    }))
}

pub fn xkf_otf(ik: i32, nkf: Grid) -> Result<Point> {
    fine_point(ik, nkf)
}
pub fn xqf_otf(iq: i32, nqf: Grid) -> Result<Point> {
    fine_point(iq, nqf)
}

pub fn kpmq_map(xk: Point, xq: Point, sign1: i32, nkf: Grid) -> Result<i32> {
    let mut xxk: Point =
        std::array::from_fn(|i| (xk[i] + f64::from(sign1) * xq[i]) * f64::from(nkf[i]));
    let eps5 = 1.0e-5;
    for x in xxk {
        let ix = integer_conversion(x, true).ok_or(ArrayError::SizeOverflow)?;
        if (x - f64::from(ix)).abs() > eps5 {
            return Err(QeError {
                routine: "kpmq_map",
                message: "k+q does not fall on k-grid",
                code: 1,
            }
            .into());
        }
    }
    backtoBZ(&mut xxk, nkf)?;
    let mut indices = [0; 3];
    for i in 0..3 {
        indices[i] = integer_conversion(xxk[i], true).ok_or(ArrayError::SizeOverflow)?;
        require((0..nkf[i]).contains(&indices[i]), "folded index")?;
    }
    Ok(dimension(position(indices, nkf) + 1)?)
}
