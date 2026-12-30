//! QE 7.6 CPV/src/smallbox_lib.f90, Copyright (C) 2002-2011 Quantum ESPRESSO groups.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::{
    cell_base::{Matrix, Vector, r_to_s3, set_h_ainv},
    fft_smallbox_type::fft_box_descriptor,
    phasefactor::phfacs_x,
    small_box::SmallBox,
};
use crate::{
    basic_algebra_routines::Result,
    fortran::{Complex64, integer_conversion},
    ph::symmetry::cartesian,
    pw::FftDimensions,
};

/// Calculate local box positions and the one-based ultrasoft atom list.
pub fn initbox(
    tau0: &[Vector],
    alat: f64,
    at: &Matrix,
    ainv: &Matrix,
    tvanp: &[bool],
    dfftp: FftDimensions,
    dfftb: &mut fft_box_descriptor,
) -> Result<(Vec<Vector>, Vec<usize>)> {
    let n = dfftb.dimensions;
    let nrb = [n.nr1, n.nr2, n.nr3];
    let nr = [dfftp.nr1, dfftp.nr2, dfftp.nr3];
    if tau0.len() != tvanp.len() || nrb.iter().chain(&nr).any(|&a| a < 1) {
        return Err("invalid small-box geometry".into());
    }
    let mut taub = Vec::new();
    let mut irb = Vec::new();
    for &point in tau0 {
        let mut x = cartesian(ainv, point);
        let mut corner = [0; 3];
        for i in 0..3 {
            x[i] %= 1.;
            if x[i] < 0. {
                x[i] += 1.;
            }
            let scaled = x[i] * f64::from(nr[i]);
            let odd = nrb[i] % 2 != 0;
            let xint = integer_conversion(scaled, odd).ok_or("box index overflow")?;
            let half = nrb[i] / 2;
            corner[i] = xint + 1 - half + i32::from(!odd);
            if corner[i] < 1 {
                corner[i] += nr[i];
            }
            let xmod = scaled - f64::from(xint);
            x[i] = (xmod + f64::from(half) - f64::from(u8::from(!odd))) / f64::from(nr[i]);
        }
        irb.push(corner);
        taub.push(cartesian(at, x).map(|v| v * alat));
    }
    dfftb.fft_box_set(&irb, dfftp, [0; 2], [nr[1], nr[2]])?;
    let iabox = tvanp
        .iter()
        .enumerate()
        .filter_map(|(i, &active)| active.then_some(i + 1))
        .collect();
    Ok((taub, iabox))
}

pub fn phbox(
    taub: &[Vector],
    cell: &SmallBox,
    dfftb: &fft_box_descriptor,
    mill_b: &[[i32; 3]],
) -> Result<Vec<Complex64>> {
    let (_, ainvb) = set_h_ainv(cell.alatb, cell.atb, cell.bgb);
    let taus = r_to_s3(taub, &ainvb);
    let d = dfftb.dimensions;
    Ok(phfacs_x(&taus, [d.nr1, d.nr2, d.nr3], mill_b, mill_b.len())?.eigr)
}
