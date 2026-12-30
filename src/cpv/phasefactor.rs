//! QE 7.6 CPV/src/phasefactor.f90, Copyright (C) 2002-2011 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-30.

use crate::constants::tpi;
use crate::diagnostics::QeError;
use crate::fortran::Complex64;
use crate::precision::{complex_product, complex_sum};
use crate::pw::nonlocal::phase;
use crate::w90_matrix::dimension;

/// Miller phases in column-major (G,atom) order, with explicit storage
/// for each axis covering its signed FFT bounds.
pub struct Phases {
    pub axes: [Vec<Complex64>; 3],
    pub eigr: Vec<Complex64>,
    ngw: usize,
    nat: usize,
}

/// Here the source uses repeated complex products along each axis,
/// unlike the direct trigonometric evaluation of the PW path.
pub fn phfacs_x(
    taus: &[[f64; 3]],
    nr: [i32; 3],
    mill: &[[i32; 3]],
    ngw: usize,
) -> Result<Phases, Box<dyn std::error::Error>> {
    for (n, message) in
        nr.into_iter()
            .zip([" nr1 too small ", " nr2 too small ", " nr3 too small "])
    {
        if n < 3 {
            return Err(QeError {
                routine: " phfacs ",
                message,
                code: 1,
            }
            .into());
        }
    }
    if ngw > mill.len() {
        return Err(QeError {
            routine: " phfacs ",
            message: " inconsistent size for eigr ",
            code: dimension(ngw)?,
        }
        .into());
    }
    let nat = taus.len();
    let mut axes: [Vec<_>; 3] = Default::default();
    for (axis, values) in axes.iter_mut().enumerate() {
        let n = nr[axis] as usize;
        let width = 2 * n + 1;
        values.resize(
            width.checked_mul(nat).ok_or("phase storage overflow")?,
            Complex64::default(),
        );
        for (column, tau) in values.chunks_exact_mut(width).zip(taus) {
            let ctep = phase(tpi * tau[axis]);
            let ctem = ctep.conj();
            column[n] = Complex64::from_real(1.);
            for i in 1..=n {
                column[n + i] = complex_product(column[n + i - 1], ctep);
                column[n - i] = complex_product(column[n - i + 1], ctem);
            }
        }
    }
    let mut eigr = vec![Complex64::default(); ngw.checked_mul(nat).ok_or("phase table overflow")?];
    for (ig, miller) in mill[..ngw].iter().enumerate() {
        if (0..3).any(|j| !(-nr[j]..=nr[j]).contains(&miller[j])) {
            return Err("Miller index outside phase table".into());
        }
        for i in 0..nat {
            let value = |j: usize| {
                axes[j][i * (2 * nr[j] as usize + 1)
                    + (i64::from(miller[j]) + i64::from(nr[j])) as usize]
            };
            eigr[ig + i * ngw] = complex_product(complex_product(value(0), value(1)), value(2));
        }
    }
    Ok(Phases {
        axes,
        eigr,
        ngw,
        nat,
    })
}

/// Reuse the products accumulated by phfacs_x for the identical G list.
pub fn strucf_x(
    phases: &Phases,
    ityp: &[usize],
    nsp: usize,
) -> Result<Vec<Complex64>, &'static str> {
    if ityp.len() != phases.nat || ityp.iter().any(|&is| is < 1 || is > nsp) {
        return Err("species indices");
    }
    let ngm = phases.ngw;
    if phases.eigr.len() != ngm * phases.nat {
        return Err("incomplete phase products");
    }
    let mut sfac =
        vec![Complex64::default(); ngm.checked_mul(nsp).ok_or("structure factor storage")?];
    for ig in 0..ngm {
        for (ia, &is) in ityp.iter().enumerate() {
            let dest = &mut sfac[ig + ngm * (is - 1)];
            *dest = complex_sum(*dest, phases.eigr[ig + ngm * ia]);
        }
    }
    Ok(sfac)
}
