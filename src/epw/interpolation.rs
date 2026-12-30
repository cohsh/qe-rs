//! QE 7.6 EPW/src/{wannier2bloch,wigner,utilities/{bzgrid,kfold,utilities}}.f90.
//! Copyright (C) 2023-2026 EPW-Collaboration
//! Copyright (C) 2016-2023 EPW-Collaboration
//! Copyright (C) 2016-2019 Samuel Ponce', Roxana Margine, Feliciano Giustino (bzgrid)
//! Copyright (C) 2010-2019 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino (wigner)
//! Copyright (C) 2010-2016 Samuel Ponce', Roxana Margine, Carla Verdi, Feliciano Giustino
//! Copyright (C) 2007-2009 Jesse Noffsinger, Brad Malone, Feliciano Giustino (wigner, kfold)
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Fine grids, degeneracy weights and serial CPU Wannier-to-Bloch transforms.
//! Array shapes supply the explicit dimensions. All input storage is defined
//! and column major. Grid indices and distributed work intervals are one-based.
//! Long-range electrostatic corrections require a separate EPW kernel.

pub use super::bzgrid::{kpmq_map, xkf_otf, xqf_otf};
pub use super::kfold::backtoBZ;
pub use super::utilities::{degenerate_average_cmplx, degenerate_average_real};
pub use super::wannier2bloch::{
    LongRange, dgwan2blochp, dmewan2bloch, dwwan2blochp, ephwan2bloch, ephwan2bloch_batch,
    ephwan2bloch_mem, rrwan2bloch, rrwan2bloch_batch, sthwan2blochp,
};
pub use super::wigner::{WignerRange, wigner_divide_ndegen, wigner_divide_ndegen_epmat};

use crate::blas::matrix::MatrixError;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64, FArray};
use crate::ph::geometry::GeometryError;

#[derive(Debug, Clone, Eq, PartialEq)]
pub enum InterpolationError {
    Array(ArrayError),
    Matrix(MatrixError),
    Geometry(GeometryError),
    Diagnostic(QeError),
    Invalid(&'static str),
    LongRangeRequired,
}
crate::diagnostics::wrap_errors!(
    InterpolationError,
    Array(ArrayError),
    Matrix(MatrixError),
    Geometry(GeometryError),
    Diagnostic(QeError)
);

impl std::fmt::Display for InterpolationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EPW interpolation: {self:?}")
    }
}
impl std::error::Error for InterpolationError {}

pub(super) type Result<T = ()> = std::result::Result<T, InterpolationError>;
pub(super) type Z<const N: usize> = FArray<Complex64, N>;

pub(super) fn require(valid: bool, what: &'static str) -> Result {
    if valid {
        Ok(())
    } else {
        Err(InterpolationError::Invalid(what))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_labels_wrap_and_off_mesh_points_keep_the_diagnostic() {
        let mesh = [3, 2, 4];
        let xk = xkf_otf(24, mesh).unwrap();
        let xq = xqf_otf(14, mesh).unwrap();
        assert_eq!(xk, [2. / 3., 0.5, 0.75]);
        assert_eq!(kpmq_map(xk, xq, 1, mesh).unwrap(), 1);
        assert!(matches!(
            kpmq_map(xk, [0., 0., 0.1], 1, mesh),
            Err(InterpolationError::Diagnostic(QeError {
                routine: "kpmq_map",
                code: 1,
                ..
            }))
        ));
    }

    #[test]
    fn averaging_preserves_the_original_column_for_each_window() {
        let mut x = FArray::from_vec([3, 1, 1], [0; 3], vec![1., 2., 6.]).unwrap();
        let energies = FArray::from_vec([3, 1], [1; 2], vec![0., 0.75e-6, 1.5e-6]).unwrap();
        degenerate_average_real(&mut x, &energies, 1).unwrap();
        assert_eq!(x.data(), &[1.5, 3., 4.]);
    }

    #[test]
    fn local_electron_phonon_range_preserves_unselected_modes() {
        let mut a = FArray::uninitialized([1, 1, 1, 3, 2], [1; 5]).unwrap();
        a.fill(Complex64::from_real(4.));
        let ndegen = FArray::from_vec([1, 2, 1], [1; 3], vec![0, 2]).unwrap();
        let bounds = WignerRange {
            irg_start: 2,
            irn_start: 5,
            irn_stop: 6,
        };
        wigner_divide_ndegen_epmat(&mut a, &ndegen, true, bounds).unwrap();
        let result: Vec<_> = a.data().iter().map(|z| z.re).collect();
        assert_eq!(result, [4., 2., 2., 4., 4., 4.]);
    }

    #[test]
    fn batched_electron_phonon_transform_retains_the_uncompacted_tail() {
        let real = Complex64::from_real;
        let epmatw = FArray::from_vec([1; 4], [1; 4], vec![real(2.)]).unwrap();
        let cuf = FArray::from_vec(
            [1, 1, 4],
            [1; 3],
            vec![real(1.), real(-1.), real(-1.), real(1.)],
        )
        .unwrap();
        let phase =
            FArray::from_vec([1, 4], [1; 2], vec![real(1.), real(2.), real(3.), real(4.)]).unwrap();
        let long = LongRange {
            lpolar: true,
            ..Default::default()
        };
        assert_eq!(
            ephwan2bloch_batch(&epmatw, &cuf, &phase, long),
            Err(InterpolationError::LongRangeRequired)
        );
        let result = ephwan2bloch_batch(
            &epmatw,
            &cuf,
            &phase,
            LongRange {
                long: Some(false),
                ..long
            },
        )
        .unwrap();
        assert_eq!(result.data(), &[real(-2.), real(-6.), real(6.), real(8.)]);
    }
}
