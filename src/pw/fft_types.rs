//! QE 7.6 `FFTXlib/src/fft_types.f90`, grid sizing and indexing.
//! Copyright (C) Quantum ESPRESSO group, GPL-2.0-or-later.
//! Communicator setup, distribution, device state and other descriptor
//! procedures remain outside this implementation.

use super::fft_support::FftBackend;
use super::gk_sort::cartesian_column;
use super::recvec_subs::reciprocal_vector;
use super::{FftDimensions, PwKernelError};
use crate::cell::dot;
use crate::fortran::{FArray, integer_conversion};
use std::ops::{Deref, DerefMut};

/// The three effective grid dimensions share the same storage type used by
/// set_cutoff. nr1x/nr2x/nr3x are the distinct padded leading dimensions.
#[allow(non_camel_case_types, reason = "Retain QE's derived type name")]
#[derive(Debug)]
pub struct fft_type_descriptor {
    pub dimensions: FftDimensions,
    /// Rust selection of the original compile-time FFT support branch.
    pub backend: FftBackend,
    pub nr1x: i32,
    pub nr2x: i32,
    pub nr3x: i32,
    pub lpara: bool,
    pub lgamma: bool,
    pub nproc: i32,
    pub mype: i32,
    pub my_nr2p: i32,
    pub my_i0r2p: i32,
    pub my_i0r3p: i32,
    pub ngm: i32,
    pub isind: Option<FArray<i32, 1>>,
    pub nl: Option<FArray<i32, 1>>,
    pub nlm: Option<FArray<i32, 1>>,
}

impl Deref for fft_type_descriptor {
    type Target = FftDimensions;

    fn deref(&self) -> &Self::Target {
        &self.dimensions
    }
}

impl DerefMut for fft_type_descriptor {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.dimensions
    }
}

impl fft_type_descriptor {
    /// ngm has no declaration initializer in the original module. Require
    /// the caller to supply it, alongside the effective grid dimensions.
    #[must_use]
    pub fn new(dimensions: FftDimensions, ngm: i32) -> Self {
        Self {
            dimensions,
            backend: FftBackend::default(),
            nr1x: 0,
            nr2x: 0,
            nr3x: 0,
            lpara: false,
            lgamma: false,
            nproc: 1,
            mype: 0,
            my_nr2p: 0,
            my_i0r2p: 0,
            my_i0r3p: 0,
            ngm,
            isind: None,
            nl: None,
            nlm: None,
        }
    }

    /// Common padded XY offset with the first coordinate one-based
    /// and the second coordinate zero-based in both source formulas.
    pub(super) fn plane_index(&self, x: i32, y: i32) -> Result<i32, PwKernelError> {
        y.checked_mul(self.nr1x)
            .and_then(|stride| x.checked_add(stride))
            .ok_or(PwKernelError::IntegerOverflow)
    }

    pub(super) fn stick_at(&self, mc: i32) -> Result<i32, PwKernelError> {
        let isind = self
            .isind
            .as_ref()
            .ok_or(PwKernelError::Unallocated("isind"))?;
        Ok(*isind.get([mc])?)
    }
}

/// This private QE routine is exposed for direct comparison with the public
/// descriptor allocator. The normal CPU branch has no __DEBUG writes.
pub fn realspace_grid_init(
    dfft: &mut fft_type_descriptor,
    at: &FArray<f64, 2>,
    bg: &FArray<f64, 2>,
    gcutm: f64,
    fft_fact: Option<&[i32; 3]>,
) -> Result<(), PwKernelError> {
    if dfft.nr1 == 0 || dfft.nr2 == 0 || dfft.nr3 == 0 {
        let estimate = |axis| -> Result<i32, PwKernelError> {
            let column = cartesian_column(at, axis)?;
            integer_conversion(gcutm.sqrt() * dot(column, column).sqrt(), false)
                .and_then(|bound| bound.checked_add(1))
                .ok_or(PwKernelError::IntegerOverflow)
        };
        dfft.nr1 = estimate(1)?;
        dfft.nr2 = estimate(2)?;
        dfft.nr3 = estimate(3)?;

        // The IN descriptor and three INOUT fields alias in the source.
        // grid_set reads only nproc/mype from the descriptor. Copy the
        // three fields back even when a later checked assignment fails.
        let mut dimensions = dfft.dimensions;
        let result = grid_set(
            dfft,
            bg,
            gcutm,
            &mut dimensions.nr1,
            &mut dimensions.nr2,
            &mut dimensions.nr3,
        );
        dfft.dimensions = dimensions;
        result?;

        dfft.nr1 = dfft
            .backend
            .good_fft_order(dfft.nr1, fft_fact.map(|f| f[0]))?;
        dfft.nr2 = dfft
            .backend
            .good_fft_order(dfft.nr2, fft_fact.map(|f| f[1]))?;
        dfft.nr3 = dfft
            .backend
            .good_fft_order(dfft.nr3, fft_fact.map(|f| f[2]))?;
    }
    dfft.nr1x = dfft.backend.good_fft_dimension(dfft.nr1)?;
    dfft.nr2x = dfft.nr2;
    dfft.nr3x = dfft.backend.good_fft_dimension(dfft.nr3)?;
    Ok(())
}

/// The strict cutoff here differs from the inclusive test in ggen.
/// Retain the source k-plane ownership test and all three signed loops,
/// independent of the Gamma-only symmetry used for subsequent G storage.
fn grid_set(
    dfft: &fft_type_descriptor,
    bg: &FArray<f64, 2>,
    gcut: f64,
    nr1: &mut i32,
    nr2: &mut i32,
    nr3: &mut i32,
) -> Result<(), PwKernelError> {
    let mut nb = [0; 3];
    let range = |bound: i32| {
        bound
            .checked_neg()
            .map(|first| first..=bound)
            .ok_or(PwKernelError::IntegerOverflow)
    };
    for k in range(*nr3)? {
        let plane = k.checked_add(*nr3).ok_or(PwKernelError::IntegerOverflow)?;
        if dfft.nproc == 0 {
            return Err(PwKernelError::ZeroDivisor("grid_set"));
        }
        if plane % dfft.nproc == dfft.mype {
            for j in range(*nr2)? {
                for i in range(*nr1)? {
                    let g = reciprocal_vector(bg, i, j, k)?;
                    let gsq = dot(g, g);
                    if gsq < gcut {
                        nb[0] = nb[0].max(i.abs());
                        nb[1] = nb[1].max(j.abs());
                        nb[2] = nb[2].max(k.abs());
                    }
                }
            }
        }
    }
    // Non-MPI build: no MPI_ALLREDUCE. A custom plane partition therefore
    // describes only the partial maxima from this processor's iterations.
    let length = |bound: i32| {
        bound
            .checked_mul(2)
            .and_then(|span| span.checked_add(1))
            .ok_or(PwKernelError::IntegerOverflow)
    };
    *nr1 = length(nb[0])?;
    *nr2 = length(nb[1])?;
    *nr3 = length(nb[2])?;
    Ok(())
}

/// Fortran MOD keeps the dividend's sign. The correction is performed
/// after adding one and is separate from the one-step FFT Miller wrap.
fn stick_coordinate(index: i32, dimension: i32) -> Result<i32, PwKernelError> {
    if dimension == 0 {
        return Err(PwKernelError::ZeroDivisor("fft_stick_index"));
    }
    let result = index
        .checked_rem(dimension)
        .and_then(|r| r.checked_add(1))
        .ok_or(PwKernelError::IntegerOverflow)?;
    if result < 1 {
        return result
            .checked_add(dimension)
            .ok_or(PwKernelError::IntegerOverflow);
    }
    Ok(result)
}

pub fn fft_stick_index(desc: &fft_type_descriptor, i: i32, j: i32) -> Result<i32, PwKernelError> {
    let m1 = stick_coordinate(i, desc.nr1)?;
    let m2 = stick_coordinate(j, desc.nr2)?;
    let mc = desc.plane_index(m1, m2.checked_sub(1).ok_or(PwKernelError::IntegerOverflow)?)?;
    let fft_stick_index = desc.stick_at(mc)?;
    Ok(fft_stick_index)
}

/// Decode the local linear index into zero-based global grid coordinates.
/// Padding locations retain their coordinates and set offrange.
pub fn fft_index_to_3d(
    ir: i32,
    dfft: &fft_type_descriptor,
    i: &mut i32,
    j: &mut i32,
    k: &mut i32,
    offrange: &mut bool,
) -> Result<(), PwKernelError> {
    *i = ir.checked_sub(1).ok_or(PwKernelError::IntegerOverflow)?;
    let plane = dfft
        .nr1x
        .checked_mul(dfft.my_nr2p)
        .ok_or(PwKernelError::IntegerOverflow)?;
    if plane == 0 {
        return Err(PwKernelError::ZeroDivisor("fft_index_to_3d"));
    }
    *k = i.checked_div(plane).ok_or(PwKernelError::IntegerOverflow)?;
    let remainder = |value: i32, stride: i32, quotient: i32| {
        stride
            .checked_mul(quotient)
            .and_then(|used| value.checked_sub(used))
            .ok_or(PwKernelError::IntegerOverflow)
    };
    *i = remainder(*i, plane, *k)?;
    *j = i
        .checked_div(dfft.nr1x)
        .ok_or(PwKernelError::IntegerOverflow)?;
    *i = remainder(*i, dfft.nr1x, *j)?;
    *j = j
        .checked_add(dfft.my_i0r2p)
        .ok_or(PwKernelError::IntegerOverflow)?;
    *k = k
        .checked_add(dfft.my_i0r3p)
        .ok_or(PwKernelError::IntegerOverflow)?;
    *offrange = *i < 0 || *i >= dfft.nr1 || *j < 0 || *j >= dfft.nr2 || *k < 0 || *k >= dfft.nr3;
    Ok(())
}

#[cfg(test)]
pub(super) fn identity() -> FArray<f64, 2> {
    FArray::from_vec(
        [3, 3],
        [1, 1],
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    )
    .unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn automatic_grid_replaces_partial_input_and_excludes_the_touching_shell() {
        let mut dfft = fft_type_descriptor::new(FftDimensions::default(), 0);
        dfft.nr2 = 73;
        let basis = identity();
        realspace_grid_init(&mut dfft, &basis, &basis, 9.0, None).unwrap();
        // |G|=3 touches the image and is excluded by grid_set's strict test.
        assert_eq!([dfft.nr1, dfft.nr2, dfft.nr3], [5; 3]);
        assert_eq!([dfft.nr1x, dfft.nr2x, dfft.nr3x], [5; 3]);
        dfft.nr1 = 0;
        realspace_grid_init(&mut dfft, &basis, &basis, 9.0, Some(&[2, 3, 4])).unwrap();
        assert_eq!([dfft.nr1, dfft.nr2, dfft.nr3], [6, 6, 8]);
    }

    #[test]
    fn explicit_grid_bypasses_cutoff_and_order_but_still_pads_first_and_last() {
        let mut dfft = fft_type_descriptor::new(
            FftDimensions {
                nr1: 4,
                nr2: 8,
                nr3: 16,
            },
            0,
        );
        dfft.backend = FftBackend::LinuxEssl;
        let unavailable = FArray::uninitialized([3, 3], [1, 1]).unwrap();
        realspace_grid_init(
            &mut dfft,
            &unavailable,
            &unavailable,
            f64::NAN,
            Some(&[0; 3]),
        )
        .unwrap();
        assert_eq!([dfft.nr1x, dfft.nr2x, dfft.nr3x], [5, 8, 17]);
    }

    #[test]
    fn second_factor_failure_keeps_first_order_and_all_previous_padding() {
        let mut dfft = fft_type_descriptor::new(FftDimensions::default(), 0);
        dfft.nr1x = 91;
        let basis = identity();
        assert!(matches!(
            realspace_grid_init(&mut dfft, &basis, &basis, 4.5, Some(&[2, 0, 4])),
            Err(PwKernelError::Qe(_))
        ));
        assert_eq!([dfft.nr1, dfft.nr2, dfft.nr3], [6, 5, 5]);
        assert_eq!([dfft.nr1x, dfft.nr2x, dfft.nr3x], [91, 0, 0]);
    }

    #[test]
    fn non_mpi_grid_set_respects_local_plane_ownership() {
        let mut dfft = fft_type_descriptor::new(FftDimensions::default(), 0);
        dfft.nproc = 2;
        let basis = identity();
        for (mype, expected) in [(0, [3, 3, 1]), (1, [1, 1, 3])] {
            dfft.mype = mype;
            let (mut nr1, mut nr2, mut nr3) = (2, 2, 2);
            grid_set(&dfft, &basis, 1.5, &mut nr1, &mut nr2, &mut nr3).unwrap();
            assert_eq!([nr1, nr2, nr3], expected);
        }
    }

    #[test]
    fn realspace_indices_keep_padding_negative_remainder_and_global_offsets() {
        let mut dfft = fft_type_descriptor::new(
            FftDimensions {
                nr1: 3,
                nr2: 5,
                nr3: 4,
            },
            0,
        );
        dfft.nr1x = 4;
        dfft.my_nr2p = 2;
        dfft.my_i0r2p = 3;
        dfft.my_i0r3p = 1;
        let (mut i, mut j, mut k, mut offrange) = (0, 0, 0, false);
        for (ir, expected) in [
            (1, (0, 3, 1, false)),
            (4, (3, 3, 1, true)),
            (15, (2, 4, 2, false)),
            (25, (0, 3, 4, true)),
            (0, (-1, 3, 1, true)),
        ] {
            fft_index_to_3d(ir, &dfft, &mut i, &mut j, &mut k, &mut offrange).unwrap();
            assert_eq!((i, j, k, offrange), expected);
        }
        dfft.my_nr2p = 0;
        assert!(matches!(
            fft_index_to_3d(7, &dfft, &mut i, &mut j, &mut k, &mut offrange),
            Err(PwKernelError::ZeroDivisor("fft_index_to_3d"))
        ));
        assert_eq!(i, 6);
    }

    #[test]
    fn stick_lookup_wraps_multiple_periods_before_padded_plane_indexing() {
        let mut desc = fft_type_descriptor::new(FftDimensions::default(), 0);
        desc.nr1 = 4;
        desc.nr2 = 3;
        desc.nr1x = 6;
        desc.isind = Some(FArray::from_vec([18], [1], (1..=18).collect()).unwrap());
        assert_eq!(fft_stick_index(&desc, -5, -4), Ok(16));
        assert_eq!(fft_stick_index(&desc, 7, 5), Ok(16));
        assert_eq!(fft_stick_index(&desc, -8, 6), Ok(1));
        desc.isind.as_mut().unwrap().set([16], 0).unwrap();
        assert_eq!(fft_stick_index(&desc, 3, -1), Ok(0));
    }

    #[test]
    fn invalid_mod_and_index_overflow_precede_stick_read() {
        let mut desc = fft_type_descriptor::new(FftDimensions::default(), 1);
        assert!(matches!(
            fft_stick_index(&desc, 0, 0),
            Err(PwKernelError::ZeroDivisor(_))
        ));
        desc.nr1 = 2;
        desc.nr2 = 3;
        desc.nr1x = i32::MAX;
        assert_eq!(
            fft_stick_index(&desc, 0, 2),
            Err(PwKernelError::IntegerOverflow)
        );
        assert_eq!(
            fft_stick_index(&desc, 0, 0),
            Err(PwKernelError::Unallocated("isind"))
        );
    }
}
