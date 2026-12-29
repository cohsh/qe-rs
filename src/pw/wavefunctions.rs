//! Serial CPU implementation of QE 7.6 `Modules/wavefunctions.f90`.
//! Copyright (C) 2002-2024 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//!
//! CUDA's pointer evc, use_gpu/istat host registration and deregistration,
//! and the OpenACC device copies are outside this CPU implementation.

use super::PwKernelError;
use crate::fortran::{Complex64, FArray, allocate, extent};

/// Rust owner of the module's SAVE variables. The FFT workspaces have
/// independent lifetimes and are untouched by both routines below.
#[derive(Debug, Default)]
pub struct Wavefunctions {
    pub evc: Option<FArray<Complex64, 2>>,
    pub psic: Option<FArray<Complex64, 1>>,
    pub psic_nc: Option<FArray<Complex64, 2>>,
}

impl Wavefunctions {
    pub fn allocate_wfc(&mut self, npwx: i32, npol: i32, nbnd: i32) -> Result<(), PwKernelError> {
        // The multiplication is a source INTEGER expression before ALLOCATE
        // interprets its result as the combined PW and spin index extent.
        let leading = npwx
            .checked_mul(npol)
            .ok_or(PwKernelError::IntegerOverflow)?;
        allocate(
            &mut self.evc,
            [extent(leading), extent(nbnd)],
            [1, 1],
            "evc",
            PwKernelError::AlreadyAllocated,
        )
    }

    pub fn deallocate_wfc(&mut self) {
        if self.evc.is_some() {
            self.evc = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evc_lifetime_is_independent_of_fft_workspaces() {
        let mut wavefunctions = Wavefunctions {
            psic: Some(FArray::uninitialized([5], [1]).unwrap()),
            psic_nc: Some(FArray::uninitialized([5, 2], [1, 1]).unwrap()),
            ..Wavefunctions::default()
        };
        wavefunctions.allocate_wfc(3, 2, 4).unwrap();
        let marker = Complex64 { re: 2.0, im: -7.0 };
        wavefunctions
            .evc
            .as_mut()
            .unwrap()
            .set([6, 4], marker)
            .unwrap();
        assert_eq!(
            wavefunctions.allocate_wfc(1, 1, 1),
            Err(PwKernelError::AlreadyAllocated("evc"))
        );
        assert_eq!(
            *wavefunctions.evc.as_ref().unwrap().get([6, 4]).unwrap(),
            marker
        );
        wavefunctions.deallocate_wfc();
        wavefunctions.deallocate_wfc();
        assert!(wavefunctions.evc.is_none());
        assert_eq!(wavefunctions.psic.unwrap().shape(), [5]);
        assert_eq!(wavefunctions.psic_nc.unwrap().shape(), [5, 2]);
    }

    #[test]
    fn source_integer_product_precedes_zero_sized_allocation() {
        let mut wavefunctions = Wavefunctions::default();
        assert_eq!(
            wavefunctions.allocate_wfc(i32::MAX, 2, 0),
            Err(PwKernelError::IntegerOverflow)
        );
        assert!(wavefunctions.evc.is_none());
        wavefunctions.allocate_wfc(3, -1, 4).unwrap();
        assert_eq!(wavefunctions.evc.unwrap().shape(), [0, 4]);
    }
}
