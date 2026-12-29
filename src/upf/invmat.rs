//! QE 7.6 `upflib/upf_invmat.f90`, complete numerical subroutine.
//! Copyright (C) 2016 Quantum ESPRESSO group. GPL-2.0-or-later; see License.
//! Fixed QE commit: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
//! The original two LAPACK calls execute Rust ports. A is unchanged; A_INV
//! keeps the original copy, factorization and inverse updates on failure.

//! Original names a, a_inv, ipiv, work, info and lwork are retained; lda is the
//! original `lda=n` leading-dimension binding. InvmatError, allocate, checked
//! extent/count/size/index values and the mutable `matrix` prefix borrow are
//! Rust additions. `matrix` represents the original a_inv actual argument.

use super::error::{UpfStop, upf_error};
use crate::fortran::{ArrayError, FArray};
use crate::lapack::{LapackError, inverse::DGETRI, lu::DGETRF};
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum InvmatError {
    Array(ArrayError),
    Lapack(LapackError),
    Stop(UpfStop),
    IntegerOverflow,
    AllocationFailure,
}
impl fmt::Display for InvmatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UPF invmat: {self:?}")
    }
}
impl std::error::Error for InvmatError {}
crate::diagnostics::wrap_errors!(
    InvmatError,
    Array(ArrayError),
    Lapack(LapackError),
    Stop(UpfStop)
);

fn allocate<T: Default + Clone>(n: usize) -> Result<Vec<T>, InvmatError> {
    super::storage::workspace(n, InvmatError::AllocationFailure)
}

/// Fortran explicit-shape (n,n) association uses the contiguous prefix even
/// when an actual array has different lower bounds or a larger shape. The
/// entire actual output becomes undefined on entry (F2018 19.6.6(15)(c)); only
/// the dummy's prefix is subsequently defined. The suffix is never read.
pub fn invmat(n: i32, a: &FArray<f64, 2>, a_inv: &mut FArray<f64, 2>) -> Result<(), InvmatError> {
    let extent = crate::fortran::extent(n);
    let count = extent
        .checked_mul(extent)
        .ok_or(InvmatError::IntegerOverflow)?;
    a_inv.undefine();
    let lwork = 64_i32.checked_mul(n).ok_or(InvmatError::IntegerOverflow)?;
    for size in [a.len(), a_inv.len()] {
        if size < count {
            return Err(ArrayError::LinearIndexOutOfBounds {
                index: count - 1,
                size,
            }
            .into());
        }
    }
    let mut ipiv: Vec<i32> = allocate(extent)?;
    let mut work: Vec<f64> = allocate(crate::fortran::extent(lwork))?;
    for i in 0..count {
        if !a.defined()[i] {
            return Err(ArrayError::UndefinedElement { offset: i }.into());
        }
        a_inv.set_linear(i, a.data()[i])?;
    }
    let matrix = a_inv.defined_prefix_mut(count)?;
    let lda = n;
    let info = DGETRF(n, n, matrix, lda, &mut ipiv)?;
    upf_error(
        b"invmat",
        b"error in DGETRF",
        info.checked_abs().ok_or(InvmatError::IntegerOverflow)?,
    )?;
    let info = DGETRI(n, matrix, lda, &ipiv, &mut work, lwork)?;
    upf_error(
        b"invmat",
        b"error in DGETRI",
        info.checked_abs().ok_or(InvmatError::IntegerOverflow)?,
    )?;
    Ok(())
}
