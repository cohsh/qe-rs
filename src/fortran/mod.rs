//! Safe representations of the Fortran data and formatted input used by QE.
//!
//! These supporting types are not claims of a complete Fortran runtime port.

mod array;
mod chars;
mod date;
pub mod format;
pub mod formatted_read;
pub mod formatted_write;
pub mod list_read;
mod pointer;
pub(crate) mod stream;
pub(crate) mod unformatted;

pub use array::{ArrayError, FArray};
pub use chars::FChar;
pub(crate) use chars::{find, trim};
pub(crate) use date::date_and_time;
pub use pointer::{FPointer, PointerError};

/// Serial QE communicator declarations shared by FFTXlib and XClib.
/// These are placeholders in the original non-MPI configuration itself.
/// The unit numbers correspond to GNU ISO_FORTRAN_ENV in the reference build.
#[allow(non_upper_case_globals, reason = "Preserve QE I/O unit aliases")]
pub(crate) mod serial {
    pub const MPI_COMM_WORLD: i32 = 0;
    pub const MPI_COMM_NULL: i32 = -1;
    pub const MPI_COMM_SELF: i32 = -2;
    pub const stdout: i32 = 6;
    pub const stderr: i32 = 0;
}

/// Extent for a default INTEGER upper bound with a lower bound of one.
pub(crate) fn extent(n: i32) -> usize {
    usize::try_from(n).unwrap_or(0)
}

/// INT truncates toward zero. NINT breaks half ties away from zero.
/// Check the rounded operand before Rust can saturate an invalid cast.
pub(crate) fn integer_conversion(v: f64, nearest: bool) -> Option<i32> {
    let v = if nearest { v.round() } else { v.trunc() };
    if !v.is_finite() || v < f64::from(i32::MIN) || v > f64::from(i32::MAX) {
        return None;
    }
    Some(v as i32)
}

/// Reserve storage before evaluating its initial value, so allocation
/// failures leave the destination descriptor untouched.
pub(crate) fn workspace<T: Clone + Default, E>(size: usize, failure: E) -> Result<Vec<T>, E> {
    let mut values = Vec::new();
    values.try_reserve_exact(size).map_err(|_| failure)?;
    values.resize(size, T::default());
    Ok(values)
}

/// MAXVAL over a one-based INTEGER section. Keep reads lazy and ordered,
/// including the empty-section result used by the GNU reference build.
pub(crate) fn maxval_i32<E>(n: i32, mut at: impl FnMut(i32) -> Result<i32, E>) -> Result<i32, E> {
    (1..=n).try_fold(i32::MIN, |maximum, i| Ok(maximum.max(at(i)?)))
}

/// A failed ALLOCATE leaves the old descriptor intact. The caller supplies
/// its own diagnostic variant, including the original field name.
pub(crate) fn allocate<T: Default + Clone, const R: usize, E: From<ArrayError>>(
    slot: &mut Option<FArray<T, R>>,
    shape: [usize; R],
    lower: [i32; R],
    name: &'static str,
    already_allocated: fn(&'static str) -> E,
) -> Result<(), E> {
    allocate_with(slot, name, already_allocated, || {
        FArray::uninitialized(shape, lower).map_err(Into::into)
    })
}

/// ALLOCATABLE, TARGET has the same duplicate-allocation check as an
/// ordinary allocatable, but its backing storage can be pointer-associated.
pub(crate) fn allocate_with<T, E>(
    slot: &mut Option<T>,
    name: &'static str,
    already_allocated: fn(&'static str) -> E,
    make: impl FnOnce() -> Result<T, E>,
) -> Result<(), E> {
    if slot.is_some() {
        return Err(already_allocated(name));
    }
    *slot = Some(make()?);
    Ok(())
}

/// Fortran complex storage with equal-precision real and imaginary parts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

pub type Complex64 = Complex<f64>;
pub type Complex32 = Complex<f32>;

impl<T: std::ops::Neg<Output = T>> Complex<T> {
    #[must_use]
    pub fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
}

impl<T: Default> Complex<T> {
    #[must_use]
    pub fn from_real(re: T) -> Self {
        Self {
            re,
            im: T::default(),
        }
    }
}
