// Direct port of the pinned LAPACK DPTSV dependency closure, excluding the
// separately ported DSCAL. external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation; 2000-2017 University of California Berkeley; 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.

//! Reference LAPACK tridiagonal solver and complete environment helpers.
//! The Fortran interfaces use column-major storage. The LAPACKE interfaces
//! support both orders. Original INFO and partial updates are retained.
//! An original XERBLA STOP is a structured error, separate from safe Rust
//! storage/overflow constraints. Arrays must not alias. No FFI is used.
#![allow(non_snake_case)]

use crate::fortran::FChar;
use std::fmt;

// Matrix storage and reduction primitives.
pub mod amv;
pub mod aux_matrix;
pub mod auxiliary;
pub mod complex_division;
pub mod lapacke;
pub mod linear;
pub mod norms;
pub mod other_norms;
pub mod storage_norms;

pub use complex_division::{CLADIV, DLADIV, DLADIV1, DLADIV2, SLADIV, SLADIV1, SLADIV2, ZLADIV};

// Factorizations, refinement and condition estimates.
pub mod band_lu;
pub mod cholesky;
pub mod equilibration;
pub mod factor_ops;
pub mod growth;
/// Bunch-Kaufman factorization and symmetric solves.
#[doc(alias = "Bunch-Kaufman")]
pub mod indefinite;
pub mod inverse;
pub mod lu;
pub mod positive_tridiagonal;
pub use positive_tridiagonal::{DPTSV, DPTTRF, DPTTRS, DPTTS2};
pub mod estimates;
pub mod general_refine;
/// Equality-constrained least squares and Gauss-Markov models.
#[doc(alias = "Gauss-Markov")]
pub mod generalized_qr;
pub mod gt_refine;
pub mod structured_refine;
pub mod triangle_solve;
pub mod tridiagonal;

// Orthogonal and unitary transforms and eigenproblems.
pub mod block_reflector;
pub mod hermitian;
pub mod orthogonal;
pub mod reduction_q;
pub mod reflector;
/// Upper-trapezoidal factorization and application of Z.
#[doc(alias = "TZRZF")]
pub mod rz;
pub mod selected_eigen;
pub mod spectrum;
pub mod unitary;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct XerblaOutput {
    pub routine: Vec<u8>,
    pub argument: i32,
    pub stdout: Vec<u8>,
    /// The reference executes a bare STOP, not a RETURN or ERROR STOP.
    pub stop: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LapackError {
    Dense(crate::dense::DenseError),
    Matrix(crate::blas::matrix::MatrixError),
    Xerbla {
        info: i32,
        event: XerblaOutput,
    },
    InsufficientStorage {
        array: &'static str,
        required: usize,
        actual: usize,
    },
    IntegerOverflow,
    AllocationFailure,
    UndefinedIntegerConversion,
    InvalidArgument(&'static str),
    Blas(crate::blas::vector::VectorError),
}
impl fmt::Display for LapackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LAPACK: {self:?}")
    }
}
impl std::error::Error for LapackError {}
impl From<crate::dense::DenseError> for LapackError {
    fn from(value: crate::dense::DenseError) -> Self {
        Self::Dense(value)
    }
}
impl From<crate::blas::matrix::MatrixError> for LapackError {
    fn from(value: crate::blas::matrix::MatrixError) -> Self {
        Self::Matrix(value)
    }
}
impl From<crate::blas::vector::VectorError> for LapackError {
    fn from(value: crate::blas::vector::VectorError) -> Self {
        Self::Blas(value)
    }
}

/// Original XERBLA WRITE followed by bare STOP, represented without terminating
/// the host process. Integer I2 overflow is printed as two asterisks.
pub fn XERBLA(SRNAME: &[u8], INFO: i32) -> XerblaOutput {
    let routine = crate::fortran::trim(SRNAME).to_vec();
    let number = INFO.to_string();
    let number = if number.len() > 2 {
        "**".into()
    } else {
        format!("{INFO:2}")
    };
    let mut stdout = b" ** On entry to ".to_vec();
    stdout.extend(&routine);
    stdout.extend(format!(" parameter number {number} had an illegal value\n").as_bytes());
    XerblaOutput {
        routine,
        argument: INFO,
        stdout,
        stop: true,
    }
}
fn illegal(routine: &[u8], info: i32) -> LapackError {
    LapackError::Xerbla {
        info,
        event: XERBLA(routine, -info),
    }
}
fn storage(array: &'static str, actual: usize, required: usize) -> Result<(), LapackError> {
    if actual < required {
        Err(LapackError::InsufficientStorage {
            array,
            required,
            actual,
        })
    } else {
        Ok(())
    }
}
pub(crate) fn matrix_storage_for(
    array: &'static str,
    n: i32,
    nrhs: i32,
    ldb: i32,
    actual: usize,
) -> Result<(), LapackError> {
    if n <= 0 || nrhs <= 0 {
        return Ok(());
    }
    // B(i,j) address arithmetic is native-sized, not a default INTEGER
    // multiplication expression in the original Fortran source.
    let last = ((nrhs - 1) as usize)
        .checked_mul(ldb as usize)
        .and_then(|x| x.checked_add(n as usize))
        .ok_or(LapackError::IntegerOverflow)?;
    storage(array, actual, last)
}

fn checked_int(value: f32) -> Result<i32, LapackError> {
    if !value.is_finite()
        || f64::from(value.trunc()) < f64::from(i32::MIN)
        || f64::from(value.trunc()) > f64::from(i32::MAX)
    {
        return Err(LapackError::UndefinedIntegerConversion);
    }
    Ok(value as i32)
}
fn upper_if_first_lower<const N: usize>(name: &[u8]) -> FChar<N> {
    let mut value = FChar::<N>::from_bytes(name);
    let mut bytes = *value.as_bytes();
    // Native Rust byte characters use ASCII, corresponding to ICHAR('Z')=90.
    // Fortran's EBCDIC/Prime branches apply only on those native encodings.
    if bytes.first().is_some_and(u8::is_ascii_lowercase) {
        for byte in bytes.iter_mut().take(6) {
            *byte = byte.to_ascii_uppercase();
        }
    }
    value = FChar::from_bytes(&bytes);
    value
}

/// Complete ILAENV 3.8.0. Default REAL operations remain binary32.
// Keep the original named routine families and their local conditional paths.
#[allow(clippy::if_same_then_else, clippy::collapsible_match)]
#[allow(clippy::too_many_arguments)]
#[allow(unused_variables)]
pub fn ILAENV(
    ISPEC: i32,
    NAME: &[u8],
    OPTS: &[u8],
    N1: i32,
    N2: i32,
    N3: i32,
    N4: i32,
) -> Result<i32, LapackError> {
    if !(1..=16).contains(&ISPEC) {
        return Ok(-1);
    }
    if ISPEC >= 4 {
        return match ISPEC {
            4 => Ok(6),
            5 => Ok(2),
            6 => checked_int((N1.min(N2) as f32) * 1.6_f32),
            7 => Ok(1),
            8 => Ok(50),
            9 => Ok(25),
            10 => Ok(IEEECK(1, 0.0, 1.0)),
            11 => Ok(IEEECK(0, 0.0, 1.0)),
            _ => IPARMQ(ISPEC, NAME, OPTS, N1, N2, N3, N4),
        };
    }
    let SUBNAM = upper_if_first_lower::<16>(NAME);
    let bytes = SUBNAM.as_bytes();
    let SNAME = matches!(bytes[0], b'S' | b'D');
    let CNAME = matches!(bytes[0], b'C' | b'Z');
    if !SNAME && !CNAME {
        return Ok(1);
    }
    let C2 = &bytes[1..3];
    let C3 = &bytes[3..6];
    let C4 = &bytes[4..6];
    let qr_family = matches!(C4, b"QR" | b"RQ" | b"LQ" | b"QL" | b"HR" | b"TR" | b"BR");
    let orthogonal = (SNAME && C2 == b"OR") || (CNAME && C2 == b"UN");
    match ISPEC {
        1 => {
            let NB = if C2 == b"GE" {
                match C3 {
                    b"TRF" | b"TRI" => 64,
                    b"QRF" | b"RQF" | b"LQF" | b"QLF" | b"HRD" | b"BRD" => 32,
                    b"QR " | b"LQ " => {
                        if (C3 == b"QR " && N3 == 1) || (C3 == b"LQ " && N3 == 2) {
                            let product = N1.checked_mul(N2).ok_or(LapackError::IntegerOverflow)?;
                            if product <= 131072 || N1 <= 8192 {
                                N1
                            } else {
                                32768 / N2
                            }
                        } else {
                            1
                        }
                    }
                    _ => 1,
                }
            } else if C2 == b"PO" && C3 == b"TRF" {
                64
            } else if C2 == b"SY" {
                match C3 {
                    b"TRF" => {
                        if bytes[10] == b'2' {
                            192
                        } else {
                            64
                        }
                    }
                    b"TRD" if SNAME => 32,
                    b"GST" if SNAME => 64,
                    _ => 1,
                }
            } else if CNAME && C2 == b"HE" {
                match C3 {
                    b"TRF" => {
                        if bytes[10] == b'2' {
                            192
                        } else {
                            64
                        }
                    }
                    b"TRD" => 32,
                    b"GST" => 64,
                    _ => 1,
                }
            } else if orthogonal && matches!(bytes[3], b'G' | b'M') && qr_family {
                32
            } else if C2 == b"GB" && C3 == b"TRF" {
                if N4 <= 64 { 1 } else { 32 }
            } else if C2 == b"PB" && C3 == b"TRF" {
                if N2 <= 64 { 1 } else { 32 }
            } else if C2 == b"TR" && matches!(C3, b"TRI" | b"EVC") {
                64
            } else if C2 == b"LA" && C3 == b"UUM" {
                64
            } else if C2 == b"GG" {
                32
            } else {
                1
            };
            Ok(NB)
        }
        2 => Ok(if C2 == b"SY" && C3 == b"TRF" { 8 } else { 2 }),
        3 => Ok(
            if (C2 == b"GE" && matches!(C3, b"QRF" | b"RQF" | b"LQF" | b"QLF" | b"HRD" | b"BRD"))
                || (orthogonal && bytes[3] == b'G' && qr_family)
                || C2 == b"GG"
            {
                128
            } else if (SNAME && C2 == b"SY" && C3 == b"TRD")
                || (CNAME && C2 == b"HE" && C3 == b"TRD")
            {
                32
            } else {
                0
            },
        ),
        _ => unreachable!(),
    }
}

/// Complete IPARMQ 3.7.1. Its LOG/REAL/NINT expression uses f32, followed by
/// default-integer division; rounding ties away from zero is intentional.
#[allow(clippy::too_many_arguments)]
#[allow(unused_variables)]
pub fn IPARMQ(
    ISPEC: i32,
    NAME: &[u8],
    OPTS: &[u8],
    N: i32,
    ILO: i32,
    IHI: i32,
    LWORK: i32,
) -> Result<i32, LapackError> {
    let mut NH = 0;
    let mut NS = 0;
    if matches!(ISPEC, 13 | 15 | 16) {
        NH = IHI
            .checked_sub(ILO)
            .and_then(|v| v.checked_add(1))
            .ok_or(LapackError::IntegerOverflow)?;
        NS = 2;
        if NH >= 30 {
            NS = 4;
        }
        if NH >= 60 {
            NS = 10;
        }
        if NH >= 150 {
            NS = 10.max(NH / checked_int(((NH as f32).ln() / 2.0_f32.ln()).round())?);
        }
        if NH >= 590 {
            NS = 64;
        }
        if NH >= 3000 {
            NS = 128;
        }
        if NH >= 6000 {
            NS = 256;
        }
        NS = 2.max(NS - NS % 2);
    }
    Ok(match ISPEC {
        12 => 75,
        14 => 14,
        15 => NS,
        13 => {
            if NH <= 500 {
                NS
            } else {
                3 * NS / 2
            }
        }
        16 => {
            let SUBNAM = upper_if_first_lower::<6>(NAME);
            let s = SUBNAM.as_bytes();
            if matches!(&s[1..6], b"GGHRD" | b"GGHD3") {
                if NH >= 14 { 2 } else { 1 }
            } else if &s[3..6] == b"EXC" {
                if NH >= 14 { 2 } else { 0 }
            } else if &s[1..6] == b"HSEQR" || &s[1..5] == b"LAQR" {
                if NS >= 14 { 2 } else { 0 }
            } else {
                0
            }
        }
        _ => -1,
    })
}

/// Complete IEEECK 3.7.0. Its arguments and all intermediates are f32.
// Inf/Inf is deliberately evaluated to test NaN arithmetic, as in the source.
#[allow(clippy::eq_op)]
pub fn IEEECK(ISPEC: i32, ZERO: f32, ONE: f32) -> i32 {
    let mut POSINF = ONE / ZERO;
    if POSINF <= ONE {
        return 0;
    }
    let mut NEGINF = -ONE / ZERO;
    if NEGINF >= ZERO {
        return 0;
    }
    let NEGZRO = ONE / (NEGINF + ONE);
    if NEGZRO != ZERO {
        return 0;
    }
    NEGINF = ONE / NEGZRO;
    if NEGINF >= ZERO {
        return 0;
    }
    let NEWZRO = NEGZRO + ZERO;
    if NEWZRO != ZERO {
        return 0;
    }
    POSINF = ONE / NEWZRO;
    if POSINF <= ONE {
        return 0;
    }
    NEGINF *= POSINF;
    if NEGINF >= ZERO {
        return 0;
    }
    POSINF *= POSINF;
    if POSINF <= ONE {
        return 0;
    }
    if ISPEC == 0 {
        return 1;
    }
    let NAN1 = POSINF + NEGINF;
    let NAN2 = POSINF / NEGINF;
    let NAN3 = POSINF / POSINF;
    let NAN4 = POSINF * ZERO;
    let NAN5 = NEGINF * NEGZRO;
    let NAN6 = NAN5 * ZERO;
    if !NAN1.is_nan()
        || !NAN2.is_nan()
        || !NAN3.is_nan()
        || !NAN4.is_nan()
        || !NAN5.is_nan()
        || !NAN6.is_nan()
    {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn matrix_offsets_are_not_limited_to_default_integer_width() {
        if usize::BITS > 32 {
            // A capacity-only check, not an allocation or a claim to have
            // executed an 80 GB solve on this validation host.
            assert!(super::matrix_storage_for("b", 2, 100_000, 100_000, usize::MAX).is_ok());
            assert!(matches!(
                super::matrix_storage_for("b", 2, 100_000, 100_000, 10),
                Err(super::LapackError::InsufficientStorage { .. })
            ));
        }
    }
}
