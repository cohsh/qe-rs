//! Reached one-based BLAS storage checks and loop control. Each caller
//! selects the original argument name, traversal direction and error order.
//! Derived from the pinned Reference BLAS. See licenses/lapack-LICENSE.

pub(super) use super::{
    VectorError,
    matrix::{LSAME, MatrixError, illegal},
};
pub(super) use crate::fortran::{Complex, Complex32, Complex64};
pub(super) use crate::precision::Real;
#[cfg(test)]
pub(super) const ONE: Complex64 = Complex64 { re: 1.0, im: 0.0 };
#[cfg(test)]
pub(super) const ZERO: Complex64 = Complex64 { re: 0.0, im: 0.0 };
#[cfg(test)]
pub(super) fn component_bits(value: Complex64) -> [u64; 2] {
    [value.re.to_bits(), value.im.to_bits()]
}
#[cfg(test)]
pub(super) fn bit_pair(value: Complex64) -> (u64, u64) {
    component_bits(value).into()
}

#[cfg(test)]
pub(super) use crate::lapack::XERBLA;
pub(super) use crate::precision::{
    DBLE, DCONJG, complex_from_real, complex_product, complex_real_product, complex_sum,
    real_complex_product,
};

pub(super) fn complex_at<'a, T>(
    values: &'a [T],
    index: i32,
    array: &'static str,
) -> Result<&'a T, VectorError> {
    let position = usize::try_from(index.checked_sub(1).ok_or(VectorError::IndexOverflow)?)
        .map_err(|_| VectorError::IndexOverflow)?;
    values
        .get(position)
        .ok_or(VectorError::InsufficientStorage {
            array,
            required: position + 1,
            actual: values.len(),
        })
}

// Vector BLAS forms (-n + 1) * increment + 1 in signed default INTEGER.
pub(super) fn level1_start(n: i32, increment: i32) -> Result<i32, VectorError> {
    n.checked_neg()
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul(increment))
        .and_then(|v| v.checked_add(1))
        .ok_or(VectorError::IndexOverflow)
}

macro_rules! checked_operation {
    ($name:ident, $operation:ident) => {
        pub(super) fn $name(left: i32, right: i32) -> Result<i32, MatrixError> {
            left.$operation(right).ok_or(MatrixError::IntegerOverflow)
        }
    };
}
checked_operation!(source_add, checked_add);
checked_operation!(source_sub, checked_sub);
checked_operation!(source_mul, checked_mul);

pub(super) fn source_assigned(value: Option<i32>) -> i32 {
    value.expect("original nonunit-stride local assigned before use")
}

pub(super) fn negative_start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    source_sub(1, source_mul(source_sub(length, 1)?, increment)?)
}
pub(super) fn vector_start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    if increment > 0 {
        Ok(1)
    } else {
        negative_start(length, increment)
    }
}
/// Checked packed-triangle count for source integer arithmetic.
pub(super) fn source_packed_last(N: i32) -> Result<i32, MatrixError> {
    Ok(source_mul(N, source_add(N, 1)?)? / 2)
}

pub(super) fn vector_last(length: i32, increment: i32, first: i32) -> Result<i32, MatrixError> {
    let last = i64::from(first) + (i64::from(length) - 1) * i64::from(increment);
    i32::try_from(last).map_err(|_| MatrixError::IntegerOverflow)
}

/// The GEMV and GER paths check the last increment only when reached.
pub(super) fn span(
    length: i32,
    increment: i32,
    first: i32,
    advance_after_last: bool,
) -> Result<usize, MatrixError> {
    let last = vector_last(length, increment, first)?;
    if advance_after_last {
        source_add(last, increment)?;
    }
    Ok(first.max(last) as usize)
}

pub(super) fn offset(first: i32, index: usize, increment: i32) -> usize {
    // The source's start and all explicit updates have already been checked.
    (i64::from(first) - 1 + index as i64 * i64::from(increment)) as usize
}

pub(super) fn storage(
    array: &'static str,
    actual: usize,
    required: usize,
) -> Result<(), MatrixError> {
    if actual < required {
        Err(MatrixError::InsufficientStorage {
            array,
            required,
            actual,
        })
    } else {
        Ok(())
    }
}

// Array offsets use the native address size. The original explicit
// loop-index arithmetic above retains signed default INTEGER limits.
fn matrix_address(row: usize, column: usize, leading: usize) -> Result<usize, MatrixError> {
    column
        .checked_mul(leading)
        .and_then(|v| v.checked_add(row))
        .ok_or(MatrixError::IntegerOverflow)
}

pub(super) fn matrix_end(
    rows: usize,
    columns: usize,
    leading: usize,
) -> Result<usize, MatrixError> {
    if rows == 0 || columns == 0 {
        return Ok(0);
    }
    matrix_address(rows, columns - 1, leading)
}

fn vector_index(index: i32) -> Result<usize, MatrixError> {
    usize::try_from(source_sub(index, 1)?).map_err(|_| MatrixError::IntegerOverflow)
}
fn matrix_index(row: i32, column: i32, leading: i32) -> Result<usize, MatrixError> {
    let row = vector_index(row)?;
    let column = vector_index(column)?;
    let leading = usize::try_from(leading).map_err(|_| MatrixError::IntegerOverflow)?;
    matrix_address(row, column, leading)
}
fn checked_offset(index: usize, actual: usize, array: &'static str) -> Result<usize, MatrixError> {
    let required = index.checked_add(1).ok_or(MatrixError::IntegerOverflow)?;
    storage(array, actual, required)?;
    Ok(index)
}
pub(super) fn vector_get<T: Copy>(
    values: &[T],
    index: i32,
    array: &'static str,
) -> Result<T, MatrixError> {
    Ok(values[checked_offset(vector_index(index)?, values.len(), array)?])
}
pub(super) fn vector_set<T: Copy>(
    values: &mut [T],
    index: i32,
    array: &'static str,
    value: T,
) -> Result<(), MatrixError> {
    let position = checked_offset(vector_index(index)?, values.len(), array)?;
    values[position] = value;
    Ok(())
}
pub(super) fn x_get<T: Copy>(values: &[T], index: i32) -> Result<T, MatrixError> {
    vector_get(values, index, "X")
}
pub(super) fn x_set<T: Copy>(values: &mut [T], index: i32, value: T) -> Result<(), MatrixError> {
    vector_set(values, index, "X", value)
}
pub(super) fn packed_get<T: Copy>(values: &[T], index: i32) -> Result<T, MatrixError> {
    vector_get(values, index, "AP")
}
pub(super) fn matrix_get<T: Copy>(
    values: &[T],
    row: i32,
    column: i32,
    leading: i32,
    array: &'static str,
) -> Result<T, MatrixError> {
    Ok(values[checked_offset(matrix_index(row, column, leading)?, values.len(), array)?])
}
pub(super) fn matrix_set<T: Copy>(
    values: &mut [T],
    row: i32,
    column: i32,
    leading: i32,
    array: &'static str,
    value: T,
) -> Result<(), MatrixError> {
    let i = checked_offset(matrix_index(row, column, leading)?, values.len(), array)?;
    values[i] = value;
    Ok(())
}
pub(super) fn a_get<T: Copy>(a: &[T], i: i32, j: i32, ld: i32) -> Result<T, MatrixError> {
    matrix_get(a, i, j, ld, "A")
}
macro_rules! matrix_writer {
    ($name:ident, $label:literal) => {
        pub(super) fn $name<T: Copy>(
            values: &mut [T],
            i: i32,
            j: i32,
            ld: i32,
            v: T,
        ) -> MatrixResult {
            matrix_set(values, i, j, ld, $label, v)
        }
    };
}
matrix_writer!(a_set, "A");
matrix_writer!(c_set, "C");

// Capture bounds and increment before assignment, including for an empty loop.
// Preserve the final checked increment and the post-loop value.
macro_rules! source_do {
    ($index:ident, $first:expr, $last:expr, $step:expr, $body:block) => {{
        let source_first: i32 = $first;
        let source_last: i32 = $last;
        let source_step: i32 = $step;
        $index = source_first;
        while (source_step > 0 && $index <= source_last)
            || (source_step < 0 && $index >= source_last)
        {
            $body
            $index = $index.checked_add(source_step).ok_or(MatrixError::IntegerOverflow)?;
        }
    }};
    ($index:ident, $first:expr, $last:expr, $body:block) => {
        source_do!($index, $first, $last, 1_i32, $body)
    };
    ($index:ident, $last:expr, $body:block) => {
        source_do!($index, 1_i32, $last, 1_i32, $body)
    };
}
pub(super) use source_do;

/// Original argument names for safe errors in the two vector precisions.
pub(super) trait VectorReal: Real {
    const X: &'static str;
    const Y: &'static str;
}

impl VectorReal for f32 {
    const X: &'static str = "CX";
    const Y: &'static str = "CY";
}

impl VectorReal for f64 {
    const X: &'static str = "ZX";
    const Y: &'static str = "ZY";
}

// A complex update observes index errors after earlier stores, unlike the
// preflighted real-vector slice API. Keep the two explicit post-increments.
pub(super) fn walk_pairs(
    N: i32,
    INCX: i32,
    INCY: i32,
    mut visit: impl FnMut(i32, i32) -> Result<(), VectorError>,
) -> Result<(), VectorError> {
    if N <= 0 {
        return Ok(());
    }
    let start = |inc| if inc < 0 { level1_start(N, inc) } else { Ok(1) };
    let mut IX = start(INCX)?;
    let mut IY = start(INCY)?;
    let mut I = 1;
    while I <= N {
        visit(IX, IY)?;
        IX = IX.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
        IY = IY.checked_add(INCY).ok_or(VectorError::IndexOverflow)?;
        I = I.checked_add(1).ok_or(VectorError::IndexOverflow)?;
    }
    Ok(())
}

pub(super) fn walk_positive(
    N: i32,
    INCX: i32,
    mut visit: impl FnMut(i32) -> Result<(), VectorError>,
) -> Result<(), VectorError> {
    if N <= 0 || INCX <= 0 {
        return Ok(());
    }
    let NINCX = N.checked_mul(INCX).ok_or(VectorError::IndexOverflow)?;
    let mut I = 1;
    while I <= NINCX {
        visit(I)?;
        I = I.checked_add(INCX).ok_or(VectorError::IndexOverflow)?;
    }
    Ok(())
}

// Cell access preserves repeated or overlapping locations in the reference order.
pub(super) fn transfer_cells<R: VectorReal>(
    N: i32,
    ZX: &[ComplexCell<R>],
    INCX: i32,
    ZY: &[ComplexCell<R>],
    INCY: i32,
    swap: bool,
) -> Result<(), VectorError> {
    walk_pairs(N, INCX, INCY, |IX, IY| {
        let x = complex_at(ZX, IX, R::X)?;
        let ZTEMP = x.get();
        let y = complex_at(ZY, IY, R::Y)?;
        if swap {
            x.set(y.get());
        }
        y.set(ZTEMP);
        Ok(())
    })
}

// All matrix entries share the original scalar, character and array roles.
// The declaration supplies an explicit type for real Hermitian coefficients
// and marks writable arrays. Unmarked dimensions and increments are INTEGER.
macro_rules! matrix_roles {
    (@resolve $t:ty, input) => { &[$t] };
    (@resolve $t:ty, scalar) => { $t };
    (@resolve $t:ty, u8) => { u8 };
    ($d:tt, $($arg:ident => $ty:tt),*) => {
        macro_rules! matrix_arg {
            ($d t:ty, $d a:ident, out) => { &mut [$d t] };
            ($d t:ty, $d a:ident, $d real:ident) => { $d real };
            $(($d t:ty, $arg) => { $crate::blas::access::matrix_roles!(@resolve $d t,$ty) };)*
            ($d t:ty, $d size:ident) => { i32 };
        }
    };
}
matrix_roles!($, UPLO=>u8,SIDE=>u8,TRANS=>u8,TRANSA=>u8,TRANSB=>u8,DIAG=>u8,
                  A=>input,B=>input,AP=>input,X=>input,Y=>input,ALPHA=>scalar,BETA=>scalar);
pub(crate) use {matrix_arg, matrix_roles};

macro_rules! matrix_entries {
    ($(pub fn $name:ident($($arg:ident $(:$role:ident)?),+) { $source:literal, $element:ty, $kernel:ident $(($mode:literal))? })+) => {
        $(#[doc=concat!("Reference BLAS, BLAS/SRC/", $source, ".")]
        #[allow(clippy::too_many_arguments, reason="Preserve the BLAS interface")]
        pub fn $name($($arg:$crate::blas::access::matrix_arg!($element,$arg $(,$role)?)),+)
            -> $crate::blas::access::MatrixResult { $kernel($($mode,)? $($arg),+) })+
    };
}
pub(super) use matrix_entries;

// Expand the same argument roles for the shared, precision-generic body.
macro_rules! matrix_kernel {
    ($(#[$attr:meta])* fn $kernel:ident<$r:ident:$bound:ident>($($arg:ident $(:$role:ident)?),+) [$element:ty] $body:block) => {
        $(#[$attr])*
        fn $kernel<$r:$bound>($($arg:$crate::blas::access::matrix_arg!($element,$arg $(,$role)?)),+)
            -> $crate::blas::access::MatrixResult $body
    };
}
pub(super) use matrix_kernel;

/// Match the source precision prefix while retaining the padded XERBLA name.
pub(super) fn illegal_kind<R: Real>(double: &[u8; 6], info: i32) -> MatrixError {
    let mut routine = *double;
    if std::mem::size_of::<R>() == std::mem::size_of::<f32>() {
        routine[0] = if routine[0] == b'D' { b'S' } else { b'C' };
    }
    illegal(&routine, info)
}

/// Argument checks for symmetric and Hermitian rank-k and rank-2k updates.
#[allow(clippy::too_many_arguments)]
pub(super) fn rank_k_check<R: Real>(
    routine: &[u8; 6],
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    LDA: i32,
    LDB: Option<i32>,
    LDC: i32,
    other_transposes: &[u8],
) -> Result<bool, MatrixError> {
    let NROWA = if LSAME(TRANS, b'N') { N } else { K };
    let UPPER = LSAME(UPLO, b'U');
    let INFO = if !UPPER && !LSAME(UPLO, b'L') {
        1
    } else if !LSAME(TRANS, b'N') && !other_transposes.iter().any(|&t| LSAME(TRANS, t)) {
        2
    } else if N < 0 {
        3
    } else if K < 0 {
        4
    } else if LDA < 1.max(NROWA) {
        7
    } else if LDB.is_some_and(|ld| ld < 1.max(NROWA)) {
        9
    } else if LDC < 1.max(N) {
        if LDB.is_some() { 12 } else { 10 }
    } else {
        0
    };
    if INFO != 0 {
        Err(illegal_kind::<R>(routine, INFO))
    } else {
        Ok(UPPER)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn structured_check<R: Real>(
    routine: &[u8; 6],
    SIDE: u8,
    UPLO: u8,
    M: i32,
    N: i32,
    LDA: i32,
    LDB: i32,
    LDC: i32,
) -> Result<bool, MatrixError> {
    let NROWA = if LSAME(SIDE, b'L') { M } else { N };
    let UPPER = LSAME(UPLO, b'U');
    let INFO = if !LSAME(SIDE, b'L') && !LSAME(SIDE, b'R') {
        1
    } else if !UPPER && !LSAME(UPLO, b'L') {
        2
    } else if M < 0 {
        3
    } else if N < 0 {
        4
    } else if LDA < 1.max(NROWA) {
        7
    } else if LDB < 1.max(M) {
        9
    } else if LDC < 1.max(M) {
        12
    } else {
        0
    };
    if INFO != 0 {
        Err(illegal_kind::<R>(routine, INFO))
    } else {
        Ok(UPPER)
    }
}

pub(super) fn empty_update<A: Scalar, B: Scalar>(
    M: i32,
    N: i32,
    K: i32,
    ALPHA: A,
    BETA: B,
) -> bool {
    M == 0 || N == 0 || ((ALPHA == A::default() || K == 0) && BETA == B::one())
}

/// ALPHA=0 path shared by full and triangular matrix updates. An untouched
/// triangle and a zero coefficient must not trigger reads from C.
pub(super) fn quick_product<A: Scalar, B: Scalar>(
    M: i32,
    N: i32,
    K: i32,
    ALPHA: A,
    BETA: B,
    scale: impl FnOnce() -> MatrixResult,
) -> Result<bool, MatrixError> {
    if empty_update(M, N, K, ALPHA, BETA) {
        return Ok(true);
    }
    if ALPHA == A::default() {
        scale()?;
        return Ok(true);
    }
    Ok(false)
}

pub(super) fn scale_matrix<T: Scalar>(
    M: i32,
    N: i32,
    triangle: Option<bool>,
    BETA: T,
    C: &mut [T],
    LDC: i32,
) -> MatrixResult {
    let (mut J, mut I);
    source_do!(J, N, {
        let (first, last) = match triangle {
            Some(true) => (1, J),
            Some(false) => (J, M),
            None => (1, M),
        };
        source_do!(I, first, last, {
            let value = if BETA == T::default() {
                T::default()
            } else {
                BETA.times(matrix_get(C, I, J, LDC, "C")?)
            };
            c_set(C, I, J, LDC, value)?;
        });
    });
    Ok(())
}

pub(super) fn scale_hermitian<R: Real>(
    N: i32,
    upper: bool,
    BETA: R,
    C: &mut [Complex<R>],
    LDC: i32,
) -> MatrixResult {
    if BETA == R::ZERO {
        return scale_matrix(N, N, Some(upper), Complex::default(), C, LDC);
    }
    let (mut I, mut J);
    let diagonal = |C: &mut [Complex<R>], j| {
        let entry = BETA * DBLE(matrix_get(C, j, j, LDC, "C")?);
        c_set(C, j, j, LDC, complex_from_real(entry))
    };
    source_do!(J, N, {
        if !upper {
            diagonal(C, J)?;
        }
        let (first, last) = if upper {
            (1, source_sub(J, 1)?)
        } else {
            (source_add(J, 1)?, N)
        };
        source_do!(I, first, last, {
            let entry = real_complex_product(BETA, matrix_get(C, I, J, LDC, "C")?);
            c_set(C, I, J, LDC, entry)?;
        });
        if upper {
            diagonal(C, J)?;
        }
    });
    Ok(())
}

// Hermitian updates accept C and project the diagonal when scaling.
#[allow(clippy::too_many_arguments)]
pub(super) fn rank_triangle<R: Real, A: Scalar>(
    routine: &[u8; 6],
    UPLO: u8,
    TRANS: u8,
    N: i32,
    K: i32,
    ALPHA: A,
    LDA: i32,
    LDB: Option<i32>,
    BETA: R,
    C: &mut [Complex<R>],
    LDC: i32,
) -> Result<Option<bool>, MatrixError> {
    let upper = rank_k_check::<R>(routine, UPLO, TRANS, N, K, LDA, LDB, LDC, b"C")?;
    let done = quick_product(N, N, K, ALPHA, BETA, || {
        scale_hermitian(N, upper, BETA, C, LDC)
    })?;
    Ok((!done).then_some(upper))
}

pub(super) fn complex_constants<R: Real>() -> (Complex<R>, Complex<R>) {
    (Complex::default(), Complex::from_real(R::ONE))
}

/// Element arithmetic shared by real and complex triangular and band operations.
/// The BLAS complex product retains all component terms even for real inputs.
pub(crate) trait Scalar: Copy + Default + PartialEq {
    type Kind: Real;
    const COMPLEX: bool;
    fn one() -> Self;
    fn conjugated(self, conjugate: bool) -> Self;
    fn times(self, rhs: Self) -> Self;
    fn times_diagonal(self, rhs: Self) -> Self {
        self.times(rhs)
    }
    fn plus(self, rhs: Self) -> Self;
    fn minus(self, rhs: Self) -> Self;
    fn over(self, rhs: Self) -> Self;
}

impl<R: Real> Scalar for R {
    type Kind = R;
    const COMPLEX: bool = false;
    fn one() -> Self {
        R::ONE
    }
    fn conjugated(self, _: bool) -> Self {
        self
    }
    fn times(self, rhs: Self) -> Self {
        self * rhs
    }
    fn plus(self, rhs: Self) -> Self {
        self + rhs
    }
    fn minus(self, rhs: Self) -> Self {
        self - rhs
    }
    fn over(self, rhs: Self) -> Self {
        self / rhs
    }
}

impl<R: Real> Scalar for Complex<R> {
    type Kind = R;
    const COMPLEX: bool = true;
    fn one() -> Self {
        Complex::from_real(R::ONE)
    }
    fn conjugated(self, conjugate: bool) -> Self {
        if conjugate { DCONJG(self) } else { self }
    }
    fn times(self, rhs: Self) -> Self {
        complex_product(self, rhs)
    }
    fn times_diagonal(self, rhs: Self) -> Self {
        complex_real_product(self, DBLE(rhs))
    }
    fn plus(self, rhs: Self) -> Self {
        complex_sum(self, rhs)
    }
    fn minus(self, rhs: Self) -> Self {
        crate::precision::complex_difference(self, rhs)
    }
    fn over(self, rhs: Self) -> Self {
        crate::precision::complex_quotient(self, rhs)
    }
}

/// Scale the reached elements before the late ALPHA return. The BETA=0
/// assignment never reads Y, even when its old contents are nonfinite.
pub(super) fn scale_y<T: Scalar>(
    Y: &mut [T],
    LENY: i32,
    KY: i32,
    INCY: i32,
    BETA: T,
) -> MatrixResult {
    if BETA != T::one() {
        let mut IY = KY;
        let mut I;
        source_do!(I, LENY, {
            let index = if INCY == 1 { I } else { IY };
            let value = if BETA == T::default() {
                T::default()
            } else {
                BETA.times(vector_get(Y, index, "Y")?)
            };
            vector_set(Y, index, "Y", value)?;
            if INCY != 1 {
                IY = source_add(IY, INCY)?;
            }
        });
    }
    Ok(())
}

pub(super) type ComplexCell<T = f64> = std::cell::Cell<Complex<T>>;
#[cfg(test)]
pub(super) fn cells<const N: usize>(values: [Complex64; N]) -> [ComplexCell; N] {
    values.map(ComplexCell::new)
}
#[cfg(test)]
pub(super) fn test_value(re: f64, im: f64) -> Complex64 {
    Complex64 { re, im }
}
#[cfg(test)]
pub(super) fn poison(re: u64, im: u64) -> Complex64 {
    test_value(f64::from_bits(re), f64::from_bits(im))
}
pub(super) fn advance(index: Option<i32>, stride: i32) -> Result<Option<i32>, MatrixError> {
    source_add(source_assigned(index), stride).map(Some)
}

/// A rank-two update advances both cursors when either stride is nonunit.
pub(super) struct RankStrides {
    pub(super) kx: Option<i32>,
    pub(super) ky: Option<i32>,
    incx: i32,
    incy: Option<i32>,
}

impl RankStrides {
    pub(super) fn new(n: i32, incx: i32, incy: Option<i32>) -> Result<Self, MatrixError> {
        let kx = if incy.is_some_and(|s| s != 1) {
            Some(vector_start(n, incx)?)
        } else {
            super::nonunit_start(n, incx)?
        };
        let ky = if kx.is_some() {
            incy.map(|s| vector_start(n, s)).transpose()?
        } else {
            None
        };
        Ok(Self { kx, ky, incx, incy })
    }

    pub(super) fn unit(&self) -> bool {
        self.kx.is_none()
    }

    pub(super) fn step(&self, ix: &mut Option<i32>, iy: &mut Option<i32>) -> MatrixResult {
        if !self.unit() {
            *ix = advance(*ix, self.incx)?;
            if let Some(iy_stride) = self.incy {
                *iy = advance(*iy, iy_stride)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn poison_mv() -> Complex64 {
    poison(0x7ff0_0000_0000_0051, 0xfff8_0000_0000_00a3)
}

#[cfg(test)]
pub(super) fn poison_rank() -> Complex64 {
    poison(0x7ff0_0000_0000_0042, 0xfff8_0000_0000_0024)
}

#[cfg(test)]
pub(super) fn poison_matrix() -> Complex64 {
    poison(0x7ff0_0000_0000_0051, 0xfff8_0000_0000_0037)
}

#[cfg(test)]
pub(super) fn poison_padding() -> Complex64 {
    poison(0x7ff0_0000_0000_0042, 0xfff8_0000_0000_0081)
}

#[cfg(test)]
pub(super) fn poison_diag() -> Complex64 {
    poison(0x7ff0_0000_0000_0042, 0xfff8_0000_0000_0071)
}

// A missing second vector means rank one. Packed storage has no leading dimension.
pub(super) fn rank_check(
    UPLO: u8,
    N: i32,
    INCX: i32,
    INCY: Option<i32>,
    LDA: Option<i32>,
) -> (bool, i32) {
    let upper = LSAME(UPLO, b'U');
    let INFO = if !upper && !LSAME(UPLO, b'L') {
        1
    } else if N < 0 {
        2
    } else if INCX == 0 {
        5
    } else if INCY == Some(0) {
        7
    } else if LDA.is_some_and(|ld| ld < 1.max(N)) {
        if INCY.is_some() { 9 } else { 7 }
    } else {
        0
    };
    (upper, INFO)
}

/// Keep the intermediate KK+N before subtracting J in the lower packed update.
pub(super) fn rank_next(KK: i32, J: i32, N: i32, upper: bool) -> Result<i32, MatrixError> {
    if upper {
        source_add(KK, J)
    } else {
        source_add(source_sub(source_add(KK, N)?, J)?, 1)
    }
}

/// For packed storage I is the original packed position K. Always read
/// the destination before evaluating the vector operands.
pub(super) fn update_element<T: Copy>(
    A: &mut [T],
    LDA: Option<i32>,
    I: i32,
    J: i32,
    evaluate: impl FnOnce(T) -> Result<T, MatrixError>,
) -> MatrixResult {
    let (index, label) = match LDA {
        Some(ld) => (matrix_index(I, J, ld)?, "A"),
        None => (vector_index(I)?, "AP"),
    };
    let index = checked_offset(index, A.len(), label)?;
    A[index] = evaluate(A[index])?;
    Ok(())
}

pub(super) fn rank2_active<T: Copy + PartialEq + Default>(
    x: &[T],
    ix: i32,
    y: &[T],
    iy: i32,
) -> Result<bool, MatrixError> {
    Ok(x_get(x, ix)? != T::default() || vector_get(y, iy, "Y")? != T::default())
}
pub(super) fn project_diagonal<R: Real>(
    a: &mut [Complex<R>],
    j: i32,
    lda: i32,
) -> Result<(), MatrixError> {
    let value = DBLE(a_get(a, j, j, lda)?);
    a_set(a, j, j, lda, complex_from_real(value))
}
pub(super) fn update_c<R: Real>(
    c: &mut [Complex<R>],
    i: i32,
    j: i32,
    ldc: i32,
    product: Complex<R>,
    beta: Complex<R>,
) -> Result<(), MatrixError> {
    let value = if beta == Complex::default() {
        product
    } else {
        complex_sum(
            product,
            complex_product(beta, matrix_get(c, i, j, ldc, "C")?),
        )
    };
    c_set(c, i, j, ldc, value)
}

#[test]
fn structured_mm_argument_priority() {
    use super::{complex_hermitian_mm::ZHEMM, complex_symmetric_mm::ZSYMM};
    for (kernel, name) in [
        (
            ZHEMM
                as fn(
                    u8,
                    u8,
                    i32,
                    i32,
                    Complex64,
                    &[Complex64],
                    i32,
                    &[Complex64],
                    i32,
                    Complex64,
                    &mut [Complex64],
                    i32,
                ) -> Result<(), MatrixError>,
            b"ZHEMM ",
        ),
        (ZSYMM, b"ZSYMM "),
    ] {
        for (SIDE, UPLO, M, N, LDA, LDB, LDC, INFO) in [
            (b'?', b'?', -1, -1, 0, 0, 0, 1),
            (b'L', b'?', -1, -1, 0, 0, 0, 2),
            (b'L', b'U', -1, -1, 0, 0, 0, 3),
            (b'R', b'L', 0, -1, 0, 0, 0, 4),
            (b'L', b'U', 2, 0, 1, 0, 0, 7),
            (b'R', b'L', 0, 2, 1, 0, 0, 7),
            (b'L', b'U', 2, 0, 2, 1, 0, 9),
            (b'L', b'U', 2, 0, 2, 2, 1, 12),
        ] {
            assert_eq!(
                kernel(
                    SIDE,
                    UPLO,
                    M,
                    N,
                    ZERO,
                    &[],
                    LDA,
                    &[],
                    LDB,
                    ONE,
                    &mut [],
                    LDC
                ),
                Err(MatrixError::Xerbla {
                    event: XERBLA(name, INFO),
                })
            );
        }
    }
}

#[test]
fn global_quicks_preserve_storage_and_skip_unused_integer_bounds() {
    use self::{bit_pair as raw, poison_matrix as poison, test_value as value};
    use super::{complex_hermitian_mm::ZHEMM, complex_symmetric_mm::ZSYMM};
    for kernel in [ZHEMM, ZSYMM] {
        for SIDE in *b"Lr" {
            for UPLO in *b"Ul" {
                let mut C = [poison()];
                let before = raw(C[0]);
                kernel(
                    SIDE,
                    UPLO,
                    0,
                    i32::MAX,
                    poison(),
                    &[],
                    if SIDE == b'L' { 1 } else { i32::MAX },
                    &[],
                    1,
                    poison(),
                    &mut C,
                    1,
                )
                .unwrap();
                assert_eq!(raw(C[0]), before);
                kernel(
                    SIDE,
                    UPLO,
                    i32::MAX,
                    0,
                    poison(),
                    &[],
                    if SIDE == b'L' { i32::MAX } else { 1 },
                    &[],
                    i32::MAX,
                    poison(),
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(raw(C[0]), before);
                kernel(
                    SIDE,
                    UPLO,
                    i32::MAX,
                    i32::MAX,
                    value(-0.0, 0.0),
                    &[],
                    i32::MAX,
                    &[],
                    i32::MAX,
                    value(1.0, -0.0),
                    &mut C,
                    i32::MAX,
                )
                .unwrap();
                assert_eq!(raw(C[0]), before);
            }
        }
    }
}

#[test]
fn zero_alpha_scales_only_c_and_preserves_leading_padding() {
    use self::{bit_pair as raw, poison_matrix as poison, test_value as value};
    use super::{complex_hermitian_mm::ZHEMM, complex_symmetric_mm::ZSYMM};
    for kernel in [ZHEMM, ZSYMM] {
        for SIDE in *b"LR" {
            for UPLO in *b"UL" {
                for (BETA, expected) in [(ZERO, ZERO), (value(2.0, -1.0), value(2.0, -1.0))] {
                    let mut C = [poison(); 7];
                    if BETA != ZERO {
                        for index in [0, 1, 3, 4] {
                            C[index] = ONE;
                        }
                    }
                    kernel(SIDE, UPLO, 2, 2, ZERO, &[], 2, &[], 2, BETA, &mut C, 3).unwrap();
                    for (index, actual) in C.into_iter().enumerate() {
                        assert_eq!(
                            raw(actual),
                            raw(if matches!(index, 0 | 1 | 3 | 4) {
                                expected
                            } else {
                                poison()
                            })
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(super) fn padded_identity() -> [Complex64; 9] {
    let mut b = [poison_matrix(); 9];
    b[0] = ONE;
    b[1] = ZERO;
    b[4] = ZERO;
    b[5] = ONE;
    b
}
pub(super) type MatrixResult = Result<(), MatrixError>;
