// DGEMM/DGEMV from Reference BLAS, LAPACK 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.
//! Shared arithmetic for direct slices and single-owner storage. Source and destination elements must
//! be disjoint. Safe per-access bounds errors are not Fortran oracle results.
#![allow(non_snake_case)]
#![allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
use super::access::Real;
use super::access::{
    LSAME, MatrixError, MatrixResult, matrix_end, offset, span, storage, vector_start,
};
use crate::dense::{Mat, Storage, VecView};

#[cfg(feature = "oracle-probe")]
fn packed_probe(
    a: &mut [f64],
    b: &mut [f64],
    c: &mut [f64],
    call: impl FnOnce(&mut Storage<'_>, Mat, Mat, Mat) -> Result<(), MatrixError>,
) -> Result<(), MatrixError> {
    use crate::dense::Buffer;
    let (pa, pb, pc) = (7, 12 + a.len(), 17 + a.len() + b.len());
    let guard = 0x7ff8_0000_0000_0042;
    let mut data = vec![f64::from_bits(guard); pc + c.len() + 5];
    data[pa..pa + a.len()].copy_from_slice(a);
    data[pb..pb + b.len()].copy_from_slice(b);
    data[pc..pc + c.len()].copy_from_slice(c);
    let result = {
        let mut storage = Storage::new(vec![Buffer::Write(&mut data)]);
        call(
            &mut storage,
            Mat::new(0, pa, "a"),
            Mat::new(0, pb, "b"),
            Mat::new(0, pc, "c"),
        )
    };
    for (i, value) in data.iter().enumerate() {
        if !(pa..pa + a.len()).contains(&i)
            && !(pb..pb + b.len()).contains(&i)
            && !(pc..pc + c.len()).contains(&i)
        {
            assert_eq!(value.to_bits(), guard, "shared probe guard {i}");
        }
    }
    a.copy_from_slice(&data[pa..pa + a.len()]);
    b.copy_from_slice(&data[pb..pb + b.len()]);
    c.copy_from_slice(&data[pc..pc + c.len()]);
    result
}
/// Validation-only packed single-owner call; all inputs and guards are
/// copied back/checked, so accidental writes cannot be hidden by the adapter.
#[cfg(feature = "oracle-probe")]
pub fn probe_dgemm_shared(
    TRANSA: u8,
    TRANSB: u8,
    M: i32,
    N: i32,
    K: i32,
    ALPHA: f64,
    A: &mut [f64],
    LDA: i32,
    B: &mut [f64],
    LDB: i32,
    BETA: f64,
    C: &mut [f64],
    LDC: i32,
) -> Result<(), MatrixError> {
    packed_probe(A, B, C, |s, A, B, C| {
        dgemm_in(
            s, TRANSA, TRANSB, M, N, K, ALPHA, A, LDA, B, LDB, BETA, C, LDC,
        )
    })
}
#[cfg(feature = "oracle-probe")]
pub fn probe_dgemv_shared(
    TRANS: u8,
    M: i32,
    N: i32,
    ALPHA: f64,
    A: &mut [f64],
    LDA: i32,
    X: &mut [f64],
    INCX: i32,
    BETA: f64,
    Y: &mut [f64],
    INCY: i32,
) -> Result<(), MatrixError> {
    packed_probe(A, X, Y, |s, A, X, Y| {
        dgemv_in(
            s,
            TRANS,
            M,
            N,
            ALPHA,
            A,
            LDA,
            X.vector(),
            INCX,
            BETA,
            Y.vector(),
            INCY,
        )
    })
}

/// Shared LU storage checks each reached address. Disjoint public slices also
/// check each operand's extent at the corresponding stage of the operation.
pub(crate) trait ProductStorage<R: Real = f64> {
    fn extent(&self, view: Mat) -> Option<usize>;
    fn read(&self, view: Mat, i: usize, j: usize, ld: usize) -> Result<R, MatrixError>;
    fn write(&mut self, view: Mat, i: usize, j: usize, ld: usize, value: R) -> MatrixResult;

    fn check_matrix(&self, view: Mat, rows: usize, cols: usize, ld: usize) -> MatrixResult {
        if let Some(actual) = self.extent(view) {
            storage(view.label, actual, matrix_end(rows, cols, ld)?)?;
        }
        Ok(())
    }

    fn check_vector(&self, view: VecView, required: usize) -> MatrixResult {
        if let Some(actual) = self.extent(view.matrix()) {
            storage(view.label, actual, required)?;
        }
        Ok(())
    }
    fn vread(&self, view: VecView, index: usize) -> Result<R, MatrixError> {
        self.read(view.matrix(), index, 0, 1)
    }
    fn vwrite(&mut self, view: VecView, index: usize, value: R) -> MatrixResult {
        self.write(view.matrix(), index, 0, 1, value)
    }
}

impl<R: Real> ProductStorage<R> for Storage<'_, R> {
    fn extent(&self, _: Mat) -> Option<usize> {
        None
    }

    fn read(&self, view: Mat, i: usize, j: usize, ld: usize) -> Result<R, MatrixError> {
        Ok(self.get(view, i, j, ld)?)
    }

    fn write(&mut self, view: Mat, i: usize, j: usize, ld: usize, value: R) -> MatrixResult {
        Ok(self.set(view, i, j, ld, value)?)
    }
}

// Three independent borrows, without packing, copying or heap allocation.
// The view indices are fixed at the public entry points in matrix.rs.
pub(super) struct Disjoint<'a, R> {
    inputs: [&'a [R]; 2],
    result: &'a mut [R],
}

impl<'a, R: Real> Disjoint<'a, R> {
    pub(super) fn bind(
        a: &'a [R],
        b: &'a [R],
        result: &'a mut [R],
        labels: [&'static str; 2],
    ) -> (Self, Mat, Mat, Mat) {
        let views = [
            Mat::new(0, 0, "a"),
            Mat::new(1, 0, labels[0]),
            Mat::new(2, 0, labels[1]),
        ];
        (
            Self {
                inputs: [a, b],
                result,
            },
            views[0],
            views[1],
            views[2],
        )
    }

    fn slice(&self, view: Mat) -> &[R] {
        debug_assert_eq!(view.base, 0);
        if view.buffer == 2 {
            self.result
        } else {
            self.inputs[view.buffer]
        }
    }
}
impl<R: Real> ProductStorage<R> for Disjoint<'_, R> {
    fn extent(&self, view: Mat) -> Option<usize> {
        Some(self.slice(view).len())
    }

    fn read(&self, view: Mat, i: usize, j: usize, ld: usize) -> Result<R, MatrixError> {
        Ok(self.slice(view)[i + j * ld])
    }

    fn write(&mut self, view: Mat, i: usize, j: usize, ld: usize, value: R) -> MatrixResult {
        debug_assert_eq!((view.buffer, view.base), (2, 0));
        self.result[i + j * ld] = value;
        Ok(())
    }
}

pub(crate) fn dgemm_in<R: Real, S: ProductStorage<R>>(
    s: &mut S,
    TRANSA: u8,
    TRANSB: u8,
    M: i32,
    N: i32,
    K: i32,
    ALPHA: R,
    A: Mat,
    LDA: i32,
    B: Mat,
    LDB: i32,
    BETA: R,
    C: Mat,
    LDC: i32,
) -> MatrixResult {
    let NOTA = LSAME(TRANSA, b'N');
    let NOTB = LSAME(TRANSB, b'N');
    let (NROWA, NCOLA) = if NOTA { (M, K) } else { (K, M) };
    let NROWB = if NOTB { K } else { N };
    let INFO = if !NOTA && !LSAME(TRANSA, b'C') && !LSAME(TRANSA, b'T') {
        1
    } else if !NOTB && !LSAME(TRANSB, b'C') && !LSAME(TRANSB, b'T') {
        2
    } else if M < 0 {
        3
    } else if N < 0 {
        4
    } else if K < 0 {
        5
    } else if LDA < 1.max(NROWA) {
        8
    } else if LDB < 1.max(NROWB) {
        10
    } else if LDC < 1.max(M) {
        13
    } else {
        0
    };
    let (zero, one) = (R::ZERO, R::ONE);
    if INFO != 0 {
        return Err(super::access::illegal_kind::<R>(b"DGEMM ", INFO));
    }
    if super::access::empty_update(M, N, K, ALPHA, BETA) {
        return Ok(());
    }
    let (M, N, K, LDA, LDB, LDC) = (
        M as usize,
        N as usize,
        K as usize,
        LDA as usize,
        LDB as usize,
        LDC as usize,
    );
    s.check_matrix(C, M, N, LDC)?;
    if ALPHA != zero {
        s.check_matrix(A, NROWA as usize, NCOLA as usize, LDA)?;
        s.check_matrix(B, NROWB as usize, if NOTB { N } else { K }, LDB)?;
    }
    // Transposing B changes only the address of each B(L,J).
    let op_b = |s: &S, L, J| {
        if NOTB {
            s.read(B, L, J, LDB)
        } else {
            s.read(B, J, L, LDB)
        }
    };
    for J in 0..N {
        if ALPHA == zero || NOTA {
            if BETA != one {
                for I in 0..M {
                    let value = if BETA == zero {
                        zero
                    } else {
                        BETA * s.read(C, I, J, LDC)?
                    };
                    s.write(C, I, J, LDC, value)?;
                }
            }
            if ALPHA != zero {
                for L in 0..K {
                    let TEMP = ALPHA * op_b(s, L, J)?;
                    for I in 0..M {
                        let value = s.read(C, I, J, LDC)? + TEMP * s.read(A, I, L, LDA)?;
                        s.write(C, I, J, LDC, value)?;
                    }
                }
            }
        } else {
            // Even at K=0 this branch evaluates ALPHA*TEMP before BETA*C.
            for I in 0..M {
                let mut TEMP = zero;
                for L in 0..K {
                    TEMP += s.read(A, L, I, LDA)? * op_b(s, L, J)?;
                }
                let value = if BETA == zero {
                    ALPHA * TEMP
                } else {
                    ALPHA * TEMP + BETA * s.read(C, I, J, LDC)?
                };
                s.write(C, I, J, LDC, value)?;
            }
        }
    }
    Ok(())
}

pub(crate) fn dgemv_in<R: Real>(
    s: &mut impl ProductStorage<R>,
    TRANS: u8,
    M: i32,
    N: i32,
    ALPHA: R,
    A: Mat,
    LDA: i32,
    X: VecView,
    INCX: i32,
    BETA: R,
    Y: VecView,
    INCY: i32,
) -> MatrixResult {
    let normal = LSAME(TRANS, b'N');
    let (zero, one) = (R::ZERO, R::ONE);
    let INFO = if !normal && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
        1
    } else if M < 0 {
        2
    } else if N < 0 {
        3
    } else if LDA < 1.max(M) {
        6
    } else if INCX == 0 {
        8
    } else if INCY == 0 {
        11
    } else {
        0
    };
    if INFO != 0 {
        return Err(super::access::illegal_kind::<R>(b"DGEMV ", INFO));
    }
    if M == 0 || N == 0 || (ALPHA == zero && BETA == one) {
        return Ok(());
    }
    let (LENX, LENY) = if normal { (N, M) } else { (M, N) };
    let KX = vector_start(LENX, INCX)?;
    let KY = vector_start(LENY, INCY)?;
    // The beta stores precede the A and X checks in the disjoint interface.
    // The shared interface still checks the explicit integer updates here.
    if BETA != one {
        s.check_vector(Y, span(LENY, INCY, KY, INCY != 1)?)?;
        for I in 0..LENY as usize {
            let IY = offset(KY, I, INCY);
            let value = if BETA == zero {
                zero
            } else {
                BETA * s.vread(Y, IY)?
            };
            s.vwrite(Y, IY, value)?;
        }
    }
    if ALPHA == zero {
        return Ok(());
    }
    s.check_matrix(A, M as usize, N as usize, LDA as usize)?;
    s.check_vector(X, span(LENX, INCX, KX, normal || INCX != 1)?)?;
    s.check_vector(Y, span(LENY, INCY, KY, !normal || INCY != 1)?)?;
    let (M, N, LDA) = (M as usize, N as usize, LDA as usize);
    for J in 0..N {
        if normal {
            let TEMP = ALPHA * s.vread(X, offset(KX, J, INCX))?;
            for I in 0..M {
                let IY = offset(KY, I, INCY);
                let value = s.vread(Y, IY)? + TEMP * s.read(A, I, J, LDA)?;
                s.vwrite(Y, IY, value)?;
            }
        } else {
            let mut TEMP = zero;
            for I in 0..M {
                TEMP += s.read(A, I, J, LDA)? * s.vread(X, offset(KX, I, INCX))?;
            }
            let JY = offset(KY, J, INCY);
            s.vwrite(Y, JY, s.vread(Y, JY)? + ALPHA * TEMP)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blas::matrix::{DGEMM, DGEMV};
    use crate::dense::Buffer;

    #[test]
    fn disjoint_gemm_preflights_a_but_shared_storage_checks_each_read() {
        let mut c = [7.0, 8.0];
        let result = DGEMM(
            b'N',
            b'N',
            2,
            1,
            1,
            1.0,
            &[3.0],
            2,
            &[2.0],
            1,
            0.0,
            &mut c,
            2,
        );
        assert_eq!(
            result,
            Err(MatrixError::InsufficientStorage {
                array: "a",
                required: 2,
                actual: 1
            })
        );
        assert_eq!(c, [7.0, 8.0]);
        let mut shared = Storage::new(vec![
            Buffer::Read(&[3.0]),
            Buffer::Read(&[2.0]),
            Buffer::Write(&mut c),
        ]);
        let result = dgemm_in(
            &mut shared,
            b'N',
            b'N',
            2,
            1,
            1,
            1.0,
            Mat::new(0, 0, "a"),
            2,
            Mat::new(1, 0, "b"),
            1,
            0.0,
            Mat::new(2, 0, "c"),
            2,
        );
        assert!(matches!(
            result,
            Err(MatrixError::Dense(
                crate::dense::DenseError::InsufficientStorage {
                    array: "a",
                    required: 2,
                    actual: 1,
                }
            ))
        ));
        // BETA clears both rows before the first column of A is read.
        assert_eq!(c, [6.0, 0.0]);
    }

    #[test]
    fn gemv_checks_y_before_scaling_and_a_after_scaling() {
        let mut y = [2.0, -3.0];
        let short = DGEMV(b'N', 2, 1, 1.0, &[], 2, &[], 1, -2.0, &mut y[..1], 1);
        assert!(matches!(
            short,
            Err(MatrixError::InsufficientStorage { array: "y", .. })
        ));
        assert_eq!(y, [2.0, -3.0]);
        let scaled = DGEMV(b'N', 2, 1, 1.0, &[], 2, &[], 1, -2.0, &mut y, 1);
        assert!(matches!(
            scaled,
            Err(MatrixError::InsufficientStorage { array: "a", .. })
        ));
        assert_eq!(y, [-4.0, 6.0]);
    }

    fn data() -> [f64; 16] {
        let mut a = [f64::from_bits(0x7ff8_0000_0000_0042); 16];
        a[..8].copy_from_slice(&[1., 2., 5., 6., 3., 4., 7., 8.]);
        a
    }
    #[test]
    fn gemm_uses_disjoint_rows_with_overlapping_bounding_ranges() {
        let mut values = data();
        let before = values;
        let mut storage = Storage::new(vec![Buffer::Write(&mut values)]);
        dgemm_in(
            &mut storage,
            b'N',
            b'N',
            2,
            2,
            2,
            1.,
            Mat::new(0, 0, "a"),
            4,
            Mat::new(0, 2, "b"),
            4,
            0.,
            Mat::new(0, 8, "c"),
            4,
        )
        .unwrap();
        assert_eq!(
            [values[8], values[9], values[12], values[13]],
            [23., 34., 31., 46.]
        );
        for i in (0..8).chain([10, 11, 14, 15]) {
            assert_eq!(values[i].to_bits(), before[i].to_bits());
        }
    }
    #[test]
    fn gemv_reuses_one_owner_for_matrix_and_both_vectors() {
        let mut values = data();
        let mut storage = Storage::new(vec![Buffer::Write(&mut values)]);
        dgemv_in(
            &mut storage,
            b'N',
            2,
            2,
            -1.,
            Mat::new(0, 0, "a"),
            4,
            VecView::new(0, 2, "x"),
            1,
            2.,
            VecView::new(0, 6, "y"),
            1,
        )
        .unwrap();
        assert_eq!([values[6], values[7]], [-9., -18.]);
        assert_eq!(&values[..6], &[1., 2., 5., 6., 3., 4.]);
    }
    #[test]
    fn quick_returns_do_not_resolve_unused_descriptors() {
        let mut storage: Storage<'_> = Storage::new(vec![]);
        let m = Mat::new(90, usize::MAX, "unused");
        dgemm_in(&mut storage, b'N', b'N', 1, 1, 1, 0., m, 1, m, 1, 1., m, 1).unwrap();
        dgemv_in(
            &mut storage,
            b'N',
            1,
            1,
            0.,
            m,
            1,
            m.vector(),
            1,
            1.,
            m.vector(),
            1,
        )
        .unwrap();
        assert_eq!(
            dgemv_in(
                &mut storage,
                b'T',
                2,
                1,
                1.,
                m,
                2,
                m.vector(),
                i32::MAX,
                1.,
                m.vector(),
                1
            ),
            Err(MatrixError::IntegerOverflow)
        );
    }
}
