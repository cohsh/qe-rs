// Same pinned Reference BLAS DGEMM/DGEMV loop nests as matrix.rs.
// Copyright University of Tennessee, University of California Berkeley,
// University of Colorado Denver and NAG Ltd. See licenses/lapack-LICENSE.
//! Internal single-owner forms; source and destination logical elements must
//! be disjoint. Safe per-access bounds errors are not Fortran oracle results.
#![allow(non_snake_case)]
#![allow(clippy::too_many_arguments, clippy::assign_op_pattern)]
use super::matrix::{LSAME, MatrixError};
use crate::dense::{Mat, Storage, VecView};
use crate::lapack::XERBLA;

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
fn illegal(routine: &[u8], argument: i32) -> MatrixError {
    MatrixError::Xerbla {
        event: XERBLA(routine, argument),
    }
}
fn start(length: i32, increment: i32) -> Result<i32, MatrixError> {
    if increment > 0 {
        return Ok(1);
    }
    (length - 1)
        .checked_mul(increment)
        .and_then(|x| 1_i32.checked_sub(x))
        .ok_or(MatrixError::IntegerOverflow)
}
fn span(
    length: i32,
    increment: i32,
    first: i32,
    advance_after_last: bool,
) -> Result<usize, MatrixError> {
    let last = i64::from(first) + i64::from(length - 1) * i64::from(increment);
    let last = i32::try_from(last).map_err(|_| MatrixError::IntegerOverflow)?;
    if advance_after_last {
        last.checked_add(increment)
            .ok_or(MatrixError::IntegerOverflow)?;
    }
    Ok(first.max(last) as usize)
}
fn offset(first: i32, index: usize, increment: i32) -> usize {
    // The source's start and all explicit updates have already been checked.
    (i64::from(first) - 1 + index as i64 * i64::from(increment)) as usize
}

pub(crate) fn dgemm_in(
    s: &mut Storage<'_>,
    TRANSA: u8,
    TRANSB: u8,
    M: i32,
    N: i32,
    K: i32,
    ALPHA: f64,
    A: Mat,
    LDA: i32,
    B: Mat,
    LDB: i32,
    BETA: f64,
    C: Mat,
    LDC: i32,
) -> Result<(), MatrixError> {
    let NOTA = LSAME(TRANSA, b'N');
    let NOTB = LSAME(TRANSB, b'N');
    let NROWA = if NOTA { M } else { K };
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
    if INFO != 0 {
        return Err(illegal(b"DGEMM ", INFO));
    }
    if M == 0 || N == 0 || ((ALPHA == 0.0 || K == 0) && BETA == 1.0) {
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
    if ALPHA == 0.0 {
        if BETA == 0.0 {
            for J in 0..N {
                for I in 0..M {
                    s.set(C, I, J, LDC, 0.0)?;
                }
            }
        } else {
            for J in 0..N {
                for I in 0..M {
                    s.set(C, I, J, LDC, BETA * s.get(C, I, J, LDC)?)?;
                }
            }
        }
        return Ok(());
    }
    if NOTB {
        if NOTA {
            for J in 0..N {
                if BETA == 0.0 {
                    for I in 0..M {
                        s.set(C, I, J, LDC, 0.0)?;
                    }
                } else if BETA != 1.0 {
                    for I in 0..M {
                        s.set(C, I, J, LDC, BETA * s.get(C, I, J, LDC)?)?;
                    }
                }
                for L in 0..K {
                    let TEMP = ALPHA * s.get(B, L, J, LDB)?;
                    for I in 0..M {
                        s.set(
                            C,
                            I,
                            J,
                            LDC,
                            s.get(C, I, J, LDC)? + TEMP * s.get(A, I, L, LDA)?,
                        )?;
                    }
                }
            }
        } else {
            for J in 0..N {
                for I in 0..M {
                    let mut TEMP = 0.0;
                    for L in 0..K {
                        TEMP += s.get(A, L, I, LDA)? * s.get(B, L, J, LDB)?;
                    }
                    s.set(
                        C,
                        I,
                        J,
                        LDC,
                        if BETA == 0.0 {
                            ALPHA * TEMP
                        } else {
                            ALPHA * TEMP + BETA * s.get(C, I, J, LDC)?
                        },
                    )?;
                }
            }
        }
    } else if NOTA {
        for J in 0..N {
            if BETA == 0.0 {
                for I in 0..M {
                    s.set(C, I, J, LDC, 0.0)?;
                }
            } else if BETA != 1.0 {
                for I in 0..M {
                    s.set(C, I, J, LDC, BETA * s.get(C, I, J, LDC)?)?;
                }
            }
            for L in 0..K {
                let TEMP = ALPHA * s.get(B, J, L, LDB)?;
                for I in 0..M {
                    s.set(
                        C,
                        I,
                        J,
                        LDC,
                        s.get(C, I, J, LDC)? + TEMP * s.get(A, I, L, LDA)?,
                    )?;
                }
            }
        }
    } else {
        for J in 0..N {
            for I in 0..M {
                let mut TEMP = 0.0;
                for L in 0..K {
                    TEMP += s.get(A, L, I, LDA)? * s.get(B, J, L, LDB)?;
                }
                s.set(
                    C,
                    I,
                    J,
                    LDC,
                    if BETA == 0.0 {
                        ALPHA * TEMP
                    } else {
                        ALPHA * TEMP + BETA * s.get(C, I, J, LDC)?
                    },
                )?;
            }
        }
    }
    Ok(())
}

pub(crate) fn dgemv_in(
    s: &mut Storage<'_>,
    TRANS: u8,
    M: i32,
    N: i32,
    ALPHA: f64,
    A: Mat,
    LDA: i32,
    X: VecView,
    INCX: i32,
    BETA: f64,
    Y: VecView,
    INCY: i32,
) -> Result<(), MatrixError> {
    let nota = LSAME(TRANS, b'N');
    let INFO = if !nota && !LSAME(TRANS, b'T') && !LSAME(TRANS, b'C') {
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
        return Err(illegal(b"DGEMV ", INFO));
    }
    if M == 0 || N == 0 || (ALPHA == 0.0 && BETA == 1.0) {
        return Ok(());
    }
    let (LENX, LENY) = if nota { (N, M) } else { (M, N) };
    let KX = start(LENX, INCX)?;
    let KY = start(LENY, INCY)?;
    // Explicit source INTEGER updates are checked separately from addresses.
    if BETA != 1.0 {
        span(LENY, INCY, KY, INCY != 1)?;
        if INCY == 1 {
            if BETA == 0.0 {
                for I in 0..LENY as usize {
                    s.vset(Y, I, 0.0)?;
                }
            } else {
                for I in 0..LENY as usize {
                    s.vset(Y, I, BETA * s.vget(Y, I)?)?;
                }
            }
        } else if BETA == 0.0 {
            for I in 0..LENY as usize {
                s.vset(Y, offset(KY, I, INCY), 0.0)?;
            }
        } else {
            for I in 0..LENY as usize {
                let IY = offset(KY, I, INCY);
                s.vset(Y, IY, BETA * s.vget(Y, IY)?)?;
            }
        }
    }
    if ALPHA == 0.0 {
        return Ok(());
    }
    span(LENX, INCX, KX, nota || INCX != 1)?;
    span(LENY, INCY, KY, !nota || INCY != 1)?;
    let (M, N, LDA) = (M as usize, N as usize, LDA as usize);
    if nota {
        if INCY == 1 {
            for J in 0..N {
                let TEMP = ALPHA * s.vget(X, offset(KX, J, INCX))?;
                for I in 0..M {
                    s.vset(Y, I, s.vget(Y, I)? + TEMP * s.get(A, I, J, LDA)?)?;
                }
            }
        } else {
            for J in 0..N {
                let TEMP = ALPHA * s.vget(X, offset(KX, J, INCX))?;
                for I in 0..M {
                    let IY = offset(KY, I, INCY);
                    s.vset(Y, IY, s.vget(Y, IY)? + TEMP * s.get(A, I, J, LDA)?)?;
                }
            }
        }
    } else if INCX == 1 {
        for J in 0..N {
            let mut TEMP = 0.0;
            for I in 0..M {
                TEMP += s.get(A, I, J, LDA)? * s.vget(X, I)?;
            }
            let JY = offset(KY, J, INCY);
            s.vset(Y, JY, s.vget(Y, JY)? + ALPHA * TEMP)?;
        }
    } else {
        for J in 0..N {
            let mut TEMP = 0.0;
            for I in 0..M {
                TEMP += s.get(A, I, J, LDA)? * s.vget(X, offset(KX, I, INCX))?;
            }
            let JY = offset(KY, J, INCY);
            s.vset(Y, JY, s.vget(Y, JY)? + ALPHA * TEMP)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dense::Buffer;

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
        let mut storage = Storage::new(vec![]);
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
