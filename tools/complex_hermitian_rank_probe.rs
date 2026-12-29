//! Separate-process raw-word caller of the registered complete ZHER/ZHER2 APIs.
//! Input/domain validation uses integers only and finishes before FP storage
//! or any kernel call. No numerical result, golden or reference is supplied.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::complex_frame::*;
use qe_rs::blas::{ZHER, ZHER2};

fn main() {
    blas_probe::run_complex(
        "COMPLEX_HERMITIAN_RANK",
        478,
        512,
        blas_probe::MAX_STORAGE,
        domain,
        |case, output| {
            let mut a = storage(&case.a);
            let b = storage(&case.b);
            let c = storage(&case.c);
            let args = case.hermitian_args()?;
            let [ar, br, cr] = case.ranges();
            // Unused scalar words remain integers throughout. The actual source
            // ALPHA scalar is separate from X/Y and mutable A in each call.
            let mut coefficients = case.coefficients;
            match case.routine.as_str() {
                "ZHER" => {
                    let alpha = f64::from_bits(coefficients[0]);
                    ZHER(
                        args.uplo, args.n, alpha, &b[br], args.incx, &mut a[ar], args.lda,
                    )?;
                    coefficients[0] = alpha.to_bits();
                }
                "ZHER2" => {
                    let alpha = complex(&coefficients);
                    ZHER2(
                        args.uplo, args.n, alpha, &b[br], args.incx, &c[cr], args.incy, &mut a[ar],
                        args.lda,
                    )?;
                    blas_probe::store_alpha(&mut coefficients, alpha);
                }
                _ => return Err(invalid("unreachable routine").into()),
            }
            blas_probe::emit_complex(output, &case, None, coefficients, &a, Some(&b), Some(&c))?;
            Ok(())
        },
    );
}

fn diagonal(
    case: &Case,
    j: i64,
    lda: i64,
    active: bool,
    jx: i64,
    jy: i64,
    rank_two: bool,
) -> io::Result<()> {
    matrix_position(j, j, lda, case.a.length)?;
    if active {
        raw_vector(&case.b, jx)?;
        if rank_two {
            raw_vector(&case.c, jy)?;
        }
    }
    Ok(())
}

fn off_diagonal(
    case: &Case,
    i: i64,
    j: i64,
    lda: i64,
    ix: i64,
    iy: i64,
    rank_two: bool,
) -> io::Result<()> {
    matrix_position(i, j, lda, case.a.length)?;
    raw_vector(&case.b, ix)?;
    if rank_two {
        raw_vector(&case.c, iy)?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    let rank_two = match case.routine.as_str() {
        "ZHER" => false,
        "ZHER2" => true,
        _ => return Err(invalid("original Hermitian-rank routine name")),
    };
    let (n, incx, incy) = case.vector_controls();
    let lda = i64::from(case.controls[5]);
    let uplo = case.uplo()?.to_ascii_uppercase();
    u8::try_from(case.controls[9]).map_err(|_| invalid("unused character byte"))?;
    // Follow the original INFO priority before global quick returns. The
    // bounded N belongs to this frozen caller, not an extra BLAS domain cap.
    require(b"UL".contains(&uplo), "source INFO1 UPLO")?;
    require(n >= 0, "source INFO2 N")?;
    require(incx != 0, "source INFO5 INCX")?;
    if rank_two {
        require(incy != 0, "source INFO7 INCY")?;
    }
    require(lda >= 1.max(n), "source LDA argument")?;
    require(n <= 5, "frozen finite N bound")?;
    let alpha_zero = if rank_two {
        zero_pair([case.coefficients[0], case.coefficients[1]])
    } else {
        // The unused imaginary canary is not part of ZHER's real ALPHA.
        zero_word(case.coefficients[0])
    };
    if n == 0 || alpha_zero {
        return Ok(());
    }
    let unit = incx == 1 && (!rank_two || incy == 1);
    let kx = if unit { 1 } else { start(n, incx)? };
    let ky = if !rank_two || unit {
        1
    } else {
        start(n, incy)?
    };
    let (mut jx, mut jy) = (kx, ky);
    for j in 1..=n {
        let active = !zero_pair(raw_vector(&case.b, jx)?)
            || rank_two && !zero_pair(raw_vector(&case.c, jy)?);
        if active {
            // TEMP1/TEMP2 or TEMP reload the actual column inputs. These
            // are integer raw reads only; no products or conjugates/models.
            if rank_two {
                raw_vector(&case.c, jy)?;
            }
            raw_vector(&case.b, jx)?;
            if uplo == b'U' {
                let (mut ix, mut iy) = (kx, ky);
                let last = source_i32(j - 1)?;
                for i in 1..=last {
                    off_diagonal(
                        case,
                        i,
                        j,
                        lda,
                        if unit { i } else { ix },
                        if unit { i } else { iy },
                        rank_two,
                    )?;
                    if !unit {
                        ix = source_i32(ix + incx)?;
                        if rank_two {
                            iy = source_i32(iy + incy)?;
                        }
                    }
                    source_i32(i + 1)?;
                }
                diagonal(case, j, lda, true, jx, jy, rank_two)?;
            } else {
                diagonal(case, j, lda, true, jx, jy, rank_two)?;
                let (mut ix, mut iy) = (jx, jy);
                let first = source_i32(j + 1)?;
                for i in first..=n {
                    if !unit {
                        ix = source_i32(ix + incx)?;
                        if rank_two {
                            iy = source_i32(iy + incy)?;
                        }
                    }
                    off_diagonal(
                        case,
                        i,
                        j,
                        lda,
                        if unit { i } else { ix },
                        if unit { i } else { iy },
                        rank_two,
                    )?;
                    source_i32(i + 1)?;
                }
            }
        } else {
            // Zero columns still reach a real-diagonal projection; only the
            // original global quick return skips this matrix access/store.
            diagonal(case, j, lda, false, jx, jy, rank_two)?;
        }
        if unit {
            jx = j + 1;
            jy = j + 1;
        } else {
            jx = source_i32(jx + incx)?;
            if rank_two {
                jy = source_i32(jy + incy)?;
            }
        }
        source_i32(j + 1)?;
    }
    Ok(())
}
