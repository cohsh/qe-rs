//! Separate-process raw-word caller of the complete ZHEMV/ZHPR/ZHPR2 APIs.
//! Input/domain validation uses integers only and finishes before FP storage
//! or any kernel call. No numerical result, golden or reference is supplied.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::complex_frame::*;
use qe_rs::blas::{ZHEMV, ZHPR, ZHPR2};

fn main() {
    blas_probe::run_complex(
        "COMPLEX_HERMITIAN_EXTRA",
        550,
        768,
        blas_probe::MAX_STORAGE,
        domain,
        |case, output| {
            let mut a = storage(&case.a);
            let b = storage(&case.b);
            let args = case.hermitian_args()?;
            let [ar, br, cr] = case.ranges();
            let mut coefficients = case.coefficients;
            let c_after = match case.routine.as_str() {
                "ZHEMV" => {
                    let mut c = storage(&case.c);
                    let (alpha, beta) = case.scalars();
                    ZHEMV(
                        args.uplo, args.n, alpha, &a[ar], args.lda, &b[br], args.incx, beta,
                        &mut c[cr], args.incy,
                    )?;
                    coefficients = blas_probe::coefficient_words(alpha, beta);
                    Some(c)
                }
                "ZHPR" => {
                    let alpha = f64::from_bits(coefficients[0]);
                    ZHPR(args.uplo, args.n, alpha, &b[br], args.incx, &mut a[ar])?;
                    coefficients[0] = alpha.to_bits();
                    // C is not a ZHPR formal: keep all its unused sNaNs as u64.
                    None
                }
                "ZHPR2" => {
                    let c = storage(&case.c);
                    let alpha = complex(&coefficients);
                    ZHPR2(
                        args.uplo, args.n, alpha, &b[br], args.incx, &c[cr], args.incy, &mut a[ar],
                    )?;
                    blas_probe::store_alpha(&mut coefficients, alpha);
                    Some(c)
                }
                _ => return Err(invalid("unreachable routine").into()),
            };
            blas_probe::emit_complex(
                output,
                &case,
                None,
                coefficients,
                &a,
                Some(&b),
                c_after.as_deref(),
            )?;
            Ok(())
        },
    );
}

fn matrix_vector_domain(case: &Case) -> io::Result<()> {
    let (n, incx, incy) = case.vector_controls();
    let lda = i64::from(case.controls[5]);
    let uplo = case.uplo()?.to_ascii_uppercase();
    require(b"UL".contains(&uplo), "source ZHEMV INFO1 UPLO")?;
    require(n >= 0, "source ZHEMV INFO2 N")?;
    require(lda >= 1.max(n), "source ZHEMV INFO5 LDA")?;
    require(incx != 0, "source ZHEMV INFO7 INCX")?;
    require(incy != 0, "source ZHEMV INFO10 INCY")?;
    let alpha_zero = zero_pair([case.coefficients[0], case.coefficients[1]]);
    let beta_one = one_pair([case.coefficients[2], case.coefficients[3]]);
    if n == 0 || alpha_zero && beta_one {
        return Ok(());
    }
    require(n <= 5, "frozen active N bound")?;
    let kx = start(n, incx)?;
    let ky = start(n, incy)?;
    // Both starts precede beta scaling and the later ALPHA-zero return.
    if !beta_one {
        let mut iy = ky;
        for i in 1..=n {
            position(if incy == 1 { i } else { iy }, case.c.length)?;
            if incy != 1 {
                iy = source_i32(iy + incy)?;
            }
            source_i32(i + 1)?;
        }
    }
    if alpha_zero {
        return Ok(());
    }
    let unit = incx == 1 && incy == 1;
    let (mut jx, mut jy) = (kx, ky);
    for j in 1..=n {
        raw_vector(&case.b, jx)?;
        if uplo == b'U' {
            let (mut ix, mut iy) = (kx, ky);
            let last = source_i32(j - 1)?;
            for i in 1..=last {
                position(if unit { i } else { iy }, case.c.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                raw_vector(&case.b, if unit { i } else { ix })?;
                if !unit {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                source_i32(i + 1)?;
            }
            position(jy, case.c.length)?;
            matrix_position(j, j, lda, case.a.length)?;
        } else {
            position(jy, case.c.length)?;
            matrix_position(j, j, lda, case.a.length)?;
            let (mut ix, mut iy) = (jx, jy);
            let first = source_i32(j + 1)?;
            for i in first..=n {
                if !unit {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                position(if unit { i } else { iy }, case.c.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                matrix_position(i, j, lda, case.a.length)?;
                raw_vector(&case.b, if unit { i } else { ix })?;
                source_i32(i + 1)?;
            }
            position(jy, case.c.length)?;
        }
        if unit {
            jx = j + 1;
            jy = j + 1;
        } else {
            jx = source_i32(jx + incx)?;
            jy = source_i32(jy + incy)?;
        }
        source_i32(j + 1)?;
    }
    Ok(())
}

fn packed_domain(case: &Case, rank_two: bool) -> io::Result<()> {
    let (n, incx, incy, uplo) = case.packed_controls()?;
    require(incx != 0, "source packed INFO5 INCX")?;
    if rank_two {
        require(incy != 0, "source ZHPR2 INFO7 INCY")?;
    }
    let alpha_zero = if rank_two {
        zero_pair([case.coefficients[0], case.coefficients[1]])
    } else {
        zero_word(case.coefficients[0])
    };
    if n == 0 || alpha_zero {
        return Ok(());
    }
    require(n <= 5, "frozen active N bound")?;
    let unit = incx == 1 && (!rank_two || incy == 1);
    let kx = if unit { 1 } else { start(n, incx)? };
    let ky = if !rank_two || unit {
        1
    } else {
        start(n, incy)?
    };
    let (mut jx, mut jy, mut kk) = (kx, ky, 1);
    for j in 1..=n {
        let active = !zero_pair(raw_vector(&case.b, jx)?)
            || rank_two && !zero_pair(raw_vector(&case.c, jy)?);
        if active {
            if rank_two {
                raw_vector(&case.c, jy)?;
            }
            raw_vector(&case.b, jx)?;
        }
        if uplo == b'U' {
            if active {
                if unit {
                    let mut k = kk;
                    let last = source_i32(j - 1)?;
                    for i in 1..=last {
                        packed_position(case, k)?;
                        raw_vector(&case.b, i)?;
                        if rank_two {
                            raw_vector(&case.c, i)?;
                        }
                        k = source_i32(k + 1)?;
                        source_i32(i + 1)?;
                    }
                } else {
                    let (mut ix, mut iy) = (kx, ky);
                    let last = source_i32(source_i32(kk + j)? - 2)?;
                    for k in kk..=last {
                        packed_position(case, k)?;
                        raw_vector(&case.b, ix)?;
                        if rank_two {
                            raw_vector(&case.c, iy)?;
                        }
                        ix = source_i32(ix + incx)?;
                        if rank_two {
                            iy = source_i32(iy + incy)?;
                        }
                        source_i32(k + 1)?;
                    }
                }
            }
            let diagonal = source_i32(source_i32(kk + j)? - 1)?;
            packed_position(case, diagonal)?;
            if active {
                raw_vector(&case.b, jx)?;
                if rank_two {
                    raw_vector(&case.c, jy)?;
                }
            }
        } else {
            packed_position(case, kk)?;
            if active {
                raw_vector(&case.b, jx)?;
                if rank_two {
                    raw_vector(&case.c, jy)?;
                }
                if unit {
                    let mut k = source_i32(kk + 1)?;
                    let first = source_i32(j + 1)?;
                    for i in first..=n {
                        packed_position(case, k)?;
                        raw_vector(&case.b, i)?;
                        if rank_two {
                            raw_vector(&case.c, i)?;
                        }
                        k = source_i32(k + 1)?;
                        source_i32(i + 1)?;
                    }
                } else {
                    let (mut ix, mut iy) = (jx, jy);
                    let first = source_i32(kk + 1)?;
                    let last = source_i32(source_i32(kk + n)? - j)?;
                    for k in first..=last {
                        ix = source_i32(ix + incx)?;
                        if rank_two {
                            iy = source_i32(iy + incy)?;
                        }
                        packed_position(case, k)?;
                        raw_vector(&case.b, ix)?;
                        if rank_two {
                            raw_vector(&case.c, iy)?;
                        }
                        source_i32(k + 1)?;
                    }
                }
            }
        }
        if !unit {
            jx = source_i32(jx + incx)?;
            if rank_two {
                jy = source_i32(jy + incy)?;
            }
        } else {
            jx = j + 1;
            jy = j + 1;
        }
        kk = if uplo == b'U' {
            source_i32(kk + j)?
        } else {
            source_i32(source_i32(source_i32(kk + n)? - j)? + 1)?
        };
        source_i32(j + 1)?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    u8::try_from(case.controls[9]).map_err(|_| invalid("unused character byte"))?;
    match case.routine.as_str() {
        "ZHEMV" => matrix_vector_domain(case),
        "ZHPR" => packed_domain(case, false),
        "ZHPR2" => packed_domain(case, true),
        _ => Err(invalid("original Hermitian extra routine name")),
    }
}
