//! Direct separate-process caller of unchanged ZTRMV/ZTRMM APIs.
//! Every raw frame, source INTEGER/storage domain and EOF is checked before
//! input FP construction or any canonical call. No answer model is supplied.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::complex_frame::*;
use qe_rs::blas::{ZTRMM, ZTRMV};

fn main() {
    blas_probe::run_complex(
        "COMPLEX_TRIANGULAR",
        1746,
        2000,
        blas_probe::MAX_STORAGE,
        domain,
        |case, output| {
            let a = storage(&case.a);
            // Neither original has a wire-B dummy. Never construct its FP values.
            let mut c = storage(&case.c);
            let [m, n, _, incx, _, lda, ldb, _, side, uplo, trans, diag, ..] = case.controls;
            let (uplo, trans, diag) = (
                u8::try_from(uplo)?,
                u8::try_from(trans)?,
                u8::try_from(diag)?,
            );
            let ar = case.a.range();
            let cr = case.c.range();
            let mut coefficients = case.coefficients;
            match case.routine.as_str() {
                "ZTRMV" => ZTRMV(uplo, trans, diag, n, &a[ar], lda, &mut c[cr], incx)?,
                "ZTRMM" => {
                    let alpha = complex(&coefficients);
                    ZTRMM(
                        u8::try_from(side)?,
                        uplo,
                        trans,
                        diag,
                        m,
                        n,
                        alpha,
                        &a[ar],
                        lda,
                        &mut c[cr],
                        ldb,
                    )?;
                    blas_probe::store_alpha(&mut coefficients, alpha);
                }
                _ => return Err(invalid("unreachable routine").into()),
            }
            blas_probe::emit_complex(output, &case, None, coefficients, &a, None, Some(&c))?;
            Ok(())
        },
    );
}

type Case = blas_probe::ComplexCase<21>;

// A limited bit certificate, not a general FP product model. A finite
// pure-real power-of-two pair with the same sign and exponent sum zero has
// four-product complex result ONE exactly; signed imaginary zeros compare zero.
fn real_power_exponent(word: u64) -> Option<i32> {
    let fraction = word & 0x000f_ffff_ffff_ffff;
    let exponent = (word >> 52) & 0x7ff;
    if exponent == 0 {
        if fraction.is_power_of_two() {
            Some(i32::try_from(fraction.trailing_zeros()).ok()? - 1074)
        } else {
            None
        }
    } else if exponent != 0x7ff && fraction == 0 {
        Some(i32::try_from(exponent).ok()? - 1023)
    } else {
        None
    }
}

fn certified_power_product_one(left: [u64; 2], right: [u64; 2]) -> bool {
    if !zero_word(left[1]) || !zero_word(right[1]) {
        return false;
    }
    let (Some(left_exponent), Some(right_exponent)) =
        (real_power_exponent(left[0]), real_power_exponent(right[0]))
    else {
        return false;
    };
    left[0] >> 63 == right[0] >> 63 && left_exponent + right_exponent == 0
}

// Additional source-domain checks only. These do not predict FP results or
// write masks. All calls execute only after every frame and EOF are validated.
fn source_loop(
    first: i64,
    last: i64,
    step: i64,
    mut body: impl FnMut(i64) -> io::Result<()>,
) -> io::Result<()> {
    let mut index = source_i32(first)?;
    let last = source_i32(last)?;
    while if step > 0 {
        index <= last
    } else {
        index >= last
    } {
        body(index)?;
        index = source_i32(index + step)?;
    }
    Ok(())
}

fn mv_domain(case: &Case) -> io::Result<()> {
    let (n, incx, lda) = (
        i64::from(case.controls[1]),
        i64::from(case.controls[3]),
        i64::from(case.controls[5]),
    );
    let (uplo, trans, diag) = (
        flag(case.controls[9])?,
        flag(case.controls[10])?,
        flag(case.controls[11])?,
    );
    require(b"UL".contains(&uplo), "ZTRMV INFO1 UPLO")?;
    require(b"NTC".contains(&trans), "ZTRMV INFO2 TRANS")?;
    require(b"UN".contains(&diag), "ZTRMV INFO3 DIAG")?;
    require(n >= 0, "ZTRMV INFO4 N")?;
    require(lda >= 1.max(n), "ZTRMV INFO6 LDA")?;
    require(incx != 0, "ZTRMV INFO8 INCX")?;
    if n == 0 {
        return Ok(());
    }
    require(n <= 4, "frozen active N after source N0 return")?;
    let mut kx = if incx <= 0 {
        Some(source_i32(1 - source_i32(source_i32(n - 1)? * incx)?)?)
    } else if incx != 1 {
        Some(1)
    } else {
        None
    };
    let upper = uplo == b'U';
    let nounit = diag == b'N';
    if trans == b'N' {
        let (first, last, step) = if upper { (1, n, 1) } else { (n, 1, -1) };
        if incx == 1 {
            source_loop(first, last, step, |j| {
                if !zero_pair(raw_vector(&case.c, j)?) {
                    raw_vector(&case.c, j)?;
                    let (ifirst, ilast, istep) = if upper {
                        (1, source_i32(j - 1)?, 1)
                    } else {
                        (n, source_i32(j + 1)?, -1)
                    };
                    source_loop(ifirst, ilast, istep, |i| {
                        raw_vector(&case.c, i)?;
                        touch(&case.a, i, j, lda)?;
                        position(i, case.c.length)
                    })?;
                    if nounit {
                        raw_vector(&case.c, j)?;
                        touch(&case.a, j, j, lda)?;
                        position(j, case.c.length)?;
                    }
                }
                Ok(())
            })?;
        } else {
            if !upper {
                kx = Some(source_i32(
                    kx.ok_or_else(|| invalid("assigned KX"))?
                        + source_i32(source_i32(n - 1)? * incx)?,
                )?);
            }
            let kx = kx.ok_or_else(|| invalid("assigned KX"))?;
            let mut jx = kx;
            source_loop(first, last, step, |j| {
                if !zero_pair(raw_vector(&case.c, jx)?) {
                    raw_vector(&case.c, jx)?;
                    let mut ix = kx;
                    let (ifirst, ilast, istep) = if upper {
                        (1, source_i32(j - 1)?, 1)
                    } else {
                        (n, source_i32(j + 1)?, -1)
                    };
                    source_loop(ifirst, ilast, istep, |i| {
                        raw_vector(&case.c, ix)?;
                        touch(&case.a, i, j, lda)?;
                        position(ix, case.c.length)?;
                        ix = source_i32(if upper { ix + incx } else { ix - incx })?;
                        Ok(())
                    })?;
                    if nounit {
                        raw_vector(&case.c, jx)?;
                        touch(&case.a, j, j, lda)?;
                        position(jx, case.c.length)?;
                    }
                }
                jx = source_i32(if upper { jx + incx } else { jx - incx })?;
                Ok(())
            })?;
        }
    } else {
        let (first, last, step) = if upper { (n, 1, -1) } else { (1, n, 1) };
        if incx == 1 {
            source_loop(first, last, step, |j| {
                raw_vector(&case.c, j)?;
                if nounit {
                    touch(&case.a, j, j, lda)?;
                }
                let (ifirst, ilast, istep) = if upper {
                    (source_i32(j - 1)?, 1, -1)
                } else {
                    (source_i32(j + 1)?, n, 1)
                };
                source_loop(ifirst, ilast, istep, |i| {
                    touch(&case.a, i, j, lda)?;
                    raw_vector(&case.c, i)?;
                    Ok(())
                })?;
                position(j, case.c.length)
            })?;
        } else {
            let kx = kx.ok_or_else(|| invalid("assigned KX"))?;
            let mut jx = if upper {
                source_i32(kx + source_i32(source_i32(n - 1)? * incx)?)?
            } else {
                kx
            };
            source_loop(first, last, step, |j| {
                raw_vector(&case.c, jx)?;
                let mut ix = jx;
                if nounit {
                    touch(&case.a, j, j, lda)?;
                }
                let (ifirst, ilast, istep) = if upper {
                    (source_i32(j - 1)?, 1, -1)
                } else {
                    (source_i32(j + 1)?, n, 1)
                };
                source_loop(ifirst, ilast, istep, |i| {
                    ix = source_i32(if upper { ix - incx } else { ix + incx })?;
                    touch(&case.a, i, j, lda)?;
                    raw_vector(&case.c, ix)?;
                    Ok(())
                })?;
                position(jx, case.c.length)?;
                jx = source_i32(if upper { jx - incx } else { jx + incx })?;
                Ok(())
            })?;
        }
    }
    Ok(())
}

fn mm_domain(case: &Case) -> io::Result<()> {
    let (m, n, lda, ldb) = (
        i64::from(case.controls[0]),
        i64::from(case.controls[1]),
        i64::from(case.controls[5]),
        i64::from(case.controls[6]),
    );
    let (side, uplo, trans, diag) = (
        flag(case.controls[8])?,
        flag(case.controls[9])?,
        flag(case.controls[10])?,
        flag(case.controls[11])?,
    );
    let left = side == b'L';
    let upper = uplo == b'U';
    let nounit = diag == b'N';
    let nrowa = if left { m } else { n };
    require(b"LR".contains(&side), "ZTRMM INFO1 SIDE")?;
    require(b"UL".contains(&uplo), "ZTRMM INFO2 UPLO")?;
    require(b"NTC".contains(&trans), "ZTRMM INFO3 TRANSA")?;
    require(b"UN".contains(&diag), "ZTRMM INFO4 DIAG")?;
    require(m >= 0, "ZTRMM INFO5 M")?;
    require(n >= 0, "ZTRMM INFO6 N")?;
    require(lda >= 1.max(nrowa), "ZTRMM INFO9 LDA")?;
    require(ldb >= 1.max(m), "ZTRMM INFO11 LDB")?;
    if m == 0 || n == 0 {
        return Ok(());
    }
    require(
        m <= 4 && n <= 4,
        "frozen active M/N after source global quick",
    )?;
    let alpha = [case.coefficients[0], case.coefficients[1]];
    if zero_pair(alpha) {
        return source_loop(1, n, 1, |j| {
            source_loop(1, m, 1, |i| touch(&case.c, i, j, ldb))
        });
    }
    if left {
        if trans == b'N' {
            source_loop(1, n, 1, |j| {
                let (first, last, step) = if upper { (1, m, 1) } else { (m, 1, -1) };
                source_loop(first, last, step, |k| {
                    // Each tested B(K,J) is still its original raw input:
                    // earlier K iterations only update already visited rows.
                    if !zero_pair(raw_matrix(&case.c, k, j, ldb)?) {
                        touch(&case.c, k, j, ldb)?;
                        if !upper {
                            touch(&case.c, k, j, ldb)?;
                            if nounit {
                                touch(&case.c, k, j, ldb)?;
                                touch(&case.a, k, k, lda)?;
                                touch(&case.c, k, j, ldb)?;
                            }
                        }
                        let (first, last) = if upper {
                            (1, source_i32(k - 1)?)
                        } else {
                            (source_i32(k + 1)?, m)
                        };
                        source_loop(first, last, 1, |i| {
                            touch(&case.c, i, j, ldb)?;
                            touch(&case.a, i, k, lda)?;
                            touch(&case.c, i, j, ldb)
                        })?;
                        if upper {
                            if nounit {
                                touch(&case.a, k, k, lda)?;
                            }
                            touch(&case.c, k, j, ldb)?;
                        }
                    }
                    Ok(())
                })
            })?;
        } else {
            source_loop(1, n, 1, |j| {
                let (first, last, step) = if upper { (m, 1, -1) } else { (1, m, 1) };
                source_loop(first, last, step, |i| {
                    touch(&case.c, i, j, ldb)?;
                    if nounit {
                        touch(&case.a, i, i, lda)?;
                    }
                    let (first, last) = if upper {
                        (1, source_i32(i - 1)?)
                    } else {
                        (source_i32(i + 1)?, m)
                    };
                    source_loop(first, last, 1, |k| {
                        touch(&case.a, k, i, lda)?;
                        touch(&case.c, k, j, ldb)
                    })?;
                    touch(&case.c, i, j, ldb)
                })
            })?;
        }
    } else if trans == b'N' {
        let (first, last, step) = if upper { (n, 1, -1) } else { (1, n, 1) };
        source_loop(first, last, step, |j| {
            if nounit {
                touch(&case.a, j, j, lda)?;
            }
            source_loop(1, m, 1, |i| {
                touch(&case.c, i, j, ldb)?;
                touch(&case.c, i, j, ldb)
            })?;
            let (first, last) = if upper {
                (1, source_i32(j - 1)?)
            } else {
                (source_i32(j + 1)?, n)
            };
            source_loop(first, last, 1, |k| {
                if !zero_pair(raw_matrix(&case.a, k, j, lda)?) {
                    touch(&case.a, k, j, lda)?;
                    source_loop(1, m, 1, |i| {
                        touch(&case.c, i, j, ldb)?;
                        touch(&case.c, i, k, ldb)?;
                        touch(&case.c, i, j, ldb)
                    })?;
                }
                Ok(())
            })
        })?;
    } else {
        let (first, last, step) = if upper { (1, n, 1) } else { (n, 1, -1) };
        source_loop(first, last, step, |k| {
            let (first, last) = if upper {
                (1, source_i32(k - 1)?)
            } else {
                (source_i32(k + 1)?, n)
            };
            source_loop(first, last, 1, |j| {
                if !zero_pair(raw_matrix(&case.a, j, k, lda)?) {
                    touch(&case.a, j, k, lda)?;
                    source_loop(1, m, 1, |i| {
                        touch(&case.c, i, j, ldb)?;
                        touch(&case.c, i, k, ldb)?;
                        touch(&case.c, i, j, ldb)
                    })?;
                }
                Ok(())
            })?;
            let skip_scaling = if nounit {
                // Conjugation only reverses the imaginary-zero sign in this
                // certificate. False does not assert TEMP!=ONE in general.
                certified_power_product_one(alpha, raw_matrix(&case.a, k, k, lda)?)
            } else {
                one_pair(alpha)
            };
            // Outside the limited certificate, require potential B storage
            // conservatively, without predicting the complex product.
            if !skip_scaling {
                source_loop(1, m, 1, |i| {
                    touch(&case.c, i, k, ldb)?;
                    touch(&case.c, i, k, ldb)
                })?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    for value in &case.controls[8..12] {
        require(u8::try_from(*value).is_ok(), "character-byte controls")?;
    }
    match case.routine.as_str() {
        "ZTRMV" => mv_domain(case),
        "ZTRMM" => mm_domain(case),
        _ => Err(invalid("original triangular routine name")),
    }
}
