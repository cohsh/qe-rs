//! Direct separate-process caller of complete ZHEMM/ZHERK/ZHER2K APIs.
//! Every raw frame, source INTEGER/storage domain and EOF is checked before
//! input FP construction or any canonical call. No answer model is supplied.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::complex_frame::*;

fn main() {
    blas_probe::run_complex(
        "COMPLEX_HERMITIAN_LEVEL3",
        1418,
        1600,
        blas_probe::MAX_STORAGE,
        domain,
        blas_probe::process_matrix,
    );
}

fn herk_conjugate_cell(
    case: &Case,
    i: i64,
    j: i64,
    k: i64,
    lda: i64,
    ldc: i64,
    bz: bool,
) -> io::Result<()> {
    for l in 1..=k {
        touch(&case.a, l, i, lda)?;
        touch(&case.a, l, j, lda)?;
        source_i32(l + 1)?;
    }
    if !bz {
        touch(&case.c, i, j, ldc)?;
    }
    touch(&case.c, i, j, ldc)
}

fn rank_domain(case: &Case) -> io::Result<()> {
    let (n, k, lda, ldb, ldc) = (
        i64::from(case.controls[1]),
        i64::from(case.controls[2]),
        i64::from(case.controls[5]),
        i64::from(case.controls[6]),
        i64::from(case.controls[7]),
    );
    let (uplo, trans) = (flag(case.controls[8])?, flag(case.controls[9])?);
    let nrowa = if trans == b'N' { n } else { k };
    let herk = case.routine == "ZHERK";
    require(b"UL".contains(&uplo), "rank INFO1 UPLO")?;
    require(b"NC".contains(&trans), "rank INFO2 TRANS")?;
    require(n >= 0, "rank INFO3 N")?;
    require(k >= 0, "rank INFO4 K")?;
    require(lda >= 1.max(nrowa), "rank INFO7 LDA")?;
    if !herk {
        require(ldb >= 1.max(nrowa), "ZHER2K INFO9 LDB")?;
    }
    require(ldc >= 1.max(n), "rank source LDC priority")?;
    let az = if herk {
        zero_word(case.coefficients[0])
    } else {
        zero_pair([case.coefficients[0], case.coefficients[1]])
    };
    let bz = zero_word(case.coefficients[2]);
    let bo = case.coefficients[2] == 0x3ff0_0000_0000_0000;
    if n == 0 || (az || k == 0) && bo {
        return Ok(());
    }
    require(n <= 4, "frozen active N only after source global quick")?;
    if az {
        for j in 1..=n {
            if bz {
                let first = if uplo == b'U' { 1 } else { j };
                let last = if uplo == b'U' { j } else { n };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
            } else {
                if uplo == b'L' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
                let (first, last) = if uplo == b'U' {
                    (1, source_i32(j - 1)?)
                } else {
                    (source_i32(j + 1)?, n)
                };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                if uplo == b'U' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
            }
            source_i32(j + 1)?;
        }
        return Ok(());
    }
    require(
        k <= 4,
        "frozen rank K cap follows ALPHA-zero scaling return",
    )?;
    if trans == b'N' {
        for j in 1..=n {
            if bz {
                let first = if uplo == b'U' { 1 } else { j };
                let last = if uplo == b'U' { j } else { n };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
            } else if !bo {
                if herk && uplo == b'L' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
                let (first, last) = if uplo == b'U' {
                    (1, source_i32(j - 1)?)
                } else {
                    (source_i32(j + 1)?, n)
                };
                for i in first..=last {
                    touch(&case.c, i, j, ldc)?;
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
                if !herk || uplo == b'U' {
                    touch(&case.c, j, j, ldc)?;
                    touch(&case.c, j, j, ldc)?;
                }
            } else {
                touch(&case.c, j, j, ldc)?;
                touch(&case.c, j, j, ldc)?;
            }
            for l in 1..=k {
                let a = raw_matrix(&case.a, j, l, lda)?;
                let mut active = !zero_pair(a);
                if !herk {
                    active |= !zero_pair(raw_matrix(&case.b, j, l, ldb)?);
                }
                if active {
                    if !herk {
                        touch(&case.b, j, l, ldb)?;
                    }
                    touch(&case.a, j, l, lda)?;
                    if herk && uplo == b'L' {
                        touch(&case.c, j, j, ldc)?;
                        touch(&case.a, j, l, lda)?;
                        touch(&case.c, j, j, ldc)?;
                    }
                    let (mut i, end) = if uplo == b'U' {
                        (1, source_i32(j - 1)?)
                    } else {
                        (source_i32(j + 1)?, n)
                    };
                    while i <= end {
                        touch(&case.c, i, j, ldc)?;
                        touch(&case.a, i, l, lda)?;
                        if !herk {
                            touch(&case.b, i, l, ldb)?;
                        }
                        touch(&case.c, i, j, ldc)?;
                        i = source_i32(i + 1)?;
                    }
                    if !herk || uplo == b'U' {
                        touch(&case.c, j, j, ldc)?;
                        touch(&case.a, if herk { i } else { j }, l, lda)?;
                        if !herk {
                            touch(&case.b, j, l, ldb)?;
                        }
                        touch(&case.c, j, j, ldc)?;
                    }
                }
                source_i32(l + 1)?;
            }
            source_i32(j + 1)?;
        }
    } else if herk {
        for j in 1..=n {
            if uplo == b'L' {
                herk_conjugate_cell(case, j, j, k, lda, ldc, bz)?;
            }
            let (first, last) = if uplo == b'U' {
                (1, source_i32(j - 1)?)
            } else {
                (source_i32(j + 1)?, n)
            };
            for i in first..=last {
                herk_conjugate_cell(case, i, j, k, lda, ldc, bz)?;
                source_i32(i + 1)?;
            }
            if uplo == b'U' {
                herk_conjugate_cell(case, j, j, k, lda, ldc, bz)?;
            }
            source_i32(j + 1)?;
        }
    } else {
        for j in 1..=n {
            let first = if uplo == b'U' { 1 } else { j };
            let last = if uplo == b'U' { j } else { n };
            for i in first..=last {
                for l in 1..=k {
                    touch(&case.a, l, i, lda)?;
                    touch(&case.b, l, j, ldb)?;
                    touch(&case.b, l, i, ldb)?;
                    touch(&case.a, l, j, lda)?;
                    source_i32(l + 1)?;
                }
                if !bz {
                    touch(&case.c, i, j, ldc)?;
                }
                touch(&case.c, i, j, ldc)?;
                source_i32(i + 1)?;
            }
            source_i32(j + 1)?;
        }
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    match case.routine.as_str() {
        "ZHEMM" => blas_probe::structured_mm_domain(case),
        "ZHERK" | "ZHER2K" => rank_domain(case),
        _ => Err(invalid("original Level3 Hermitian routine name")),
    }
}
