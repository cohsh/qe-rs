//! Direct separate-process caller of complete ZSYMM/ZSYRK/ZSYR2K APIs.
//! Every raw frame, source INTEGER/storage domain and EOF is checked before
//! input FP construction or any canonical call. No answer model is supplied.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::complex_frame::*;

fn main() {
    blas_probe::run_complex(
        "COMPLEX_SYMMETRIC",
        1566,
        2000,
        blas_probe::MAX_STORAGE,
        domain,
        blas_probe::process_matrix,
    );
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
    let rank2 = case.routine == "ZSYR2K";
    require(b"UL".contains(&uplo), "rank INFO1 UPLO")?;
    require(b"NT".contains(&trans), "rank INFO2 TRANS N/T only")?;
    require(n >= 0, "rank INFO3 N")?;
    require(k >= 0, "rank INFO4 K")?;
    require(lda >= 1.max(nrowa), "rank INFO7 LDA")?;
    if rank2 {
        require(ldb >= 1.max(nrowa), "ZSYR2K INFO9 LDB")?;
    }
    require(ldc >= 1.max(n), "rank source LDC priority")?;
    let az = zero_pair([case.coefficients[0], case.coefficients[1]]);
    let bz = zero_pair([case.coefficients[2], case.coefficients[3]]);
    let bo = one_pair([case.coefficients[2], case.coefficients[3]]);
    if n == 0 || (az || k == 0) && bo {
        return Ok(());
    }
    require(n <= 4, "frozen active N after source global quick")?;
    if az {
        for j in 1..=n {
            let (first, last) = if uplo == b'U' { (1, j) } else { (j, n) };
            for i in first..=last {
                if !bz {
                    touch(&case.c, i, j, ldc)?;
                }
                touch(&case.c, i, j, ldc)?;
                source_i32(i + 1)?;
            }
            source_i32(j + 1)?;
        }
        return Ok(());
    }
    require(k <= 4, "frozen rank K after ALPHA-zero scaling return")?;
    if trans == b'N' {
        for j in 1..=n {
            let (first, last) = if uplo == b'U' { (1, j) } else { (j, n) };
            if bz || !bo {
                for i in first..=last {
                    if !bz {
                        touch(&case.c, i, j, ldc)?;
                    }
                    touch(&case.c, i, j, ldc)?;
                    source_i32(i + 1)?;
                }
            }
            for l in 1..=k {
                let mut active = !zero_pair(raw_matrix(&case.a, j, l, lda)?);
                if rank2 {
                    active |= !zero_pair(raw_matrix(&case.b, j, l, ldb)?);
                }
                if active {
                    if rank2 {
                        touch(&case.b, j, l, ldb)?;
                    }
                    touch(&case.a, j, l, lda)?;
                    for i in first..=last {
                        touch(&case.c, i, j, ldc)?;
                        touch(&case.a, i, l, lda)?;
                        if rank2 {
                            touch(&case.b, i, l, ldb)?;
                        }
                        touch(&case.c, i, j, ldc)?;
                        source_i32(i + 1)?;
                    }
                }
                source_i32(l + 1)?;
            }
            source_i32(j + 1)?;
        }
    } else {
        for j in 1..=n {
            let (first, last) = if uplo == b'U' { (1, j) } else { (j, n) };
            for i in first..=last {
                for l in 1..=k {
                    touch(&case.a, l, i, lda)?;
                    if rank2 {
                        touch(&case.b, l, j, ldb)?;
                        touch(&case.b, l, i, ldb)?;
                    }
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
        "ZSYMM" => blas_probe::structured_mm_domain(case),
        "ZSYRK" | "ZSYR2K" => rank_domain(case),
        _ => Err(invalid("original complex symmetric routine name")),
    }
}
