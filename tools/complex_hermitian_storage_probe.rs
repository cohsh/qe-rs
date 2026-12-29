//! Separate-process raw-word caller of the complete ZHPMV/ZHBMV APIs.
//! Input/domain validation uses integers only and finishes before FP storage
//! or any kernel call. No numerical result, golden or reference is supplied.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::complex_frame::*;
use qe_rs::blas::{ZHBMV, ZHPMV};

fn main() {
    blas_probe::run_complex(
        "COMPLEX_HERMITIAN_STORAGE",
        996,
        1024,
        blas_probe::MAX_STORAGE,
        domain,
        |case, output| {
            let a = storage(&case.a);
            let b = storage(&case.b);
            let mut c = storage(&case.c);
            let args = case.hermitian_args()?;
            let [ar, br, cr] = case.ranges();
            let (alpha, beta) = case.scalars();
            match case.routine.as_str() {
                "ZHPMV" => ZHPMV(
                    args.uplo, args.n, alpha, &a[ar], &b[br], args.incx, beta, &mut c[cr],
                    args.incy,
                )?,
                "ZHBMV" => ZHBMV(
                    args.uplo, args.n, args.k, alpha, &a[ar], args.lda, &b[br], args.incx, beta,
                    &mut c[cr], args.incy,
                )?,
                _ => return Err(invalid("unreachable routine").into()),
            }
            let coefficients = blas_probe::coefficient_words(alpha, beta);
            blas_probe::emit_complex(output, &case, None, coefficients, &a, Some(&b), Some(&c))?;
            Ok(())
        },
    );
}

fn packed_domain(case: &Case) -> io::Result<()> {
    let (n, incx, incy, uplo) = case.packed_controls()?;
    require(incx != 0, "source ZHPMV INFO6 INCX")?;
    require(incy != 0, "source ZHPMV INFO9 INCY")?;
    let alpha_zero = zero_pair([case.coefficients[0], case.coefficients[1]]);
    let beta_one = one_pair([case.coefficients[2], case.coefficients[3]]);
    if n == 0 || alpha_zero && beta_one {
        return Ok(());
    }
    require(n <= 5, "frozen active N bound after global quick")?;
    let (kx, ky) = (start(n, incx)?, start(n, incy)?);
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
    let (mut jx, mut jy, mut kk) = (kx, ky, 1);
    for j in 1..=n {
        raw_vector(&case.b, jx)?;
        if uplo == b'U' {
            if unit {
                let mut k = kk;
                let last = source_i32(j - 1)?;
                for i in 1..=last {
                    position(i, case.c.length)?;
                    packed_position(case, k)?;
                    packed_position(case, k)?;
                    raw_vector(&case.b, i)?;
                    k = source_i32(k + 1)?;
                    source_i32(i + 1)?;
                }
            } else {
                let (mut ix, mut iy) = (kx, ky);
                let last = source_i32(source_i32(kk + j)? - 2)?;
                for k in kk..=last {
                    position(iy, case.c.length)?;
                    packed_position(case, k)?;
                    packed_position(case, k)?;
                    raw_vector(&case.b, ix)?;
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                    source_i32(k + 1)?;
                }
            }
            position(jy, case.c.length)?;
            packed_position(case, source_i32(source_i32(kk + j)? - 1)?)?;
        } else {
            position(jy, case.c.length)?;
            packed_position(case, kk)?;
            if unit {
                let mut k = source_i32(kk + 1)?;
                let first = source_i32(j + 1)?;
                for i in first..=n {
                    position(i, case.c.length)?;
                    packed_position(case, k)?;
                    packed_position(case, k)?;
                    raw_vector(&case.b, i)?;
                    k = source_i32(k + 1)?;
                    source_i32(i + 1)?;
                }
            } else {
                let (mut ix, mut iy) = (jx, jy);
                let first = source_i32(kk + 1)?;
                let last = source_i32(source_i32(kk + n)? - j)?;
                for k in first..=last {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                    position(iy, case.c.length)?;
                    packed_position(case, k)?;
                    packed_position(case, k)?;
                    raw_vector(&case.b, ix)?;
                    source_i32(k + 1)?;
                }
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
        kk = if uplo == b'U' {
            source_i32(kk + j)?
        } else {
            source_i32(kk + source_i32(source_i32(n - j)? + 1)?)?
        };
        source_i32(j + 1)?;
    }
    Ok(())
}

fn band_domain(case: &Case) -> io::Result<()> {
    let n = i64::from(case.controls[1]);
    let k = i64::from(case.controls[2]);
    let incx = i64::from(case.controls[3]);
    let incy = i64::from(case.controls[4]);
    let lda = i64::from(case.controls[5]);
    let uplo = case.uplo()?.to_ascii_uppercase();
    require(b"UL".contains(&uplo), "source ZHBMV INFO1 UPLO")?;
    require(n >= 0, "source ZHBMV INFO2 N")?;
    require(k >= 0, "source ZHBMV INFO3 K")?;
    let mut kplus1 = source_i32(k + 1)?;
    require(lda >= kplus1, "source ZHBMV INFO6 LDA")?;
    require(incx != 0, "source ZHBMV INFO8 INCX")?;
    require(incy != 0, "source ZHBMV INFO11 INCY")?;
    let alpha_zero = zero_pair([case.coefficients[0], case.coefficients[1]]);
    let beta_one = one_pair([case.coefficients[2], case.coefficients[3]]);
    if n == 0 || alpha_zero && beta_one {
        return Ok(());
    }
    require(n <= 5, "frozen active N bound after global quick")?;
    let (mut kx, mut ky) = (start(n, incx)?, start(n, incy)?);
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
    require(
        k <= 6,
        "frozen band K bound only after late alpha-zero return",
    )?;
    let unit = incx == 1 && incy == 1;
    if uplo == b'U' {
        kplus1 = source_i32(k + 1)?;
    }
    let (mut jx, mut jy) = (kx, ky);
    for j in 1..=n {
        raw_vector(&case.b, jx)?;
        if uplo == b'U' {
            let (mut ix, mut iy) = (kx, ky);
            let l = source_i32(kplus1 - j)?;
            let first = 1.max(source_i32(j - k)?);
            let last = source_i32(j - 1)?;
            for i in first..=last {
                position(if unit { i } else { iy }, case.c.length)?;
                matrix_position(source_i32(l + i)?, j, lda, case.a.length)?;
                matrix_position(source_i32(l + i)?, j, lda, case.a.length)?;
                raw_vector(&case.b, if unit { i } else { ix })?;
                if !unit {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                source_i32(i + 1)?;
            }
            position(jy, case.c.length)?;
            matrix_position(kplus1, j, lda, case.a.length)?;
        } else {
            position(jy, case.c.length)?;
            matrix_position(1, j, lda, case.a.length)?;
            let l = source_i32(1 - j)?;
            let (mut ix, mut iy) = (jx, jy);
            let first = source_i32(j + 1)?;
            let last = n.min(source_i32(j + k)?);
            for i in first..=last {
                if !unit {
                    ix = source_i32(ix + incx)?;
                    iy = source_i32(iy + incy)?;
                }
                position(if unit { i } else { iy }, case.c.length)?;
                matrix_position(source_i32(l + i)?, j, lda, case.a.length)?;
                matrix_position(source_i32(l + i)?, j, lda, case.a.length)?;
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
            if uplo == b'U' && j > k {
                kx = source_i32(kx + incx)?;
                ky = source_i32(ky + incy)?;
            }
        }
        source_i32(j + 1)?;
    }
    Ok(())
}

fn domain(case: &Case) -> io::Result<()> {
    u8::try_from(case.controls[9]).map_err(|_| invalid("unused character byte"))?;
    match case.routine.as_str() {
        "ZHPMV" => packed_domain(case),
        "ZHBMV" => band_domain(case),
        _ => Err(invalid("original Hermitian storage routine name")),
    }
}
