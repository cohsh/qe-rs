//! Separate-process raw-word caller of the seven real complex BLAS APIs.
//! Input/domain validation uses integers only and finishes before FP storage
//! or any kernel call. No numerical result, golden or reference is supplied.

pub mod blas_probe;
pub mod probe_values;
use blas_probe::complex_frame::*;
use qe_rs::blas::{ZDOTC, ZDOTU, ZGEMM, ZGEMV, ZGERC, ZGERU, ZSWAP};
use std::cell::Cell;

fn main() {
    blas_probe::run_complex("COMPLEX_LINEAR", 598, 1024, 1024, domain, |case, output| {
        let mut a = storage(&case.a);
        let mut b = storage(&case.b);
        let mut c = storage(&case.c);
        let (alpha, beta) = case.scalars();
        let [m, n, k, incx, incy, lda, ldb, ldc, transa, transb, ..] = case.controls;
        let [ar, br, cr] = case.ranges();
        let result = match case.routine.as_str() {
            "ZSWAP" => {
                let zx = Cell::from_mut(&mut a[ar]).as_slice_of_cells();
                let zy = Cell::from_mut(&mut b[br]).as_slice_of_cells();
                ZSWAP(n, zx, incx, zy, incy)?;
                None
            }
            "ZDOTU" => Some(ZDOTU(n, &a[ar], incx, &b[br], incy)?),
            "ZDOTC" => Some(ZDOTC(n, &a[ar], incx, &b[br], incy)?),
            "ZGEMM" => {
                ZGEMM(
                    u8::try_from(transa)?,
                    u8::try_from(transb)?,
                    m,
                    n,
                    k,
                    alpha,
                    &a[ar],
                    lda,
                    &b[br],
                    ldb,
                    beta,
                    &mut c[cr],
                    ldc,
                )?;
                None
            }
            "ZGEMV" => {
                ZGEMV(
                    u8::try_from(transa)?,
                    m,
                    n,
                    alpha,
                    &a[ar],
                    lda,
                    &b[br],
                    incx,
                    beta,
                    &mut c[cr],
                    incy,
                )?;
                None
            }
            "ZGERU" => {
                ZGERU(m, n, alpha, &b[br], incx, &c[cr], incy, &mut a[ar], lda)?;
                None
            }
            "ZGERC" => {
                ZGERC(m, n, alpha, &b[br], incx, &c[cr], incy, &mut a[ar], lda)?;
                None
            }
            _ => return Err(invalid("unreachable routine").into()),
        };
        let coefficients = blas_probe::coefficient_words(alpha, beta);
        blas_probe::emit_complex(output, &case, result, coefficients, &a, Some(&b), Some(&c))?;
        Ok(())
    });
}

fn start(length: i64, increment: i64, dot_form: bool) -> io::Result<i64> {
    require((1..=5).contains(&length), "bounded active length")?;
    if increment >= 0 {
        return Ok(1);
    }
    if dot_form {
        let product = source_i32(source_i32(source_i32(-length)? + 1)? * increment)?;
        source_i32(product + 1)
    } else {
        let product = source_i32(source_i32(length - 1)? * increment)?;
        source_i32(1 - product)
    }
}

fn vector(
    length: i64,
    increment: i64,
    available: usize,
    dot_form: bool,
    explicit_post: bool,
) -> io::Result<()> {
    let mut index = start(length, increment, dot_form)?;
    source_i32(length + 1)?;
    require(
        explicit_post || increment == 1,
        "original unit-index branch",
    )?;
    for i in 1..=length {
        position(index, available)?;
        index = if explicit_post {
            source_i32(index + increment)?
        } else {
            i + 1
        };
    }
    Ok(())
}

fn matrix(rows: i64, columns: i64, leading: i64, available: usize) -> io::Result<()> {
    if rows == 0 || columns == 0 {
        return Ok(());
    }
    // Array addressing uses native-size offsets, not a source INTEGER32
    // multiplication. Small dimensions and i32 leading dimensions fit i64.
    let last = (columns - 1)
        .checked_mul(leading)
        .and_then(|v| v.checked_add(rows))
        .ok_or_else(|| invalid("native matrix address overflow"))?;
    position(last, available)
}

fn domain(case: &Case) -> io::Result<()> {
    let [m, n, k, ix, iy, lda, ldb, ldc, ..] = case.controls.map(i64::from);
    let ta = u8::try_from(case.controls[8])
        .map_err(|_| invalid("character control byte"))?
        .to_ascii_uppercase();
    let tb = u8::try_from(case.controls[9])
        .map_err(|_| invalid("character control byte"))?
        .to_ascii_uppercase();
    let azero = zero_pair([case.coefficients[0], case.coefficients[1]]);
    let bone = one_pair([case.coefficients[2], case.coefficients[3]]);
    match case.routine.as_str() {
        "ZSWAP" | "ZDOTU" | "ZDOTC" => {
            if n <= 0 {
                return Ok(());
            }
            require(n <= 5, "bounded vector N")?;
            let unit = ix == 1 && iy == 1;
            vector(n, ix, case.a.length, true, !unit)?;
            vector(n, iy, case.b.length, true, !unit)?;
        }
        "ZGEMM" => {
            require(
                b"NTC".contains(&ta) && b"NTC".contains(&tb),
                "valid GEMM flags",
            )?;
            require(
                (0..=4).contains(&m) && (0..=4).contains(&n) && (0..=5).contains(&k),
                "small defined GEMM dimensions",
            )?;
            require(
                lda >= 1.max(if ta == b'N' { m } else { k })
                    && ldb >= 1.max(if tb == b'N' { k } else { n })
                    && ldc >= 1.max(m),
                "original GEMM leading dimensions",
            )?;
            if m == 0 || n == 0 || ((azero || k == 0) && bone) {
                return Ok(());
            }
            matrix(m, n, ldc, case.c.length)?;
            if !azero && k > 0 {
                if ta == b'N' {
                    matrix(m, k, lda, case.a.length)?;
                } else {
                    matrix(k, m, lda, case.a.length)?;
                }
                if tb == b'N' {
                    matrix(k, n, ldb, case.b.length)?;
                } else {
                    matrix(n, k, ldb, case.b.length)?;
                }
            }
        }
        "ZGEMV" => {
            require(b"NTC".contains(&ta), "valid GEMV flag")?;
            require(
                (0..=4).contains(&m) && (0..=4).contains(&n),
                "small GEMV dimensions",
            )?;
            require(
                lda >= 1.max(m) && ix != 0 && iy != 0,
                "original GEMV argument domain",
            )?;
            if m == 0 || n == 0 || (azero && bone) {
                return Ok(());
            }
            let (lenx, leny) = if ta == b'N' { (n, m) } else { (m, n) };
            // These starts precede the ALPHA-zero return in the source.
            let kx = start(lenx, ix, false)?;
            let ky = start(leny, iy, false)?;
            require(kx >= 1 && ky >= 1, "original GEMV KX/KY")?;
            if !bone {
                vector(leny, iy, case.c.length, false, iy != 1)?;
            }
            if azero {
                return Ok(());
            }
            matrix(m, n, lda, case.a.length)?;
            vector(lenx, ix, case.b.length, false, ta == b'N' || ix != 1)?;
            vector(leny, iy, case.c.length, false, ta != b'N' || iy != 1)?;
        }
        "ZGERU" | "ZGERC" => {
            require(
                (0..=4).contains(&m) && (0..=4).contains(&n),
                "small GER dimensions",
            )?;
            require(
                lda >= 1.max(m) && ix != 0 && iy != 0,
                "original GER argument domain",
            )?;
            if m == 0 || n == 0 || azero {
                return Ok(());
            }
            let mut py = start(n, iy, false)?;
            let kx = start(m, ix, false)?;
            require(kx >= 1, "GER KX before zero-Y column tests")?;
            for j in 1..=n {
                position(py, case.c.length)?;
                let py_index = usize::try_from(py - 1).map_err(|_| invalid("Y subscript"))?;
                let y = case.c.words[case.c.offset + py_index];
                // Y is immutable and separate from A/X. Only this raw zero
                // classification controls reached storage; no FP is evaluated.
                if !zero_pair(y) {
                    vector(m, ix, case.b.length, false, ix != 1)?;
                    position((j - 1) * lda + m, case.a.length)?;
                }
                py = source_i32(py + iy)?;
            }
        }
        _ => return Err(invalid("original routine name")),
    }
    Ok(())
}
