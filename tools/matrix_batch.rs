//! Shared control decoding and complete output storage for matrix probes.
use crate::probe_values::{
    ProbeResult, fields, integer_fields, parse_values, records, word_record,
};

#[derive(Copy, Clone)]
pub struct Controls {
    pub dimensions: [i32; 3],
    pub flags: [u8; 7],
    pub strides: [i32; 2],
}

pub fn compare(
    mut observe: impl FnMut(Controls, &[f64], &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    records(|line, _, output| {
        let v = parse_values(fields::<112>(line).ok_or("expected a 112-word matrix record")?)?;
        let [m, n, k, side, uplo, ta, tb, diag, incx, incy, th, ts] = integer_fields(&v[..12])?;
        let controls = Controls {
            dimensions: [m, n, k],
            flags: [side, uplo, ta, tb, diag, th, ts].map(|flag| flag as u8),
            strides: [incx, incy],
        };
        let mut results = Vec::new();
        observe(controls, &v[12..], &mut results)?;
        word_record(output, results)?;
        Ok(())
    })
}

pub struct Matrices<T, const F: usize> {
    pub alpha: T,
    pub beta: T,
    pub a: [T; 12],
    pub b: [T; 12],
    pub x: [T; 6],
    pub y: [T; 6],
    pub full: [[T; 12]; F],
    pub packed: [[T; 7]; 2],
    pub vectors: [[T; 6]; 11],
}

impl<T: Copy, const F: usize> Matrices<T, F> {
    pub fn new(data: &[T]) -> Result<Self, std::array::TryFromSliceError> {
        let x = data[38..44].try_into()?;
        let y = data[44..50].try_into()?;
        let mut vectors = [y; 11];
        vectors[4..10].fill(x);
        Ok(Self {
            alpha: data[0],
            beta: data[1],
            a: data[2..14].try_into()?,
            b: data[14..26].try_into()?,
            x,
            y,
            full: [data[26..38].try_into()?; F],
            packed: [data[26..33].try_into()?; 2],
            vectors,
        })
    }
    pub fn destinations(&self) -> [&[T]; 3] {
        [
            self.full.as_flattened(),
            self.packed.as_flattened(),
            self.vectors.as_flattened(),
        ]
    }
}

// Each signature is shared by the real and complex matrix families.
macro_rules! common_products {
    ($control:ident,$data:ident,'S') => {
        common_products!(
            $control, $data, SGEMM, STRMM, STRSM, SGEMV, SSYMV, SSPMV, SSBMV, STRMV, STRSV, STPMV,
            STPSV, STBMV, STBSV, SGBMV
        )
    };
    ($control:ident,$data:ident,'D') => {
        common_products!(
            $control, $data, DGEMM, DTRMM, DTRSM, DGEMV, DSYMV, DSPMV, DSBMV, DTRMV, DTRSV, DTPMV,
            DTPSV, DTBMV, DTBSV, DGBMV
        )
    };
    ($control:ident,$data:ident,'C') => {
        common_products!(
            $control, $data, CGEMM, CTRMM, CTRSM, CGEMV, CHEMV, CHPMV, CHBMV, CTRMV, CTRSV, CTPMV,
            CTPSV, CTBMV, CTBSV, CGBMV
        )
    };
    ($control:ident,$data:ident,'Z') => {
        common_products!(
            $control, $data, ZGEMM, ZTRMM, ZTRSM, ZGEMV, ZHEMV, ZHPMV, ZHBMV, ZTRMV, ZTRSV, ZTPMV,
            ZTPSV, ZTBMV, ZTBSV, ZGBMV
        )
    };

    ($control:ident,$data:ident,$gemm:ident,$trmm:ident,$trsm:ident,$gemv:ident,
     $symv:ident,$spmv:ident,$sbmv:ident,$trmv:ident,$trsv:ident,$tpmv:ident,
     $tpsv:ident,$tbmv:ident,$tbsv:ident,$gbmv:ident) => {{
        let [m, n, k] = $control.dimensions;
        let [side, uplo, ta, tb, diag, _, _] = $control.flags;
        let [incx, incy] = $control.strides;
        let (alpha, beta) = ($data.alpha, $data.beta);
        let (a, b, x, y) = (&$data.a, &$data.b, &$data.x, &$data.y);
        let full = &mut $data.full;
        let vectors = &mut $data.vectors;
        $gemm(ta, tb, m, n, k, alpha, a, 4, b, 4, beta, &mut full[0], 4)?;
        let start = full.len() - 2;
        for (matrix, operation) in full[start..].iter_mut().zip([$trmm, $trsm]) {
            operation(side, uplo, ta, diag, m, n, alpha, a, 4, matrix, 4)?;
        }
        $gemv(ta, m, n, alpha, a, 4, x, incx, beta, &mut vectors[0], incy)?;
        $symv(uplo, n, alpha, a, 4, x, incx, beta, &mut vectors[1], incy)?;
        $spmv(uplo, n, alpha, a, x, incx, beta, &mut vectors[2], incy)?;
        $sbmv(
            uplo,
            n,
            k,
            alpha,
            a,
            4,
            x,
            incx,
            beta,
            &mut vectors[3],
            incy,
        )?;
        for i in 0..2 {
            [$trmv, $trsv][i](uplo, ta, diag, n, a, 4, &mut vectors[4 + i], incx)?;
            [$tpmv, $tpsv][i](uplo, ta, diag, n, a, &mut vectors[6 + i], incx)?;
            [$tbmv, $tbsv][i](uplo, ta, diag, n, k, a, 4, &mut vectors[8 + i], incx)?;
        }
        $gbmv(
            ta,
            m,
            n,
            k,
            3 - k,
            alpha,
            a,
            4,
            x,
            incx,
            beta,
            &mut vectors[10],
            incy,
        )?;
        (alpha, beta, a, b, x, y, full)
    }};
}
pub(crate) use common_products;
