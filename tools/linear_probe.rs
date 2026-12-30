//! Exercise six layout directions independently, retaining all destination guards.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use probe_values::integer_fields;
use qe_rs::fortran::Complex;
use qe_rs::lapack::linear::*;

fn main() -> probe_values::ProbeResult {
    compare::<101, 5>(|[m, n, part, trans, forward], v, result| {
        let uplo = part as u8;
        macro_rules! observe {
            ($t:ty,$op:literal,[$trttp:ident,$tpttr:ident],[$trttf:ident,$tfttr:ident],[$tpttf:ident,$tfttp:ident],[$lapmr:ident,$lapmt:ident]) => {{
                let transr = if trans != 0 { $op } else { b'n' };
                let a = <$t>::read::<42>(&v[12..]);
                let mut kr = integer_fields::<6>(&v[0..6])?;
                let mut kc = integer_fields::<6>(&v[6..12])?;
                let mut rows = a;
                let mut cols = a;
                let [mut ap, mut packed, mut rect, mut arf] =
                    [-19., -21., -23., -25.].map(|guard| [<$t>::read::<1>(&[guard, 0.0])[0]; 23]);
                let [mut dense, mut from_rfp] =
                    [-27., -29.].map(|guard| [<$t>::read::<1>(&[guard, 0.0])[0]; 42]);
                let info = [
                    $trttp(uplo, n, &a, 7, &mut ap)?,
                    $tpttr(uplo, n, &a, &mut dense, 7)?,
                    $trttf(transr, uplo, n, &a, 7, &mut rect)?,
                    $tfttr(transr, uplo, n, &a, &mut from_rfp, 7)?,
                    $tpttf(transr, uplo, n, &a, &mut arf)?,
                    $tfttp(transr, uplo, n, &a, &mut packed)?,
                ];
                $lapmr(forward != 0, m, n, &mut rows, 7, &mut kr)?;
                $lapmt(forward != 0, m, n, &mut cols, 7, &mut kc)?;
                result.extend(info.into_iter().chain(kr).chain(kc).map(f64::from));
                for values in [
                    &ap[..],
                    &packed,
                    &rect,
                    &arf,
                    &dense,
                    &from_rfp,
                    &rows,
                    &cols,
                ] {
                    <$t>::append(result, values);
                }
            }};
        }
        observe!(
            f32,
            b'T',
            [STRTTP, STPTTR],
            [STRTTF, STFTTR],
            [STPTTF, STFTTP],
            [SLAPMR, SLAPMT]
        );
        observe!(
            Complex<f32>,
            b'C',
            [CTRTTP, CTPTTR],
            [CTRTTF, CTFTTR],
            [CTPTTF, CTFTTP],
            [CLAPMR, CLAPMT]
        );
        observe!(
            f64,
            b'T',
            [DTRTTP, DTPTTR],
            [DTRTTF, DTFTTR],
            [DTPTTF, DTFTTP],
            [DLAPMR, DLAPMT]
        );
        observe!(
            Complex<f64>,
            b'C',
            [ZTRTTP, ZTPTTR],
            [ZTRTTF, ZTFTTR],
            [ZTPTTF, ZTFTTP],
            [ZLAPMR, ZLAPMT]
        );
        Ok(())
    })
}
