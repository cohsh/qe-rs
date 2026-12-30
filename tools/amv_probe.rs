//! Exercise every real and complex product with shared binary64 input records.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use probe_values::ProbeReal;
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::amv::*;

fn main() -> probe_values::ProbeResult {
    compare::<111, 10>(
        |[m, n, kl, ku, trans, uplo, incx, incy, flag, code], v, result| {
            let ch = flag as u8;
            let codes = [
                ILATRANS(ch),
                ILAUPLO(ch),
                ILADIAG(ch),
                ILAPREC(ch),
                i32::from(CHLA_TRANSTYPE(code)),
            ];
            macro_rules! observe {
            ($t:ty,$r:ty,$ge:ident,$gb:ident,$sy:ident $(,$he:ident)?)=>{{
                let values:Vec<_>=v[..15].iter().copied().map(<$r>::from_input).collect();
                let (alpha,beta)=(values[0],values[1]);
                let a=<$t>::read::<30>(&v[15..]);
                let x=<$t>::read::<13>(&v[75..]);
                let mut y=values[2..].to_vec();
                result.extend(codes.map(f64::from));
                $ge(trans,m,n,alpha,&a,6,&x,incx,beta,&mut y,incy)?;
                result.extend(y.iter().copied().map(f64::from));
                y.copy_from_slice(&values[2..]);
                $gb(trans,m,n,kl,ku,alpha,&a,6,&x,incx,beta,&mut y,incy)?;
                result.extend(y.iter().copied().map(f64::from));
                for product in [$sy $(,$he)?] {
                    y.copy_from_slice(&values[2..]);
                    product(uplo,n,alpha,&a,6,&x,incx,beta,&mut y,incy)?;
                    result.extend(y.iter().copied().map(f64::from));
                }
            }};
        }
            observe!(f32, f32, SLA_GEAMV, SLA_GBAMV, SLA_SYAMV);
            observe!(Complex32, f32, CLA_GEAMV, CLA_GBAMV, CLA_SYAMV, CLA_HEAMV);
            observe!(f64, f64, DLA_GEAMV, DLA_GBAMV, DLA_SYAMV);
            observe!(Complex64, f64, ZLA_GEAMV, ZLA_GBAMV, ZLA_SYAMV, ZLA_HEAMV);
            Ok(())
        },
    )
}
