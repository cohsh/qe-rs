//! Observe all factor destinations and complete padded right-hand sides.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, variable};
use probe_values::parse_values;
use qe_rs::fortran::Complex;
use qe_rs::lapack::cholesky::*;

fn main() -> probe_values::ProbeResult {
    variable::<4>(
        |line| Ok(parse_values(line.split_whitespace())?),
        |[n, kd, nrhs, uplo], v, result| {
            let ld = n.checked_add(2).ok_or("invalid leading dimension")?;
            let slots = usize::try_from(ld)? * usize::try_from(n.max(1))?;
            if v.len() != 2 * (2 * slots + 3 * ld as usize) {
                return Err("invalid Cholesky arrays".into());
            }
            let uplo = uplo as u8;
            macro_rules! observe {
                ($t:ty,[$potf2:ident,$potrf2:ident,$potrf:ident,$posv:ident],[$pbtf2:ident,$pbtrf:ident,$pbsv:ident]) => {{
                    let data = <$t>::unpack(v);
                    let mut a: [Vec<_>; 7] = std::array::from_fn(|i| {
                        if i < 4 {
                            data[..slots].to_vec()
                        } else {
                            data[slots..2 * slots].to_vec()
                        }
                    });
                    let mut b: [Vec<_>; 2] = std::array::from_fn(|_| data[2 * slots..].to_vec());
                    let info = [
                        $potf2(uplo, n, &mut a[0], ld)?,
                        $potrf2(uplo, n, &mut a[1], ld)?,
                        $potrf(uplo, n, &mut a[2], ld)?,
                        $posv(uplo, n, nrhs, &mut a[3], ld, &mut b[0], ld)?,
                        $pbtf2(uplo, n, kd, &mut a[4], ld)?,
                        $pbtrf(uplo, n, kd, &mut a[5], ld)?,
                        $pbsv(uplo, n, kd, nrhs, &mut a[6], ld, &mut b[1], ld)?,
                    ];
                    result.extend(info.map(f64::from));
                    for x in a.iter().chain(&b) {
                        <$t>::append(result, x);
                    }
                }};
            }
            observe!(
                f32,
                [SPOTF2, SPOTRF2, SPOTRF, SPOSV],
                [SPBTF2, SPBTRF, SPBSV]
            );
            observe!(
                Complex<f32>,
                [CPOTF2, CPOTRF2, CPOTRF, CPOSV],
                [CPBTF2, CPBTRF, CPBSV]
            );
            observe!(
                f64,
                [DPOTF2, DPOTRF2, DPOTRF, DPOSV],
                [DPBTF2, DPBTRF, DPBSV]
            );
            observe!(
                Complex<f64>,
                [ZPOTF2, ZPOTRF2, ZPOTRF, ZPOSV],
                [ZPBTF2, ZPBTRF, ZPBSV]
            );
            Ok(())
        },
    )
}
