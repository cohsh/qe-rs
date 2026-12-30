//! Compare dense and band LU panels with separate copies of each destination.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, variable};
use qe_rs::lapack::{band_lu::*, lu::*};

fn main() -> probe_values::ProbeResult {
    variable::<6>(|[m, n, kl, ku, nrhs, trans], v, result| {
        let ld = m.max(n).checked_add(2).ok_or("invalid dense dimension")?;
        let ldab = 2 * kl + ku + 3;
        let cols = usize::try_from(n.max(1))?;
        let na = usize::try_from(ld)? * cols;
        let last = na + usize::try_from(ldab)? * cols;
        if v.len() != 2 * (last + 3 * ld as usize) {
            return Err("invalid LU record".into());
        }
        macro_rules! run {
            ($t:ty,[$f2:ident,$rf2:ident,$rf:ident],[$bf2:ident,$brf:ident],[$sv:ident,$bsv:ident],$brs:ident) => {{
                let input = <$t>::unpack(v);
                let mut a: [Vec<_>; 4] = std::array::from_fn(|_| input[..na].to_vec());
                let mut ab: [Vec<_>; 3] = std::array::from_fn(|_| input[na..last].to_vec());
                let mut b: [Vec<_>; 3] = std::array::from_fn(|_| input[last..].to_vec());
                let mut p: [Vec<i32>; 7] = std::array::from_fn(|_| vec![-19; ld as usize]);
                let mut info = [-20; 8];
                for (i, op) in [$f2, $rf2, $rf].into_iter().enumerate() {
                    info[i] = op(m, n, &mut a[i], ld, &mut p[i])?;
                }
                info[3] = $sv(n, nrhs, &mut a[3], ld, &mut p[3], &mut b[0], ld)?;
                for (i, op) in [$bf2, $brf].into_iter().enumerate() {
                    info[4 + i] = op(m, n, kl, ku, &mut ab[i], ldab, &mut p[4 + i])?;
                }
                info[6] = $bsv(n, kl, ku, nrhs, &mut ab[2], ldab, &mut p[6], &mut b[1], ld)?;
                if info[6] == 0 {
                    info[7] = $brs(
                        trans as u8,
                        n,
                        kl,
                        ku,
                        nrhs,
                        &ab[2],
                        ldab,
                        &p[6],
                        &mut b[2],
                        ld,
                    )?;
                }
                result.extend(
                    info.into_iter()
                        .chain(p.into_iter().flatten())
                        .map(f64::from),
                );
                for storage in a.iter().chain(&ab).chain(&b) {
                    <$t>::append(result, storage);
                }
            }};
        }

        factor_families!(
            run,
            'S' => ([SGETF2, SGETRF2, SGETRF],
                [SGBTF2, SGBTRF],
                [SGESV, SGBSV],
                SGBTRS
            ),
            'C' => ([CGETF2, CGETRF2, CGETRF],
                [CGBTF2, CGBTRF],
                [CGESV, CGBSV],
                CGBTRS
            ),
            'D' => ([DGETF2, DGETRF2, DGETRF],
                [DGBTF2, DGBTRF],
                [DGESV, DGBSV],
                DGBTRS
            ),
            'Z' => ([ZGETF2, ZGETRF2, ZGETRF],
                [ZGBTF2, ZGBTRF],
                [ZGESV, ZGBSV],
                ZGBTRS
            )
        );
        Ok(())
    })
}
