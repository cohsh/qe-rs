//! Observe all native pivot, scaling and balancing results with inactive cells.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use probe_values::ProbeReal;
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::growth::*;

fn main() -> probe_values::ProbeResult {
    compare::<171, 11>(
        |[n, cols, kl, ku, uplo, i1, i2, ilo, ihi, job, side], v, result| {
            let [uplo, job, side] = [uplo, job, side].map(|c| c as u8);
            macro_rules! observe {
            ($t:ty,$r:ty,
             [$ww:ident,$rscl:ident,$ge:ident,$gb:ident,$po:ident,$lin:ident],
             [$sy:ident,$bak:ident,$gg:ident,$getc:ident,$gesc:ident $(,$he:ident)?])=>{{
                let reals:Vec<_>=v[..30].iter().copied().map(<$r>::from_input).collect();
                let (ls,rs)=reals[..10].split_at(5);
                let d=&reals[10..15];
                let ayb=&reals[15..];
                let a=<$t>::read::<30>(&v[30..]);
                let af=<$t>::read::<30>(&v[90..]);
                let mut rhs=<$t>::read::<5>(&v[150..]);
                let mut x:[_;5]=a[..5].try_into()?;
                let mut y:[_;5]=af[..5].try_into()?;
                let [mut scaled,mut sym,mut back,mut gen_v,mut lu]=[a;5];
                let (mut work,mut berr)=([-41.;10],[-43.;3]);
                let (mut ipiv,mut jpiv,mut scale)=([-45;5],[-47;5],0.);
                $ww(n,&mut x,&mut y,&rhs)?;
                $rscl(n,cols,d,&mut scaled,6)?;
                let growth=[$ge(n,cols,&a,6,&af,6)?,
                           $gb(n,kl,ku,cols,&a,6,&af,6)?,
                           $po(uplo,cols,&a,6,&af,6,&mut work)?];
                $lin(n,n+1,3,&af,ayb,&mut berr)?;
                $sy(uplo,n,&mut sym,6,i1,i2)?;
                let info=[$bak(job,side,n,ilo,ihi,ls,cols,&mut back,6)?,
                          $gg(job,side,n,ilo,ihi,ls,rs,cols,&mut gen_v,6)?,
                          $getc(n,&mut lu,6,&mut ipiv,&mut jpiv)?];
                $gesc(n,&lu,6,&mut rhs,&ipiv,&jpiv,&mut scale)?;
                result.extend(info.into_iter().chain(ipiv).chain(jpiv).map(f64::from));
                result.extend([scale].into_iter().chain(growth).chain(work).chain(berr).map(f64::from));
                for array in [&x[..],&y,&scaled,&sym,&back,&gen_v,&lu,&rhs] {
                    <$t>::append(result,array);
                }
                $(let mut h=a;
                $he(uplo,n,&mut h,6,i1,i2)?;
                <$t>::append(result,&h);)?
            }};
        }
            observe!(
                f32,
                f32,
                [
                    SLA_WWADDW,
                    SLARSCL2,
                    SLA_GERPVGRW,
                    SLA_GBRPVGRW,
                    SLA_PORPVGRW,
                    SLA_LIN_BERR
                ],
                [SSYSWAPR, SGEBAK, SGGBAK, SGETC2, SGESC2]
            );
            observe!(
                Complex32,
                f32,
                [
                    CLA_WWADDW,
                    CLARSCL2,
                    CLA_GERPVGRW,
                    CLA_GBRPVGRW,
                    CLA_PORPVGRW,
                    CLA_LIN_BERR
                ],
                [CSYSWAPR, CGEBAK, CGGBAK, CGETC2, CGESC2, CHESWAPR]
            );
            observe!(
                f64,
                f64,
                [
                    DLA_WWADDW,
                    DLARSCL2,
                    DLA_GERPVGRW,
                    DLA_GBRPVGRW,
                    DLA_PORPVGRW,
                    DLA_LIN_BERR
                ],
                [DSYSWAPR, DGEBAK, DGGBAK, DGETC2, DGESC2]
            );
            observe!(
                Complex64,
                f64,
                [
                    ZLA_WWADDW,
                    ZLARSCL2,
                    ZLA_GERPVGRW,
                    ZLA_GBRPVGRW,
                    ZLA_PORPVGRW,
                    ZLA_LIN_BERR
                ],
                [ZSYSWAPR, ZGEBAK, ZGGBAK, ZGETC2, ZGESC2, ZHESWAPR]
            );
            Ok(())
        },
    )
}
