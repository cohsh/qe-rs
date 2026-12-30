//! Compare native work arrays for positive tridiagonal systems.
pub mod paired_probe;
pub mod probe_values;
use paired_probe::{Native, compare};
use probe_values::ProbeReal;
use qe_rs::fortran::Complex;
use qe_rs::lapack::positive_tridiagonal::*;

fn main() -> probe_values::ProbeResult {
    compare::<66, 3>(|[n, nrhs, iu], v, out| {
        let u = if iu == 1 { b'U' } else { b'l' };
        macro_rules! run {
            ($r:ty,$t:ty,$slots:literal,[$factor:ident,$solve:ident,$direct:ident,$kernel:ident],[$refine:ident,$expert:ident] $(,[$up:ident,$flag:ident,$rw:ident])?)=>{{
                let d:[_;7]=std::array::from_fn(|i|<$r>::from_input(v[i]));
                let e=<$t>::read::<7>(&v[7..]);
                let b=<$t>::read::<21>(&v[21..]);
                let mut df=[d;3];
                let mut ef=[e;3];
                let mut x=[b;5];
                x[3..].fill([<$t>::default();21]);
                let mut info=[-11;5];
                let (mut ferr,mut berr,mut rcond)=([[-12.;4];2],[[-13.;4];2],-14.);
                let mut w=[[<$t>::read::<1>(&[-15.,0.])[0];$slots];2];
                $(let mut $rw=[[-16.;7];2];)?
                info[0]=$factor(n,&mut df[0],&mut ef[0])?;
                if info[0]==0{
                    info[1]=$solve($($up,)?n,nrhs,&df[0],&ef[0],&mut x[0],7)?;
                    $kernel($($flag,)?n,nrhs,&df[0],&ef[0],&mut x[1],7)?;
                    info[3]=$refine($($up,)?n,nrhs,&d,&e,&df[0],&ef[0],&b,7,&mut x[3],7,&mut ferr[0],&mut berr[0],&mut w[0]$(,&mut $rw[0])?)?;
                }
                info[2]=$direct(n,nrhs,&mut df[1],&mut ef[1],&mut x[2],7)?;
                let fact=if iu==1&&info[0]==0{
                    df[2]=df[0];ef[2]=ef[0];b'F'
                }else{b'N'};
                info[4]=$expert(fact,n,nrhs,&d,&e,&mut df[2],&mut ef[2],&b,7,&mut x[4],7,&mut rcond,&mut ferr[1],&mut berr[1],&mut w[1]$(,&mut $rw[1])?)?;
                out.extend(info.map(f64::from));
                for values in [df.as_flattened(),ferr.as_flattened(),berr.as_flattened(),&[rcond]]{
                    <$r>::append(out,values);
                }
                for values in [ef.as_flattened(),x.as_flattened(),w.as_flattened()]{
                    <$t>::append(out,values);
                }
                $(<$r>::append(out,$rw.as_flattened());)?
            }};
        }
        run!(
            f32,
            f32,
            14,
            [SPTTRF, SPTTRS, SPTSV, SPTTS2],
            [SPTRFS, SPTSVX]
        );
        run!(
            f32,
            Complex<f32>,
            7,
            [CPTTRF, CPTTRS, CPTSV, CPTTS2],
            [CPTRFS, CPTSVX],
            [u, iu, rw]
        );
        run!(
            f64,
            f64,
            14,
            [DPTTRF, DPTTRS, DPTSV, DPTTS2],
            [DPTRFS, DPTSVX]
        );
        run!(
            f64,
            Complex<f64>,
            7,
            [ZPTTRF, ZPTTRS, ZPTSV, ZPTTS2],
            [ZPTRFS, ZPTSVX],
            [u, iu, rw]
        );
        Ok(())
    })
}
