//! Observe new factors and then reuse them in each refinement interface.
pub mod paired_probe;
pub mod probe_values;
use paired_probe::{Native, compare};
use qe_rs::fortran::Complex;
use qe_rs::lapack::gt_refine::*;

fn main() -> probe_values::ProbeResult {
    compare::<76, 4>(|[n, nrhs, t, norm], v, out| {
        let t = t as u8;
        macro_rules! run {
            ($t:ty,$r:ty,$slots:literal,$marker:expr,[$con:ident,$rfs:ident,$svx:ident],$extra:ident $(,$signs:ident)?)=>{{
                let l=<$t>::read::<6>(v);
                let d=<$t>::read::<6>(&v[12..]);
                let u=<$t>::read::<6>(&v[24..]);
                let b=<$t>::read::<18>(&v[36..]);
                let (mut info,mut ipiv)=([-11;4],[-12;6]);
                let (mut rc,mut ferr,mut berr)=([-13.;3],[[-14.;4];3],[[-15.;4];3]);
                let [mut lf,mut df,mut uf,mut u2]=[[<$t>::read::<1>(&[-16.,0.])[0];6];4];
                let mut $extra=[[$marker;6];4];
                let mut w=[[<$t>::read::<1>(&[-18.,0.])[0];$slots];4];
                let mut x=[[<$t>::default();18];3];
                for (fact,j,i) in [(b'N',0,0),(b'F',2,3)]{
                    info[i]=$svx(fact,t,n,nrhs,&l,&d,&u,&mut lf,&mut df,&mut uf,&mut u2,&mut ipiv,&b,6,
                        &mut x[j],6,&mut rc[j],&mut ferr[j],&mut berr[j],&mut w[i],&mut $extra[i])?;
                    if i!=0||(info[0]!=0&&info[0]!=n+1){break;}
                    info[1]=$con(norm as u8,n,&lf,&df,&uf,&u2,&ipiv,5.,&mut rc[1],&mut w[1]$(,&mut $signs[1])?)?;
                    info[2]=$rfs(t,n,nrhs,&l,&d,&u,&lf,&df,&uf,&u2,&ipiv,&b,6,&mut x[1],6,
                        &mut ferr[1],&mut berr[1],&mut w[2],&mut $extra[2])?;
                }
                paired_probe::append_status(out,&info,&ipiv);
                paired_probe::append_estimates::<$r,_>(out,&rc,ferr.as_flattened(),berr.as_flattened(),$extra.as_flattened());
                for v in [&lf[..],&df,&uf,&u2,x.as_flattened(),w.as_flattened()]{<$t>::append(out,v);}
            }};
        }
        run!(f32, f32, 18, -17, [SGTCON, SGTRFS, SGTSVX], aux, aux);
        run!(Complex<f32>, f32, 12, -17., [CGTCON, CGTRFS, CGTSVX], aux);
        run!(f64, f64, 18, -17, [DGTCON, DGTRFS, DGTSVX], aux, aux);
        run!(Complex<f64>, f64, 12, -17., [ZGTCON, ZGTRFS, ZGTSVX], aux);
        Ok(())
    })
}
