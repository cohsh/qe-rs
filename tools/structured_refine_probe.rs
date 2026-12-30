//! Compare source work arrays, condition estimates and refined solutions.
pub mod paired_probe;
pub mod probe_values;
use paired_probe::{Native, compare};
use qe_rs::fortran::Complex;
use qe_rs::lapack::structured_refine::*;

fn main() -> probe_values::ProbeResult {
    compare::<306, 4>(|[n, nrhs, kd, part], v, result| {
        let u = part as u8;
        macro_rules! observe {
            ($t:ty,$r:ty,$slots:literal,$marker:expr,$aux:ident,[$($signs:ident)?],
             [$full:ident,$con:ident,$rfs:ident],[$packed:ident,$pc:ident,$pr:ident],[$po:ident,$pp:ident,$pb:ident])=>{{
                let data=<$t>::read::<151>(v);
                let (a,ap,b)=(&data[..20],&data[20..32],&data[32..47]);
                let (pos,pf)=(&data[47..67],&data[67..87]);
                let (pp,ppf)=(&data[87..99],&data[99..111]);
                let (band,bf)=(&data[111..131],&data[131..]);
                let (mut info,mut piv)=([-11;12],[[-12;5];2]);
                let (mut rc,mut ferr,mut berr)=([-13.;6],[[-14.;4];9],[[-15.;4];9]);
                let mut work=[[<$t>::read::<1>(&[-16.,0.])[0];$slots];12];
                let mut $aux=[[$marker;5];12];
                let mut af=[<$t>::read::<1>(&[-18.,0.])[0];20];
                let mut apf=[<$t>::read::<1>(&[-19.,0.])[0];12];
                let mut x=[[<$t>::default();15];9];
                for (i,j,fact,lwork) in [(0,0,b'N',-1),(1,0,b'N',$slots),(2,1,b'F',$slots)]{
                    info[i]=$full(fact,u,n,nrhs,a,5,&mut af,5,&mut piv[0],b,5,&mut x[j],5,&mut rc[j],
                        &mut ferr[j],&mut berr[j],&mut work[i],lwork,&mut $aux[i])?;
                    if i==1&&info[i]!=0&&info[i]!=n+1{break;}
                }
                if info[1]==0||info[1]==n+1{
                    info[4]=$rfs(u,n,nrhs,a,5,&af,5,&piv[0],b,5,&mut x[2],5,&mut ferr[2],&mut berr[2],&mut work[4],&mut $aux[4])?;
                }
                info[3]=$con(u,n,&af,5,&piv[0],8.,&mut rc[2],&mut work[3]$(,&mut $signs[3])?)?;
                for (i,j,fact) in [(5,3,b'N'),(6,4,b'F')]{
                    info[i]=$packed(fact,u,n,nrhs,ap,&mut apf,&mut piv[1],b,5,&mut x[j],5,&mut rc[j+1],
                        &mut ferr[j],&mut berr[j],&mut work[i],&mut $aux[i])?;
                    if info[i]!=0&&info[i]!=n+1{break;}
                }
                if info[5]==0||info[5]==n+1{
                    info[8]=$pr(u,n,nrhs,ap,&apf,&piv[1],b,5,&mut x[5],5,&mut ferr[5],&mut berr[5],&mut work[8],&mut $aux[8])?;
                }
                info[7]=$pc(u,n,&apf,&piv[1],8.,&mut rc[3],&mut work[7]$(,&mut $signs[7])?)?;
                info[9]=$po(u,n,nrhs,pos,5,pf,5,b,5,&mut x[6],5,&mut ferr[6],&mut berr[6],&mut work[9],&mut $aux[9])?;
                info[10]=$pp(u,n,nrhs,pp,ppf,b,5,&mut x[7],5,&mut ferr[7],&mut berr[7],&mut work[10],&mut $aux[10])?;
                info[11]=$pb(u,n,kd,nrhs,band,5,bf,5,b,5,&mut x[8],5,&mut ferr[8],&mut berr[8],&mut work[11],&mut $aux[11])?;
                paired_probe::append_status(result,&info,piv.as_flattened());
                paired_probe::append_estimates::<$r,_>(result,&rc,ferr.as_flattened(),berr.as_flattened(),$aux.as_flattened());
                for data in [&af[..],&apf,x.as_flattened(),work.as_flattened()]{<$t>::append(result,data);}
            }};
        }
        observe!(
            f32,
            f32,
            13,
            -17,
            aux,
            [aux],
            [SSYSVX, SSYCON, SSYRFS],
            [SSPSVX, SSPCON, SSPRFS],
            [SPORFS, SPPRFS, SPBRFS]
        );
        observe!(
            Complex<f32>,
            f32,
            9,
            -17.,
            aux,
            [],
            [CHESVX, CHECON, CHERFS],
            [CHPSVX, CHPCON, CHPRFS],
            [CPORFS, CPPRFS, CPBRFS]
        );
        observe!(
            f64,
            f64,
            13,
            -17,
            aux,
            [aux],
            [DSYSVX, DSYCON, DSYRFS],
            [DSPSVX, DSPCON, DSPRFS],
            [DPORFS, DPPRFS, DPBRFS]
        );
        observe!(
            Complex<f64>,
            f64,
            9,
            -17.,
            aux,
            [],
            [ZHESVX, ZHECON, ZHERFS],
            [ZHPSVX, ZHPCON, ZHPRFS],
            [ZPORFS, ZPPRFS, ZPBRFS]
        );
        Ok(())
    })
}
