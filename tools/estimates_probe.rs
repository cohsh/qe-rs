//! Preserve the full request sequence for the two estimator interfaces.
pub mod paired_probe;
pub mod probe_values;
use paired_probe::{Native, compare};
use probe_values::ProbeReal;
use qe_rs::fortran::Complex;
use qe_rs::lapack::estimates::*;

fn main() -> probe_values::ProbeResult {
    compare::<27, 2>(|[n, inc], v, out| {
        macro_rules! run{
            (@scale real,$x:ident,$factor:ident)=>{*$x*=$factor};
            (@scale complex,$x:ident,$factor:ident)=>{{$x.re*=$factor;$x.im*=$factor;}};
            ($mode:ident,$t:ty,$r:ty,[$save:ident,$state:ident],[$($signs:ident)?] $(,[$max:ident,$sum:ident])?)=>{{
                let mut x=[[<$t>::read::<1>(&[-12.,0.])[0];6];2];
                let mut y=[[<$t>::read::<1>(&[-13.,0.])[0];6];2];
                let mut est=[-11.;2];
                let mut history=[[-16;12];2];
                let mut isave=[-15;3];
                let mut local=[0;3];
                $(let mut $signs=[[-14;6];2];)?
                for j in 0..2 {
                    let mut kase=0;
                    for event in &mut history[j]{
                        if j==0{
                            $save(n,&mut y[j],&mut x[j],$(&mut $signs[j],)?&mut est[j],&mut kase,&mut local)?;
                        }else{
                            $state(n,&mut y[j],&mut x[j],$(&mut $signs[j],)?&mut est[j],&mut kase,&mut isave)?;
                        }
                        *event=kase;
                        if kase==0{break;}
                        for (value,d) in x[j].iter_mut().zip(v).take(n as usize){
                            let factor=<$r>::from_input(*d);
                            run!(@scale $mode,value,factor);
                        }
                    }
                    if kase!=0{return Err("incomplete estimator history".into());}
                }
                out.extend(history.into_iter().flatten().chain(isave).map(f64::from));
                <$r>::append(out,&est);
                <$t>::append(out,x.as_flattened());
                <$t>::append(out,y.as_flattened());
                $(out.extend($signs.into_iter().flatten().map(f64::from));)?
                $(
                    let z=<$t>::read::<10>(&v[5..]);
                    out.push(f64::from($max(n,&z,inc)?));
                    out.push(f64::from($sum(n,&z,inc)?));
                )?
            }};
        }
        run!(real, f32, f32, [SLACON, SLACN2], [signs]);
        run!(
            complex,
            Complex<f32>,
            f32,
            [CLACON, CLACN2],
            [],
            [ICMAX1, SCSUM1]
        );
        run!(real, f64, f64, [DLACON, DLACN2], [signs]);
        run!(
            complex,
            Complex<f64>,
            f64,
            [ZLACON, ZLACN2],
            [],
            [IZMAX1, DZSUM1]
        );
        Ok(())
    })
}
