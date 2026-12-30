//! Observe condition estimates, early exits and every scaled matrix slot.
pub mod paired_probe;
pub mod probe_values;

use paired_probe::{Native, compare};
use probe_values::ProbeReal;
use qe_rs::fortran::Complex;
use qe_rs::lapack::equilibration::*;

fn main() -> probe_values::ProbeResult {
    compare::<57, 6>(|[m, n, kl, ku, kd, u], v, result| {
        let u = u as u8;
        macro_rules! observe{
            ($r:ty,$t:ty,[$po:ident,$pob:ident,$pp:ident,$pb:ident],
             [$ge:ident,$geb:ident,$gb:ident,$gbb:ident],[$laqge:ident,$laqgb:ident],
             $count:literal,[$sy:ident,$sp:ident,$sb:ident] $(,[$he:ident,$hp:ident,$hb:ident])?)=>{{
                let a=<$t>::read::<20>(&v[11..]);
                let [rc,cc,amax]=std::array::from_fn(|i|<$r>::from_input(v[i]));
                let r:[_;4]=std::array::from_fn(|i|<$r>::from_input(v[3+i]));
                let c:[_;4]=std::array::from_fn(|i|<$r>::from_input(v[7+i]));
                let (mut s,mut sc,mut pm)=([[-11.;5];4],[-12.;4],[-13.;4]);
                let (mut rows,mut cols)=([[-14.;5];4],[[-15.;5];4]);
                let (mut rowc,mut colc,mut gm)=([-16.;4],[-17.;4],[-18.;4]);
                let mut info=[0;8];
                for (i,operation) in [$po,$pob].into_iter().enumerate(){
                    info[i]=operation(n,&a,5,&mut s[i],&mut sc[i],&mut pm[i])?;
                }
                info[2]=$pp(u,n,&a,&mut s[2],&mut sc[2],&mut pm[2])?;
                info[3]=$pb(u,n,kd,&a,5,&mut s[3],&mut sc[3],&mut pm[3])?;
                for (i,operation) in [$ge,$geb].into_iter().enumerate(){
                    info[4+i]=operation(m,n,&a,5,&mut rows[i],&mut cols[i],&mut rowc[i],&mut colc[i],&mut gm[i])?;
                }
                for (offset,operation) in [$gb,$gbb].into_iter().enumerate(){
                    let i=offset+2;
                    info[4+i]=operation(m,n,kl,ku,&a,5,&mut rows[i],&mut cols[i],&mut rowc[i],&mut colc[i],&mut gm[i])?;
                }
                let mut x=[a;$count];
                let equed=[
                    $laqge(m,n,&mut x[0],5,&r,&c,rc,cc,amax)?,
                    $laqgb(m,n,kl,ku,&mut x[1],5,&r,&c,rc,cc,amax)?,
                    $sy(u,n,&mut x[2],5,&r,rc,amax)?,
                    $sp(u,n,&mut x[3],&r,rc,amax)?,
                    $sb(u,n,kd,&mut x[4],5,&r,rc,amax)?,
                    $($he(u,n,&mut x[5],5,&r,rc,amax)?,
                      $hp(u,n,&mut x[6],&r,rc,amax)?,
                      $hb(u,n,kd,&mut x[7],5,&r,rc,amax)?,)?
                ];
                result.extend(info.map(f64::from));
                for values in [s.as_flattened(),&sc,&pm,rows.as_flattened(),cols.as_flattened(),&rowc,&colc,&gm]{
                    <$r>::append(result,values);
                }
                result.extend(equed.map(f64::from));
                <$t>::append(result,x.as_flattened());
            }};
        }
        observe!(
            f32,
            f32,
            [SPOEQU, SPOEQUB, SPPEQU, SPBEQU],
            [SGEEQU, SGEEQUB, SGBEQU, SGBEQUB],
            [SLAQGE, SLAQGB],
            5,
            [SLAQSY, SLAQSP, SLAQSB]
        );
        observe!(
            f32,
            Complex<f32>,
            [CPOEQU, CPOEQUB, CPPEQU, CPBEQU],
            [CGEEQU, CGEEQUB, CGBEQU, CGBEQUB],
            [CLAQGE, CLAQGB],
            8,
            [CLAQSY, CLAQSP, CLAQSB],
            [CLAQHE, CLAQHP, CLAQHB]
        );
        observe!(
            f64,
            f64,
            [DPOEQU, DPOEQUB, DPPEQU, DPBEQU],
            [DGEEQU, DGEEQUB, DGBEQU, DGBEQUB],
            [DLAQGE, DLAQGB],
            5,
            [DLAQSY, DLAQSP, DLAQSB]
        );
        observe!(
            f64,
            Complex<f64>,
            [ZPOEQU, ZPOEQUB, ZPPEQU, ZPBEQU],
            [ZGEEQU, ZGEEQUB, ZGBEQU, ZGBEQUB],
            [ZLAQGE, ZLAQGB],
            8,
            [ZLAQSY, ZLAQSP, ZLAQSB],
            [ZLAQHE, ZLAQHP, ZLAQHB]
        );
        Ok(())
    })
}
