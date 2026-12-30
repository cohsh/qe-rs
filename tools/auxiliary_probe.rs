//! Observe active components, unchanged padding and native auxiliary outputs.
pub mod paired_probe;
pub mod probe_values;
use paired_probe::{Native, compare};
use probe_values::ProbeReal;
use qe_rs::fortran::Complex;
use qe_rs::lapack::auxiliary::*;

fn main() -> probe_values::ProbeResult {
    compare::<355, 7>(|[n, ix, iy, step, order, which, twist], v, result| {
        macro_rules! vectors{
            ($t:ty,$r:ty,$rscl:ident,$lapll:ident,$out:ident,$data:ident,$h:ident,$shift:ident,$body:block)=>{{
                let $data=<$t>::read::<38>(&v[9..]);
                let mut x:[_;12]=$data[0..12].try_into()?;
                let mut y:[_;12]=$data[12..24].try_into()?;
                let mut sx=x;
                let $h=&$data[24..36];
                let mut $shift=[<$t>::read::<1>(&[-13.,0.])[0];4];
                let mut ssmin=0.;
                $rscl(n,<$r>::from_input(v[6]),&mut sx,ix)?;
                $lapll(n,&mut x,ix,&mut y,iy,&mut ssmin)?;
                let mut $out=Vec::new();
                $body
                result.push(f64::from(ssmin));
                for a in [&x[..],&y,&sx,&$shift]{<$t>::append(result,a);}
                result.extend($out);
            }};
        }
        macro_rules! precision {
            ($r:ty,[$rscl:ident,$lapll:ident,$qr:ident],[$adjust:ident,$eig:ident,$svd:ident,$count:ident],
             [$cs:ident,$cp:ident,$crt:ident,$cq:ident]) => {{
                vectors!($r, $r, $rscl, $lapll, extra, raw, h, shift, {
                    let scalar = |i: usize| <$r>::from_input(v[i]);
                    let d = [scalar(0), scalar(1)];
                    let z = [scalar(2), scalar(3)];
                    let mut small = scalar(7);
                    let mut large = scalar(8);
                    let diag: [_; 132] = std::array::from_fn(|i| scalar(85 + i));
                    let lld: [_; 131] = std::array::from_fn(|i| scalar(217 + i));
                    let (mut de, mut ds, mut work) = ([0.; 2], [0.; 2], [0.; 2]);
                    let (mut lambda, mut sigma) = (0., 0.);
                    $adjust(&mut small, &mut large)?;
                    $eig(which, &d, &z, &mut de, scalar(4), &mut lambda)?;
                    $svd(which, &d, &z, &mut ds, scalar(4), &mut sigma, &mut work)?;
                    let neg = $count(132, &diag, &lld, scalar(5), small, twist)?;
                    $qr(
                        order,
                        h,
                        4,
                        raw[36],
                        scalar(82),
                        raw[37],
                        scalar(84),
                        &mut shift,
                    )?;
                    extra.extend(
                        [
                            small, large, de[0], de[1], ds[0], ds[1], lambda, sigma, work[0],
                            work[1],
                        ]
                        .map(f64::from),
                    );
                    extra.push(f64::from(neg));
                });
                vectors!(Complex<$r>, $r, $cs, $cp, extra, raw, h, shift, {
                    let mut cx: [_; 12] = raw[0..12].try_into()?;
                    let mut cy: [_; 12] = raw[12..24].try_into()?;
                    $crt(n, &mut cx, step * ix, &mut cy, iy, raw[36], raw[37])?;
                    $cq(order, h, 4, raw[36], raw[37], &mut shift)?;
                    Complex::<$r>::append(&mut extra, &cx);
                    Complex::<$r>::append(&mut extra, &cy);
                });
            }};
        }
        precision!(
            f32,
            [SRSCL, SLAPLL, SLAQR1],
            [SLABAD, SLAED5, SLASD5, SLANEG],
            [CSRSCL, CLAPLL, CLACRT, CLAQR1]
        );
        precision!(
            f64,
            [DRSCL, DLAPLL, DLAQR1],
            [DLABAD, DLAED5, DLASD5, DLANEG],
            [ZDRSCL, ZLAPLL, ZLACRT, ZLAQR1]
        );
        Ok(())
    })
}
