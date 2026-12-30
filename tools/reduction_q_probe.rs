//! Query and execute each reduction at its native precision.
pub mod paired_probe;
pub mod probe_values;
pub mod reflector_case;
use paired_probe::Native;
use qe_rs::fortran::{Complex32, Complex64};
use qe_rs::lapack::reduction_q::*;
use reflector_case::Buffers;

fn main() -> probe_values::ProbeResult {
    reflector_case::run(|dims, [nq, k, trans, inc], v, result| {
        let (side, mc, nc) = (dims.side, dims.mc, dims.nc);
        let ilo = if inc < 0 && nq > 2 { 2 } else { 1 };
        let ihi = if inc.abs() == 2 && nq > ilo {
            nq - 1
        } else {
            nq
        };
        let uplo = if dims.which % 2 == 0 { b'U' } else { b'l' };
        let vect = if dims.which < 2 { b'Q' } else { b'p' };
        let kb = if dims.which % 2 == 0 { k } else { nq + 1 };
        macro_rules! observe {
            ($t:ty,$adj:literal,$ghr:ident,$gtr:ident,$gbr:ident,$mhr:ident,$mtr:ident,$mbr:ident) => {{
                let Buffers { a, c, mut w, .. } = Buffers::<$t, 6>::read(v);
                let tau = <$t>::read::<5>(&v[120..]);
                let mut q = [a; 3];
                let mut c = [c; 3];
                let mut query = [<$t>::default(); 6];
                let tr = if trans == 0 { b'n' } else { $adj };
                for lw in [-1, 6] {
                    let mut run = |i: usize| -> Result<i32, qe_rs::lapack::LapackError> {
                        let scratch = if lw == -1 {
                            &mut query[i..=i]
                        } else {
                            &mut w[i][..]
                        };
                        match i {
                            0 => $ghr(nq, ilo, ihi, &mut q[i], 6, &tau, scratch, lw),
                            1 => $gtr(uplo, nq, &mut q[i], 6, &tau, scratch, lw),
                            2 => $gbr(vect, nq, nq, kb, &mut q[i], 6, &tau, scratch, lw),
                            3 => $mhr(
                                side, tr, mc, nc, ilo, ihi, &a, 6, &tau, &mut c[0], 6, scratch, lw,
                            ),
                            4 => $mtr(
                                side, uplo, tr, mc, nc, &a, 6, &tau, &mut c[1], 6, scratch, lw,
                            ),
                            _ => $mbr(
                                vect, side, tr, mc, nc, kb, &a, 6, &tau, &mut c[2], 6, scratch, lw,
                            ),
                        }
                    };
                    for i in 0..6 {
                        result.push(f64::from(run(i)?));
                    }
                }
                for values in [q.as_flattened(), c.as_flattened(), w.as_flattened(), &query] {
                    <$t>::append(result, values);
                }
            }};
        }
        observe!(f32, b'T', SORGHR, SORGTR, SORGBR, SORMHR, SORMTR, SORMBR);
        observe!(
            Complex32, b'C', CUNGHR, CUNGTR, CUNGBR, CUNMHR, CUNMTR, CUNMBR
        );
        observe!(f64, b'T', DORGHR, DORGTR, DORGBR, DORMHR, DORMTR, DORMBR);
        observe!(
            Complex64, b'C', ZUNGHR, ZUNGTR, ZUNGBR, ZUNMHR, ZUNMTR, ZUNMBR
        );
        Ok(())
    })
}
