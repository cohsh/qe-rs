//! Fixed-width storage snapshots for the LAPACK matrix auxiliary comparisons.
pub mod probe_values;

use probe_values::{ProbeReal, complex_pairs, complex_words, fields, parse_values, word_record};
use qe_rs::lapack::aux_matrix::*;
use qe_rs::lapack::lu::{DLASWP, SLAMC3, SLAMCH};

fn real<T: ProbeReal>(words: &[f64]) -> Vec<T> {
    words.iter().copied().map(T::from_input).collect()
}

fn main() -> probe_values::ProbeResult {
    let machine = b"ESBPNRMULO".map(|option| f64::from(SLAMCH(option)));
    let sum = f64::from(SLAMC3(1., f32::EPSILON));
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<424>(line).ok_or("expected a matrix record")?)?;
        let [op, kind, option, m, n, lda, ldb, k1, k2, incx] =
            probe_values::integer_fields(&v[..10])?;
        let uplo = u8::try_from(option)?;
        let ipiv = probe_values::integer_fields::<8>(&v[20..28])?;
        let mut info = 0;
        let mut values = Vec::with_capacity(210);

        // The original precision is selected before entering the routine.
        // The destination of each precision conversion has its own initial bits.
        macro_rules! apply {
            ($r:ty, $load:ident, $store:ident, $dst:ty,
             $set:ident, $copy:ident, $diagonal:ident, $swap:ident, $scale:ident, $convert:ident $(, $conjugate:ident)?) => {{
                let mut a = $load::<$r>(&v[28..226]);
                match op {
                    1 => {
                        let alpha=$load::<$r>(&v[10..12])[0];
                        let beta=$load::<$r>(&v[12..14])[0];
                        $set(uplo,m,n,alpha,beta,&mut a,lda)?;
                    }
                    2 => {
                        let mut b=$load::<$r>(&v[226..]);
                        $copy(uplo,m,n,&a,lda,&mut b,ldb)?;
                        a=b;
                    }
                    3 => $diagonal(m,n,&real::<$r>(&v[14..20]),&mut a,lda)?,
                    4 => $swap(n,&mut a,lda,k1,k2,&ipiv,incx)?,
                    $(5 => $conjugate(n,&mut a,incx)?,)?
                    6 => info=$scale(uplo,k1,k2,v[10] as $r,v[12] as $r,m,n,&mut a,lda)?,
                    7 => {
                        let mut b=$load::<$dst>(&v[226..]);
                        info=$convert(m,n,&a,lda,&mut b,ldb)?;
                        if info!=0 {return Err("undefined conversion destination".into());}
                        values.extend($store(&b));
                    }
                    _=>return Err("unknown matrix operation".into()),
                }
                if op!=7 {values.extend($store(&a));}
            }};
        }

        match kind {
            1 => apply!(
                f32, real, real_words, f64, SLASET, SLACPY, SLASCL2, SLASWP, SLASCL, SLAG2D
            ),
            2 => apply!(
                f64, real, real_words, f32, DLASET, DLACPY, DLASCL2, DLASWP, DLASCL, DLAG2S
            ),
            3 => apply!(
                f32,
                complex_pairs,
                complex_words,
                f64,
                CLASET,
                CLACPY,
                CLASCL2,
                CLASWP,
                CLASCL,
                CLAG2Z,
                CLACGV
            ),
            4 => apply!(
                f64,
                complex_pairs,
                complex_words,
                f32,
                ZLASET,
                ZLACPY,
                ZLASCL2,
                ZLASWP,
                ZLASCL,
                ZLAG2C,
                ZLACGV
            ),
            _ => return Err("unknown matrix precision".into()),
        }
        word_record(
            out,
            [f64::from(info)]
                .into_iter()
                .chain(values)
                .chain(machine)
                .chain([sum]),
        )?;
        Ok(())
    })
}

fn real_words<T: ProbeReal>(values: &[T]) -> impl Iterator<Item = f64> + '_ {
    values.iter().copied().map(Into::into)
}
