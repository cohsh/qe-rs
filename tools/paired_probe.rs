//! Input and output adapters for the four LAPACK precision families.

use crate::probe_values::{
    ProbeReal, ProbeResult, complex_pairs, complex_words, fields, parse_values, records,
    word_record,
};
use qe_rs::fortran::Complex;

pub trait Native: Copy {
    fn read<const N: usize>(v: &[f64]) -> [Self; N];
    fn unpack(v: &[f64]) -> Vec<Self>;
    fn append(result: &mut Vec<f64>, values: &[Self]);
}

macro_rules! reals {
    ($r:ty) => {
        impl Native for $r {
            fn unpack(v: &[f64]) -> Vec<Self> {
                v.iter().step_by(2).copied().map(Self::from_input).collect()
            }
            fn read<const N: usize>(v: &[f64]) -> [Self; N] {
                std::array::from_fn(|i| Self::from_input(v[2 * i]))
            }
            fn append(result: &mut Vec<f64>, values: &[Self]) {
                result.extend(values.iter().copied().map(f64::from));
            }
        }
    };
}
reals!(f32);
reals!(f64);

impl<R: ProbeReal> Native for Complex<R> {
    fn unpack(v: &[f64]) -> Vec<Self> {
        complex_pairs::<R>(v)
    }
    fn read<const N: usize>(v: &[f64]) -> [Self; N] {
        let data = Self::unpack(&v[..2 * N]);
        std::array::from_fn(|i| data[i])
    }
    fn append(result: &mut Vec<f64>, values: &[Self]) {
        result.extend(complex_words(values));
    }
}

pub fn compare<const N: usize, const C: usize>(
    mut run: impl FnMut([i32; C], &[f64], &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    variable(
        |line| parse_values(fields::<N>(line).ok_or("invalid LAPACK record")?).map_err(Into::into),
        &mut run,
    )
}

pub fn variable<const C: usize>(
    decode: impl Fn(&str) -> Result<Vec<f64>, Box<dyn std::error::Error>>,
    mut run: impl FnMut([i32; C], &[f64], &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    records(|line, _, out| {
        let v = decode(line)?;
        if v.len() < C {
            return Err("truncated LAPACK controls".into());
        }
        let mut result = Vec::new();
        run(
            crate::probe_values::integer_fields(&v[..C])?,
            &v[C..],
            &mut result,
        )?;
        word_record(out, result)?;
        Ok(())
    })
}
