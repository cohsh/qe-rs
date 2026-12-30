//! Input and output adapters for the four LAPACK precision families.

use crate::probe_values::{
    ProbeReal, ProbeResult, complex_pairs, complex_words, fields, parse_values, records,
    word_record,
};
pub use qe_rs::fortran::Complex;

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

pub fn append_status(result: &mut Vec<f64>, info: &[i32], pivots: &[i32]) {
    result.extend(info.iter().chain(pivots).copied().map(f64::from));
}

pub fn append_estimates<R: Native, T: Copy + Into<f64>>(
    result: &mut Vec<f64>,
    rc: &[R],
    ferr: &[R],
    berr: &[R],
    work: &[T],
) {
    for values in [rc, ferr, berr] {
        R::append(result, values);
    }
    result.extend(work.iter().copied().map(|v| -> f64 { v.into() }));
}

pub fn compare<const N: usize, const C: usize>(
    mut run: impl FnMut([i32; C], &[f64], &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    decode_cases(
        |line| parse_values(fields::<N>(line).ok_or("invalid LAPACK record")?).map_err(Into::into),
        &mut run,
    )
}

/// Use the panel layout and precision adapters with a specific LAPACK family.
#[macro_export]
macro_rules! square_driver {
    ($family:ident, $run:expr) => {
        fn main() -> probe_values::ProbeResult {
            use paired_probe::{Complex, Native};
            use qe_rs::lapack::$family::*;
            paired_probe::square_panel($run)
        }
    };
}

/// Full square panels with two guard rows and a four-field control record.
pub fn square_panel(
    mut run: impl FnMut([i32; 4], i32, usize, &[f64], &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    variable::<4>(|header, v, result| {
        let n = header[0];
        let ld = n.checked_add(2).ok_or("invalid leading dimension")?;
        let slots = usize::try_from(ld)? * usize::try_from(n.max(1))?;
        run(header, ld, slots, v, result)
    })
}

pub fn variable<const C: usize>(
    run: impl FnMut([i32; C], &[f64], &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    decode_cases(|line| Ok(parse_values(line.split_whitespace())?), run)
}

fn decode_cases<const C: usize>(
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

// Both factorization drivers observe every native type in the same order.
#[macro_export]
macro_rules! factor_families {
    ($run:ident, 'S'=>($($s:tt)*), 'C'=>($($c:tt)*), 'D'=>($($d:tt)*), 'Z'=>($($z:tt)*)) => {
        $run!(f32, $($s)*);
        $run!(qe_rs::fortran::Complex32, $($c)*);
        $run!(f64, $($d)*);
        $run!(qe_rs::fortran::Complex64, $($z)*);
    };
}
