//! Exercise the public Level 1 BLAS entries in one independent process.
//! The transport widens binary32 words exactly to binary64.
pub mod probe_values;

use probe_values::{
    ProbeReal, complex_pairs, complex_words, fields, pair, read_values, word_record,
};
use qe_rs::blas::{SNRM2, rotations::*, vector::*};
use qe_rs::fortran::Complex;

struct Frame<T> {
    x: [T; 16],
    y: [T; 16],
    a: T,
    b: T,
    c: T,
    s: T,
    param: [T; 5],
}

impl<T: Copy + Into<f64>> Frame<T> {
    fn new(v: &[T; 41]) -> Self {
        Self {
            x: v[..16].try_into().unwrap(),
            y: v[16..32].try_into().unwrap(),
            a: v[32],
            b: v[33],
            c: v[34],
            s: v[35],
            param: v[36..].try_into().unwrap(),
        }
    }

    fn words(self) -> impl Iterator<Item = f64> {
        self.x
            .into_iter()
            .chain(self.y)
            .chain([self.a, self.b, self.c, self.s])
            .chain(self.param)
            .map(Into::into)
    }

    fn generate(&mut self, run: impl FnOnce(&mut Complex<T>, Complex<T>, &mut T, &mut Complex<T>)) {
        let mut a = Complex {
            re: self.a,
            im: self.b,
        };
        let b = Complex {
            re: self.c,
            im: self.s,
        };
        let mut sine = Complex {
            re: self.param[1],
            im: self.param[2],
        };
        run(&mut a, b, &mut self.param[0], &mut sine);
        self.a = a.re;
        self.b = a.im;
        self.param[1] = sine.re;
        self.param[2] = sine.im;
    }
}

fn rotate_complex<T: ProbeReal>(
    v: &[f64; 41],
    output: &mut impl std::io::Write,
    run: impl FnOnce(&mut [Complex<T>], &mut [Complex<T>], T, T) -> VectorResult,
) -> probe_values::ProbeResult {
    let mut x = complex_pairs::<T>(&v[..16]);
    let mut y = complex_pairs::<T>(&v[16..32]);
    run(&mut x, &mut y, T::from_input(v[34]), T::from_input(v[35]))?;
    let controls = v[32..].iter().map(|&a| T::from_input(a).into());
    word_record(
        output,
        complex_words(&x)
            .chain(complex_words(&y))
            .chain(controls)
            .chain([0.0]),
    )?;
    Ok(())
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, output| {
        let [name, length, incx, incy] = fields::<4>(header).ok_or("invalid rotation header")?;
        let n: i32 = length.parse()?;
        let (ix, iy) = pair::<i32>(incx, incy)?;
        let values: [f64; 41] = read_values(lines, 41)?
            .try_into()
            .map_err(|_| "invalid frame")?;
        let mut result = 0.0;
        if name == "csrot" {
            return rotate_complex(&values, output, |x, y, c, s| CSROT(n, x, ix, y, iy, c, s));
        }
        if name == "zdrot" {
            return rotate_complex(&values, output, |x, y, c, s| ZDROT(n, x, ix, y, iy, c, s));
        }
        if matches!(name, "drot" | "drotg" | "zrotg" | "drotm" | "drotmg") {
            let mut d = Frame::new(&values);
            match name {
                "drot" => DROT(n, &mut d.x, ix, &mut d.y, iy, d.c, d.s)?,
                "drotg" => DROTG(&mut d.a, &mut d.b, &mut d.c, &mut d.s),
                "zrotg" => d.generate(ZROTG),
                "drotm" => DROTM(n, &mut d.x, ix, &mut d.y, iy, &d.param)?,
                "drotmg" => DROTMG(&mut d.a, &mut d.b, &mut d.c, d.s, &mut d.param)?,
                _ => unreachable!(),
            }
            word_record(output, d.words().chain([result]))?;
        } else {
            let mut f = Frame::new(&values.map(f32::from_input));
            match name {
                "sasum" => result = SASUM(n, &f.x, ix)?.into(),
                "saxpy" => SAXPY(n, f.a, &f.x, ix, &mut f.y, iy)?,
                "scopy" => SCOPY(n, &f.x, ix, &mut f.y, iy)?,
                "sdot" => result = SDOT(n, &f.x, ix, &f.y, iy)?.into(),
                "sscal" => SSCAL(n, f.a, &mut f.x, ix)?,
                "sswap" => SSWAP(n, &mut f.x, ix, &mut f.y, iy)?,
                "isamax" => result = ISAMAX(n, &f.x, ix)?.into(),
                "snrm2" => result = SNRM2(n, &f.x, ix)?.into(),
                "dsdot" => result = DSDOT(n, &f.x, ix, &f.y, iy)?,
                "sdsdot" => result = SDSDOT(n, f.a, &f.x, ix, &f.y, iy)?.into(),
                "srot" => SROT(n, &mut f.x, ix, &mut f.y, iy, f.c, f.s)?,
                "srotg" => SROTG(&mut f.a, &mut f.b, &mut f.c, &mut f.s),
                "crotg" => f.generate(CROTG),
                "srotm" => SROTM(n, &mut f.x, ix, &mut f.y, iy, &f.param)?,
                "srotmg" => SROTMG(&mut f.a, &mut f.b, &mut f.c, f.s, &mut f.param)?,
                _ => return Err("unknown rotation or vector routine".into()),
            }
            word_record(output, f.words().chain([result]))?;
        }
        Ok(())
    })
}
