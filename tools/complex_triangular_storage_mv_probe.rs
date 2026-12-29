//! Separate-process validation caller for original-name Rust packed/band triangular multiplies.
//! All2880 integer/raw frames are checked before input floating conversion.
//! The Rust kernel supplies every result; no numerical answer or branch model exists.

use qe_rs::blas::{ZTBMV, ZTPMV};
use qe_rs::fortran::Complex64;
use std::io::{self, Read, Write};

const CASES: usize = 2880;
const MAX_INPUT: u64 = 4 * 1024 * 1024;
const MAX_STORAGE: usize = 128;

struct Case {
    controls: [i32; 11],
    a: Vec<u64>,
    x: Vec<u64>,
}

fn require(condition: bool, message: &str) -> io::Result<()> {
    if condition {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidData, message))
    }
}

fn integer(text: &str) -> io::Result<i32> {
    let value: i32 = text
        .parse()
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "INTEGER32"))?;
    require(value.to_string() == text, "canonical decimal")?;
    Ok(value)
}

fn bank(line: &str, tag: &str, count: usize) -> io::Result<Vec<u64>> {
    let fields: Vec<_> = line.split(' ').collect();
    require(
        fields.len() == count + 1 && fields[0] == tag,
        "bank framing",
    )?;
    fields[1..]
        .iter()
        .map(|word| {
            require(
                word.len() == 16
                    && word
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b)),
                "uppercase16HEX word",
            )?;
            u64::from_str_radix(word, 16)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "raw word"))
        })
        .collect()
}

fn parse(input: &str) -> io::Result<Vec<Case>> {
    require(
        input.is_ascii() && !input.contains('\r') && input.ends_with('\n'),
        "complete ASCII/LF input",
    )?;
    let lines: Vec<_> = input.lines().collect();
    require(
        lines.len() == 3 * CASES + 2
            && lines[0] == format!("COMPLEX_TRIANGULAR_STORAGE_MV_INPUT_V1 {CASES}")
            && lines[3 * CASES + 1] == format!("END_INPUT {CASES}"),
        "fixed2880 complete framing and EOF",
    )?;
    let mut cases = Vec::with_capacity(CASES);
    for id in 0..CASES {
        let fields: Vec<_> = lines[3 * id + 1].split(' ').collect();
        require(fields.len() == 12 && fields[0] == "CASE", "CASE controls")?;
        let mut controls = [0; 11];
        for (target, field) in controls.iter_mut().zip(&fields[1..]) {
            *target = integer(field)?;
        }
        let [index, routine, up, trans, diag, n, k, lda, incx, alen, xlen] = controls;
        require(
            index == id as i32 && (2..=3).contains(&routine),
            "case identity",
        )?;
        for (flag, allowed) in [(up, &b"UL"[..]), (trans, &b"NTC"[..]), (diag, &b"UN"[..])] {
            require(
                u8::try_from(flag).is_ok_and(|b| allowed.contains(&b.to_ascii_uppercase())),
                "ASCII original flag domain",
            )?;
        }
        require(
            [0, 1, 3, 7].contains(&n) && [-3_i32, -1, 1, 2].contains(&incx),
            "finite corpus N/stride domain",
        )?;
        require(
            (5..=MAX_STORAGE as i32).contains(&alen)
                && (5..=MAX_STORAGE as i32).contains(&xlen)
                && xlen == 5 + (n - 1).max(0) * incx.abs(),
            "guarded physical storage counts",
        )?;
        let required = match routine {
            2 => {
                require(k == 0 && lda == 0, "unused packed controls")?;
                (n * (n + 1) / 2).max(1) + 4
            }
            _ => {
                require(
                    (0..=8).contains(&k) && lda > k && lda <= 16,
                    "band source domain",
                )?;
                lda * n.max(1) + 4
            }
        };
        require(
            alen >= required && (routine == 2 || alen == required),
            "valid original matrix storage",
        )?;
        cases.push(Case {
            controls,
            a: bank(lines[3 * id + 2], "A", 2 * alen as usize)?,
            x: bank(lines[3 * id + 3], "X", 2 * xlen as usize)?,
        });
    }
    Ok(cases)
}

fn emit<W: Write>(output: &mut W, tag: &str, values: &[Complex64]) -> io::Result<()> {
    write!(output, "{tag}")?;
    for value in values {
        write!(
            output,
            " {:016X} {:016X}",
            value.re.to_bits(),
            value.im.to_bits()
        )?;
    }
    writeln!(output)
}

fn main() -> io::Result<()> {
    require(std::env::args_os().count() == 1, "stdin only")?;
    let mut input = String::new();
    io::stdin().take(MAX_INPUT + 1).read_to_string(&mut input)?;
    require(input.len() as u64 <= MAX_INPUT, "finite wire byte bound")?;
    let cases = parse(&input)?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    writeln!(output, "COMPLEX_TRIANGULAR_STORAGE_MV_RESULTS_V1 {CASES}")?;
    writeln!(
        output,
        "KIND {} {} {}",
        i32::BITS,
        std::mem::size_of::<f64>() * 8,
        std::mem::size_of::<Complex64>() * 8
    )?;
    eprintln!(
        "PROFILE COMPLEX_TRIANGULAR_STORAGE_MV_V1 language=Rust FP_CONTROLS=unobserved_fresh_default"
    );
    for case in cases {
        let [id, routine, up, trans, diag, n, k, lda, incx, _, _] = case.controls;
        let a: Vec<_> = case
            .a
            .chunks_exact(2)
            .map(|pair| Complex64 {
                re: f64::from_bits(pair[0]),
                im: f64::from_bits(pair[1]),
            })
            .collect();
        let mut x: Vec<_> = case
            .x
            .chunks_exact(2)
            .map(|pair| Complex64 {
                re: f64::from_bits(pair[0]),
                im: f64::from_bits(pair[1]),
            })
            .collect();
        let result = match routine {
            2 => ZTPMV(
                up as u8,
                trans as u8,
                diag as u8,
                n,
                &a[2..],
                &mut x[2..],
                incx,
            ),
            3 => ZTBMV(
                up as u8,
                trans as u8,
                diag as u8,
                n,
                k,
                &a[2..],
                lda,
                &mut x[2..],
                incx,
            ),
            _ => unreachable!("integer frame checked before input floating conversion"),
        };
        result.map_err(io::Error::other)?;
        write!(output, "CASE")?;
        for control in case.controls {
            write!(output, " {control}")?;
        }
        writeln!(output)?;
        emit(&mut output, "A", &a)?;
        emit(&mut output, "X", &x)?;
        writeln!(output, "END_CASE {id}")?;
    }
    writeln!(output, "END_RESULTS {CASES}")?;
    output.flush()
}
