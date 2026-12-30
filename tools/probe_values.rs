//! Decode binary64 words for the separate-process numerical probes.

use qe_rs::diagnostics::QeError;
use std::error::Error;
use std::io::{self, BufRead, Write};
use std::num::ParseIntError;
use std::str::FromStr;

pub type ProbeResult = Result<(), Box<dyn Error>>;
pub type Lines = io::Lines<io::StdinLock<'static>>;
pub type Output = io::BufWriter<io::StdoutLock<'static>>;

/// A case starts with one header. Its handler consumes any following records.
pub fn records(
    mut process: impl FnMut(&str, &mut Lines, &mut Output) -> ProbeResult,
) -> ProbeResult {
    let mut lines = io::stdin().lock().lines();
    let mut output = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        process(&header?, &mut lines, &mut output)?;
    }
    output.flush()?;
    Ok(())
}

pub fn fields<const N: usize>(header: &str) -> Option<[&str; N]> {
    header
        .split_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .ok()
}

pub fn pair<T: FromStr>(first: &str, second: &str) -> Result<(T, T), T::Err> {
    Ok((first.parse()?, second.parse()?))
}

/// Read the two signed controls and two array lengths in a checked vector header.
pub fn controls_and_sizes(words: &[&str]) -> Result<(i32, i32, usize, usize), ParseIntError> {
    let (first, second) = pair(words[0], words[1])?;
    let (left, right) = pair(words[2], words[3])?;
    Ok((first, second, left, right))
}

pub fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

pub fn raw_word(word: &str) -> Result<u64, ParseIntError> {
    u64::from_str_radix(word, 16)
}

pub fn parse_word(word: &str) -> Result<f64, ParseIntError> {
    raw_word(word).map(f64::from_bits)
}

pub fn parse_values<'a>(
    words: impl IntoIterator<Item = &'a str>,
) -> Result<Vec<f64>, ParseIntError> {
    words.into_iter().map(parse_word).collect()
}

/// Extract three consecutive vector-major triples from a length-checked record.
pub fn vectors(values: &[f64], offset: usize) -> [[f64; 3]; 3] {
    std::array::from_fn(|i| std::array::from_fn(|j| values[offset + 3 * i + j]))
}

/// The protocols use different error types and messages for malformed records.
pub fn read_record(
    lines: &mut impl Iterator<Item = io::Result<String>>,
    expected: usize,
    missing: impl FnOnce() -> Box<dyn Error>,
    mismatch: impl FnOnce() -> Box<dyn Error>,
) -> Result<Vec<f64>, Box<dyn Error>> {
    let line = lines.next().ok_or_else(missing)??;
    let values = parse_values(line.split_whitespace())?;
    if values.len() != expected {
        return Err(mismatch());
    }
    Ok(values)
}

pub fn read_values(
    lines: &mut impl Iterator<Item = io::Result<String>>,
    expected: usize,
) -> Result<Vec<f64>, Box<dyn Error>> {
    read_record(
        lines,
        expected,
        || invalid("missing value line").into(),
        || invalid("value count does not match header").into(),
    )
}

fn write_words(
    output: &mut impl Write,
    values: impl IntoIterator<Item = f64>,
    mut separator: &str,
) -> io::Result<()> {
    for value in values {
        write!(output, "{separator}{:016x}", value.to_bits())?;
        separator = " ";
    }
    Ok(())
}

/// Append to an existing record, separating the first word from the header.
pub fn write_values(
    output: &mut impl Write,
    values: impl IntoIterator<Item = f64>,
) -> io::Result<()> {
    write_words(output, values, " ")
}

pub fn write_line(
    output: &mut impl Write,
    values: impl IntoIterator<Item = f64>,
) -> io::Result<()> {
    write_values(output, values)?;
    writeln!(output)
}

/// A complete record with no header or leading space.
pub fn word_record(
    output: &mut impl Write,
    values: impl IntoIterator<Item = f64>,
) -> io::Result<()> {
    write_words(output, values, "")?;
    writeln!(output)
}

pub fn hex(text: &str) -> String {
    if text.is_empty() {
        return "-".to_owned();
    }
    text.bytes().map(|byte| format!("{byte:02x}")).collect()
}

pub fn error_record(error: QeError) -> String {
    let message = hex(&format!("{}:{}", error.routine, error.message));
    format!("ERR {} {message}", error.code)
}

pub fn qe_error(output: &mut impl Write, error: QeError) -> io::Result<()> {
    writeln!(
        output,
        "QE {} {} {}",
        error.routine, error.code, error.message
    )
}

pub fn fatal(output: &mut impl Write, error: QeError) -> ProbeResult {
    writeln!(
        output,
        "fatal|{}|{}|{}",
        error.code, error.routine, error.message
    )?;
    Ok(())
}

/// Staged real components use binary64 words in both precision modes.
pub trait ProbeReal: Copy + Into<f64> {
    fn from_input(value: f64) -> Self;
}
impl ProbeReal for f32 {
    fn from_input(value: f64) -> Self {
        value as f32
    }
}
impl ProbeReal for f64 {
    fn from_input(value: f64) -> Self {
        value
    }
}

pub fn complex_pairs<T: ProbeReal>(values: &[f64]) -> Vec<qe_rs::fortran::Complex<T>> {
    let pairs = values.chunks_exact(2);
    assert!(pairs.remainder().is_empty(), "unpaired complex input");
    pairs
        .map(|v| qe_rs::fortran::Complex {
            re: T::from_input(v[0]),
            im: T::from_input(v[1]),
        })
        .collect()
}

pub fn complex_words<T: ProbeReal>(
    values: &[qe_rs::fortran::Complex<T>],
) -> impl Iterator<Item = f64> + '_ {
    values.iter().flat_map(|v| [v.re.into(), v.im.into()])
}

/// Decode the fixed integer fields transported in a binary64 record.
pub fn integer_fields<const N: usize>(
    v: &[f64],
) -> Result<[i32; N], std::array::TryFromSliceError> {
    let fields: [f64; N] = v.try_into()?;
    Ok(fields.map(|x| x as i32))
}

/// Build the unscaled cubic basis shared by operator and symmetry checks.
pub fn cubic_basis(
    mesh: qe_rs::pw::klist::KlistState,
    dimensions: qe_rs::pw::FftDimensions,
    ngm: i32,
    gcutm: f64,
    gcutw: f64,
) -> Result<qe_rs::pw::hamiltonian::PlaneWaveBasis, Box<dyn Error>> {
    let at =
        qe_rs::fortran::FArray::from_vec([3, 3], [1, 1], qe_rs::pw::electrons::CUBIC.concat())?;
    Ok(qe_rs::pw::hamiltonian::PlaneWaveBasis::new(
        &at, &at, gcutm, gcutw, dimensions, ngm, mesh,
    )?)
}
