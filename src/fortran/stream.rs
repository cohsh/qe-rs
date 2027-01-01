//! Statement-oriented external I/O shared by the standalone programs.
//! List syntax, null fields, slash termination and numeric conversion are
//! handled by the same RecordFile implementation used for the UPF readers.

use super::list_read::{ListValue, RecordFile};
use super::{
    FChar,
    format::Format,
    formatted_write::{exponent_parts, real_field, scientific_field, write_formatted},
};
use crate::upf::read_ps::filename_path;
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};

pub(crate) type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Read physical records through the end of one list statement. Retrying
/// an incomplete record must start from the original destinations.
pub(crate) fn read_list(input: &mut impl BufRead, values: &mut [ListValue]) -> io::Result<i32> {
    let mut bytes = Vec::new();
    let previous = values.to_vec();
    loop {
        if input.read_until(b'\n', &mut bytes)? == 0 {
            for value in values {
                value.undefine();
            }
            return Ok(-1);
        }
        values.clone_from_slice(&previous);
        let status = RecordFile::from_bytes(&bytes).read_values(values).iostat;
        if status >= 0 || bytes.last() != Some(&b'\n') {
            return Ok(status);
        }
    }
}

pub(crate) fn read_reals<const N: usize>(
    input: &mut impl BufRead,
    previous: [Option<f64>; N],
) -> io::Result<(i32, [Option<f64>; N])> {
    let mut values = previous.map(ListValue::Real);
    let status = read_list(input, &mut values)?;
    Ok((status, real_values(values)))
}

fn real_value(value: ListValue) -> Option<f64> {
    match value {
        ListValue::Real(real) => real,
        _ => unreachable!("real input destinations"),
    }
}

fn real_values<const N: usize>(values: [ListValue; N]) -> [Option<f64>; N] {
    values.map(real_value)
}

fn defined_reals<const N: usize>(status: i32, values: [Option<f64>; N]) -> Result<[f64; N]> {
    if status != 0 || values.contains(&None) {
        return Err("missing or invalid real input".into());
    }
    Ok(values.map(Option::unwrap))
}

pub(crate) fn reals<const N: usize>(input: &mut impl BufRead) -> Result<[f64; N]> {
    let (status, values) = read_reals(input, [None; N])?;
    defined_reals(status, values)
}

/// One list-directed READ of real numbers from an opened file.
pub(crate) fn record_reals<const N: usize>(file: &mut RecordFile) -> Result<[f64; N]> {
    let values = fields(file, None, [None; N].map(ListValue::Real))?;
    defined_reals(0, real_values(values))
}

/// One list-directed READ of an array from an opened file.
pub(crate) fn record_vector(file: &mut RecordFile, count: usize) -> Result<Vec<f64>> {
    match vector_status(file, count)? {
        (0, values) => Ok(values),
        _ => Err("invalid data record".into()),
    }
}

/// As record_vector with IOSTAT. There are values only if that is zero.
pub(crate) fn vector_status(file: &mut RecordFile, count: usize) -> Result<(i32, Vec<f64>)> {
    let mut fields = vec![ListValue::Real(None); count];
    let status = file.read_values(&mut fields).iostat;
    if status != 0 {
        return Ok((status, Vec::new()));
    }
    let values: Option<Vec<_>> = fields.into_iter().map(real_value).collect();
    Ok((status, values.ok_or("missing real input")?))
}

pub(crate) fn prompt(output: &mut impl Write, message: &[u8]) -> io::Result<()> {
    output.write_all(message)?;
    output.flush()
}

pub(crate) fn filename_record<const N: usize>(input: &mut impl BufRead) -> Result<FChar<N>> {
    let mut line = Vec::new();
    input.read_until(b'\n', &mut line)?;
    let bytes = RecordFile::from_bytes(&line)
        .read_record()
        .ok_or("end of input while reading filename")?;
    Ok(FChar::from_bytes(&bytes))
}

pub(crate) fn record(out: &mut impl Write, fmt: &Format, values: &[f64]) -> Result<()> {
    out.write_all(&write_formatted(
        fmt,
        &values
            .iter()
            .map(|&v| ListValue::Real(Some(v)))
            .collect::<Vec<_>>(),
    )?)?;
    Ok(())
}

pub(crate) fn integers<const N: usize>(input: &mut impl BufRead) -> Result<[i32; N]> {
    integers_or(input, [None; N])
}

/// As integers, but a null value keeps the previous one.
pub(crate) fn integers_or<const N: usize>(
    input: &mut impl BufRead,
    previous: [Option<i32>; N],
) -> Result<[i32; N]> {
    let mut fields = previous.map(ListValue::Integer);
    if read_list(input, &mut fields)? != 0 {
        return Err("invalid integer input".into());
    }
    defined_integers(fields)
}

/// One list-directed READ of a vector and of the integer that belongs to it.
pub(crate) fn vector_and_integer(input: &mut impl BufRead) -> Result<([f64; 3], i32)> {
    let mut values = [None; 4].map(ListValue::Real);
    values[3] = ListValue::Integer(None);
    let status = read_list(input, &mut values)?;
    let [x, y, z, ListValue::Integer(Some(n))] = values else {
        return Err("missing integer after a vector".into());
    };
    Ok((defined_reals(status, real_values([x, y, z]))?, n))
}

/// One list-directed READ of integers from an opened file.
pub(crate) fn record_integers<const N: usize>(file: &mut RecordFile) -> Result<[i32; N]> {
    defined_integers(fields(file, None, [None; N].map(ListValue::Integer))?)
}

fn defined_integers<const N: usize>(fields: [ListValue; N]) -> Result<[i32; N]> {
    let mut values = [0; N];
    for (value, field) in values.iter_mut().zip(fields) {
        let ListValue::Integer(Some(n)) = field else {
            return Err("missing integer".into());
        };
        *value = n;
    }
    Ok(values)
}

/// GNU list-directed output for finite real values. The leading separator
/// belongs to the scalar, including when it follows a character field.
pub(crate) fn list_real(output: &mut impl Write, value: f64, single: bool) -> Result<()> {
    if !value.is_finite() {
        return Err("expected finite real output".into());
    }
    if !single {
        output.write_all(&crate::upf::xmltools::list_field(value))?;
        return Ok(());
    }
    let (width, digits) = (16, 9);
    let exponent = exponent_parts(value, digits - 1).1;
    output.write_all(b" ")?;
    if value != 0. && (exponent < -1 || exponent >= digits as i32) {
        output.write_all(&scientific_field(value, width, digits - 1, None, true)?)?;
    } else {
        let decimals = (digits as i32 - 1 - exponent) as usize;
        output.write_all(&real_field(value, width - 4, decimals, 0)?)?;
        output.write_all(b"    ")?;
    }
    Ok(())
}

pub(crate) fn fields<const N: usize>(
    file: &mut RecordFile,
    fmt: Option<&Format>,
    mut values: [ListValue; N],
) -> Result<[ListValue; N]> {
    let status = match fmt {
        Some(f) => file.read_formatted(f, &mut values)?,
        None => file.read_values(&mut values),
    };
    if status.iostat != 0 {
        return Err("invalid data record".into());
    }
    Ok(values)
}

/// A READ without a list, which passes over one record.
pub(crate) fn skip_record(file: &mut RecordFile) -> Result<()> {
    file.read_record().ok_or("missing data record")?;
    Ok(())
}

pub(crate) fn skip_records(file: &mut RecordFile, count: usize) -> Result<()> {
    for _ in 0..count {
        skip_record(file)?;
    }
    Ok(())
}

pub(crate) fn read_file(name: &[u8]) -> Result<RecordFile> {
    let bytes = read_bytes(name)?;
    Ok(RecordFile::from_bytes(&bytes))
}

pub(crate) fn read_bytes(name: &[u8]) -> Result<Vec<u8>> {
    Ok(std::fs::read(filename_path(name)?)?)
}

/// Create an output file or replace the existing one.
pub(crate) fn open(name: &[u8]) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(File::create(filename_path(name)?)?))
}

/// Sequential output with STATUS='unknown'. Create the file at OPEN and
/// keep any existing records until the first nonempty write.
pub(crate) fn open_unknown(filename: &[u8]) -> Result<UnknownOutput> {
    let file = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(filename_path(filename)?)?;
    Ok(UnknownOutput {
        file: BufWriter::new(file),
        first: true,
    })
}

pub(crate) struct UnknownOutput {
    file: BufWriter<File>,
    first: bool,
}

impl Write for UnknownOutput {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if self.first && !buf.is_empty() {
            self.file.get_ref().set_len(0)?;
            self.first = false;
        }
        self.file.write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;

    #[test]
    fn unknown_preserves_records_until_the_first_nonempty_write() -> Result<()> {
        let scratch = Scratch::new("unknown");
        let path = scratch.file("records");
        std::fs::write(&path, b"old records\n")?;
        let filename = path.as_os_str().as_encoded_bytes();
        let mut file = open_unknown(filename)?;
        assert_eq!(file.write(b"")?, 0);
        file.flush()?;
        drop(file);
        assert_eq!(read_bytes(filename)?, b"old records\n");

        let mut file = open_unknown(filename)?;
        file.write_all(b"a\n")?;
        file.flush()?;
        assert_eq!(read_bytes(filename)?, b"a\n");
        file.write_all(b"b\n")?;
        file.flush()?;
        assert_eq!(read_bytes(filename)?, b"a\nb\n");
        Ok(())
    }
}
