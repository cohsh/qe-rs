//! Statement-oriented external I/O shared by the standalone programs.
//! List syntax, null fields, slash termination and numeric conversion are
//! handled by the same RecordFile implementation used for the UPF readers.

use super::FChar;
use super::list_read::{ListValue, RecordFile};
use std::io::{self, BufRead, Write};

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
    Ok((
        status,
        values.map(|value| match value {
            ListValue::Real(real) => real,
            _ => unreachable!("real input destinations"),
        }),
    ))
}

pub(crate) fn reals<const N: usize>(input: &mut impl BufRead) -> Result<[f64; N]> {
    let (status, values) = read_reals(input, [None; N])?;
    if status != 0 || values.contains(&None) {
        return Err("missing or invalid real input".into());
    }
    Ok(values.map(Option::unwrap))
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
