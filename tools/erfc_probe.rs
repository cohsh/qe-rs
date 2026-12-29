//! Raw-word ERFC validation caller. Production uses the Rust implementation.
use qe_rs::math::erfc;
use std::error::Error;
use std::io::{self, BufRead, Write};

fn line<R: BufRead>(reader: &mut R) -> Result<String, Box<dyn Error>> {
    let mut text = String::new();
    if reader.read_line(&mut text)? == 0 || !text.ends_with('\n') || text.contains('\r') {
        return Err("missing canonical LF-terminated input line".into());
    }
    text.pop();
    Ok(text)
}

fn main() -> Result<(), Box<dyn Error>> {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let count_line = line(&mut reader)?;
    if count_line.is_empty() || !count_line.bytes().all(|c| c.is_ascii_digit()) {
        return Err("invalid count".into());
    }
    let n: usize = count_line.parse()?;
    if n > 1_000_000 || count_line != n.to_string() {
        return Err("count exceeds caller contract or has noncanonical spelling".into());
    }
    let stdout = io::stdout();
    let mut writer = io::BufWriter::new(stdout.lock());
    writeln!(
        writer,
        "@@CONFIG ERFC {} {} {} {}",
        std::mem::size_of::<f64>() * 8,
        std::mem::size_of::<i32>() * 8,
        std::mem::size_of::<std::ffi::c_int>() * 8,
        std::mem::size_of::<usize>() * 8
    )?;
    writer.flush()?;
    for i in 0..n {
        let text = line(&mut reader)?;
        if text.len() != 16
            || !text
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'A'..=b'F').contains(&c))
        {
            return Err("invalid uppercase input word".into());
        }
        let word = u64::from_str_radix(&text, 16)?;
        let x = f64::from_bits(word);
        let y = erfc(x);
        writeln!(
            writer,
            "@@VALUE {i} {word:016X} {:016X} {:016X}",
            x.to_bits(),
            y.to_bits()
        )?;
        writer.flush()?;
    }
    let mut extra = String::new();
    if reader.read_line(&mut extra)? != 0 {
        return Err("extra input".into());
    }
    writeln!(writer, "@@RETURNED {n}")?;
    writeln!(writer, "@@COMPLETE ERFC")?;
    writer.flush()?;
    Ok(())
}
