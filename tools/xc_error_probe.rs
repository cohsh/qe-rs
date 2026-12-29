// SPDX-License-Identifier: GPL-2.0-or-later
//! Process-only validation adapter for XClib's serial error/infomsg routines.
use qe_rs::xc::error::{xclib_error, xclib_infomsg};
use std::io::{self, Read, Write};

fn unhex(value: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if value == "-" {
        return Ok(Vec::new());
    }
    let bytes = value.as_bytes();
    if bytes.len() % 2 != 0 {
        return Err("odd hexadecimal input length".into());
    }
    let digit = |byte: u8| -> Result<u8, Box<dyn std::error::Error>> {
        match byte {
            b'0'..=b'9' => Ok(byte - b'0'),
            b'a'..=b'f' => Ok(byte - b'a' + 10),
            b'A'..=b'F' => Ok(byte - b'A' + 10),
            _ => Err("nonhexadecimal input".into()),
        }
    };
    bytes
        .chunks_exact(2)
        .map(|pair| Ok((digit(pair[0])? << 4) | digit(pair[1])?))
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut lines = input.lines();
    let count: usize = lines.next().ok_or("missing operation count")?.parse()?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for _ in 0..count {
        let mut fields = lines.next().ok_or("missing operation")?.split_whitespace();
        let kind = fields.next().ok_or("missing operation kind")?;
        let ierr: i32 = fields.next().ok_or("missing ierr")?.parse()?;
        let routine = unhex(fields.next().ok_or("missing routine")?)?;
        let message = unhex(fields.next().ok_or("missing message")?)?;
        if fields.next().is_some() {
            return Err("unexpected operation tail".into());
        }
        match kind {
            "I" => out.write_all(&xclib_infomsg(&routine, &message))?,
            "E" => {
                if let Err(stop) = xclib_error(&routine, &message, ierr) {
                    out.write_all(&stop.stdout)?;
                    out.flush()?;
                    io::stderr().write_all(b"STOP 1\n")?;
                    // The source stops with 1, regardless of the displayed ierr.
                    std::process::exit(1);
                }
            }
            _ => return Err("unknown operation kind".into()),
        }
    }
    if lines.next().is_some() {
        return Err("unexpected input tail".into());
    }
    out.write_all(b"@@RETURN\n")?;
    out.flush()?;
    Ok(())
}
