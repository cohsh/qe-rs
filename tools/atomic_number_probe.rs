//! Separate-process exact-byte protocol, including original PRINT messages.
use qe_rs::upf::atomic_number::{atom_name, atomic_number};
use std::io::{self, BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = io::stdin();
    let mut lines = input.lock().lines();
    let mut output = io::BufWriter::new(io::stdout().lock());
    while let Some(header) = lines.next() {
        let header = header?;
        let words: Vec<_> = header.split_whitespace().collect();
        if words.len() != 3 {
            return Err("expected op byte-length atomic-number".into());
        }
        let op: i32 = words[0].parse()?;
        let len: usize = words[1].parse()?;
        let z: i32 = words[2].parse()?;
        let encoded = lines.next().ok_or("missing character HEX record")??;
        let mut label = Vec::new();
        if len > 0 {
            if encoded.len() != 2 * len {
                return Err("character HEX length mismatch".into());
            }
            for i in 0..len {
                label.push(u8::from_str_radix(&encoded[2 * i..2 * i + 2], 16)?);
            }
        }
        if op == 0 {
            match atomic_number(&label) {
                Ok((z, warning)) => {
                    output.write_all(&warning)?;
                    writeln!(output, "@@RESULT I {z}")?;
                }
                Err(_) => writeln!(output, "@@SAFE EmptyLabel")?,
            }
        } else if op == 1 {
            let (name, warning) = atom_name(z);
            output.write_all(&warning)?;
            writeln!(
                output,
                "@@RESULT C {:02X}{:02X}",
                name.as_bytes()[0],
                name.as_bytes()[1]
            )?;
        } else {
            return Err("unknown operation".into());
        }
    }
    Ok(())
}
