//! Separate-process validation interface. Never used by production calculations.

use qe_rs::lattice::recips;
use std::io::{self, BufRead, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for (line_number, line) in stdin.lock().lines().enumerate() {
        let line = line?;
        let words: Vec<_> = line.split_whitespace().collect();
        if words.len() != 9 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "line {}: expected nine hexadecimal f64 words",
                    line_number + 1
                ),
            )
            .into());
        }
        let mut a = [0.0; 9];
        for (value, word) in a.iter_mut().zip(words) {
            *value = f64::from_bits(u64::from_str_radix(word, 16)?);
        }
        let b = recips([a[0], a[1], a[2]], [a[3], a[4], a[5]], [a[6], a[7], a[8]]);
        for (index, value) in b.into_iter().flatten().enumerate() {
            if index != 0 {
                write!(stdout, " ")?;
            }
            write!(stdout, "{:016x}", value.to_bits())?;
        }
        writeln!(stdout)?;
    }
    stdout.flush()?;
    Ok(())
}
