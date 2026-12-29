//! Binary64 protocol for separate-process BLAS/rgen oracle validation.
use qe_rs::{
    blas::DNRM2,
    lattice::{RgenError, rgen},
};
use std::io::{self, BufRead};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    for line in io::stdin().lock().lines() {
        let line = line?;
        let words: Vec<_> = line.split_whitespace().collect();
        if words.len() < 4 {
            return Err("expected operation and integer fields".into());
        }
        let op = words[0];
        let first: i32 = words[1].parse()?;
        let second: i32 = words[2].parse()?;
        let length: usize = words[3].parse()?;
        if words.len() != length + 4 {
            return Err("invalid input value count".into());
        }
        let values: Vec<_> = words[4..]
            .iter()
            .map(|word| u64::from_str_radix(word, 16).map(f64::from_bits))
            .collect::<Result<_, _>>()?;
        let (code, out) = match op {
            "norm" => (0, vec![DNRM2(first, &values, second)?]),
            "rgen" if length == 22 => {
                let dtau = [values[1], values[2], values[3]];
                let at = std::array::from_fn(|i| std::array::from_fn(|j| values[4 + 3 * i + j]));
                let bg = std::array::from_fn(|i| std::array::from_fn(|j| values[13 + 3 * i + j]));
                let capacity = usize::try_from(first).unwrap_or(0);
                let mut r = vec![[0.0; 3]; capacity];
                let mut r2 = vec![0.0; capacity];
                match rgen(dtau, values[0], first, at, bg, &mut r, &mut r2) {
                    Ok(count) => (
                        i32::try_from(count)?,
                        r[..count]
                            .iter()
                            .copied()
                            .flatten()
                            .chain(r2[..count].iter().copied())
                            .collect(),
                    ),
                    Err(RgenError::Qe(error)) => {
                        let text = format!("{}:{}", error.routine, error.message);
                        let hex: String = text.bytes().map(|byte| format!("{byte:02x}")).collect();
                        println!("ERR {} {hex}", error.code);
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            _ => return Err("unknown operation or wrong rgen input length".into()),
        };
        print!("OK {code} {}", out.len());
        for value in out {
            print!(" {:016x}", value.to_bits());
        }
        println!();
    }
    Ok(())
}
