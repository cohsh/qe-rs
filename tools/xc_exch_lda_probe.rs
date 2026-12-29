// SPDX-License-Identifier: GPL-2.0-or-later
//! Separate raw-binary64 validation process; production contains no I/O.
use qe_rs::constants::{C_AU, pi};
use qe_rs::xc::exch_lda::{
    slater, slater_rxc, slater_rxc_spin, slater_spin, slater1, slater1_spin, slaterKZK,
};
use std::error::Error;
use std::fmt::Write as _;
use std::io::{self, Read, Write};

fn main() -> Result<(), Box<dyn Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut lines = input.lines();
    let count: usize = lines.next().ok_or("missing count")?.parse()?;
    let mut output = format!(
        "@@CONFIG EXCH_LDA 64 32\n@@CONSTANTS {:016X} {:016X}\n",
        pi.to_bits(),
        C_AU.to_bits()
    );
    for step in 0..count {
        let words: Vec<_> = lines.next().ok_or("missing case")?.split(' ').collect();
        let op: usize = words.first().ok_or("missing opcode")?.parse()?;
        if !(1..=7).contains(&op) {
            return Err("invalid opcode".into());
        }
        let nargs = if op >= 4 { 2 } else { 1 };
        if words.len() != nargs + 1 {
            return Err("wrong argument count".into());
        }
        let mut args = [0.0_f64; 2];
        for i in 0..nargs {
            if words[i + 1].len() != 16 {
                return Err("wrong binary64 width".into());
            }
            args[i] = f64::from_bits(u64::from_str_radix(words[i + 1], 16)?);
        }
        let result = match op {
            1..=4 => {
                let (ex, vx) = match op {
                    1 => slater(args[0]),
                    2 => slater1(args[0]),
                    3 => slater_rxc(args[0]),
                    _ => slaterKZK(args[0], &mut args[1]),
                };
                vec![ex, vx]
            }
            _ => {
                let (ex, up, down) = match op {
                    5 => slater_spin(args[0], args[1]),
                    6 => slater_rxc_spin(args[0], args[1]),
                    _ => slater1_spin(args[0], args[1]),
                };
                vec![ex, up, down]
            }
        };
        write!(output, "@@RESULT {step} {op} {}", result.len())?;
        for number in result {
            write!(output, " {:016X}", number.to_bits())?;
        }
        write!(output, "\n@@INPUT {step} {nargs}")?;
        for number in &args[..nargs] {
            write!(output, " {:016X}", number.to_bits())?;
        }
        writeln!(output, "\n@@RETURNED {step}")?;
    }
    if lines.next().is_some() {
        return Err("unexpected trailing input".into());
    }
    writeln!(output, "@@COMPLETE {count}")?;
    io::stdout().lock().write_all(output.as_bytes())?;
    Ok(())
}
