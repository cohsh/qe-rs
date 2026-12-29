// SPDX-License-Identifier: GPL-2.0-or-later
//! Validation caller for the real production pbecor procedures.
//! No scientific formula is copied here. The feature-gated child helper calls
//! the original private gcor2 body. All cell snapshots are safe initialized
//! Cell bit-copies, never numeric comparisons or shadow-canary substitution.
use qe_rs::xc::pbecor::{
    PbecorPointerAccess, PbecorPointerError, corpbe, corpbespin, validation_access::call_gcor2,
};
use std::cell::Cell;
use std::error::Error;
use std::io::{self, BufRead, Write};

type AnyResult<T> = Result<T, Box<dyn Error>>;
const MAX_CALLS: usize = 100_000;
const MAX_BANKS: usize = 64;
const MAX_CELL: usize = 7;
const MAX_LINE: usize = 1024;

struct Bank {
    initialized: bool,
    ncell: usize,
    cells: [Cell<f64>; MAX_CELL],
}

fn line(reader: &mut impl BufRead) -> AnyResult<Option<String>> {
    let mut value = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            if !value.is_empty() {
                return Err("unterminated input record".into());
            }
            return Ok(None);
        }
        let byte = available[0];
        reader.consume(1);
        if byte == b'\n' {
            return Ok(Some(String::from_utf8(value)?));
        }
        if !(0x20..=0x7e).contains(&byte) || value.len() + 1 >= MAX_LINE {
            return Err("invalid or oversized input record".into());
        }
        value.push(byte);
    }
}

fn required_line(reader: &mut impl BufRead) -> AnyResult<String> {
    line(reader)?.ok_or_else(|| "missing input record".into())
}

fn fields(value: &str, required: usize) -> AnyResult<Vec<&str>> {
    let fields: Vec<_> = value.split(' ').collect();
    if fields.len() != required || fields.iter().any(|field| field.is_empty()) {
        return Err("noncanonical field spacing/count".into());
    }
    Ok(fields)
}

fn decimal_usize(token: &str, maximum: usize) -> AnyResult<usize> {
    let value: usize = token.parse()?;
    if value > maximum || value.to_string() != token {
        return Err("noncanonical or out-of-bound unsigned decimal".into());
    }
    Ok(value)
}

fn decimal_i32(token: &str) -> AnyResult<i32> {
    let value: i32 = token.parse()?;
    if value.to_string() != token {
        return Err("noncanonical signed decimal".into());
    }
    Ok(value)
}

fn word(token: &str) -> AnyResult<u64> {
    if token.len() != 16
        || !token
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'A'..=b'F').contains(&byte))
    {
        return Err("noncanonical uppercase binary64 word".into());
    }
    Ok(u64::from_str_radix(token, 16)?)
}

fn case_id(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 21
        && bytes[0] == b'C'
        && bytes[1..]
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

fn emit_args(
    out: &mut impl Write,
    phase: &str,
    step: usize,
    lgga: i32,
    lpot: i32,
    reals: &[f64],
) -> io::Result<()> {
    write!(
        out,
        "@@{phase} {step} {:08X} {:08X} {}",
        lgga as u32,
        lpot as u32,
        reals.len()
    )?;
    for value in reals {
        write!(out, " {:016X}", value.to_bits())?;
    }
    writeln!(out)
}

fn emit_cells(out: &mut impl Write, phase: &str, step: usize, bank: &Bank) -> io::Result<()> {
    write!(out, "@@{phase} {step} {}", bank.ncell)?;
    for cell in &bank.cells[..bank.ncell] {
        // Safe initialized-value copy followed by exact integer bitcast. No
        // floating operation/comparison is performed on an untouched canary.
        write!(out, " {:016X}", cell.get().to_bits())?;
    }
    writeln!(out)
}

// Additional validation-only arithmetic calibration, not an original kernel.
// black_box makes each input and arithmetic result opaque to constant folding;
// actual generated-code/FP behavior remains a separately reviewed build claim.
fn fp_add_words(a: u64, b: u64) -> u64 {
    let a = std::hint::black_box(f64::from_bits(a));
    let b = std::hint::black_box(f64::from_bits(b));
    std::hint::black_box(a + b).to_bits()
}

fn fp_mul_words(a: u64, b: u64) -> u64 {
    let a = std::hint::black_box(f64::from_bits(a));
    let b = std::hint::black_box(f64::from_bits(b));
    std::hint::black_box(a * b).to_bits()
}

fn fp_div_words(a: u64, b: u64) -> u64 {
    let a = std::hint::black_box(f64::from_bits(a));
    let b = std::hint::black_box(f64::from_bits(b));
    std::hint::black_box(a / b).to_bits()
}

fn emit_fp_words(out: &mut impl Write, words: &[u64; 11]) -> io::Result<()> {
    write!(out, "@@FP_WORDS BEEF_PBECOR")?;
    for word in words {
        write!(out, " {word:016X}")?;
    }
    writeln!(out)?;
    out.flush()
}

fn fp_pair_flag(actual: [u64; 2], gradual: [u64; 2]) -> AnyResult<bool> {
    if actual == gradual {
        Ok(false)
    } else if actual == [0, 0x8000_0000_0000_0000] {
        Ok(true)
    } else {
        Err("unrecognized arithmetic FP calibration words".into())
    }
}

fn emit_fp_rust(out: &mut impl Write) -> AnyResult<()> {
    let round_words = [
        fp_add_words(0x3FF0_0000_0000_0000, 0x3CA0_0000_0000_0000),
        fp_add_words(0x3FF0_0000_0000_0001, 0x3CA0_0000_0000_0000),
        fp_add_words(0xBFF0_0000_0000_0000, 0xBCA0_0000_0000_0000),
        fp_add_words(0xBFF0_0000_0000_0001, 0xBCA0_0000_0000_0000),
    ];
    let daz_words = [
        fp_mul_words(0x0000_0000_0000_0001, 0x4330_0000_0000_0000),
        fp_mul_words(0x8000_0000_0000_0001, 0x4330_0000_0000_0000),
    ];
    // nextup(0.5) makes the product tiny AND inexact, with an even RN tie.
    let ftz_words = [
        fp_mul_words(0x0010_0000_0000_0000, 0x3FE0_0000_0000_0001),
        fp_mul_words(0x8010_0000_0000_0000, 0x3FE0_0000_0000_0001),
    ];
    let trap_words = [
        fp_div_words(0x0000_0000_0000_0000, 0x0000_0000_0000_0000),
        fp_div_words(0x3FF0_0000_0000_0000, 0x0000_0000_0000_0000),
        fp_mul_words(0x7FEF_FFFF_FFFF_FFFF, 0x4000_0000_0000_0000),
    ];
    let words = [
        round_words[0],
        round_words[1],
        round_words[2],
        round_words[3],
        daz_words[0],
        daz_words[1],
        ftz_words[0],
        ftz_words[1],
        trap_words[0],
        trap_words[1],
        trap_words[2],
    ];
    let nearest = round_words
        == [
            0x3FF0_0000_0000_0000,
            0x3FF0_0000_0000_0002,
            0xBFF0_0000_0000_0000,
            0xBFF0_0000_0000_0002,
        ];
    let daz = match fp_pair_flag(daz_words, [0x0010_0000_0000_0000, 0x8010_0000_0000_0000]) {
        Ok(value) => value,
        Err(error) => {
            emit_fp_words(out, &words)?;
            return Err(error);
        }
    };
    let ftz = match fp_pair_flag(ftz_words, [0x0008_0000_0000_0000, 0x8008_0000_0000_0000]) {
        Ok(value) => value,
        Err(error) => {
            emit_fp_words(out, &words)?;
            return Err(error);
        }
    };
    writeln!(
        out,
        "@@FP_RUST BEEF_PBECOR {} {} {}",
        u8::from(nearest),
        u8::from(daz),
        u8::from(ftz)
    )?;
    emit_fp_words(out, &words)?;
    let invalid_is_nan = trap_words[0] & 0x7FF0_0000_0000_0000 == 0x7FF0_0000_0000_0000
        && trap_words[0] & 0x000F_FFFF_FFFF_FFFF != 0;
    if !nearest
        || daz
        || ftz
        || !invalid_is_nan
        || trap_words[1] != 0x7FF0_0000_0000_0000
        || trap_words[2] != 0x7FF0_0000_0000_0000
    {
        return Err("arithmetic FP calibration differs from required environment".into());
    }
    // Rust has no safe standard trap-mask getter.
    // The row records observed arithmetic/normal return only. These operations
    // set sticky IEEE flags; original exception-flag compatibility is unproven.
    Ok(())
}

fn run() -> AnyResult<()> {
    if std::env::args_os().len() != 1 {
        return Err("no command-line arguments are accepted".into());
    }
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let count = decimal_usize(&required_line(&mut reader)?, MAX_CALLS)?;
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let widths = [
        std::mem::size_of::<f64>() * 8,
        std::mem::size_of::<i32>() * 8,
        std::mem::size_of::<u32>() * 8,
        std::mem::size_of::<usize>() * 8,
    ];
    writeln!(
        out,
        "@@CONFIG BEEF_PBECOR {} {} {} {}",
        widths[0], widths[1], widths[2], widths[3]
    )?;
    out.flush()?;
    if widths[..3] != [64, 32, 32] || ![32, 64].contains(&widths[3]) {
        return Err("unsupported actual numeric/integer/pointer widths".into());
    }
    emit_fp_rust(&mut out)?;
    // Backing zeros are never observed before SET initializes the active extent.
    // KEEP rejects every uninitialized bank or changed cell extent.
    let mut banks: [Bank; MAX_BANKS] = std::array::from_fn(|_| Bank {
        initialized: false,
        ncell: 0,
        cells: std::array::from_fn(|_| Cell::new(0.0)),
    });
    for step in 0..count {
        let header = required_line(&mut reader)?;
        let tokens = fields(&header, 9)?;
        let id = tokens[0];
        let routine = tokens[1];
        let bank_id = decimal_usize(tokens[2], MAX_BANKS - 1)?;
        let mode = tokens[3];
        if !case_id(id) || !matches!(mode, "SET" | "KEEP") {
            return Err("invalid case identifier or bank mode".into());
        }
        let nreal = decimal_usize(tokens[4], 7)?;
        let npointer = decimal_usize(tokens[5], 7)?;
        let ncell = decimal_usize(tokens[6], MAX_CELL)?;
        let lgga = decimal_i32(tokens[7])?;
        let lpot = decimal_i32(tokens[8])?;
        let (required_real, required_pointer) = match routine {
            "gcor2" => (7, 2),
            "corpbe" => (2, 5),
            "corpbespin" => (3, 7),
            _ => return Err("unknown routine".into()),
        };
        if (nreal, npointer) != (required_real, required_pointer)
            || (routine == "gcor2" && (lgga != 0 || lpot != 0))
        {
            return Err("routine arity or control mismatch".into());
        }
        let real_line = required_line(&mut reader)?;
        let reals: Vec<f64> = fields(&real_line, nreal)?
            .iter()
            .map(|token| word(token).map(f64::from_bits))
            .collect::<AnyResult<_>>()?;
        let alias_line = required_line(&mut reader)?;
        let mut next_cell = 0;
        let mut aliases = Vec::with_capacity(npointer);
        for token in fields(&alias_line, npointer)? {
            if token == "N" {
                aliases.push(None);
            } else {
                let index = decimal_usize(token, MAX_CELL - 1)?;
                if index >= ncell || index > next_cell {
                    return Err("noncanonical alias map".into());
                }
                if index == next_cell {
                    next_cell += 1;
                }
                aliases.push(Some(index));
            }
        }
        if next_cell != ncell {
            return Err("alias map/cell extent mismatch".into());
        }
        let seed_line = required_line(&mut reader)?;
        let seeds: Vec<u64> = if mode == "KEEP" || ncell == 0 {
            if seed_line != "-" {
                return Err("KEEP/zero-cell seed must be '-'".into());
            }
            Vec::new()
        } else {
            fields(&seed_line, ncell)?
                .iter()
                .map(|token| word(token))
                .collect::<AnyResult<_>>()?
        };
        let bank = &mut banks[bank_id];
        if mode == "SET" {
            for (cell, seed) in bank.cells[..ncell].iter().zip(seeds) {
                cell.set(f64::from_bits(seed));
            }
            bank.ncell = ncell;
            bank.initialized = true;
        } else if !bank.initialized || bank.ncell != ncell {
            return Err("KEEP requires an existing bank with identical cell extent".into());
        }
        let pointer: Vec<Option<&Cell<f64>>> = aliases
            .iter()
            .map(|index| index.map(|index| &bank.cells[index]))
            .collect();
        writeln!(
            out,
            "@@CALL {step} {id} {routine} {bank_id} {mode} {nreal} {npointer} {ncell} {lgga} {lpot}"
        )?;
        emit_args(&mut out, "BEFORE", step, lgga, lpot, &reals)?;
        write!(out, "@@ALIAS {step} {npointer}")?;
        for index in &aliases {
            if let Some(index) = index {
                write!(out, " {index}")?;
            } else {
                write!(out, " N")?;
            }
        }
        writeln!(out)?;
        emit_cells(&mut out, "CELLS_BEFORE", step, bank)?;
        out.flush()?;

        let result: Result<(), PbecorPointerError> = match routine {
            "gcor2" => call_gcor2(
                reals[0], reals[1], reals[2], reals[3], reals[4], reals[5], reals[6], pointer[0],
                pointer[1],
            ),
            "corpbe" => corpbe(
                reals[0], reals[1], lgga, lpot, pointer[0], pointer[1], pointer[2], pointer[3],
                pointer[4],
            ),
            "corpbespin" => corpbespin(
                reals[0], reals[1], reals[2], lgga, lpot, pointer[0], pointer[1], pointer[2],
                pointer[3], pointer[4], pointer[5], pointer[6],
            ),
            _ => return Err("routine unexpectedly changed after parsing".into()),
        };

        emit_args(&mut out, "AFTER", step, lgga, lpot, &reals)?;
        emit_cells(&mut out, "RESULT", step, bank)?;
        match result {
            Ok(()) => writeln!(out, "@@OK {step}")?,
            Err(error) => {
                let access = match error.access {
                    PbecorPointerAccess::Load => "Load",
                    PbecorPointerAccess::Store => "Store",
                };
                writeln!(
                    out,
                    "@@ERROR {step} {} {} {access}",
                    error.routine, error.argument
                )?;
            }
        }
        writeln!(out, "@@RETURNED {step}")?;
        out.flush()?;
    }
    if line(&mut reader)?.is_some() {
        return Err("extra input record".into());
    }
    writeln!(out, "@@COMPLETE BEEF_PBECOR {count}")?;
    out.flush()?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("BEEF_PBECOR caller: {error}");
        std::process::exit(2);
    }
}
