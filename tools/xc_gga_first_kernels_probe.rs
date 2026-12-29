// SPDX-License-Identifier: GPL-2.0-or-later
//! Validation caller only: strict canonical wire, original OUT order, raw words.
use qe_rs::xc::exch_gga::{ExchGgaIndexError, becke88, becke88_spin, ggax, pbex};
use std::error::Error;
use std::io::{self, BufRead, Write};

type AnyResult<T> = Result<T, Box<dyn Error>>;

fn line(reader: &mut impl BufRead) -> AnyResult<String> {
    let mut value = String::new();
    if reader.read_line(&mut value)? == 0 || !value.ends_with('\n') || value.contains('\r') {
        return Err("missing canonical LF-terminated input line".into());
    }
    value.pop();
    Ok(value)
}

fn decimal_i32(token: &str) -> AnyResult<i32> {
    let value: i32 = token.parse()?;
    if value.to_string() != token {
        return Err("noncanonical selector".into());
    }
    Ok(value)
}

fn decimal_usize(token: &str) -> AnyResult<usize> {
    let value: usize = token.parse()?;
    if value.to_string() != token {
        return Err("noncanonical nonnegative count".into());
    }
    Ok(value)
}

fn case_id(token: &str, prefix: u8) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 21
        && bytes[0] == prefix
        && bytes[1..]
            .iter()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(c))
}

fn real(token: &str) -> AnyResult<f64> {
    if token.len() != 16
        || !token
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'A'..=b'F').contains(&c))
    {
        return Err("noncanonical uppercase binary64 word".into());
    }
    Ok(f64::from_bits(u64::from_str_radix(token, 16)?))
}

fn emit_args(
    out: &mut impl Write,
    phase: &str,
    step: usize,
    iflag: i32,
    args: &[f64],
) -> io::Result<()> {
    write!(out, "@@{phase} {step} {:08X} {}", iflag as u32, args.len())?;
    for value in args {
        write!(out, " {:016X}", value.to_bits())?;
    }
    writeln!(out)
}

fn main() -> AnyResult<()> {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let count = decimal_usize(&line(&mut reader)?)?;
    if count > 100_000 {
        return Err("call count exceeds validation contract".into());
    }
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let widths = [
        std::mem::size_of::<f64>() * 8,
        std::mem::size_of::<i32>() * 8,
        std::mem::size_of::<std::ffi::c_int>() * 8,
        std::mem::size_of::<usize>() * 8,
    ];
    writeln!(
        out,
        "@@CONFIG GGA_FIRST {} {} {} {}",
        widths[0], widths[1], widths[2], widths[3]
    )?;
    out.flush()?;
    if widths != [64, 32, 32, 64] {
        return Err("unsupported actual numeric/integer/pointer widths".into());
    }

    for step in 0..count {
        let header = line(&mut reader)?;
        let fields: Vec<_> = header.split(' ').collect();
        if fields.len() != 4 || fields.iter().any(|word| word.is_empty()) {
            return Err("noncanonical call header".into());
        }
        let label = fields[0];
        let routine = fields[1];
        let iflag = decimal_i32(fields[2])?;
        let nargs = decimal_usize(fields[3])?;
        let required = match routine {
            "becke88" | "ggax" | "pbex" => 2,
            "becke88_spin" => 4,
            _ => return Err("unknown routine label".into()),
        };
        if nargs != required || (routine != "pbex" && iflag != 0) {
            return Err("wrong argument count or metadata selector".into());
        }
        let expected_error = routine == "pbex" && !(1..=9).contains(&iflag);
        if !case_id(label, if expected_error { b'E' } else { b'C' }) {
            return Err("case identity is not canonical for this dispatch".into());
        }
        let words = line(&mut reader)?;
        let tokens: Vec<_> = words.split(' ').collect();
        if tokens.len() != nargs {
            return Err("argument word count".into());
        }
        let args: Vec<f64> = tokens.into_iter().map(real).collect::<AnyResult<_>>()?;
        let before: Vec<_> = args.iter().map(|v| v.to_bits()).collect();
        writeln!(out, "@@CALL {step} {label} {routine} {iflag}")?;
        emit_args(&mut out, "BEFORE", step, iflag, &args)?;
        out.flush()?;

        let result: Result<Vec<f64>, ExchGgaIndexError> = match routine {
            "becke88" => {
                let (sx, v1x, v2x) = becke88(args[0], args[1]);
                Ok(vec![sx, v1x, v2x])
            }
            "ggax" => {
                let (sx, v1x, v2x) = ggax(args[0], args[1]);
                Ok(vec![sx, v1x, v2x])
            }
            "pbex" => pbex(args[0], args[1], iflag).map(|(sx, v1x, v2x)| vec![sx, v1x, v2x]),
            "becke88_spin" => {
                let (sx_up, sx_dw, v1x_up, v1x_dw, v2x_up, v2x_dw) =
                    becke88_spin(args[0], args[1], args[2], args[3]);
                Ok(vec![sx_up, sx_dw, v1x_up, v1x_dw, v2x_up, v2x_dw])
            }
            _ => unreachable!("routine was validated before dispatch"),
        };

        emit_args(&mut out, "AFTER", step, iflag, &args)?;
        match result {
            Ok(values) => {
                write!(out, "@@RESULT {step} {}", values.len())?;
                for value in values {
                    write!(out, " {:016X}", value.to_bits())?;
                }
                writeln!(out)?;
                if expected_error {
                    return Err("invalid selector returned a numerical tuple".into());
                }
            }
            Err(error) => {
                writeln!(
                    out,
                    "@@ERROR {step} ExchGgaIndexError {} {} {} {} {}",
                    error.routine, error.argument, error.value, error.lower, error.upper
                )?;
                if !expected_error
                    || error.routine != "pbex"
                    || error.argument != "iflag"
                    || error.value != iflag
                    || error.lower != 1
                    || error.upper != 9
                {
                    return Err("selector safety error fields differ from contract".into());
                }
            }
        }
        if args.iter().map(|v| v.to_bits()).collect::<Vec<_>>() != before {
            return Err("caller input words changed".into());
        }
        writeln!(out, "@@RETURNED {step}")?;
        out.flush()?;
    }
    let mut trailing = String::new();
    if reader.read_line(&mut trailing)? != 0 {
        return Err("trailing stdin bytes".into());
    }
    writeln!(out, "@@COMPLETE GGA_FIRST {count}")?;
    out.flush()?;
    Ok(())
}
