// SPDX-License-Identifier: GPL-2.0-or-later
//! Independent-process caller for all17 correlation kernels; no formula here.
use qe_rs::xc::corr_lda::{
    CorrLdaIndexError, gl, hl, lsd_lyp, lyp, padefit_ParSet1, padefit_ParSet2, pw, pw_spin, pz,
    pz_polarized, pz_spin, pzKZK, vwn, vwn_spin, vwn1_rpa, vwn1_rpa_spin, wignerc,
};
use std::error::Error;
use std::fmt::Write as _;
use std::io::{self, Read, Write};

fn pair(result: Result<(f64, f64), CorrLdaIndexError>) -> Result<Vec<f64>, CorrLdaIndexError> {
    result.map(|(a, b)| vec![a, b])
}

fn triple(
    result: Result<(f64, f64, f64), CorrLdaIndexError>,
) -> Result<Vec<f64>, CorrLdaIndexError> {
    result.map(|(a, b, c)| vec![a, b, c])
}

fn input_record(
    output: &mut String,
    label: &str,
    step: usize,
    op: usize,
    args: &[f64],
    selector: i32,
) {
    write!(output, "{label} {step} {op} {}", args.len()).unwrap();
    for (i, arg) in args.iter().enumerate() {
        if i == 1 && [1, 6, 13, 14].contains(&op) {
            write!(output, " {:08X}", selector as u32).unwrap();
        } else {
            write!(output, " {:016X}", arg.to_bits()).unwrap();
        }
    }
    output.push('\n');
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut lines = input.lines();
    let count: usize = lines.next().ok_or("missing count")?.parse()?;
    let mut output = String::from("@@CONFIG CORR_LDA 64 32 32\n");
    for step in 0..count {
        let words: Vec<_> = lines.next().ok_or("missing case")?.split(' ').collect();
        let op: usize = words.first().ok_or("missing opcode")?.parse()?;
        if !(1..=17).contains(&op) {
            return Err("invalid opcode".into());
        }
        let nargs = if [1, 2, 6].contains(&op) || op >= 11 {
            2
        } else {
            1
        };
        if words.len() != nargs + 1 {
            return Err("wrong input arity".into());
        }
        let mut args = [0.0_f64; 2];
        let mut selector = 0_i32;
        for i in 0..nargs {
            if i == 1 && [1, 6, 13, 14].contains(&op) {
                selector = words[i + 1].parse()?;
            } else {
                if words[i + 1].len() != 16 {
                    return Err("wrong binary64 width".into());
                }
                args[i] = f64::from_bits(u64::from_str_radix(words[i + 1], 16)?);
            }
        }
        input_record(&mut output, "@@CALL", step, op, &args[..nargs], selector);
        let result = match op {
            1 => pair(pz(args[0], selector)),
            6 => pair(pw(args[0], selector)),
            11 => triple(pz_spin(args[0], args[1])),
            12 => triple(vwn_spin(args[0], args[1])),
            13 => pair(padefit_ParSet1(&mut args[0], &mut selector)),
            14 => pair(padefit_ParSet2(&mut args[0], &mut selector)),
            15 => triple(vwn1_rpa_spin(args[0], args[1])),
            16 | 17 => {
                let (a, b, c) = if op == 16 {
                    pw_spin(args[0], args[1])
                } else {
                    lsd_lyp(args[0], args[1])
                };
                Ok(vec![a, b, c])
            }
            _ => {
                let (a, b) = match op {
                    2 => pzKZK(args[0], &mut args[1]),
                    3 => vwn(args[0]),
                    4 => vwn1_rpa(args[0]),
                    5 => lyp(args[0]),
                    7 => wignerc(args[0]),
                    8 => hl(args[0]),
                    9 => gl(args[0]),
                    10 => pz_polarized(args[0]),
                    _ => return Err("unreachable opcode".into()),
                };
                Ok(vec![a, b])
            }
        };
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                writeln!(
                    output,
                    "@@SAFE_BOUNDS {step} {} {} {} {} {}",
                    error.routine, error.argument, error.value, error.lower, error.upper
                )?;
                io::stdout().lock().write_all(output.as_bytes())?;
                eprintln!("{error}");
                std::process::exit(2);
            }
        };
        write!(output, "@@RESULT {step} {op} {}", result.len())?;
        for number in result {
            write!(output, " {:016X}", number.to_bits())?;
        }
        output.push('\n');
        input_record(&mut output, "@@INPUT", step, op, &args[..nargs], selector);
        writeln!(output, "@@RETURNED {step}")?;
    }
    if lines.next().is_some() {
        return Err("unexpected trailing input".into());
    }
    writeln!(output, "@@COMPLETE {count}")?;
    io::stdout().lock().write_all(output.as_bytes())?;
    Ok(())
}
