// SPDX-License-Identifier: GPL-2.0-or-later
//! Rust validation caller for all nine original corr_gga procedures.
//! This executable adds protocol/FP metadata only; scientific values come from
//! the production Rust procedures, in their original declared OUT order.
use qe_rs::xc::corr_gga::{
    CorrGgaIndexError, cpbe2d, ggac, ggac_spin, glyp, lsd_glyp, pbec, pbec_spin, perdew86,
    perdew86_spin,
};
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

fn case_id(token: &str) -> bool {
    let bytes = token.as_bytes();
    bytes.len() == 21
        && bytes[0] == b'C'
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
    write!(out, "@@FP_WORDS CORR_GGA")?;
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
        "@@FP_RUST CORR_GGA {} {} {}",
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
    // Rust has no safe standard halting-mode or default-Fortran-REAL getter.
    // The row records observed arithmetic/normal return only. These operations
    // set sticky IEEE flags; original exception-flag compatibility is unproven.
    Ok(())
}

fn main() -> AnyResult<()> {
    let command: Vec<_> = std::env::args().collect();
    if command.len() != 2 || !matches!(command[1].as_str(), "normal" | "selectors") {
        return Err("expected exactly one mode: normal or selectors".into());
    }
    let selector_mode = command[1] == "selectors";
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
        "@@CONFIG CORR_GGA {} {} {} {}",
        widths[0], widths[1], widths[2], widths[3]
    )?;
    out.flush()?;
    if widths != [64, 32, 32, 64] {
        return Err("unsupported actual numeric/integer/pointer widths".into());
    }
    emit_fp_rust(&mut out)?;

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
        let (required, nout, upper) = match routine {
            "perdew86" | "ggac" | "glyp" | "cpbe2d" => (2, 3, 0),
            "pbec" => (2, 3, 3),
            "perdew86_spin" | "ggac_spin" => (3, 4, 0),
            "pbec_spin" => (3, 4, 2),
            "lsd_glyp" => (5, 6, 0),
            _ => return Err("unknown routine label".into()),
        };
        if nargs != required || (upper == 0 && iflag != 0) {
            return Err("wrong argument count or metadata selector".into());
        }
        let expected_error = upper != 0 && !(1..=upper).contains(&iflag);
        if selector_mode != expected_error || !case_id(label) {
            return Err("case identity or selector dispatch mode is not canonical".into());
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

        let result: Result<Vec<f64>, CorrGgaIndexError> = match routine {
            "perdew86" => {
                let (sc, v1c, v2c) = perdew86(args[0], args[1]);
                Ok(vec![sc, v1c, v2c])
            }
            "ggac" => {
                let (sc, v1c, v2c) = ggac(args[0], args[1]);
                Ok(vec![sc, v1c, v2c])
            }
            "glyp" => {
                let (sc, v1c, v2c) = glyp(args[0], args[1]);
                Ok(vec![sc, v1c, v2c])
            }
            "pbec" => pbec(args[0], args[1], iflag).map(|(sc, v1c, v2c)| vec![sc, v1c, v2c]),
            "perdew86_spin" => {
                let (sc, v1c_up, v1c_dw, v2c) = perdew86_spin(args[0], args[1], args[2]);
                Ok(vec![sc, v1c_up, v1c_dw, v2c])
            }
            "ggac_spin" => {
                let (sc, v1c_up, v1c_dw, v2c) = ggac_spin(args[0], args[1], args[2]);
                Ok(vec![sc, v1c_up, v1c_dw, v2c])
            }
            "pbec_spin" => pbec_spin(args[0], args[1], args[2], iflag)
                .map(|(sc, v1c_up, v1c_dw, v2c)| vec![sc, v1c_up, v1c_dw, v2c]),
            "lsd_glyp" => {
                let (sc, v1c_up, v1c_dw, v2c_up, v2c_dw, v2c_ud) =
                    lsd_glyp(args[0], args[1], args[2], args[3], args[4]);
                Ok(vec![sc, v1c_up, v1c_dw, v2c_up, v2c_dw, v2c_ud])
            }
            "cpbe2d" => {
                let (sc, v1c, v2c) = cpbe2d(args[0], args[1]);
                Ok(vec![sc, v1c, v2c])
            }
            _ => unreachable!("routine was validated before dispatch"),
        };

        emit_args(&mut out, "AFTER", step, iflag, &args)?;
        match result {
            Ok(values) => {
                if expected_error || values.len() != nout {
                    return Err(
                        "wrong result length or invalid selector returned numerical OUT".into(),
                    );
                }
                write!(out, "@@RESULT {step} {}", values.len())?;
                for value in values {
                    write!(out, " {:016X}", value.to_bits())?;
                }
                writeln!(out)?;
            }
            Err(error) => {
                writeln!(
                    out,
                    "@@ERROR {step} CorrGgaIndexError {} {} {} {} {}",
                    error.routine, error.argument, error.value, error.lower, error.upper
                )?;
                if !expected_error
                    || error.routine != routine
                    || error.argument != "iflag"
                    || error.value != iflag
                    || error.lower != 1
                    || error.upper != upper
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
    writeln!(out, "@@COMPLETE CORR_GGA {count}")?;
    out.flush()?;
    Ok(())
}
