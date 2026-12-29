//! Source-only prepared differential driver for the six deterministic BEEF
//! parent routines. All numerical work calls canonical production Rust bodies.
//! SOURCE_MASK describes source control flow; it is not store instrumentation.
//! The frozen text input owns all raw values, pointer maps and state history.

#![forbid(unsafe_code)]

#[cfg(not(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64",
    target_pointer_width = "64"
)))]
compile_error!("This validation driver profile requires x86_64 Linux GNU LP64");

use std::cell::Cell;
use std::error::Error;
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

use qe_rs::xc::beefun::{
    BeefSafetyError, BeefState, beef_set_type_, beeflocalcorr_, beeflocalcorrpot_,
    beeflocalcorrpotspin_, beeflocalcorrspin_, beefsetmode_, beefx_, beefxpot_,
};

const MAX_INPUT_BYTES: u64 = 16 * 1024 * 1024;
const MAX_OUTPUT_BYTES: usize = 64 * 1024 * 1024;
const MAX_CALLS: usize = 32768;
const CELLS: usize = 8;

#[derive(Clone, Copy)]
enum Routine {
    X,
    Xpot,
    Corr,
    Corrpot,
    Corrspin,
    Corrpotspin,
}

impl Routine {
    fn parse(value: &str) -> io::Result<Self> {
        match value {
            "beefx_" => Ok(Self::X),
            "beefxpot_" => Ok(Self::Xpot),
            "beeflocalcorr_" => Ok(Self::Corr),
            "beeflocalcorrpot_" => Ok(Self::Corrpot),
            "beeflocalcorrspin_" => Ok(Self::Corrspin),
            "beeflocalcorrpotspin_" => Ok(Self::Corrpotspin),
            _ => Err(invalid("unknown routine")),
        }
    }

    fn spelling(self) -> &'static str {
        match self {
            Self::X => "beefx_",
            Self::Xpot => "beefxpot_",
            Self::Corr => "beeflocalcorr_",
            Self::Corrpot => "beeflocalcorrpot_",
            Self::Corrspin => "beeflocalcorrspin_",
            Self::Corrpotspin => "beeflocalcorrpotspin_",
        }
    }

    fn exchange(self) -> bool {
        matches!(self, Self::X | Self::Xpot)
    }

    fn spin(self) -> bool {
        matches!(self, Self::Corrspin | Self::Corrpotspin)
    }

    fn outputs(self) -> &'static [(usize, u8)] {
        // Original store order, not argument order. Codes identify quantities:
        // 1=e, 2=dr, 3=drup, 4=drdown, 5=dg; zero means untouched.
        match self {
            Self::X => &[(4, 2), (7, 5), (3, 1)],
            Self::Corr => &[(3, 1), (4, 2), (7, 5)],
            Self::Corrspin => &[(3, 1), (5, 3), (6, 4), (7, 5)],
            Self::Xpot | Self::Corrpot | Self::Corrpotspin => &[(3, 1)],
        }
    }

    fn formal_mask(self) -> u8 {
        let inputs = if self.spin() { 0b111 } else { 0b011 };
        self.outputs()
            .iter()
            .fold(inputs, |mask, (position, _)| mask | (1 << position))
    }
}

#[derive(Clone, Copy)]
enum Addlda {
    Value,
    Null,
    Mode,
    Type,
}

impl Addlda {
    fn spelling(self) -> &'static str {
        match self {
            Self::Value => "VALUE",
            Self::Null => "NULL",
            Self::Mode => "MODE",
            Self::Type => "TYPE",
        }
    }
}

struct Call {
    id: usize,
    routine: Routine,
    type_set: bool,
    type_value: i32,
    mode_set: bool,
    mode_value: i32,
    addlda: Addlda,
    addlda_value: i32,
    map: [i8; CELLS],
    words: [u64; CELLS],
}

#[derive(Default)]
struct SourceMask {
    formal_store: u8,
    formal_zero: u8,
    unique_store: u8,
    unique_zero: u8,
    writer: [u8; CELLS],
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn integer(value: &str) -> io::Result<i32> {
    let digits = value.strip_prefix('-').unwrap_or(value);
    if digits.is_empty()
        || !digits.bytes().all(|byte| byte.is_ascii_digit())
        || (digits.len() > 1 && digits.starts_with('0'))
        || value == "-0"
    {
        return Err(invalid("noncanonical integer"));
    }
    value.parse().map_err(|_| invalid("i32 overflow"))
}

fn natural(value: &str) -> io::Result<usize> {
    if value.starts_with('-') {
        return Err(invalid("negative count or id"));
    }
    usize::try_from(integer(value)?).map_err(|_| invalid("invalid count or id"))
}

fn action(name: &str, value: i32) -> io::Result<bool> {
    match name {
        "SET" => Ok(true),
        "KEEP" if value == 0 => Ok(false),
        _ => Err(invalid("invalid action or nonzero KEEP payload")),
    }
}

fn fields(line: &str) -> io::Result<Vec<&str>> {
    let values: Vec<_> = line.split(' ').collect();
    if values.iter().any(|value| value.is_empty()) {
        return Err(invalid("noncanonical spacing"));
    }
    Ok(values)
}

fn source_mask(call: &Call, beeftype: i32, beeforder: i32) -> io::Result<SourceMask> {
    let mut result = SourceMask::default();
    let early_zero = !call.routine.exchange() && beeforder >= 0;
    if !early_zero && beeftype != 0 {
        return Ok(result);
    }
    if call.routine.exchange() && beeforder >= 30 {
        return Err(invalid("type0 exchange basis>=30 is C-undefined"));
    }
    if !early_zero {
        for position in [0, 1] {
            if call.map[position] < 0 {
                return Err(invalid("reached r/g is NULL"));
            }
        }
        if call.routine.spin() && call.map[2] < 0 {
            return Err(invalid("reached z is NULL"));
        }
        if beeforder == -1 && matches!(call.addlda, Addlda::Null) {
            return Err(invalid("reached addlda is NULL"));
        }
    }
    for &(position, writer) in call.routine.outputs() {
        let cell =
            usize::try_from(call.map[position]).map_err(|_| invalid("reached output is NULL"))?;
        let literal = if call.routine.exchange() {
            beeforder < -1
        } else {
            early_zero || beeforder < -3 || (beeforder == -3 && position == 7)
        };
        result.formal_store |= 1 << position;
        result.unique_store |= 1 << cell;
        result.writer[cell] = writer;
        if literal {
            result.formal_zero |= 1 << position;
            result.unique_zero |= 1 << cell;
        } else {
            result.unique_zero &= !(1 << cell);
        }
    }
    Ok(result)
}

fn parse(input: &[u8]) -> io::Result<Vec<Call>> {
    if input.len() as u64 > MAX_INPUT_BYTES
        || input.last() != Some(&b'\n')
        || !input
            .iter()
            .all(|byte| *byte == b'\n' || (32..=126).contains(byte))
    {
        return Err(invalid(
            "stdin requires bounded canonical ASCII and final LF",
        ));
    }
    let text = std::str::from_utf8(input).map_err(|_| invalid("stdin is not ASCII"))?;
    let mut lines = text.split_terminator('\n');
    if lines.next() != Some("BEEFUN_FINITE_V1") || lines.next() != Some("CELLS 8") {
        return Err(invalid("incorrect protocol header"));
    }
    let count = lines
        .next()
        .and_then(|line| line.strip_prefix("CALLS "))
        .ok_or_else(|| invalid("missing CALLS"))
        .and_then(natural)?;
    if count == 0 || count > MAX_CALLS {
        return Err(invalid("call count out of bounds"));
    }
    let mut calls = Vec::with_capacity(count);
    let (mut beeftype, mut beeforder) = (0, -1);
    for id in 0..count {
        let values = fields(lines.next().ok_or_else(|| invalid("missing CALL"))?)?;
        if values.len() != 25 || values[0] != "CALL" || natural(values[1])? != id {
            return Err(invalid("incorrect CALL arity or id"));
        }
        let type_value = integer(values[4])?;
        let mode_value = integer(values[6])?;
        let addlda_value = integer(values[8])?;
        let addlda = match values[7] {
            "VALUE" => Addlda::Value,
            "NULL" => Addlda::Null,
            "MODE" => Addlda::Mode,
            "TYPE" => Addlda::Type,
            _ => return Err(invalid("unknown addlda kind")),
        };
        if !matches!(addlda, Addlda::Value) && addlda_value != 0 {
            return Err(invalid("non-VALUE addlda payload must be0"));
        }
        let mut call = Call {
            id,
            routine: Routine::parse(values[2])?,
            type_set: action(values[3], type_value)?,
            type_value,
            mode_set: action(values[5], mode_value)?,
            mode_value,
            addlda,
            addlda_value,
            map: [-1; CELLS],
            words: [0; CELLS],
        };
        for position in 0..CELLS {
            let map = integer(values[9 + position])?;
            if !(-1..=7).contains(&map) {
                return Err(invalid("pointer map out of bounds"));
            }
            call.map[position] = map as i8;
            if call.routine.formal_mask() & (1 << position) == 0 && map != -1 {
                return Err(invalid("nonexistent formal must map to NULL"));
            }
            let word = values[17 + position];
            if word.len() != 16
                || !word
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'A'..=b'F').contains(&byte))
            {
                return Err(invalid("raw word requires16 uppercase hex digits"));
            }
            call.words[position] =
                u64::from_str_radix(word, 16).map_err(|_| invalid("raw word overflow"))?;
        }
        if call.type_set {
            beeftype = call.type_value;
        }
        if call.mode_set {
            beeforder = call.mode_value;
        }
        // Complete all C memory/initialized-local preflight before invoking any
        // production body. Numerical domains and aliases are never filtered.
        source_mask(&call, beeftype, beeforder)?;
        calls.push(call);
    }
    if lines.next() != Some("END") || lines.next().is_some() {
        return Err(invalid("incorrect END or trailing input"));
    }
    Ok(calls)
}

struct BoundedWriter<W> {
    inner: W,
    used: usize,
}

impl<W: Write> Write for BoundedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > MAX_OUTPUT_BYTES.saturating_sub(self.used) {
            return Err(io::Error::other("stdout limit exceeded"));
        }
        let written = self.inner.write(bytes)?;
        self.used += written;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn snapshot(
    out: &mut impl Write,
    marker: &str,
    id: usize,
    cells: &[Cell<f64>; CELLS],
) -> io::Result<()> {
    write!(out, "{marker} {id}")?;
    for cell in cells {
        write!(out, " {:016X}", cell.get().to_bits())?;
    }
    writeln!(out)
}

fn state(out: &mut impl Write, id: usize, when: &str, context: &BeefState) -> io::Result<()> {
    writeln!(
        out,
        "STATE {id} {when} {} {}",
        context.beeftype.get(),
        context.beeforder.get()
    )
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789ABCDEF";
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        result.push(char::from(DIGITS[usize::from(byte >> 4)]));
        result.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
    result
}

fn dispatch(
    call: &Call,
    context: &BeefState,
    cells: &[Cell<f64>; CELLS],
    value: &Cell<i32>,
) -> Result<(), BeefSafetyError> {
    let pointers: [Option<&Cell<f64>>; CELLS] =
        std::array::from_fn(|position| usize::try_from(call.map[position]).ok().map(|i| &cells[i]));
    let [r, g, z, e, dr, drup, drdown, dg] = pointers;
    let addlda = match call.addlda {
        Addlda::Value => Some(value),
        Addlda::Null => None,
        Addlda::Mode => Some(&context.beeforder),
        Addlda::Type => Some(&context.beeftype),
    };
    match call.routine {
        Routine::X => beefx_(context, r, g, e, dr, dg, addlda),
        Routine::Xpot => beefxpot_(context, r, g, e, addlda),
        Routine::Corr => beeflocalcorr_(context, r, g, e, dr, dg, addlda),
        Routine::Corrpot => beeflocalcorrpot_(context, r, g, e, addlda),
        Routine::Corrspin => beeflocalcorrspin_(context, r, z, g, e, drup, drdown, dg, addlda),
        Routine::Corrpotspin => beeflocalcorrpotspin_(context, r, z, g, e, addlda),
    }
}

fn run() -> Result<bool, Box<dyn Error>> {
    let mut input = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut input)?;
    let calls = parse(&input)?;
    eprintln!(
        "PROFILE BEEFUN_FINITE_V1 language=Rust target=x86_64-linux-gnu pointer_bits={} f64_bits={} fenv=unavailable_safe_std errno=unavailable_safe_std calibration=none rng_calls=0",
        usize::BITS,
        std::mem::size_of::<f64>() * 8
    );
    let stdout = io::stdout();
    let mut out = BoundedWriter {
        inner: BufWriter::new(stdout.lock()),
        used: 0,
    };
    let context = BeefState::default();
    let cells: [Cell<f64>; CELLS] = std::array::from_fn(|_| Cell::new(0.0));
    let mut errors = 0usize;
    writeln!(out, "BEGIN BEEFUN_FINITE_V1 8 {}", calls.len())?;
    writeln!(
        out,
        "START_STATE {} {}",
        context.beeftype.get(),
        context.beeforder.get()
    )?;
    for call in &calls {
        for (cell, word) in cells.iter().zip(call.words) {
            cell.set(f64::from_bits(word));
        }
        writeln!(out, "CALL_BEGIN {} {}", call.id, call.routine.spelling())?;
        write!(out, "MAP {}", call.id)?;
        for map in call.map {
            write!(out, " {map}")?;
        }
        writeln!(out, " {} {}", call.addlda.spelling(), call.addlda_value)?;
        snapshot(&mut out, "INITIAL", call.id, &cells)?;
        state(&mut out, call.id, "BEFORE", &context)?;
        let mut control_stdout = Vec::new();
        let type_result = if call.type_set {
            beef_set_type_(
                &context,
                Some(&Cell::new(call.type_value)),
                Some(&Cell::new(0)),
                &mut control_stdout,
            )?
            .to_string()
        } else {
            "KEEP".to_owned()
        };
        if call.mode_set {
            beefsetmode_(&context, Some(&Cell::new(call.mode_value)))?;
        }
        let control_hex = if control_stdout.is_empty() {
            "-".to_owned()
        } else {
            hex(&control_stdout)
        };
        writeln!(
            out,
            "CONTROL {} {} {} {}",
            call.id,
            type_result,
            if call.mode_set { "VOID" } else { "KEEP" },
            control_hex
        )?;
        state(&mut out, call.id, "READY", &context)?;
        let mask = source_mask(call, context.beeftype.get(), context.beeforder.get())?;
        write!(
            out,
            "SOURCE_MASK {} {} {} {} {}",
            call.id, mask.formal_store, mask.formal_zero, mask.unique_store, mask.unique_zero
        )?;
        for writer in mask.writer {
            write!(out, " {writer}")?;
        }
        writeln!(out)?;
        out.flush()?;
        let result = dispatch(call, &context, &cells, &Cell::new(call.addlda_value));
        match result {
            Ok(()) => writeln!(out, "STATUS {} VOID", call.id)?,
            Err(error) => {
                errors += 1;
                writeln!(
                    out,
                    "STATUS {} ERROR {}",
                    call.id,
                    hex(format!("{error:?}").as_bytes())
                )?;
            }
        }
        snapshot(&mut out, "FINAL", call.id, &cells)?;
        state(&mut out, call.id, "AFTER", &context)?;
        writeln!(out, "CALL_END {}", call.id)?;
        out.flush()?;
    }
    writeln!(out, "END {} ERRORS {errors}", calls.len())?;
    out.flush()?;
    Ok(errors == 0)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("beefun-numeric-probe: {error}");
            ExitCode::FAILURE
        }
    }
}
