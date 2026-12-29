// SPDX-License-Identifier: GPL-2.0-or-later
//! Validation-only caller for the three native CPU LDA derivative APIs.
use qe_rs::fortran::FChar;
use qe_rs::xc::dft_setting_params::DftSettingParams;
use qe_rs::xc::qe_drivers_d_lda_lsda::{XcDerivativeError, dmxc_lda, dmxc_lsda, dmxc_nc};
use std::error::Error;
use std::io::{self, BufWriter, Read, Write};

type AnyResult<T> = Result<T, Box<dyn Error>>;

fn real(word: &str) -> AnyResult<f64> {
    if word.len() != 16 {
        return Err("binary64 width".into());
    }
    Ok(f64::from_bits(u64::from_str_radix(word, 16)?))
}
fn logical(word: &str) -> AnyResult<bool> {
    match word {
        "0" => Ok(false),
        "1" => Ok(true),
        _ => Err("logical word".into()),
    }
}
fn logical6(word: &str) -> AnyResult<[bool; 6]> {
    if word.len() != 6 {
        return Err("logical6 width".into());
    }
    let mut values = [false; 6];
    for (value, byte) in values.iter_mut().zip(word.bytes()) {
        *value = match byte {
            b'0' => false,
            b'1' => true,
            _ => return Err("logical6 bit".into()),
        };
    }
    Ok(values)
}
fn decode(word: &str) -> AnyResult<Vec<u8>> {
    if word.len() != 64 {
        return Err("CHARACTER32 hex width".into());
    }
    (0..64)
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&word[i..i + 2], 16)?))
        .collect()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02X}")).collect()
}
fn flags(values: [bool; 6]) -> String {
    values
        .into_iter()
        .map(|b| if b { '1' } else { '0' })
        .collect()
}
fn optional(value: Option<f64>) -> String {
    value.map_or_else(|| "UNDEFINED".into(), |v| format!("{:016X}", v.to_bits()))
}
fn state_from(line: &str) -> AnyResult<DftSettingParams> {
    let words: Vec<_> = line.split(' ').collect();
    if words.len() != 30 {
        return Err("state field count".into());
    }
    if words[13] != "U" || words[14] != "U" {
        return Err("undefined state marker".into());
    }
    Ok(DftSettingParams {
        dft: FChar::from_bytes(&decode(words[0])?),
        is_libxc: logical6(words[1])?,
        libxc_initialized: logical6(words[2])?,
        exx_started: logical(words[3])?,
        exx_fraction: real(words[4])?,
        iexch: words[5].parse()?,
        icorr: words[6].parse()?,
        finite_size_cell_volume: real(words[7])?,
        rho_threshold_lda: real(words[8])?,
        igcx: words[9].parse()?,
        igcc: words[10].parse()?,
        rho_threshold_gga: real(words[11])?,
        grho_threshold_gga: real(words[12])?,
        screening_parameter: None,
        gau_parameter: None,
        imeta: words[15].parse()?,
        imetac: words[16].parse()?,
        rho_threshold_mgga: real(words[17])?,
        grho2_threshold_mgga: real(words[18])?,
        tau_threshold_mgga: real(words[19])?,
        islda: logical(words[20])?,
        isgradient: logical(words[21])?,
        has_finite_size_correction: logical(words[22])?,
        finite_size_cell_volume_set: logical(words[23])?,
        ismeta: logical(words[24])?,
        ishybrid: logical(words[25])?,
        exx_term: words[26].parse()?,
        discard_input_dft: logical(words[27])?,
        beeftype: words[28].parse()?,
        beefvdw: words[29].parse()?,
    })
}
fn state(out: &mut impl Write, s: &DftSettingParams, step: usize, phase: &str) -> io::Result<()> {
    let words = [
        hex(s.dft.as_bytes()),
        flags(s.is_libxc),
        flags(s.libxc_initialized),
        i32::from(s.exx_started).to_string(),
        format!("{:016X}", s.exx_fraction.to_bits()),
        s.iexch.to_string(),
        s.icorr.to_string(),
        format!("{:016X}", s.finite_size_cell_volume.to_bits()),
        format!("{:016X}", s.rho_threshold_lda.to_bits()),
        s.igcx.to_string(),
        s.igcc.to_string(),
        format!("{:016X}", s.rho_threshold_gga.to_bits()),
        format!("{:016X}", s.grho_threshold_gga.to_bits()),
        optional(s.screening_parameter),
        optional(s.gau_parameter),
        s.imeta.to_string(),
        s.imetac.to_string(),
        format!("{:016X}", s.rho_threshold_mgga.to_bits()),
        format!("{:016X}", s.grho2_threshold_mgga.to_bits()),
        format!("{:016X}", s.tau_threshold_mgga.to_bits()),
        i32::from(s.islda).to_string(),
        i32::from(s.isgradient).to_string(),
        i32::from(s.has_finite_size_correction).to_string(),
        i32::from(s.finite_size_cell_volume_set).to_string(),
        i32::from(s.ismeta).to_string(),
        i32::from(s.ishybrid).to_string(),
        s.exx_term.to_string(),
        i32::from(s.discard_input_dft).to_string(),
        s.beeftype.to_string(),
        s.beefvdw.to_string(),
    ];
    writeln!(out, "@@STATE {step} {phase} {}", words.join(" "))
}
#[derive(Default)]
struct Arrays {
    rho_in: Vec<f64>,
    dmuxc: Vec<f64>,
}
impl Arrays {
    fn ordered(&self) -> [(&str, &[f64]); 2] {
        [("rho_in", &self.rho_in), ("dmuxc", &self.dmuxc)]
    }
    fn dump(&self, out: &mut impl Write, step: usize, phase: &str) -> io::Result<()> {
        for (name, values) in self.ordered() {
            write!(out, "@@ARRAY {step} {phase} {name} {}", values.len())?;
            for value in values {
                write!(out, " {:016X}", value.to_bits())?;
            }
            writeln!(out)?;
        }
        Ok(())
    }
    fn snapshot(&self) -> [Vec<u64>; 2] {
        self.ordered()
            .map(|(_, values)| values.iter().map(|x| x.to_bits()).collect())
    }
}
fn state_bits(s: &DftSettingParams) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    state(&mut bytes, s, 0, "SNAPSHOT")?;
    Ok(bytes)
}
fn result_error(
    out: &mut impl Write,
    error: &XcDerivativeError,
    routine_name: &str,
    step: usize,
) -> AnyResult<bool> {
    match error {
        XcDerivativeError::SourceIntegerOverflow {
            routine,
            length,
            factor,
        } if *routine == routine_name => {
            writeln!(out, "@@RESULT {step} ERROR product {factor} {length}")?;
        }
        XcDerivativeError::ExtentOverflow {
            routine,
            argument,
            rows,
            columns,
        } if *routine == routine_name => {
            writeln!(
                out,
                "@@RESULT {step} ERROR overflow {argument} {rows} {columns}"
            )?;
        }
        XcDerivativeError::TooShort {
            routine,
            argument,
            required,
            actual,
        } if *routine == routine_name => {
            writeln!(
                out,
                "@@RESULT {step} ERROR short {argument} {required} {actual}"
            )?;
        }
        _ => {
            writeln!(
                out,
                "@@RESULT {step} ERROR unexpected {}",
                hex(format!("{error:?}").as_bytes())
            )?;
            return Ok(false);
        }
    }
    Ok(true)
}
fn main() -> AnyResult<()> {
    let arguments: Vec<_> = std::env::args().skip(1).collect();
    let shapes = match arguments.as_slice() {
        [] => false,
        [flag] if flag == "--shapes" => true,
        _ => return Err("probe arguments".into()),
    };
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut lines = input.lines();
    let count: usize = lines.next().ok_or("call count")?.parse()?;
    let mut out = BufWriter::new(io::stdout().lock());
    let mut unexpected = false;
    let mut settings: Option<DftSettingParams> = None;
    writeln!(
        out,
        "@@CONFIG {} 64 32 32 {}",
        if shapes {
            "LDA_DERIVATIVES_SHAPES"
        } else {
            "LDA_DERIVATIVES"
        },
        usize::BITS
    )?;
    for step in 0..count {
        let call: Vec<_> = lines.next().ok_or("call identity")?.split(' ').collect();
        if call.len() != 2 {
            return Err("call arity".into());
        }
        let op: i32 = call[0].parse()?;
        let length: i32 = call[1].parse()?;
        let routine_name = match op {
            1 => "dmxc_lda",
            2 => "dmxc_lsda",
            3 => "dmxc_nc",
            _ => return Err("derivative opcode".into()),
        };
        match lines.next().ok_or("state")? {
            "KEEP" => {
                if settings.is_none() {
                    return Err("KEEP before SET".into());
                }
            }
            line => {
                settings = Some(state_from(
                    line.strip_prefix("SET ").ok_or("SET/KEEP state mode")?,
                )?);
            }
        }
        let s = settings.as_mut().ok_or("missing settings")?;
        let mut a = Arrays::default();
        for name in ["rho_in", "dmuxc"] {
            let header: Vec<_> = lines.next().ok_or("array identity")?.split(' ').collect();
            if header.len() != 2 || header[0] != name {
                return Err("array order".into());
            }
            let size: usize = header[1].parse()?;
            let line = lines.next().ok_or("array words")?;
            let words: Vec<_> = if line.is_empty() {
                Vec::new()
            } else {
                line.split(' ').collect()
            };
            if words.len() != size {
                return Err("array size".into());
            }
            let values = words.into_iter().map(real).collect::<AnyResult<Vec<_>>>()?;
            match name {
                "rho_in" => a.rho_in = values,
                "dmuxc" => a.dmuxc = values,
                _ => unreachable!(),
            }
        }
        writeln!(out, "@@CALL {step} {op} {length}")?;
        state(&mut out, s, step, "BEFORE")?;
        a.dump(&mut out, step, "BEFORE")?;
        out.flush()?;
        let before = a.snapshot();
        let state_before = state_bits(s)?;
        let result = match op {
            1 => dmxc_lda(s, length, &a.rho_in, &mut a.dmuxc),
            2 => dmxc_lsda(s, length, &a.rho_in, &mut a.dmuxc),
            3 => dmxc_nc(s, length, &a.rho_in, &mut a.dmuxc),
            _ => unreachable!(),
        };
        let extent = (length.max(0) as usize).checked_mul(1 << (2 * (op - 1)));
        let succeeded = result.is_ok();
        match result {
            Ok(()) => {
                let Some(extent) = extent else {
                    out.flush()?;
                    std::process::exit(2);
                };
                writeln!(out, "@@RESULT {step} OK")?;
                writeln!(out, "@@DEFINITION {step} {extent}")?;
            }
            Err(error) => {
                unexpected |= !result_error(&mut out, &error, routine_name, step)? || !shapes;
            }
        }
        let after = a.snapshot();
        let arrays_safe = before[0] == after[0]
            && if succeeded {
                let Some(extent) = extent else {
                    out.flush()?;
                    std::process::exit(2);
                };
                extent <= after[1].len() && before[1][extent..] == after[1][extent..]
            } else {
                before[1] == after[1]
            };
        unexpected |= !arrays_safe || state_before != state_bits(s)?;
        a.dump(&mut out, step, "AFTER")?;
        state(&mut out, s, step, "AFTER")?;
        writeln!(out, "@@RETURNED {step}")?;
    }
    if lines.next().is_some() {
        return Err("trailing input".into());
    }
    writeln!(out, "@@COMPLETE {count}")?;
    out.flush()?;
    if unexpected {
        std::process::exit(2);
    }
    Ok(())
}
