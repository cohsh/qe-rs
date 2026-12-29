// SPDX-License-Identifier: GPL-2.0-or-later
//! Validation-only caller for both complete native LDA/LSDA driver APIs.
use qe_rs::fortran::FChar;
use qe_rs::xc::dft_setting_params::DftSettingParams;
use qe_rs::xc::qe_drivers_lda_lsda::{XcDriverError, xc_lda, xc_lsda};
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
    zeta_in: Vec<f64>,
    ex_out: Vec<f64>,
    ec_out: Vec<f64>,
    vx_out: Vec<f64>,
    vc_out: Vec<f64>,
}
impl Arrays {
    fn get_mut(&mut self, name: &str) -> AnyResult<&mut Vec<f64>> {
        match name {
            "rho_in" => Ok(&mut self.rho_in),
            "zeta_in" => Ok(&mut self.zeta_in),
            "ex_out" => Ok(&mut self.ex_out),
            "ec_out" => Ok(&mut self.ec_out),
            "vx_out" => Ok(&mut self.vx_out),
            "vc_out" => Ok(&mut self.vc_out),
            _ => Err("array name".into()),
        }
    }
    fn ordered(&self, op: i32) -> Vec<(&str, &[f64])> {
        let mut values = vec![("rho_in", self.rho_in.as_slice())];
        if op == 2 {
            values.push(("zeta_in", self.zeta_in.as_slice()));
        }
        values.extend([
            ("ex_out", self.ex_out.as_slice()),
            ("ec_out", self.ec_out.as_slice()),
            ("vx_out", self.vx_out.as_slice()),
            ("vc_out", self.vc_out.as_slice()),
        ]);
        values
    }
    fn dump(&self, out: &mut impl Write, step: usize, op: i32, phase: &str) -> io::Result<()> {
        for (name, values) in self.ordered(op) {
            write!(out, "@@ARRAY {step} {phase} {name} {}", values.len())?;
            for value in values {
                write!(out, " {:016X}", value.to_bits())?;
            }
            writeln!(out)?;
        }
        Ok(())
    }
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
    writeln!(
        out,
        "@@CONFIG {} 64 32 32",
        if shapes {
            "LDA_DRIVERS_SHAPES"
        } else {
            "LDA_DRIVERS"
        }
    )?;
    for step in 0..count {
        let call: Vec<_> = lines.next().ok_or("call identity")?.split(' ').collect();
        if call.len() != 2 {
            return Err("call arity".into());
        }
        let op: i32 = call[0].parse()?;
        let length: i32 = call[1].parse()?;
        if ![1, 2].contains(&op) {
            return Err("driver opcode".into());
        }
        let mut s = state_from(lines.next().ok_or("state")?)?;
        let mut a = Arrays::default();
        let names: &[&str] = if op == 1 {
            &["rho_in", "ex_out", "ec_out", "vx_out", "vc_out"]
        } else {
            &["rho_in", "zeta_in", "ex_out", "ec_out", "vx_out", "vc_out"]
        };
        for name in names {
            let header: Vec<_> = lines.next().ok_or("array identity")?.split(' ').collect();
            if header.len() != 2 || header[0] != *name {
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
            *a.get_mut(name)? = words.into_iter().map(real).collect::<AnyResult<Vec<_>>>()?;
        }
        writeln!(out, "@@CALL {step} {op} {length}")?;
        state(&mut out, &s, step, "BEFORE")?;
        a.dump(&mut out, step, op, "BEFORE")?;
        out.flush()?;
        let result = if op == 1 {
            xc_lda(
                &mut s,
                length,
                &a.rho_in,
                &mut a.ex_out,
                &mut a.ec_out,
                &mut a.vx_out,
                &mut a.vc_out,
            )
        } else {
            xc_lsda(
                &mut s,
                length,
                &a.rho_in,
                &a.zeta_in,
                &mut a.ex_out,
                &mut a.ec_out,
                &mut a.vx_out,
                &mut a.vc_out,
            )
        };
        if shapes {
            match result {
                Err(XcDriverError::TooShort {
                    routine,
                    argument,
                    required,
                    actual,
                }) => writeln!(
                    out,
                    "@@SHAPE_ERROR {step} {routine} {argument} {required} {actual}"
                )?,
                Err(error) => {
                    writeln!(out, "@@UNEXPECTED_ERROR {step} {error}")?;
                    unexpected = true;
                }
                Ok(()) => {
                    writeln!(out, "@@UNEXPECTED_OK {step}")?;
                    unexpected = true;
                }
            }
        } else if let Err(error) = result {
            writeln!(out, "@@UNEXPECTED_ERROR {step} {error}")?;
            out.flush()?;
            std::process::exit(2);
        }
        a.dump(&mut out, step, op, "AFTER")?;
        state(&mut out, &s, step, "AFTER")?;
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
