// SPDX-License-Identifier: GPL-2.0-or-later
//! Validation-only caller for both native CPU xc/xc_ wrapper APIs.
use qe_rs::fortran::FChar;
use qe_rs::xc::dft_setting_params::DftSettingParams;
use qe_rs::xc::wrapper_lda::{XcOutputDefinition, XcWrapperError, xc, xc_};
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
    ex_out: Vec<f64>,
    ec_out: Vec<f64>,
    vx_out: Vec<f64>,
    vc_out: Vec<f64>,
}
impl Arrays {
    fn get_mut(&mut self, name: &str) -> AnyResult<&mut Vec<f64>> {
        match name {
            "rho_in" => Ok(&mut self.rho_in),
            "ex_out" => Ok(&mut self.ex_out),
            "ec_out" => Ok(&mut self.ec_out),
            "vx_out" => Ok(&mut self.vx_out),
            "vc_out" => Ok(&mut self.vc_out),
            _ => Err("array name".into()),
        }
    }
    fn ordered(&self) -> [(&str, &[f64]); 5] {
        [
            ("rho_in", &self.rho_in),
            ("ex_out", &self.ex_out),
            ("ec_out", &self.ec_out),
            ("vx_out", &self.vx_out),
            ("vc_out", &self.vc_out),
        ]
    }
    fn snapshot(&self) -> Vec<Vec<u64>> {
        self.ordered()
            .iter()
            .map(|(_, values)| values.iter().map(|x| x.to_bits()).collect())
            .collect()
    }
    fn defined(definition: &XcOutputDefinition, name: &str, index: usize) -> bool {
        match name {
            "ex_out" | "ec_out" => {
                index >= definition.energy_extent() || definition.energy_is_defined(index)
            }
            "vx_out" | "vc_out" => {
                index >= definition.potential_extent() || definition.potential_is_defined(index)
            }
            _ => true,
        }
    }
    fn dump(
        &self,
        out: &mut impl Write,
        step: usize,
        phase: &str,
        definition: Option<&XcOutputDefinition>,
    ) -> io::Result<()> {
        for (name, values) in self.ordered() {
            write!(out, "@@ARRAY {step} {phase} {name} {}", values.len())?;
            for (i, value) in values.iter().enumerate() {
                if definition.is_some_and(|d| !Self::defined(d, name, i)) {
                    write!(out, " UNDEFINED")?;
                } else {
                    write!(out, " {:016X}", value.to_bits())?;
                }
            }
            writeln!(out)?;
        }
        Ok(())
    }
    fn unassigned_retained(&self, definition: &XcOutputDefinition, before: &[Vec<u64>]) -> bool {
        self.ordered()
            .iter()
            .enumerate()
            .all(|(a, (name, values))| {
                values
                    .iter()
                    .enumerate()
                    .all(|(i, v)| Self::defined(definition, name, i) || v.to_bits() == before[a][i])
            })
    }
}
fn definition(out: &mut impl Write, d: &XcOutputDefinition, step: usize) -> AnyResult<()> {
    if d.safe_zeta_zero_extension != !d.source_unassigned_zeta_indices.is_empty()
        || d.source_execution_is_defined() != d.source_unassigned_zeta_indices.is_empty()
    {
        return Err("inconsistent wrapper definition metadata".into());
    }
    write!(
        out,
        "@@DEFINITION {step} {} {} {} {}",
        i32::from(d.native_evaluated),
        d.assigned_potential_columns,
        i32::from(d.safe_zeta_zero_extension),
        d.source_unassigned_zeta_indices.len()
    )?;
    for index in &d.source_unassigned_zeta_indices {
        write!(out, " {index}")?;
    }
    writeln!(out)?;
    for name in ["ex_out", "ec_out", "vx_out", "vc_out"] {
        let energy = name == "ex_out" || name == "ec_out";
        let extent = if energy {
            d.energy_extent()
        } else {
            d.potential_extent()
        };
        write!(out, "@@MASK {step} {name} {extent} ")?;
        if extent == 0 {
            write!(out, "-")?;
        }
        for i in 0..extent {
            let defined = if energy {
                d.energy_is_defined(i)
            } else {
                d.potential_is_defined(i)
            };
            write!(out, "{}", i32::from(defined))?;
        }
        writeln!(out)?;
    }
    Ok(())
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
        "@@CONFIG {} 64 32 32 {}",
        if shapes {
            "LDA_WRAPPER_SHAPES"
        } else {
            "LDA_WRAPPER"
        },
        usize::BITS
    )?;
    for step in 0..count {
        let call: Vec<_> = lines.next().ok_or("call identity")?.split(' ').collect();
        if call.len() != 4 {
            return Err("call arity".into());
        }
        let op: i32 = call[0].parse()?;
        let length: i32 = call[1].parse()?;
        let srd: i32 = call[2].parse()?;
        let svd: i32 = call[3].parse()?;
        if !(0..=3).contains(&op) {
            return Err("wrapper opcode".into());
        }
        let mut s = state_from(lines.next().ok_or("state")?)?;
        let mut a = Arrays::default();
        for name in ["rho_in", "ex_out", "ec_out", "vx_out", "vc_out"] {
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
            *a.get_mut(name)? = words.into_iter().map(real).collect::<AnyResult<Vec<_>>>()?;
        }
        writeln!(out, "@@CALL {step} {op} {length} {srd} {svd}")?;
        state(&mut out, &s, step, "BEFORE")?;
        a.dump(&mut out, step, "BEFORE", None)?;
        out.flush()?;
        let before = a.snapshot();
        let result = if op == 3 {
            xc_(
                &mut s,
                length,
                srd,
                svd,
                &a.rho_in,
                &mut a.ex_out,
                &mut a.ec_out,
                &mut a.vx_out,
                &mut a.vc_out,
            )
        } else {
            xc(
                &mut s,
                length,
                srd,
                svd,
                &a.rho_in,
                &mut a.ex_out,
                &mut a.ec_out,
                &mut a.vx_out,
                &mut a.vc_out,
                match op {
                    0 => None,
                    1 => Some(false),
                    _ => Some(true),
                },
            )
        };
        let safety;
        let returned = if shapes {
            match result {
                Err(XcWrapperError::TooShort {
                    argument,
                    required,
                    actual,
                }) => writeln!(
                    out,
                    "@@SHAPE_ERROR {step} short {argument} {required} {actual}"
                )?,
                Err(XcWrapperError::ExtentOverflow {
                    argument,
                    rows,
                    columns,
                }) => writeln!(
                    out,
                    "@@SHAPE_ERROR {step} overflow {argument} {rows} {columns}"
                )?,
                Err(XcWrapperError::NativePotentialDimension { minimum, actual }) => {
                    writeln!(out, "@@SHAPE_ERROR {step} dimension {minimum} {actual}")?
                }
                Err(error) => {
                    writeln!(out, "@@UNEXPECTED_ERROR {step} {error}")?;
                    unexpected = true;
                }
                Ok(_) => {
                    writeln!(out, "@@UNEXPECTED_OK {step}")?;
                    unexpected = true;
                }
            }
            safety = a.snapshot() == before;
            None
        } else {
            match result {
                Ok(d) => {
                    let n = length.max(0) as usize;
                    if d.energy_extent() != n || d.potential_extent() != n * (svd.max(0) as usize) {
                        return Err("metadata declared dummy extents".into());
                    }
                    definition(&mut out, &d, step)?;
                    safety = a.unassigned_retained(&d, &before);
                    Some(d)
                }
                Err(XcWrapperError::Stop(stop)) => {
                    out.write_all(&stop.stdout)?;
                    out.flush()?;
                    io::stderr().write_all(b"STOP 1\n")?;
                    std::process::exit(1);
                }
                Err(error) => {
                    writeln!(out, "@@UNEXPECTED_ERROR {step} {error}")?;
                    out.flush()?;
                    std::process::exit(2);
                }
            }
        };
        a.dump(&mut out, step, "AFTER", returned.as_ref())?;
        writeln!(
            out,
            "@@SAFETY {step} {}",
            if safety { "OK" } else { "FAIL" }
        )?;
        unexpected |= !safety;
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
