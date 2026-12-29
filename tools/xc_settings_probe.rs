// SPDX-License-Identifier: GPL-2.0-or-later
//! Separate validation process for the no-Libxc/no-MPI settings branch.
use qe_rs::xc::dft_setting_routines::{XcSettings, XcSettingsError, capital};
use std::error::Error;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::str::SplitWhitespace;

type AnyResult<T> = Result<T, Box<dyn Error>>;

fn hex(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return "-".into();
    }
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(&mut result, "{byte:02X}").unwrap();
    }
    result
}
fn word<'a>(words: &mut SplitWhitespace<'a>) -> AnyResult<&'a str> {
    words
        .next()
        .ok_or_else(|| "missing adapter argument".into())
}
fn decimal(words: &mut SplitWhitespace<'_>) -> AnyResult<i32> {
    Ok(word(words)?.parse()?)
}
fn boolean(words: &mut SplitWhitespace<'_>) -> AnyResult<bool> {
    match decimal(words)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err("invalid adapter logical".into()),
    }
}
fn bytes(words: &mut SplitWhitespace<'_>) -> AnyResult<Vec<u8>> {
    let value = word(words)?;
    if value == "-" {
        return Ok(Vec::new());
    }
    if value.len() % 2 != 0 {
        return Err("odd adapter hex".into());
    }
    (0..value.len())
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&value[i..i + 2], 16)?))
        .collect()
}
fn real(words: &mut SplitWhitespace<'_>) -> AnyResult<f64> {
    Ok(f64::from_bits(u64::from_str_radix(word(words)?, 16)?))
}
fn ids(words: &mut SplitWhitespace<'_>) -> AnyResult<[i32; 6]> {
    let mut ids = [0; 6];
    for value in &mut ids {
        *value = decimal(words)?;
    }
    Ok(ids)
}
fn integers(values: impl IntoIterator<Item = i32>) -> String {
    values.into_iter().map(|v| format!(" {v}")).collect()
}
fn real_text(value: Option<f64>) -> String {
    value.map_or_else(
        || "UNDEFINED".into(),
        |value| format!("{:016X}", value.to_bits()),
    )
}
fn state(out: &mut impl Write, s: &XcSettings, step: i32) -> io::Result<()> {
    let p = &s.params;
    writeln!(out, "@@STATE {step} DFT {}", hex(p.dft.as_bytes()))?;
    writeln!(
        out,
        "@@STATE {step} IDS{}",
        integers([p.iexch, p.icorr, p.igcx, p.igcc, p.imeta, p.imetac])
    )?;
    let flags = p.is_libxc.into_iter().chain(p.libxc_initialized).chain([
        p.exx_started,
        p.islda,
        p.isgradient,
        p.has_finite_size_correction,
        p.finite_size_cell_volume_set,
        p.ismeta,
        p.ishybrid,
        p.discard_input_dft,
    ]);
    writeln!(
        out,
        "@@STATE {step} FLAGS{}",
        integers(flags.map(i32::from))
    )?;
    writeln!(
        out,
        "@@STATE {step} INTS{}",
        integers([p.exx_term, p.beeftype, p.beefvdw])
    )?;
    let values = [
        p.exx_fraction,
        p.finite_size_cell_volume,
        p.rho_threshold_lda,
        p.rho_threshold_gga,
        p.grho_threshold_gga,
        p.rho_threshold_mgga,
        p.grho2_threshold_mgga,
        p.tau_threshold_mgga,
    ];
    writeln!(
        out,
        "@@STATE {step} REAL{}",
        values
            .iter()
            .map(|value| format!(" {:016X}", value.to_bits()))
            .collect::<String>()
    )?;
    writeln!(
        out,
        "@@STATE {step} OPTIONAL {} {}",
        real_text(p.screening_parameter),
        real_text(p.gau_parameter)
    )?;
    writeln!(
        out,
        "@@STATE {step} UTILS {}{}",
        i32::from(s.utils.nowarning),
        s.utils
            .error_msg
            .iter()
            .map(|message| format!(" {}", hex(message.as_bytes())))
            .collect::<String>()
    )
}
fn tables(s: &XcSettings, step: i32) -> String {
    let mut out = String::new();
    for (family, table) in [
        s.tables.dft_LDAx_name.as_slice(),
        s.tables.dft_LDAc_name.as_slice(),
        s.tables.dft_GGAx_name.as_slice(),
        s.tables.dft_GGAc_name.as_slice(),
        s.tables.dft_MGGA_name.as_slice(),
    ]
    .into_iter()
    .enumerate()
    {
        writeln!(&mut out, "@@SHAPE {step} {} 0 {}", family + 1, table.len()).unwrap();
        for (index, name) in table.iter().enumerate() {
            writeln!(
                &mut out,
                "@@TERM {step} {} {index} {}",
                family + 1,
                hex(name.as_bytes())
            )
            .unwrap();
        }
    }
    writeln!(&mut out, "@@FULL_SHAPE {step} 1 43").unwrap();
    for (i, entry) in s.tables.dft_full.iter().enumerate() {
        writeln!(
            &mut out,
            "@@LABEL {step} {} {} {}{}",
            i + 1,
            hex(entry.name.as_bytes()),
            hex(entry.name2.as_bytes()),
            integers(entry.IDs)
        )
        .unwrap();
    }
    out
}

fn execute(s: &mut XcSettings, line: &str, step: i32) -> AnyResult<(String, bool)> {
    let mut words = line.split_whitespace();
    let op = word(&mut words)?;
    let mut result = String::new();
    let mut observation_end = false;
    match op {
        "P" => {
            let value = s.xclib_set_dft_IDs(ids(&mut words)?);
            result = format!("BOOL {}", i32::from(value));
        }
        "N" => s.xclib_set_dft_from_name(&bytes(&mut words)?)?,
        "A" => s.xclib_set_auxiliary_flags(boolean(&mut words)?)?,
        "E" => s.xclib_set_exx_fraction(real(&mut words)?)?,
        "S" => s.set_screening_parameter(real(&mut words)?)?,
        "G" => s.set_gau_parameter(real(&mut words)?)?,
        "F" => {
            let present = boolean(&mut words)?;
            let mut value = boolean(&mut words)?;
            s.dft_force_hybrid(present.then_some(&mut value));
            result = if present {
                format!("BOOL {}", i32::from(value))
            } else {
                "ABSENT".into()
            };
        }
        "START" => s.start_exx()?,
        "STOP" => s.stop_exx()?,
        "Q" | "UNDEFID" => {
            let family = bytes(&mut words)?;
            let kind = bytes(&mut words)?;
            let value = s.xclib_get_ID(&family, &kind)?;
            if op == "UNDEFID" {
                if value.is_some() {
                    return Err("UNDEFID requires an unassigned source result".into());
                }
                observation_end = true;
            } else {
                result = value.map_or_else(|| "UNDEFINED".into(), |value| format!("INT {value}"));
            }
        }
        "L" => {
            let family = bytes(&mut words)?;
            let kind = bytes(&mut words)?;
            let seed = bytes(&mut words)?;
            let mut storage = [b"\xA1\xB2\xC3\xD4".as_slice(), &seed, b"\xD4\xC3\xB2\xA1"].concat();
            s.xclib_get_name(&family, &kind, &mut storage[4..4 + seed.len()])?;
            result = format!("CHAR {}", hex(&storage));
        }
        "I" => {
            let family = bytes(&mut words)?;
            let present = boolean(&mut words)?;
            let kind = bytes(&mut words)?;
            result = format!(
                "BOOL {}",
                i32::from(s.xclib_dft_is_libxc(&family, present.then_some(kind.as_slice()))?)
            );
        }
        "D" => result = format!("BOOL {}", i32::from(s.xclib_dft_is(&bytes(&mut words)?)?)),
        "C" => {
            let which = decimal(&mut words)?;
            result = match which {
                0 => format!("REAL {:016X}", s.xclib_get_exx_fraction().to_bits()),
                1 => format!("BOOL {}", i32::from(s.exx_is_active())),
                2 => format!("BOOL {}", i32::from(s.igcc_is_lyp())),
                3 => format!("BOOL {}", i32::from(s.dft_has_finite_size_correction())),
                4 => {
                    let (present, value) = s.xclib_get_finite_size_cell_volume();
                    format!("VOLUME {} {:016X}", i32::from(present), value.to_bits())
                }
                5 => s.get_gau_parameter().map_or_else(
                    || "SOURCE_UNDEFINED_GETTER_NOT_READ".into(),
                    |value| format!("REAL {:016X}", value.to_bits()),
                ),
                6 => s.get_screening_parameter().map_or_else(
                    || "SOURCE_UNDEFINED_GETTER_NOT_READ".into(),
                    |value| format!("REAL {:016X}", value.to_bits()),
                ),
                7 => format!("CHAR {}", hex(s.xclib_get_dft_short()?.as_bytes())),
                8 => format!("CHAR {}", hex(s.xclib_get_dft_long()?.as_bytes())),
                _ => return Err("unknown adapter getter".into()),
            };
        }
        "R" => s.xclib_reset_dft(),
        "T" => {
            let family = bytes(&mut words)?;
            let rho = real(&mut words)?;
            let has_grho = boolean(&mut words)?;
            let grho = real(&mut words)?;
            let has_tau = boolean(&mut words)?;
            let tau = real(&mut words)?;
            s.xclib_set_threshold(
                &family,
                rho,
                has_grho.then_some(grho),
                has_tau.then_some(tau),
            )?;
        }
        "V" => s.xclib_set_finite_size_volume(f32::from_bits(u32::from_str_radix(
            word(&mut words)?,
            16,
        )?))?,
        "X" => {
            let sid = decimal(&mut words)?;
            let index = decimal(&mut words)?;
            s.set_libxc_ext_param(sid, index, real(&mut words)?);
        }
        "Y" => {
            let sid = decimal(&mut words)?;
            let index = decimal(&mut words)?;
            result = format!("REAL {:016X}", s.get_libxc_ext_param(sid, index).to_bits());
        }
        "Z" => {
            let nspin = decimal(&mut words)?;
            s.xclib_init_libxc(nspin, boolean(&mut words)?);
        }
        "ZF" => s.xclib_finalize_libxc(),
        "M" => {
            let field = decimal(&mut words)?;
            let value = decimal(&mut words)?;
            match field {
                0 => s.params.is_libxc = std::array::from_fn(|i| value & (1 << i) != 0),
                1 => s.params.libxc_initialized = std::array::from_fn(|i| value & (1 << i) != 0),
                2 => s.params.exx_term = value,
                3 => s.params.discard_input_dft = value != 0,
                4 => s.utils.nowarning = value != 0,
                5 => s.params.beeftype = value,
                6 => s.params.beefvdw = value,
                _ => return Err("unknown adapter public field".into()),
            }
        }
        "ERR" => {
            let index: usize = word(&mut words)?.parse()?;
            let target = s
                .utils
                .error_msg
                .get_mut(
                    index
                        .checked_sub(1)
                        .ok_or("adapter error_msg lower bound")?,
                )
                .ok_or("adapter error_msg upper bound")?;
            target.assign(&bytes(&mut words)?);
        }
        "LABEL" => {
            let index: usize = word(&mut words)?.parse()?;
            let name = bytes(&mut words)?;
            let alias = bytes(&mut words)?;
            let ids = ids(&mut words)?;
            let target = s
                .tables
                .dft_full
                .get_mut(index.checked_sub(1).ok_or("adapter label lower bound")?)
                .ok_or("adapter label upper bound")?;
            target.name.assign(&name);
            target.name2.assign(&alias);
            target.IDs = ids;
            result = format!(
                "LABEL {index} {} {}{}",
                hex(target.name.as_bytes()),
                hex(target.name2.as_bytes()),
                integers(ids)
            );
        }
        "TERM" => {
            let family = decimal(&mut words)?;
            let index: usize = word(&mut words)?.parse()?;
            let value = bytes(&mut words)?;
            let target = match family {
                1 => s.tables.dft_LDAx_name.as_mut_slice(),
                2 => s.tables.dft_LDAc_name.as_mut_slice(),
                3 => s.tables.dft_GGAx_name.as_mut_slice(),
                4 => s.tables.dft_GGAc_name.as_mut_slice(),
                5 => s.tables.dft_MGGA_name.as_mut_slice(),
                _ => return Err("adapter term family".into()),
            }
            .get_mut(index)
            .ok_or("adapter term subscript")?;
            target.assign(&value);
            result = format!("TERM {family} {index} {}", hex(target.as_bytes()));
        }
        "TABLES" => result = tables(s, step),
        "CAP" => {
            let value = bytes(&mut words)?;
            if value.len() != 1 {
                return Err("adapter capital CHARACTER(1)".into());
            }
            result = format!("CHAR {}", hex(&[capital(value[0])]));
        }
        _ => return Err("unknown adapter opcode".into()),
    }
    if words.next().is_some() {
        return Err("extra adapter argument".into());
    }
    Ok((result, observation_end))
}

fn main() -> AnyResult<()> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut lines = input.lines();
    let count: i32 = lines.next().ok_or("adapter command count")?.parse()?;
    if count < 0 {
        return Err("negative adapter command count".into());
    }
    let mut s = XcSettings::new();
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(out, "@@CONFIG NO_LIBXC NO_MPI 64 32 0 -1 -2 6 -1 29")?;
    state(&mut out, &s, -1)?;
    let mut printed = 0;
    for step in 0..count {
        let line = lines.next().ok_or("missing adapter command")?;
        let result = execute(&mut s, line, step);
        out.write_all(&s.stdout[printed..])?;
        printed = s.stdout.len();
        match result {
            Ok((reply, observation_end)) => {
                if observation_end {
                    writeln!(out, "@@UNDEFINED_RETURN {step}")?;
                    out.flush()?;
                    return Ok(());
                }
                if reply.starts_with("@@SHAPE") {
                    out.write_all(reply.as_bytes())?;
                } else if !reply.is_empty() {
                    writeln!(out, "@@RET {step} {reply}")?;
                }
                state(&mut out, &s, step)?;
                writeln!(out, "@@RETURNED {step}")?;
            }
            Err(error) => {
                out.flush()?;
                if matches!(
                    error.downcast_ref::<XcSettingsError>(),
                    Some(XcSettingsError::Stop(_))
                ) {
                    io::stderr().write_all(b"STOP 1\n")?;
                    std::process::exit(1);
                }
                eprintln!("XC settings safe error: {error}");
                std::process::exit(2);
            }
        }
    }
    if lines.next().is_some() {
        return Err("extra adapter record".into());
    }
    writeln!(out, "@@COMPLETE {count}")?;
    out.flush()?;
    Ok(())
}
