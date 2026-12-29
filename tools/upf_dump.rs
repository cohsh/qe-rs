//! Validation-only UPF state serialization; never used by production readers.
//! Undefined Fortran storage is excluded by explicit source policies, not by
//! assuming it is equal to Rust undefined masks.
#![allow(dead_code)]
use qe_rs::fortran::FChar;
use qe_rs::upf::pseudo_types::{pseudo_upf, reset_upf};
use std::io::Write;
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|x| format!("{x:02X}")).collect()
}
pub fn seed_upf(upf: &mut pseudo_upf) {
    upf.generated = Some(FChar::from_bytes(&[34; 80]));
    upf.author = Some(FChar::from_bytes(&[35; 80]));
    upf.date = Some(FChar::from_bytes(&[36; 80]));
    upf.comment = Some(FChar::from_bytes(&[37; 80]));
    upf.psd = Some(FChar::from_bytes(&[38; 2]));
    upf.typ = Some(FChar::from_bytes(&[39; 4]));
    upf.rel = Some(FChar::from_bytes(&[40; 6]));
    upf.tvanp = Some(true);
    upf.tcoulombp = Some(false);
    upf.nlcc = Some(true);
    upf.is_gth = Some(false);
    upf.is_multiproj = Some(true);
    upf.with_metagga_info = Some(false);
    upf.dft = Some(FChar::from_bytes(&[47; 25]));
    upf.zp = Some(15.0 / 8.0);
    upf.etotps = Some(16.0 / 8.0);
    upf.ecutwfc = Some(17.0 / 8.0);
    upf.ecutrho = Some(18.0 / 8.0);
    upf.nv = Some(FChar::from_bytes(&[52; 11]));
    upf.lmax = Some(20);
    upf.lmax_rho = Some(21);
    upf.nwfc = Some(23);
    upf.nbeta = Some(24);
    upf.kkbeta = Some(26);
    upf.mesh = Some(39);
    upf.xmin = Some(40.0 / 8.0);
    upf.rmax = Some(41.0 / 8.0);
    upf.zmesh = Some(42.0 / 8.0);
    upf.dx = Some(43.0 / 8.0);
    upf.lloc = Some(47);
    upf.rcloc = Some(48.0 / 8.0);
    upf.q_with_l = Some(false);
    upf.nqf = Some(52);
    upf.nqlc = Some(53);
    upf.qqq_eps = Some(54.0 / 8.0);
    upf.has_wfc = Some(true);
    upf.has_so = Some(false);
    upf.paw_data_format = Some(70);
    upf.tpawp = Some(false);
    upf.has_gipaw = Some(true);
    upf.paw_as_gipaw = Some(false);
    upf.gipaw_data_format = Some(74);
    upf.gipaw_ncore_orbitals = Some(75);
    upf.gipaw_wfs_nchannels = Some(82);
    upf.MD5_cksum = Some(FChar::from_bytes(&[122; 32]));
    upf.paw.raug = Some(98.0 / 8.0);
    upf.paw.iraug = Some(99);
    upf.paw.lmax_aug = Some(100);
    upf.paw.core_energy = Some(101.0 / 8.0);
    upf.paw.augshape = Some(FChar::from_bytes(&[45; 12]));
    reset_upf(upf);
}
#[allow(clippy::too_many_arguments)]
fn policy(
    upf: &pseudo_upf,
    name: &str,
    ierr: i32,
    legacy: bool,
    skip_qfuncl: bool,
    ncpp: bool,
    psml: bool,
    uspp_version: Option<i32>,
) -> Option<&'static str> {
    if ierr != 0 && ierr != -2 {
        return Some("error-output-policy");
    }
    if let Some(version) = uspp_version {
        if name == "chi" && (10..60).contains(&version) {
            return Some("uspp-chi-unwritten");
        }
        if name == "rinner" && (10..51).contains(&version) {
            return Some("uspp-rinner-definedness-separate");
        }
        if name == "rab" && (10..20).contains(&version) {
            return Some("uspp-rab-definedness-separate");
        }
        if name == "lll" && version == 0 && upf.nbeta.zip(upf.nwfc).is_some_and(|(n, w)| n > w) {
            return Some("uspp-lll-definedness-separate");
        }
        if matches!(name, "qqq" | "rinner") {
            return None;
        }
    }
    if ncpp && name == "beta" {
        return Some("ncpp-beta-definedness-separate");
    }
    if ncpp && matches!(name, "kbeta" | "dion" | "rcut" | "rcutus" | "els_beta") {
        return None;
    }
    if psml && name == "oc" {
        return Some("psml-occupancy-definedness-separate");
    }
    if psml && name == "qqq" {
        return None;
    }
    if skip_qfuncl && name == "qfuncl" {
        return Some("internal-qfuncl-definedness-separate");
    }
    if upf.nbeta == Some(0)
        && matches!(
            name,
            "kbeta"
                | "lll"
                | "beta"
                | "dion"
                | "rinner"
                | "qqq"
                | "qfunc"
                | "qfcoef"
                | "rcut"
                | "rcutus"
                | "els_beta"
        )
    {
        return Some("zero-projector-dummy-storage");
    }
    if !legacy && name == "qqq" && upf.tvanp == Some(false) && upf.tpawp == Some(false) {
        return Some("new-normconserving-qqq-unwritten");
    }
    if !legacy && name == "rinner" && ierr == 0 {
        return Some("new-schema-rinner-unwritten");
    }
    if !legacy && name == "rinner" && upf.nqf.is_some_and(|x| x <= 0) {
        return Some("new-nqf-zero-rinner-unwritten");
    }
    if name == "vnl" {
        return Some("semilocal-unwritten-channels");
    }
    None
}
pub fn dump_upf(upf: &pseudo_upf, ierr: i32) -> Vec<u8> {
    dump(upf, ierr, false, false, false, false, None)
}
pub fn dump_upf_v1(upf: &pseudo_upf, ierr: i32) -> Vec<u8> {
    dump(upf, ierr, true, false, false, false, None)
}
pub fn dump_upf_internal(upf: &pseudo_upf, ierr: i32, legacy: bool) -> Vec<u8> {
    dump(upf, ierr, legacy, true, false, false, None)
}
pub fn dump_upf_ncpp(upf: &pseudo_upf, ierr: i32) -> Vec<u8> {
    dump(upf, ierr, false, false, true, false, None)
}
pub fn dump_upf_psml(upf: &pseudo_upf, ierr: i32) -> Vec<u8> {
    dump(upf, ierr, false, false, false, true, None)
}
/// USPP source-definedness policy. version = major*10+minor; RRKJ3 = 0.
/// Skipped partial arrays are checked by the probe's explicit mask/value dump.
pub fn dump_upf_uspp(upf: &pseudo_upf, ierr: i32, version: i32) -> Vec<u8> {
    dump(upf, ierr, true, false, false, false, Some(version))
}
fn dump(
    upf: &pseudo_upf,
    ierr: i32,
    legacy: bool,
    skip_qfuncl: bool,
    ncpp: bool,
    psml: bool,
    uspp_version: Option<i32>,
) -> Vec<u8> {
    let mut out = Vec::new();
    writeln!(&mut out, "IERR {ierr}").unwrap();
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.generated SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.generated {
            writeln!(&mut out, "upf.generated {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.generated UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.author SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.author {
            writeln!(&mut out, "upf.author {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.author UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.date SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.date {
            writeln!(&mut out, "upf.date {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.date UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.comment SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.comment {
            writeln!(&mut out, "upf.comment {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.comment UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.psd SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.psd {
            writeln!(&mut out, "upf.psd {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.psd UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.typ SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.typ {
            writeln!(&mut out, "upf.typ {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.typ UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.rel SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.rel {
            writeln!(&mut out, "upf.rel {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.rel UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.tvanp SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.tvanp {
            writeln!(&mut out, "upf.tvanp {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.tvanp UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.tcoulombp SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.tcoulombp {
            writeln!(&mut out, "upf.tcoulombp {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.tcoulombp UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.nlcc SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.nlcc {
            writeln!(&mut out, "upf.nlcc {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.nlcc UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.is_gth SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.is_gth {
            writeln!(&mut out, "upf.is_gth {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.is_gth UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.is_multiproj SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.is_multiproj {
            writeln!(
                &mut out,
                "upf.is_multiproj {}",
                if *value { "T" } else { "F" }
            )
            .unwrap();
        } else {
            writeln!(&mut out, "upf.is_multiproj UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.with_metagga_info SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.with_metagga_info {
            writeln!(
                &mut out,
                "upf.with_metagga_info {}",
                if *value { "T" } else { "F" }
            )
            .unwrap();
        } else {
            writeln!(&mut out, "upf.with_metagga_info UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.dft SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.dft {
            writeln!(&mut out, "upf.dft {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.dft UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.zp SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.zp {
            if value.is_nan() {
                writeln!(&mut out, "upf.zp NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.zp {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.zp UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.etotps SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.etotps {
            if value.is_nan() {
                writeln!(&mut out, "upf.etotps NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.etotps {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.etotps UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.ecutwfc SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.ecutwfc {
            if value.is_nan() {
                writeln!(&mut out, "upf.ecutwfc NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.ecutwfc {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.ecutwfc UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.ecutrho SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.ecutrho {
            if value.is_nan() {
                writeln!(&mut out, "upf.ecutrho NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.ecutrho {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.ecutrho UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.nv SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.nv {
            writeln!(&mut out, "upf.nv {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.nv UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.lmax SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.lmax {
            writeln!(&mut out, "upf.lmax {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.lmax UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.lmax_rho SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.lmax_rho {
            writeln!(&mut out, "upf.lmax_rho {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.lmax_rho UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.vnl {
        writeln!(&mut out, "upf.vnl A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "vnl",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.vnl U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.nwfc SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.nwfc {
            writeln!(&mut out, "upf.nwfc {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.nwfc UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.nbeta SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.nbeta {
            writeln!(&mut out, "upf.nbeta {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.nbeta UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.kbeta {
        writeln!(&mut out, "upf.kbeta A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "kbeta",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{value}").unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.kbeta U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.kkbeta SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.kkbeta {
            writeln!(&mut out, "upf.kkbeta {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.kkbeta UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.lll {
        writeln!(&mut out, "upf.lll A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "lll",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{value}").unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.lll U").unwrap();
    }
    if let Some(a) = &upf.beta {
        writeln!(&mut out, "upf.beta A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "beta",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.beta U").unwrap();
    }
    if let Some(a) = &upf.els {
        writeln!(&mut out, "upf.els A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "els",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{}", hex(value.as_bytes())).unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.els U").unwrap();
    }
    if let Some(a) = &upf.els_beta {
        writeln!(&mut out, "upf.els_beta A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "els_beta",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{}", hex(value.as_bytes())).unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.els_beta U").unwrap();
    }
    if let Some(a) = &upf.nchi {
        writeln!(&mut out, "upf.nchi A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "nchi",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{value}").unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.nchi U").unwrap();
    }
    if let Some(a) = &upf.lchi {
        writeln!(&mut out, "upf.lchi A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "lchi",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{value}").unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.lchi U").unwrap();
    }
    if let Some(a) = &upf.oc {
        writeln!(&mut out, "upf.oc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "oc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.oc U").unwrap();
    }
    if let Some(a) = &upf.epseu {
        writeln!(&mut out, "upf.epseu A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "epseu",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.epseu U").unwrap();
    }
    if let Some(a) = &upf.rcut_chi {
        writeln!(&mut out, "upf.rcut_chi A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rcut_chi",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rcut_chi U").unwrap();
    }
    if let Some(a) = &upf.rcutus_chi {
        writeln!(&mut out, "upf.rcutus_chi A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rcutus_chi",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rcutus_chi U").unwrap();
    }
    if let Some(a) = &upf.chi {
        writeln!(&mut out, "upf.chi A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "chi",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.chi U").unwrap();
    }
    if let Some(a) = &upf.rho_at {
        writeln!(&mut out, "upf.rho_at A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rho_at",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rho_at U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.mesh SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.mesh {
            writeln!(&mut out, "upf.mesh {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.mesh UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.xmin SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.xmin {
            if value.is_nan() {
                writeln!(&mut out, "upf.xmin NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.xmin {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.xmin UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.rmax SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.rmax {
            if value.is_nan() {
                writeln!(&mut out, "upf.rmax NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.rmax {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.rmax UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.zmesh SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.zmesh {
            if value.is_nan() {
                writeln!(&mut out, "upf.zmesh NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.zmesh {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.zmesh UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.dx SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.dx {
            if value.is_nan() {
                writeln!(&mut out, "upf.dx NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.dx {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.dx UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.r {
        writeln!(&mut out, "upf.r A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "r",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.r U").unwrap();
    }
    if let Some(a) = &upf.rab {
        writeln!(&mut out, "upf.rab A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rab",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rab U").unwrap();
    }
    if let Some(a) = &upf.rho_atc {
        writeln!(&mut out, "upf.rho_atc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rho_atc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rho_atc U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.lloc SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.lloc {
            writeln!(&mut out, "upf.lloc {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.lloc UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.rcloc SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.rcloc {
            if value.is_nan() {
                writeln!(&mut out, "upf.rcloc NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.rcloc {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.rcloc UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.vloc {
        writeln!(&mut out, "upf.vloc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "vloc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.vloc U").unwrap();
    }
    if let Some(a) = &upf.dion {
        writeln!(&mut out, "upf.dion A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "dion",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.dion U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.q_with_l SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.q_with_l {
            writeln!(&mut out, "upf.q_with_l {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.q_with_l UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.nqf SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.nqf {
            writeln!(&mut out, "upf.nqf {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.nqf UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.nqlc SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.nqlc {
            writeln!(&mut out, "upf.nqlc {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.nqlc UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.qqq_eps SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.qqq_eps {
            if value.is_nan() {
                writeln!(&mut out, "upf.qqq_eps NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.qqq_eps {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.qqq_eps UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.rinner {
        writeln!(&mut out, "upf.rinner A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rinner",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rinner U").unwrap();
    }
    if let Some(a) = &upf.qqq {
        writeln!(&mut out, "upf.qqq A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "qqq",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.qqq U").unwrap();
    }
    if let Some(a) = &upf.qfunc {
        writeln!(&mut out, "upf.qfunc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "qfunc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.qfunc U").unwrap();
    }
    if let Some(a) = &upf.qfuncl {
        writeln!(&mut out, "upf.qfuncl A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "qfuncl",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.qfuncl U").unwrap();
    }
    if let Some(a) = &upf.qfcoef {
        writeln!(&mut out, "upf.qfcoef A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "qfcoef",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.qfcoef U").unwrap();
    }
    if let Some(a) = &upf.tau_core {
        writeln!(&mut out, "upf.tau_core A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "tau_core",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.tau_core U").unwrap();
    }
    if let Some(a) = &upf.tau_atom {
        writeln!(&mut out, "upf.tau_atom A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "tau_atom",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.tau_atom U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.has_wfc SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.has_wfc {
            writeln!(&mut out, "upf.has_wfc {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.has_wfc UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.aewfc {
        writeln!(&mut out, "upf.aewfc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "aewfc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.aewfc U").unwrap();
    }
    if let Some(a) = &upf.pswfc {
        writeln!(&mut out, "upf.pswfc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "pswfc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.pswfc U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.has_so SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.has_so {
            writeln!(&mut out, "upf.has_so {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.has_so UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.rcut {
        writeln!(&mut out, "upf.rcut A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rcut",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rcut U").unwrap();
    }
    if let Some(a) = &upf.rcutus {
        writeln!(&mut out, "upf.rcutus A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "rcutus",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.rcutus U").unwrap();
    }
    if let Some(a) = &upf.jchi {
        writeln!(&mut out, "upf.jchi A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "jchi",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.jchi U").unwrap();
    }
    if let Some(a) = &upf.jjj {
        writeln!(&mut out, "upf.jjj A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "jjj",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.jjj U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.paw_data_format SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.paw_data_format {
            writeln!(&mut out, "upf.paw_data_format {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.paw_data_format UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.tpawp SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.tpawp {
            writeln!(&mut out, "upf.tpawp {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.tpawp UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.has_gipaw SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.has_gipaw {
            writeln!(&mut out, "upf.has_gipaw {}", if *value { "T" } else { "F" }).unwrap();
        } else {
            writeln!(&mut out, "upf.has_gipaw UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.paw_as_gipaw SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.paw_as_gipaw {
            writeln!(
                &mut out,
                "upf.paw_as_gipaw {}",
                if *value { "T" } else { "F" }
            )
            .unwrap();
        } else {
            writeln!(&mut out, "upf.paw_as_gipaw UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.gipaw_data_format SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.gipaw_data_format {
            writeln!(&mut out, "upf.gipaw_data_format {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.gipaw_data_format UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(
            &mut out,
            "upf.gipaw_ncore_orbitals SKIP error-output-policy"
        )
        .unwrap();
    } else {
        if let Some(value) = &upf.gipaw_ncore_orbitals {
            writeln!(&mut out, "upf.gipaw_ncore_orbitals {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.gipaw_ncore_orbitals UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.gipaw_core_orbital_n {
        writeln!(&mut out, "upf.gipaw_core_orbital_n A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_core_orbital_n",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_core_orbital_n U").unwrap();
    }
    if let Some(a) = &upf.gipaw_core_orbital_l {
        writeln!(&mut out, "upf.gipaw_core_orbital_l A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_core_orbital_l",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_core_orbital_l U").unwrap();
    }
    if let Some(a) = &upf.gipaw_core_orbital_el {
        writeln!(&mut out, "upf.gipaw_core_orbital_el A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_core_orbital_el",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{}", hex(value.as_bytes())).unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_core_orbital_el U").unwrap();
    }
    if let Some(a) = &upf.gipaw_core_orbital {
        writeln!(&mut out, "upf.gipaw_core_orbital A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_core_orbital",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_core_orbital U").unwrap();
    }
    if let Some(a) = &upf.gipaw_vlocal_ae {
        writeln!(&mut out, "upf.gipaw_vlocal_ae A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_vlocal_ae",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_vlocal_ae U").unwrap();
    }
    if let Some(a) = &upf.gipaw_vlocal_ps {
        writeln!(&mut out, "upf.gipaw_vlocal_ps A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_vlocal_ps",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_vlocal_ps U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.gipaw_wfs_nchannels SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.gipaw_wfs_nchannels {
            writeln!(&mut out, "upf.gipaw_wfs_nchannels {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.gipaw_wfs_nchannels UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.gipaw_wfs_el {
        writeln!(&mut out, "upf.gipaw_wfs_el A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_wfs_el",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{}", hex(value.as_bytes())).unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_wfs_el U").unwrap();
    }
    if let Some(a) = &upf.gipaw_wfs_ll {
        writeln!(&mut out, "upf.gipaw_wfs_ll A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_wfs_ll",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                writeln!(&mut out, "{value}").unwrap();
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_wfs_ll U").unwrap();
    }
    if let Some(a) = &upf.gipaw_wfs_ae {
        writeln!(&mut out, "upf.gipaw_wfs_ae A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_wfs_ae",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_wfs_ae U").unwrap();
    }
    if let Some(a) = &upf.gipaw_wfs_rcut {
        writeln!(&mut out, "upf.gipaw_wfs_rcut A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_wfs_rcut",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_wfs_rcut U").unwrap();
    }
    if let Some(a) = &upf.gipaw_wfs_rcutus {
        writeln!(&mut out, "upf.gipaw_wfs_rcutus A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_wfs_rcutus",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_wfs_rcutus U").unwrap();
    }
    if let Some(a) = &upf.gipaw_wfs_ps {
        writeln!(&mut out, "upf.gipaw_wfs_ps A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "gipaw_wfs_ps",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.gipaw_wfs_ps U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.md5_cksum SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.MD5_cksum {
            writeln!(&mut out, "upf.md5_cksum {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.md5_cksum UNDEFINED").unwrap();
        }
    }
    if let Some(a) = &upf.paw.ae_rho_atc {
        writeln!(&mut out, "upf.paw.ae_rho_atc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "ae_rho_atc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.ae_rho_atc U").unwrap();
    }
    if let Some(a) = &upf.paw.pfunc {
        writeln!(&mut out, "upf.paw.pfunc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "pfunc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.pfunc U").unwrap();
    }
    if let Some(a) = &upf.paw.pfunc_rel {
        writeln!(&mut out, "upf.paw.pfunc_rel A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "pfunc_rel",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.pfunc_rel U").unwrap();
    }
    if let Some(a) = &upf.paw.ptfunc {
        writeln!(&mut out, "upf.paw.ptfunc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "ptfunc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.ptfunc U").unwrap();
    }
    if let Some(a) = &upf.paw.aewfc_rel {
        writeln!(&mut out, "upf.paw.aewfc_rel A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "aewfc_rel",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.aewfc_rel U").unwrap();
    }
    if let Some(a) = &upf.paw.ae_vloc {
        writeln!(&mut out, "upf.paw.ae_vloc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "ae_vloc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.ae_vloc U").unwrap();
    }
    if let Some(a) = &upf.paw.oc {
        writeln!(&mut out, "upf.paw.oc A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "oc",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.oc U").unwrap();
    }
    if let Some(a) = &upf.paw.augmom {
        writeln!(&mut out, "upf.paw.augmom A").unwrap();
        for x in a.shape() {
            writeln!(&mut out, "{x}").unwrap();
        }
        for x in a.lower_bounds() {
            writeln!(&mut out, "{x}").unwrap();
        }
        if let Some(reason) = policy(
            upf,
            "augmom",
            ierr,
            legacy,
            skip_qfuncl,
            ncpp,
            psml,
            uspp_version,
        ) {
            writeln!(&mut out, "SKIP {reason}").unwrap();
        } else {
            for (value, defined) in a.data().iter().zip(a.defined()) {
                if !defined {
                    writeln!(&mut out, "UNDEFINED").unwrap();
                    continue;
                }
                if value.is_nan() {
                    writeln!(&mut out, "NAN").unwrap();
                } else {
                    writeln!(&mut out, "{:016X}", value.to_bits()).unwrap();
                }
            }
        }
    } else {
        writeln!(&mut out, "upf.paw.augmom U").unwrap();
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.paw.raug SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.paw.raug {
            if value.is_nan() {
                writeln!(&mut out, "upf.paw.raug NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.paw.raug {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.paw.raug UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.paw.iraug SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.paw.iraug {
            writeln!(&mut out, "upf.paw.iraug {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.paw.iraug UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.paw.lmax_aug SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.paw.lmax_aug {
            writeln!(&mut out, "upf.paw.lmax_aug {value}").unwrap();
        } else {
            writeln!(&mut out, "upf.paw.lmax_aug UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.paw.core_energy SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.paw.core_energy {
            if value.is_nan() {
                writeln!(&mut out, "upf.paw.core_energy NAN").unwrap();
            } else {
                writeln!(&mut out, "upf.paw.core_energy {:016X}", value.to_bits()).unwrap();
            }
        } else {
            writeln!(&mut out, "upf.paw.core_energy UNDEFINED").unwrap();
        }
    }
    if ierr != 0 && (legacy || ierr != -2) {
        writeln!(&mut out, "upf.paw.augshape SKIP error-output-policy").unwrap();
    } else {
        if let Some(value) = &upf.paw.augshape {
            writeln!(&mut out, "upf.paw.augshape {}", hex(value.as_bytes())).unwrap();
        } else {
            writeln!(&mut out, "upf.paw.augshape UNDEFINED").unwrap();
        }
    }
    out
}
