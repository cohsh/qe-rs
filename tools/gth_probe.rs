//! Separate-process public-interface oracle protocol for the unchanged GTH module.
use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::m_gth::{GthError, GthState};
use qe_rs::upf::pseudo_types::pseudo_upf;
use std::io::{self, BufRead, Write};
fn real(o: &mut impl Write, v: f64) -> io::Result<()> {
    if v.is_nan() {
        writeln!(o, "NAN")
    } else {
        writeln!(o, "{:016X}", v.to_bits())
    }
}
fn character<const N: usize>(
    o: &mut impl Write,
    name: &str,
    v: Option<FChar<N>>,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(o, "{name}")?;
    for b in v.ok_or("undefined CHARACTER")?.as_bytes() {
        write!(o, "{b:02X}")?;
    }
    writeln!(o)?;
    Ok(())
}
fn array_real<const R: usize>(
    o: &mut impl Write,
    name: &str,
    a: &Option<FArray<f64, R>>,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(o, "{name}")?;
    if let Some(a) = a {
        writeln!(o, "A")?;
        for d in a.shape() {
            writeln!(o, "{d}")?;
        }
        for d in a.lower_bounds() {
            writeln!(o, "{d}")?;
        }
        for (v, d) in a.data().iter().zip(a.defined()) {
            if *d {
                real(o, *v)?
            } else {
                writeln!(o, "UNDEFINED")?
            }
        }
    } else {
        writeln!(o, "U")?;
    }
    Ok(())
}
fn array_int(
    o: &mut impl Write,
    name: &str,
    a: &Option<FArray<i32, 1>>,
) -> Result<(), Box<dyn std::error::Error>> {
    writeln!(o, "{name}")?;
    if let Some(a) = a {
        writeln!(o, "A\n{}\n{}", a.shape()[0], a.lower_bounds()[0])?;
        for (v, d) in a.data().iter().zip(a.defined()) {
            if *d {
                writeln!(o, "{v}")?
            } else {
                writeln!(o, "UNDEFINED")?
            }
        }
    } else {
        writeln!(o, "U")?;
    }
    Ok(())
}
fn dump(o: &mut impl Write, p: &pseudo_upf) -> Result<(), Box<dyn std::error::Error>> {
    character(o, "generated", p.generated)?;
    character(o, "author", p.author)?;
    character(o, "comment", p.comment)?;
    character(o, "psd", p.psd)?;
    character(o, "typ", p.typ)?;
    character(o, "rel", p.rel)?;
    character(o, "dft", p.dft)?;
    character(o, "nv", p.nv)?;
    writeln!(o, "lmax\n{}", p.lmax.ok_or("undefined lmax")?)?;
    writeln!(o, "lmax_rho\n{}", p.lmax_rho.ok_or("undefined lmax_rho")?)?;
    writeln!(o, "nwfc\n{}", p.nwfc.ok_or("undefined nwfc")?)?;
    writeln!(o, "nbeta\n{}", p.nbeta.ok_or("undefined nbeta")?)?;
    writeln!(o, "kkbeta\n{}", p.kkbeta.ok_or("undefined kkbeta")?)?;
    writeln!(o, "mesh\n{}", p.mesh.ok_or("undefined mesh")?)?;
    writeln!(o, "lloc\n{}", p.lloc.ok_or("undefined lloc")?)?;
    writeln!(o, "nqf\n{}", p.nqf.ok_or("undefined nqf")?)?;
    writeln!(o, "nqlc\n{}", p.nqlc.ok_or("undefined nqlc")?)?;
    writeln!(
        o,
        "paw_data_format\n{}",
        p.paw_data_format.ok_or("undefined paw_data_format")?
    )?;
    writeln!(
        o,
        "gipaw_data_format\n{}",
        p.gipaw_data_format.ok_or("undefined gipaw_data_format")?
    )?;
    writeln!(
        o,
        "gipaw_ncore_orbitals\n{}",
        p.gipaw_ncore_orbitals
            .ok_or("undefined gipaw_ncore_orbitals")?
    )?;
    writeln!(
        o,
        "gipaw_wfs_nchannels\n{}",
        p.gipaw_wfs_nchannels
            .ok_or("undefined gipaw_wfs_nchannels")?
    )?;
    writeln!(o, "zp")?;
    real(o, p.zp.ok_or("undefined zp")?)?;
    writeln!(o, "etotps")?;
    real(o, p.etotps.ok_or("undefined etotps")?)?;
    writeln!(o, "ecutwfc")?;
    real(o, p.ecutwfc.ok_or("undefined ecutwfc")?)?;
    writeln!(o, "ecutrho")?;
    real(o, p.ecutrho.ok_or("undefined ecutrho")?)?;
    writeln!(o, "xmin")?;
    real(o, p.xmin.ok_or("undefined xmin")?)?;
    writeln!(o, "rmax")?;
    real(o, p.rmax.ok_or("undefined rmax")?)?;
    writeln!(o, "zmesh")?;
    real(o, p.zmesh.ok_or("undefined zmesh")?)?;
    writeln!(o, "dx")?;
    real(o, p.dx.ok_or("undefined dx")?)?;
    writeln!(o, "rcloc")?;
    real(o, p.rcloc.ok_or("undefined rcloc")?)?;
    writeln!(o, "qqq_eps")?;
    real(o, p.qqq_eps.ok_or("undefined qqq_eps")?)?;
    writeln!(o, "tvanp\n{}", i32::from(p.tvanp.ok_or("undefined tvanp")?))?;
    writeln!(
        o,
        "tcoulombp\n{}",
        i32::from(p.tcoulombp.ok_or("undefined tcoulombp")?)
    )?;
    writeln!(o, "nlcc\n{}", i32::from(p.nlcc.ok_or("undefined nlcc")?))?;
    writeln!(
        o,
        "has_so\n{}",
        i32::from(p.has_so.ok_or("undefined has_so")?)
    )?;
    writeln!(
        o,
        "is_gth\n{}",
        i32::from(p.is_gth.ok_or("undefined is_gth")?)
    )?;
    writeln!(
        o,
        "is_multiproj\n{}",
        i32::from(p.is_multiproj.ok_or("undefined is_multiproj")?)
    )?;
    writeln!(
        o,
        "with_metagga_info\n{}",
        i32::from(p.with_metagga_info.ok_or("undefined with_metagga_info")?)
    )?;
    writeln!(
        o,
        "q_with_l\n{}",
        i32::from(p.q_with_l.ok_or("undefined q_with_l")?)
    )?;
    writeln!(
        o,
        "has_wfc\n{}",
        i32::from(p.has_wfc.ok_or("undefined has_wfc")?)
    )?;
    writeln!(o, "tpawp\n{}", i32::from(p.tpawp.ok_or("undefined tpawp")?))?;
    writeln!(
        o,
        "has_gipaw\n{}",
        i32::from(p.has_gipaw.ok_or("undefined has_gipaw")?)
    )?;
    writeln!(
        o,
        "paw_as_gipaw\n{}",
        i32::from(p.paw_as_gipaw.ok_or("undefined paw_as_gipaw")?)
    )?;
    array_int(o, "lchi", &p.lchi)?;
    array_int(o, "lll", &p.lll)?;
    array_int(o, "kbeta", &p.kbeta)?;
    array_real(o, "r", &p.r)?;
    array_real(o, "rab", &p.rab)?;
    array_real(o, "rho_at", &p.rho_at)?;
    array_real(o, "rho_atc", &p.rho_atc)?;
    array_real(o, "rcut", &p.rcut)?;
    array_real(o, "rcutus", &p.rcutus)?;
    array_real(o, "dion", &p.dion)?;
    writeln!(o, "els_beta")?;
    if let Some(a) = &p.els_beta {
        writeln!(o, "A\n{}\n{}", a.shape()[0], a.lower_bounds()[0])?;
        for (v, d) in a.data().iter().zip(a.defined()) {
            if *d {
                for b in v.as_bytes() {
                    write!(o, "{b:02X}")?;
                }
                writeln!(o)?;
            } else {
                writeln!(o, "UNDEFINED")?;
            }
        }
    } else {
        writeln!(o, "U")?;
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let mut out = io::stdout().lock();
    let mut state = GthState::default();
    let mut seq = 0;
    while let Some(header) = lines.next() {
        let header = header?;
        let w: Vec<_> = header.split_whitespace().collect();
        if w.is_empty() {
            continue;
        }
        let op: i32 = w[0].parse()?;
        seq += 1;
        let result: Result<(), GthError> = if op == 1 {
            let np: i32 = w[1].parse()?;
            let file: i32 = w[2].parse()?;
            let path = format!("p{file}.gth");
            let bytes = std::fs::read(path).ok();
            let mut p = pseudo_upf::default();
            let r = state.readgth(bytes.as_deref(), np, &mut p);
            out.write_all(&std::mem::take(&mut state.stdout))?;
            match r {
                Ok(ierr) => {
                    writeln!(out, "@@BEGIN {seq} READ {ierr}")?;
                    if ierr == 0 {
                        dump(&mut out, &p)?;
                    }
                    writeln!(out, "@@END {seq}")?;
                    Ok(())
                }
                Err(e) => Err(e),
            }
        } else if op == 6 {
            let r = state.deallocate_gth(w[1] == "1");
            if r.is_ok() {
                writeln!(out, "@@BEGIN {seq} DEALLOC\n@@END {seq}")?;
            }
            r
        } else {
            if w.len() != 10 {
                return Err(
                    "numeric header: op itype ibeta n actual out omega tpiba zion reserved".into(),
                );
            }
            let itype: i32 = w[1].parse()?;
            let ibeta: i32 = w[2].parse()?;
            let n: i32 = w[3].parse()?;
            let actual: usize = w[4].parse()?;
            let output: usize = w[5].parse()?;
            let f = |s: &str| -> Result<f64, std::num::ParseIntError> {
                Ok(f64::from_bits(u64::from_str_radix(s, 16)?))
            };
            let omega = f(w[6])?;
            let tpiba = f(w[7])?;
            let zion = f(w[8])?;
            let data = lines.next().ok_or("missing input HEX")??;
            let q: Vec<f64> = data
                .split_whitespace()
                .filter(|s| *s != "-")
                .map(f)
                .collect::<Result<_, _>>()?;
            if q.len() != actual {
                return Err("input extent mismatch".into());
            }
            let q = FArray::from_vec([actual], [1], q)?;
            let mut v = FArray::from_vec(
                [output],
                [1],
                vec![f64::from_bits(0x7ff8123456789abc); output],
            )?;
            let r = match op {
                2 => state.mk_ffnl_gth(itype, ibeta, n, omega, &q, &mut v),
                3 => state.mk_dffnl_gth(itype, ibeta, n, omega, tpiba, &q, &mut v),
                4 => state.vloc_gth(itype, zion, tpiba, n, &q, omega, &mut v),
                5 => state.dvloc_gth(itype, zion, tpiba, n, &q, omega, &mut v),
                _ => return Err("unknown operation".into()),
            };
            if r.is_ok() {
                writeln!(out, "@@BEGIN {seq} VECTOR")?;
                array_real(&mut out, "result", &Some(v))?;
                writeln!(out, "@@END {seq}")?;
            }
            r
        };
        if let Err(e) = result {
            if let GthError::FortranStop(stop) = &e {
                out.write_all(&stop.stdout)?;
                out.flush()?;
                eprintln!("STOP 1");
                std::process::exit(1);
            }
            writeln!(out, "@@SAFE {e:?}")?;
            out.flush()?;
            return Err(e.into());
        }
    }
    Ok(())
}
