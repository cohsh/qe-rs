//! QE 7.6 PHonon/PH/write_eigenvectors.f90, Copyright (C) 2012 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! Frequencies and displacements in readable form and in the formats of
//! molden and XCrySDen. The squared frequencies w2(3*nat) are in Ry^2 and
//! the displacement patterns are the columns of z(3*nat,3*nat).

use super::geometry::Cartesian;
use super::io_dyn_mat::DynMatHeader;
use crate::constants::{AMU_RY, BOHR_RADIUS_ANGS, RY_TO_CMM1, RY_TO_THZ};
use crate::fortran::format::Format;
use crate::fortran::formatted_write::formatted;
use crate::fortran::stream::{Result, record};
use crate::fortran::{Complex64 as Z, FChar};
use crate::precision::{complex_quotient, complex_real_product, square};
use crate::upf::read_ps::filename_path;
use std::fs::File;
use std::io::{BufWriter, Write};

/// The square root of a squared frequency with the sign of the square.
pub(super) fn frequency(w2: f64) -> f64 {
    let freq = w2.abs().sqrt();
    if w2 < 0.0 { -freq } else { freq }
}

/// The norm of one displacement pattern.
fn norm(z: &[Z]) -> f64 {
    let mut znorm: f64 = 0.0;
    for z in z {
        znorm += square(z.re.hypot(z.im));
    }
    znorm.sqrt()
}

/// Real displacements at the zone center and their moduli elsewhere.
fn normalized(z: &[Z], gamma: bool, znorm: f64) -> Vec<f64> {
    z.iter()
        .map(|z| {
            let part = if gamma { z.re } else { z.re.hypot(z.im) };
            part / znorm
        })
        .collect()
}

fn modes(q: &Cartesian, format: &[u8], w2: &[f64], z: &[Z], iout: &mut impl Write) -> Result<()> {
    let rule = "*".repeat(74);
    writeln!(iout, "     diagonalizing the dynamical matrix ...\n")?;
    record(iout, &Format::parse(format)?, q)?;
    writeln!(iout, " {rule}")?;
    let displacement = Format::parse(b"(1x,'(',3(f10.6,1x,f10.6,3x),')')")?;
    for (i, (&w2, z)) in (1..).zip(w2.iter().zip(z.chunks_exact(w2.len()))) {
        let freq = frequency(w2);
        let values = [freq * RY_TO_THZ, freq * RY_TO_CMM1];
        let format = "(5x,'freq (',i5,') =',f15.6,' [THz] =',f15.6,' [cm-1]')";
        iout.write_all(formatted(format, &[i], &values).as_bytes())?;
        for z in z.chunks_exact(3) {
            let parts: Vec<_> = z.iter().flat_map(|z| [z.re, z.im]).collect();
            record(iout, &displacement, &parts)?;
        }
    }
    writeln!(iout, " {rule}")?;
    Ok(())
}

/// Write the frequencies and the eigenvectors of the dynamical matrix. The
/// masses amass of the species are in atomic mass units.
pub fn write_eigenvectors(
    amass: &[f64],
    ityp: &[usize],
    q: &Cartesian,
    w2: &[f64],
    z: &[Z],
    iout: &mut impl Write,
) -> Result<()> {
    let mass = |index: usize| amass[ityp[index % w2.len() / 3]];
    let z_: Vec<_> = z
        .iter()
        .enumerate()
        .map(|(index, &z)| complex_real_product(z, (AMU_RY * mass(index)).sqrt()))
        .collect();
    modes(q, b"(1x,'q = ',3f12.4)", w2, &z_, iout)
}

/// Write the frequencies and the normalized displacements.
pub fn writemodes(q: &Cartesian, w2: &[f64], z: &[Z], iout: &mut impl Write) -> Result<()> {
    let z_: Vec<_> = z
        .chunks_exact(w2.len())
        .flat_map(|z| {
            let znorm = Z::from_real(norm(z));
            z.iter().map(move |&z| complex_quotient(z, znorm))
        })
        .collect();
    modes(q, b"(1x,'q = ',3f15.8)", w2, &z_, iout)
}

/// Create an output file or replace the existing one.
pub(super) fn open(name: &[u8]) -> Result<BufWriter<File>> {
    Ok(BufWriter::new(File::create(filename_path(name)?)?))
}

/// Open an output file unless its name is blank. The original passes the
/// names of the next two files as 50 characters and drops the rest.
fn open_named(name: &str) -> Result<Option<BufWriter<File>>> {
    let name = FChar::<50>::from(name);
    let name = name.trimmed_bytes();
    if name.is_empty() {
        return Ok(None);
    }
    Ok(Some(open(name)?))
}

/// Write the modes for molden. An imaginary frequency is written as zero.
pub fn writemolden(
    flmol: &str,
    gamma: bool,
    crystal: &DynMatHeader,
    w2: &[f64],
    z: &[Z],
) -> Result<()> {
    let Some(mut iout) = open_named(flmol)? else {
        return Ok(());
    };
    molden(gamma, crystal, w2, z, &mut iout)?;
    Ok(iout.flush()?)
}

fn molden(
    gamma: bool,
    crystal: &DynMatHeader,
    w2: &[f64],
    z: &[Z],
    iout: &mut impl Write,
) -> Result<()> {
    let a0 = crystal.celldm[0];
    iout.write_all(b"[Molden Format]\n[FREQ]\n")?;
    let format = Format::parse(b"(f8.2)")?;
    for &w2 in w2 {
        let freq = frequency(w2).max(0.0) * RY_TO_CMM1;
        record(iout, &format, &[freq])?;
    }
    iout.write_all(b"[FR-COORD]\n")?;
    let format = Format::parse(b"(1x,3f15.5)")?;
    for (&ityp, tau) in crystal.ityp.iter().zip(&crystal.tau) {
        write!(iout, "{:<6.6}", crystal.atm[ityp])?;
        record(iout, &format, &tau.map(|tau| a0 * tau))?;
    }
    iout.write_all(b"[FR-NORM-COORD]\n")?;
    let format = Format::parse(b"(3f10.5)")?;
    for (i, z) in (1..).zip(z.chunks_exact(w2.len())) {
        iout.write_all(formatted("(' vibration',i6)", &[i], &[]).as_bytes())?;
        let znorm = norm(z);
        for z in z.chunks_exact(3) {
            record(iout, &format, &normalized(z, gamma, znorm))?;
        }
    }
    Ok(())
}

/// Write the modes as an animated XCrySDen structure.
pub fn writexsf(xsffile: &str, gamma: bool, crystal: &DynMatHeader, z: &[Z]) -> Result<()> {
    let Some(mut iout) = open_named(xsffile)? else {
        return Ok(());
    };
    xsf(gamma, crystal, z, &mut iout)?;
    Ok(iout.flush()?)
}

fn xsf(gamma: bool, crystal: &DynMatHeader, z: &[Z], iout: &mut impl Write) -> Result<()> {
    let (a0, nat) = (crystal.celldm[0], i32::try_from(crystal.nat)?);
    let format = "('ANIMSTEPS ',i4,/,'CRYSTAL',/,'PRIMVEC')";
    iout.write_all(formatted(format, &[3 * nat], &[]).as_bytes())?;
    let at = crystal.at.map(|at| at.map(|at| at * a0 * BOHR_RADIUS_ANGS));
    record(
        iout,
        &Format::parse(b"(2(3F15.9/),3f15.9)")?,
        at.as_flattened(),
    )?;
    let format = Format::parse(b"(1x,6f10.5)")?;
    for (i, z) in (1..).zip(z.chunks_exact(3 * crystal.nat)) {
        let title = formatted("('PRIMCOORD ',i4,/,3x,2i4)", &[i, nat, 1], &[]);
        iout.write_all(title.as_bytes())?;
        // The empirical factor makes the norm of each pattern 0.1.
        let znorm = norm(z) * 10.0;
        for ((&ityp, tau), z) in crystal.ityp.iter().zip(&crystal.tau).zip(z.chunks_exact(3)) {
            let mut values = tau.map(|tau| a0 * BOHR_RADIUS_ANGS * tau).to_vec();
            values.extend(normalized(z, gamma, znorm));
            write!(iout, "{:<6.6}", crystal.atm[ityp])?;
            record(iout, &format, &values)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One atom with modes at -200, 0 and 100 cm-1.
    fn hydrogen() -> (DynMatHeader, [f64; 3], Vec<Z>) {
        let crystal = DynMatHeader {
            ntyp: 1,
            nat: 1,
            celldm: [2.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            at: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 1.0]],
            atm: vec!["H".into()],
            amass: vec![1.0],
            tau: vec![[0.25, 0.0, -0.5]],
            ityp: vec![0],
            ..DynMatHeader::default()
        };
        let square = |freq: f64| (freq / RY_TO_CMM1).powi(2);
        let part = |re, im| Z { re, im };
        let z = vec![
            part(3.0, 0.0),
            part(0.0, 4.0),
            part(0.0, 0.0),
            part(0.0, 0.0),
            part(0.0, 0.0),
            part(2.0, 0.0),
            part(-1.0, 0.0),
            part(0.0, 0.0),
            part(0.0, 0.0),
        ];
        (crystal, [-square(200.0), 0.0, square(100.0)], z)
    }

    #[test]
    fn normalized_displacements_follow_each_frequency() {
        let (_, w2, z) = hydrogen();
        let mut output = Vec::new();
        writemodes(&[0.0, 0.0, 0.5], &w2, &z, &mut output).unwrap();
        let rule = "*".repeat(74);
        let expected = format!(
            "     diagonalizing the dynamical matrix ...\n\n\
             \x20q =      0.00000000     0.00000000     0.50000000\n {rule}\n\
             \x20    freq (    1) =      -5.995849 [THz] =    -200.000000 [cm-1]\n\
             \x20(  0.600000   0.000000     0.000000   0.800000     0.000000   0.000000   )\n\
             \x20    freq (    2) =       0.000000 [THz] =       0.000000 [cm-1]\n\
             \x20(  0.000000   0.000000     0.000000   0.000000     1.000000   0.000000   )\n\
             \x20    freq (    3) =       2.997925 [THz] =     100.000000 [cm-1]\n\
             \x20( -1.000000   0.000000     0.000000   0.000000     0.000000   0.000000   )\n\
             \x20{rule}\n"
        );
        assert_eq!(String::from_utf8(output).unwrap(), expected);
    }

    #[test]
    fn eigenvectors_are_multiplied_by_the_root_of_the_masses() {
        let (crystal, w2, mut z) = hydrogen();
        for z in &mut z {
            *z = complex_quotient(*z, Z::from_real((AMU_RY * 4.0).sqrt()));
        }
        let mut output = Vec::new();
        write_eigenvectors(&[4.0], &crystal.ityp, &[0.25; 3], &w2, &z, &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(lines[2], " q =       0.2500      0.2500      0.2500");
        assert_eq!(
            lines[5],
            " (  3.000000   0.000000     0.000000   4.000000     0.000000   0.000000   )"
        );
        assert_eq!(lines.len(), 11);
    }

    #[test]
    fn molden_receives_zero_for_an_imaginary_frequency() {
        let (crystal, w2, z) = hydrogen();
        let mut output = Vec::new();
        molden(false, &crystal, &w2, &z, &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        assert!(output.starts_with(
            "[Molden Format]\n[FREQ]\n    0.00\n    0.00\n  100.00\n[FR-COORD]\n\
             H              0.50000        0.00000       -1.00000\n[FR-NORM-COORD]\n \
             vibration     1\n   0.60000   0.80000   0.00000\n vibration     2\n"
        ));
        assert!(output.ends_with(" vibration     3\n   1.00000   0.00000   0.00000\n"));
        // The real part keeps its sign and drops the imaginary component.
        let mut output = Vec::new();
        molden(true, &crystal, &w2, &z, &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        assert!(output.contains(" vibration     1\n   0.60000   0.00000   0.00000\n"));
        assert!(output.ends_with("  -1.00000   0.00000   0.00000\n"));
    }

    #[test]
    fn the_structure_file_holds_lengths_in_angstrom() {
        let (crystal, _, z) = hydrogen();
        let mut output = Vec::new();
        xsf(true, &crystal, &z, &mut output).unwrap();
        let output = String::from_utf8(output).unwrap();
        let lines: Vec<_> = output.lines().collect();
        assert_eq!(
            lines[..5],
            [
                "ANIMSTEPS    3",
                "CRYSTAL",
                "PRIMVEC",
                "    1.058354422    0.000000000    0.000000000",
                "    0.000000000    1.058354422    0.000000000",
            ]
        );
        assert_eq!(lines[5], "    0.000000000    0.529177211    1.058354422");
        assert_eq!(lines[6..8], ["PRIMCOORD    1", "      1   1"]);
        assert_eq!(
            lines[8],
            "H         0.26459   0.00000  -0.52918   0.06000   0.00000   0.00000"
        );
        assert_eq!(lines.len(), 15);
    }

    #[test]
    fn a_blank_name_writes_no_file() {
        let (crystal, w2, z) = hydrogen();
        writemolden("  ", true, &crystal, &w2, &z).unwrap();
        writexsf("", true, &crystal, &z).unwrap();
        let missing = "no-such-directory/modes.mold";
        assert!(writemolden(missing, true, &crystal, &w2, &z).is_err());
    }
}
