//! QE 7.6 atomic/src/write_results.f90, Copyright (C) 2004-2012 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The printed results and the files of the all-electron calculation. The
//! state n, the point i and the spin is of the original have the indices
//! n-1, i-1 and is-1. The sections of the original routine are functions
//! that return the text.

use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1_parameters::nwfx;
use super::ld1inc::{Ld1inc, points};
use super::write_files::{open_or_stop, write_wfcfile};
use crate::constants::eps6;
use crate::fortran::format::Format;
use crate::fortran::formatted_write::{formatted, list_number};
use crate::fortran::stream::{self, Result, record};
use crate::fortran::{FChar, extent};
use crate::xc::funct::Funct;
use std::io::Write;

/// Print the results and write the wavefunctions, the charge and the
/// exchange potential of an optimized potential.
pub fn write_results(ld1: &mut Ld1inc, funct: &mut Funct, output: &mut impl Write) -> Result<()> {
    let oep = funct.native_exchange()? == Some(4);
    let dft_name = FChar::<20>::from_bytes(funct.get_dft_name().as_bytes());
    let dashes = |count: usize| "-".repeat(count);
    let (left, right) = (dashes(27), dashes(28));
    writeln!(output, "     {left} All-electron run {right}\n")?;
    let title = [b"     ".as_slice(), ld1.title.as_bytes(), b"\n"].concat();
    output.write_all(&title)?;
    if ld1.rel == 1 {
        writeln!(output, "     scalar relativistic calculation")?;
    }
    if ld1.rel == 2 {
        writeln!(output, "     dirac relativistic calculation")?;
    }
    if ld1.zed != 0.0 {
        let charge = formatted("(/5x,'atomic number is',f6.2)", &[], &[ld1.zed]);
        output.write_all(charge.as_bytes())?;
    }
    output.write_all(b"     dft =")?;
    output.write_all(dft_name.trimmed_bytes())?;
    let settings = formatted(
        "('   lsd =',i1,' sic =',i1,' latt =',i1,'  beta=',f4.2,' tr2=',es7.1)",
        &[ld1.lsd, ld1.isic, ld1.latt],
        &[ld1.beta, ld1.tr2],
    );
    output.write_all(settings.as_bytes())?;
    funct.write_dft_name(output)?;
    output.write_all(units(ld1)?.as_bytes())?;
    let levels = if ld1.rel < 2 {
        eigenvalues(ld1, oep)
    } else {
        spin_orbit_eigenvalues(ld1)?
    };
    output.write_all(levels.as_bytes())?;
    //
    // eigenvalues with perturbative relativistic corrections
    //
    if ld1.relpert {
        output.write_all(corrected_eigenvalues(ld1).as_bytes())?;
    }
    if !ld1.noscf {
        output.write_all(energies(ld1).as_bytes())?;
    }
    output.write_all(overlaps(ld1)?.as_bytes())?;
    wavefunctions(ld1)?;
    if ld1.file_charge != FChar::blank() {
        charge(ld1)?;
    }
    let dashes = dashes(24);
    writeln!(output, "\n     {dashes} End of All-electron run {dashes}\n")?;
    let grid = points(&ld1.grid)?;
    for (vx, suffix) in ld1.vx.iter().zip(file_suffixes(ld1)).take(ld1.nspin) {
        savetxtv2(&format!("vx.pot{suffix}"), &grid.r, vx)?;
    }
    Ok(())
}

/// The mesh and the units.
fn units(ld1: &Ld1inc) -> Result<String> {
    let grid = points(&ld1.grid)?;
    let mesh = formatted(
        "(5x,'mesh =',i4,' r(mesh) =',f10.5,' a.u. xmin =',f6.2,' dx =',f8.5)",
        &[grid.mesh as i32],
        &[grid.r[grid.mesh - 1], grid.xmin, grid.dx],
    );
    let units = if ld1.rel == 0 && !ld1.relpert {
        let format = r#"(5x,"1 Ry = ",f12.8, " eV" )"#;
        formatted(format, &[], &[ld1.rytoev_fact])
    } else {
        let format = r#"(5x,"1 Ry = ",f12.8, " eV, c = ",f12.8 )"#;
        formatted(format, &[], &[ld1.rytoev_fact, ld1.cau_fact])
    };
    Ok(mesh + &units)
}

/// One line for the state n: the quantum numbers, perhaps with j, the label
/// and the spin, perhaps the occupation, and an energy in three units.
fn state(ld1: &Ld1inc, n: usize, jj: Option<f64>, oc: Option<f64>, e: f64) -> String {
    let energies = if ld1.verbose() {
        "f18.9,f18.9,f15.7"
    } else {
        "f15.4,f15.4,f15.4"
    };
    let mut values = vec![e, e * 0.5, e * ld1.rytoev_fact];
    let occupation = if let Some(oc) = oc {
        values.insert(0, oc);
        "'(',f5.2,')'"
    } else {
        "7x"
    };
    let values = formatted(&format!("({occupation},{energies})"), &[], &values);
    let jj = jj.map_or("     ".into(), |jj| format!("{jj:4.1} "));
    let (nn, ll, el, isw) = (ld1.nn[n], ld1.ll[n], ld1.el[n], ld1.isw[n]);
    format!("    {nn:2}{ll:2}{jj}{el}{isw:2}{values}")
}

/// The eigenvalues without spin-orbit coupling.
fn eigenvalues(ld1: &mut Ld1inc, oep: bool) -> String {
    let mut text = formatted(
        "(/5x,'n l     nl                  e(Ry) ','         e(Ha)          e(eV)')",
        &[],
        &[],
    );
    if oep {
        for n in 0..ld1.nwf {
            ld1.enl[n] -= ld1.enzero[ld1.isw[n] - 1];
        }
    }
    let rytoev_fact = ld1.rytoev_fact;
    let line = |format: &str, e: f64| formatted(format, &[], &[e, e * 0.5, e * rytoev_fact]);
    for n in 0..ld1.nwf {
        if ld1.oc[n] > -eps6 {
            text += &state(ld1, n, None, Some(ld1.oc[n]), ld1.enl[n]);
            // relativistic perturbative terms
            if ld1.verbose() && ld1.relpert && ld1.rel == 0 {
                text += &line("(18x,'-E_vel',f15.4,f15.4,f15.4)", ld1.evel[n]);
                text += &line("(18x,'-E_Dar',f15.4,f15.4,f15.4)", ld1.edar[n]);
                if ld1.ll[n] > 0 {
                    text += &line("(18x,'-E_S-O',f15.4,f15.4,f15.4)", ld1.eso[n]);
                }
            }
        }
    }
    if oep {
        for n in 0..ld1.nwf {
            ld1.enl[n] += ld1.enzero[ld1.isw[n] - 1];
        }
        text += "\n     OEP WARNING: printed eigenvalues were shifted by\n";
        for (is, &enzero) in ld1.enzero[..ld1.nspin].iter().enumerate() {
            let format = if ld1.nspin == 1 {
                String::from("(17x,'shift :',3f15.4)")
            } else {
                format!("(8x,'spin{:2}',3x,'shift :',3f15.4)", is + 1)
            };
            text += &line(&format, enzero);
        }
    }
    text
}

/// The titles of the columns for the levels with j.
const TITLES: &str = "(/5x,'n l j   nl                  e(Ry) ','         e(Ha)          e(eV)')";

/// The eigenvalues of the Dirac equation and the averages over j.
fn spin_orbit_eigenvalues(ld1: &Ld1inc) -> Result<String> {
    let mut text = formatted(TITLES, &[], &[]);
    text += "     Spin orbit split results\n";
    for n in 0..ld1.nwf {
        if ld1.oc[n] > -eps6 {
            text += &state(ld1, n, Some(ld1.jj[n]), Some(ld1.oc[n]), ld1.enl[n]);
        }
    }
    text += "     Averaged results\n";
    let mut ok = true;
    for n in 0..ld1.nwf {
        if ld1.ll[n] > 0 && ok {
            if n + 1 == nwfx {
                return Err("write_results: the last state has no other j".into());
            }
            let oc = ld1.oc[n] + ld1.oc[n + 1];
            if oc > -eps6 {
                let ll = f64::from(ld1.ll[n]);
                let ene =
                    (ld1.enl[n] * 2.0 * ll + ld1.enl[n + 1] * (2.0 * ll + 2.0)) / (4.0 * ll + 2.0);
                text += &state(ld1, n, None, Some(oc), ene);
                ok = false;
            }
        } else if ld1.ll[n] == 0 {
            if ld1.oc[n] > -eps6 {
                text += &state(ld1, n, None, Some(ld1.oc[n]), ld1.enl[n]);
                ok = true;
            }
        } else {
            ok = true;
        }
    }
    Ok(text)
}

/// The eigenvalues with the relativistic terms of the first order.
fn corrected_eigenvalues(ld1: &Ld1inc) -> String {
    let title = "relativistic eigenvalues in first order perturbation theory";
    let mut text = format!("\n     {title}\n");
    text += &formatted(TITLES, &[], &[]);
    for n in 0..ld1.nwf {
        if ld1.oc[n] > -eps6 {
            let ll = f64::from(ld1.ll[n]);
            let ene = ld1.enl[n] - ld1.evel[n] - ld1.edar[n];
            if ld1.ll[n] > 0 {
                // j = l-1/2
                let lower = ene + ld1.eso[n] * (ll + 1.0);
                text += &state(ld1, n, Some(ll - 0.5), None, lower);
                // j = l+1/2
                let upper = ene - ld1.eso[n] * ll;
                text += &state(ld1, n, Some(ll + 0.5), None, upper);
            } else {
                // j = l+1/2
                text += &state(ld1, n, Some(ll + 0.5), None, ene);
            }
        }
    }
    text
}

/// The error of the scf and the parts of the total energy. The separate
/// energies of core and valence need a calculation with iswitch > 1.
fn energies(ld1: &Ld1inc) -> String {
    // The width of the first number depends on the length of the name.
    let energy = |name: &str, width: usize, e: f64| {
        let format = format!("(5x,'{name}',f{width}.6,' Ry,',f15.6,' Ha,',f15.6,' eV')");
        formatted(&format, &[], &[e, e * 0.5, e * ld1.rytoev_fact])
    };
    let eps0 = formatted("(es8.1)", &[], &[ld1.eps0]);
    let (eps0, iter) = (eps0.trim_end(), ld1.iter);
    let mut text = format!("\n     final scf error: {eps0} reached in {iter:3} iterations\n\n");
    let print_fc = ld1.verbose() && ld1.iswitch > 1;
    let parts = &ld1.core_valence;
    if print_fc {
        let mut vstates = FChar::<60>::blank();
        for n in 0..ld1.nwf {
            if !ld1.core_state[n] {
                vstates = FChar::from(format!("{vstates}{},", ld1.el[n]).as_str());
            }
        }
        text += &format!(
            "     The valence states are: {:60}\n\n",
            vstates.to_string()
        );
        text += "     Total energy of the atom:\n\n";
    }
    text += &energy("Etot =", 15, ld1.etot);
    if ld1.lsd == 1 {
        let mut mm = 0.0;
        for n in 0..ld1.nwf {
            if ld1.oc[n] > 0.0 {
                if ld1.isw[n] == 1 {
                    mm += ld1.oc[n];
                }
                if ld1.isw[n] == 2 {
                    mm -= ld1.oc[n];
                }
            }
        }
        text += &formatted("(5x,'Total magnetization:',f8.2,' Bohr mag. ')", &[], &[mm]);
    }
    if print_fc {
        text += "\n     Kinetic energy:\n";
    }
    text += "\n";
    text += &energy("Ekin =", 15, ld1.ekin);
    if print_fc {
        text += &energy("Ekinc=", 15, parts.ekinc);
        text += &energy("Ekinv=", 15, parts.ekinv);
        text += "\n\n     Interaction between the nucleus and the electrons:\n\n";
    }
    text += &energy("Encl =", 15, ld1.encl);
    if print_fc {
        text += &energy("Enclc=", 15, parts.enclc);
        text += &energy("Enclv=", 15, parts.enclv);
        text += "\n\n     Hartree energy:\n\n";
    }
    text += &energy("Eh   =", 15, ld1.ehrt);
    if print_fc {
        text += &energy("Ehcc =", 15, parts.ehrtcc);
        text += &energy("Ehcv =", 15, parts.ehrtcv);
        text += &energy("Ehvv =", 15, parts.ehrtvv);
        text += "\n\n     Exchange and correlation energy:\n\n";
    }
    text += &energy("Exc  =", 15, ld1.ecxc);
    if print_fc {
        text += "\n";
    }
    if ld1.evxt.abs() > 0.0 {
        if ld1.verbose() {
            text += "\n     Interaction with the external potential:\n";
        }
        text += &energy("Evxt =", 15, ld1.evxt);
    }
    if print_fc {
        text += "\n     Estimated frozen-core energy from all-electron calculation:\n";
        text += "     Efc = Ekinv + Enclv + Ehvv + Ehcv + Exc\n";
        text += "     Ed = Etot - Efc\n\n";
        text += &energy("Efc  =", 15, parts.ae_fc_energy);
        text += &energy("Ed   =", 15, ld1.etot - parts.ae_fc_energy);
    }
    if ld1.isic != 0 {
        let (dhrsic, dxcsic) = (ld1.dhrsic, ld1.dxcsic);
        text += "\n     SIC information:\n";
        text += &energy("Esich=", 15, dhrsic);
        text += &energy("Esicxc=", 14, dxcsic);
        text += &energy("Esictot=", 13, dxcsic + dhrsic);
        text += "\n";
        text += &energy("tot-Exc=", 13, ld1.ecxc - dxcsic - dhrsic);
        text += &energy("int-Exc=", 13, ld1.ecxc - dhrsic);
        text += &energy("int-Eh=", 14, ld1.ehrt + dhrsic);
    }
    text
}

/// The norms of the states with averages of r, and the overlaps of those
/// with the same symmetry.
fn overlaps(ld1: &Ld1inc) -> Result<String> {
    let mut text = String::from("\n\n     normalization and overlap integrals\n\n");
    let grid = points(&ld1.grid)?;
    let mesh = grid.mesh;
    let integral = |f: &[f64], nst: i32| int_0_inf_dr(f, &ld1.grid, mesh, nst);
    let mut im = [0; nwfx];
    for i in 0..ld1.nwf {
        let mut dum = 0.0_f64;
        for m in 0..mesh {
            dum = dum.max(ld1.psi[i][0][m].abs());
            if dum == ld1.psi[i][0][m].abs() {
                im[i] = m;
            }
        }
    }

    let mut charge_large = 0.0;
    let mut charge_small = 0.0;
    let components = |i: usize, j: usize, k: usize| -> Vec<f64> {
        let (left, right) = (&ld1.psi[i][k], &ld1.psi[j][k]);
        (0..mesh).map(|m| left[m] * right[m]).collect()
    };
    for i in 0..ld1.nwf {
        for j in i..ld1.nwf {
            if ld1.ll[i] == ld1.ll[j]
                && ld1.jj[i] == ld1.jj[j]
                && ld1.isw[i] == ld1.isw[j]
                && ld1.oc[i] >= -1.0e-12
                && ld1.oc[j] >= -1.0e-12
            {
                let ll = ld1.ll[i];
                let work1 = components(i, j, 0);
                let mut work = work1.clone();
                let mut work2 = Vec::new();
                if ld1.rel >= 2 {
                    work2 = components(i, j, 1);
                    for m in 0..mesh {
                        work[m] = work1[m] + work2[m];
                    }
                }
                let sij = integral(&work, 2 * ll + 2)?;
                text += &format!("     s({}/{}) =", ld1.el[i], ld1.el[j]);
                if i == j {
                    for m in 0..mesh {
                        work[m] *= grid.r[m];
                    }
                    let ravg = integral(&work, 2 * ll + 3)?;
                    for m in 0..mesh {
                        work[m] *= grid.r[m];
                    }
                    let r2avg = integral(&work, 2 * ll + 4)?;
                    text += &formatted(
                        "(f10.6,2x,'<r> =',f9.4,2x,'<r2> =',f10.4,2x,'r(max) =',f9.4)",
                        &[],
                        &[sij, ravg, r2avg, grid.r[im[i]]],
                    );
                    if ld1.rel == 2 && ld1.verbose() {
                        let sij1 = integral(&work1, 2 * ll + 2)?;
                        let sij2 = integral(&work2, 2 * ll + 2)?;
                        text += &formatted(
                            r#"(5x,"LC norm =",f12.8," + SC norm =",f12.8," =",f12.8 )"#,
                            &[],
                            &[sij1, sij2, sij1 + sij2],
                        );
                        charge_large += ld1.oc[i] * sij1;
                        charge_small += ld1.oc[i] * sij2;
                    }
                } else {
                    text += &formatted("(f10.6)", &[], &[sij]);
                }
            }
        }
    }
    if ld1.rel == 2 && ld1.verbose() && !ld1.noscf {
        text += &formatted(
            r#"(/,5x,"LC charge =",f12.8," + SC charge =",f12.8," =",f12.8)"#,
            &[],
            &[charge_large, charge_small, charge_large + charge_small],
        );
    }
    Ok(text)
}

/// QE reuses the wavefunction suffixes for the first nspin potential files.
fn file_suffixes(ld1: &Ld1inc) -> &'static [&'static str] {
    if ld1.rel == 2 && ld1.lsmall {
        &["", ".small"]
    } else if ld1.rel < 2 && ld1.nspin == 2 {
        &[".up", ".dw"]
    } else {
        &[""]
    }
}

/// Write the last wavefunctions, beginning with the highest state. Two
/// files have the spins or, with lsmall, the components of the solutions of
/// the Dirac equation.
fn wavefunctions(ld1: &Ld1inc) -> Result<()> {
    if ld1.file_wavefunctions == FChar::blank() {
        return Ok(());
    }
    if ld1.max_out_wfc < 1 {
        // The original writes beyond its arrays.
        return Err("write_results: max_out_wfc has to be positive".into());
    }
    for (is, suffix) in file_suffixes(ld1).iter().enumerate() {
        let file_wavefunctions = ld1.file_wavefunctions.trimmed_bytes();
        let nomefile = [file_wavefunctions, suffix.as_bytes()].concat();
        let mut elaux = Vec::new();
        let mut psiaux = Vec::new();
        for i in (0..ld1.nwf).rev() {
            let component = if ld1.rel < 2 {
                if ld1.isw[i] != is + 1 {
                    continue;
                }
                0
            } else {
                is
            };
            elaux.push(ld1.el[i]);
            psiaux.push(ld1.psi[i][component].as_slice());
            if psiaux.len() == extent(ld1.max_out_wfc) {
                break;
            }
        }
        // The name has 256 characters.
        let nomefile = FChar::<256>::from_bytes(&nomefile);
        write_wfcfile(nomefile.as_bytes(), &psiaux, &elaux, &ld1.grid)?;
    }
    Ok(())
}

/// Write the charge of the electrons, or of the two spins.
fn charge(ld1: &Ld1inc) -> Result<()> {
    let mut file = open_or_stop("write_results", "opening file", ld1.file_charge.as_bytes())?;
    let grid = points(&ld1.grid)?;
    let format = Format::parse(b"(3e20.9)")?;
    let spins = ld1.spin_channels();
    for n in 0..grid.mesh {
        let row = [grid.r[n], ld1.rho[0][n], ld1.rho[1][n]];
        record(&mut file, &format, &row[..=spins])?;
    }
    Ok(file.flush()?)
}

/// Saves a x,y array into a textfile.
fn savetxtv2(filename: &str, x: &[f64], y: &[f64]) -> Result<()> {
    let mut s = stream::open(filename.as_bytes())?;
    for (&x, &y) in x.iter().zip(y) {
        writeln!(s, "{}{}", list_number(x), list_number(y))?;
    }
    Ok(s.flush()?)
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::bare_atom;
    use super::*;
    use crate::ph::io_dyn_mat::tests::Scratch;

    /// The levels 1s and 2p of the charge 1 with the electrons of neon.
    fn atom() -> Ld1inc {
        let mut ld1 = bare_atom(1.0, &[(1, 2.0, 1), (2, 6.0, 1)]);
        (ld1.el[0], ld1.el[1]) = ("1S".into(), "2P".into());
        ld1.rytoev_fact = 13.5;
        ld1
    }

    #[test]
    fn each_level_has_a_line_with_three_units() {
        let mut ld1 = atom();
        ld1.enzero[0] = 0.5;
        let title = "\n     n l     nl                  e(Ry)          e(Ha)          e(eV)\n";
        let levels = "     1 0     1S 1( 2.00)        -1.0000        -0.5000       -13.5000
     2 1     2P 1( 6.00)        -0.2500        -0.1250        -3.3750\n";
        assert_eq!(eigenvalues(&mut ld1, false), format!("{title}{levels}"));
        // The levels of an optimized potential refer to its average. A
        // state without electrons is not printed.
        ld1.oc[1] = -1.0;
        let shifted = "     1 0     1S 1( 2.00)        -1.5000        -0.7500       -20.2500

     OEP WARNING: printed eigenvalues were shifted by
                 shift :         0.5000         0.2500         6.7500\n";
        assert_eq!(eigenvalues(&mut ld1, true), format!("{title}{shifted}"));
        assert_eq!(ld1.enl[0], -1.0);
        // More digits and the terms of the first order.
        (ld1.verbosity, ld1.relpert) = ("high".into(), true);
        (ld1.evel[0], ld1.edar[0]) = (0.25, -0.125);
        let level = "     1 0     1S 1( 2.00)      -1.000000000      -0.500000000    -13.5000000
                  -E_vel         0.2500         0.1250         3.3750
                  -E_Dar        -0.1250        -0.0625        -1.6875\n";
        assert_eq!(eigenvalues(&mut ld1, false), format!("{title}{level}"));
    }

    #[test]
    fn the_levels_with_j_have_weighted_averages() {
        let mut ld1 = bare_atom(1.0, &[(1, 2.0, 1), (2, 2.0, 1), (2, 4.0, 1)]);
        ld1.el[..3].copy_from_slice(&["1S".into(), "2P".into(), "2P".into()]);
        ld1.jj[..3].copy_from_slice(&[0.5, 0.5, 1.5]);
        ld1.rytoev_fact = 10.0;
        (ld1.enl[1], ld1.enl[2]) = (-1.0, -0.7);
        let title = "\n     n l j   nl                  e(Ry)          e(Ha)          e(eV)\n";
        let split = "     Spin orbit split results
     1 0 0.5 1S 1( 2.00)        -1.0000        -0.5000       -10.0000
     2 1 0.5 2P 1( 2.00)        -1.0000        -0.5000       -10.0000
     2 1 1.5 2P 1( 4.00)        -0.7000        -0.3500        -7.0000
     Averaged results
     1 0     1S 1( 2.00)        -1.0000        -0.5000       -10.0000
     2 1     2P 1( 6.00)        -0.8000        -0.4000        -8.0000\n";
        let text = spin_orbit_eigenvalues(&ld1).unwrap();
        assert_eq!(text, format!("{title}{split}"));
        // Without the Dirac equation: e - evel - edar + (l+1)*eso for
        // j = l-1/2 and e - evel - edar - l*eso for j = l+1/2.
        ld1.nwf = 2;
        (ld1.enl[0], ld1.evel[0], ld1.edar[0]) = (-1.0, 0.25, -0.125);
        (ld1.evel[1], ld1.eso[1]) = (0.5, -0.125);
        let heading = "\n     relativistic eigenvalues in first order perturbation theory\n";
        let corrected = "     1 0 0.5 1S 1               -1.1250        -0.5625       -11.2500
     2 1 0.5 2P 1               -1.7500        -0.8750       -17.5000
     2 1 1.5 2P 1               -1.3750        -0.6875       -13.7500\n";
        let text = corrected_eigenvalues(&ld1);
        assert_eq!(text, format!("{heading}{title}{corrected}"));
    }

    #[test]
    fn the_energies_have_the_names_and_widths_of_the_original() {
        let mut ld1 = atom();
        (ld1.eps0, ld1.iter, ld1.lsd, ld1.isw[1]) = (2.5e-15, 12, 1, 2);
        (ld1.etot, ld1.ekin, ld1.encl) = (-2.0, 2.0, -5.0);
        (ld1.ehrt, ld1.ecxc) = (1.5, -0.5);
        let common = "
     final scf error:  2.5E-15 reached in  12 iterations

     Etot =      -2.000000 Ry,      -1.000000 Ha,     -27.000000 eV
     Total magnetization:   -4.00 Bohr mag.\x20

     Ekin =       2.000000 Ry,       1.000000 Ha,      27.000000 eV
     Encl =      -5.000000 Ry,      -2.500000 Ha,     -67.500000 eV
     Eh   =       1.500000 Ry,       0.750000 Ha,      20.250000 eV
     Exc  =      -0.500000 Ry,      -0.250000 Ha,      -6.750000 eV\n";
        assert_eq!(energies(&ld1), common);
        (ld1.isic, ld1.dhrsic, ld1.dxcsic) = (1, -0.25, 0.125);
        ld1.evxt = 1.0;
        let further = "     Evxt =       1.000000 Ry,       0.500000 Ha,      13.500000 eV

     SIC information:
     Esich=      -0.250000 Ry,      -0.125000 Ha,      -3.375000 eV
     Esicxc=      0.125000 Ry,       0.062500 Ha,       1.687500 eV
     Esictot=    -0.125000 Ry,      -0.062500 Ha,      -1.687500 eV

     tot-Exc=    -0.375000 Ry,      -0.187500 Ha,      -5.062500 eV
     int-Exc=    -0.250000 Ry,      -0.125000 Ha,      -3.375000 eV
     int-Eh=      1.250000 Ry,       0.625000 Ha,      16.875000 eV\n";
        assert_eq!(energies(&ld1), format!("{common}{further}"));
    }

    #[test]
    fn circular_states_have_the_known_averages_of_the_radius() {
        // <r> = n(n+1/2), <r2> = n(n+1/2)(n+1)n and the maximum at n**2, here
        // at the points exp(0) and exp(-7+1048*0.008) = 3.9908 of the grid.
        let mut ld1 = atom();
        let heading = "\n\n     normalization and overlap integrals\n\n";
        let first =
            "     s(1S/1S) =  1.000000  <r> =   1.5000  <r2> =    3.0000  r(max) =   1.0000\n";
        let second =
            "     s(2P/2P) =  1.000000  <r> =   5.0000  <r2> =   30.0000  r(max) =   3.9908\n";
        assert_eq!(overlaps(&ld1).unwrap(), format!("{heading}{first}{second}"));
        // Two states with the same symmetry overlap. The small component of
        // the solutions of the Dirac equation is zero here.
        ld1.psi[1][0] = ld1.psi[0][0].clone();
        (ld1.ll[1], ld1.oc[1], ld1.rel) = (0, 0.0, 2);
        ld1.verbosity = "high".into();
        let norm = "     LC norm =  1.00000000 + SC norm =  0.00000000 =  1.00000000\n";
        let overlap = "     s(1S/2P) =  1.000000\n";
        let third = first.replace("1S", "2P");
        let sum = "\n     LC charge =  2.00000000 + SC charge =  0.00000000 =  2.00000000\n";
        let expected = [heading, first, norm, overlap, &third, norm, sum].concat();
        assert_eq!(overlaps(&ld1).unwrap(), expected);
    }

    #[test]
    fn each_spin_has_a_file_with_the_last_states() {
        let scratch = Scratch::new("write-results");
        let mut ld1 = atom();
        let name = |suffix: &str| scratch.file(&format!("a.wfc{suffix}"));
        ld1.file_wavefunctions = name("").to_str().unwrap().into();
        ld1.max_out_wfc = 1;
        wavefunctions(&ld1).unwrap();
        let header = |suffix: &str| {
            let text = std::fs::read_to_string(name(suffix)).unwrap();
            assert_eq!(text.lines().count(), 1452);
            text.lines().next().unwrap().to_string()
        };
        assert_eq!(header(""), "#            r                  2P");
        (ld1.nspin, ld1.isw[1]) = (2, 2);
        wavefunctions(&ld1).unwrap();
        assert_eq!(header(".up"), "#            r                  1S");
        assert_eq!(header(".dw"), "#            r                  2P");
        (ld1.nspin, ld1.rel, ld1.lsmall, ld1.max_out_wfc) = (1, 2, true, 7);
        wavefunctions(&ld1).unwrap();
        for suffix in ["", ".small"] {
            let labels = "#            r                  2P                  1S";
            assert_eq!(header(suffix), labels);
        }
        ld1.max_out_wfc = 0;
        assert!(wavefunctions(&ld1).is_err());
    }

    #[test]
    fn the_charge_and_the_potential_are_tables() {
        let scratch = Scratch::new("write-charge");
        let path = scratch.file("rho");
        let mut ld1 = atom();
        ld1.file_charge = path.to_str().unwrap().into();
        ld1.rho[0][0] = 0.5;
        ld1.rho[1][0] = -2.0;
        for (lsd, line) in [
            (0, "     0.911881966E-03     0.500000000E+00"),
            (
                1,
                "     0.911881966E-03     0.500000000E+00    -0.200000000E+01",
            ),
        ] {
            ld1.lsd = lsd;
            charge(&ld1).unwrap();
            let text = std::fs::read_to_string(&path).unwrap();
            assert_eq!(text.lines().next(), Some(line));
        }
        savetxtv2(path.to_str().unwrap(), &[1.0, 2.5], &[0.0, -4.0, 1.0]).unwrap();
        let table = [
            "   1.0000000000000000        0.0000000000000000     \n",
            "   2.5000000000000000       -4.0000000000000000     \n",
        ];
        assert_eq!(std::fs::read_to_string(&path).unwrap(), table.concat());
    }
}
