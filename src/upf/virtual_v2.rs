//! QE 7.6 upflib/virtual_v2.f90, Copyright (C) 2020 Quantum ESPRESSO
//! Foundation. Author of the original: Jingyang Wang. GPL-2.0-or-later.
//! Rust translation, 2026-12-31, updated 2027-01-01.
//!
//! Generate a pseudopotential in the Virtual Crystal Approximation. The
//! local potential is x V(1) + (1-x) V(2), and the nonlocal part has the
//! projectors of both potentials with the matrices x D(1) and (1-x) D(2).
//!
//! For USPP the original can compare undefined inner radii before attempting
//! to allocate the augmentation functions twice. With US in the first file
//! it writes functions that it has not set. It also writes wavefunctions that
//! it has not set if their numbers differ, and goes on after a reader has
//! failed. These cases end here with an error. The date is that of UTC, and
//! the list of the angular momenta is empty without projectors.

use super::converters::{Projectors, ask, output_upf, read_pseudo};
use super::storage::{add, allocated, array, column, element, need, opt};
use super::{error::upf_error, read_ps::filename_path, upf_utils::matches};
use super::{pseudo_types::pseudo_upf, splinelib::dosplineint_1D};
use crate::fortran::formatted_write::{formatted, list_integer, list_number};
use crate::fortran::stream::{Result, filename_record, prompt, reals};
use crate::fortran::{FArray, FChar, date_and_time, extent};
use std::io::{BufRead, Write};

/// The program virtual_v2.x, whose name in the source is virtual_test.
pub fn virtual_test(input: &mut impl BufRead, stdout: &mut impl Write) -> Result<()> {
    writeln!(
        stdout,
        " \n Generate the UPF pseudopotential for a virtual atom "
    )?;
    writeln!(stdout, " combining two pseudopootentials in UPF format \n ")?;

    // Read pseudopotentials
    let mut filein = [FChar::<256>::blank(); 2];
    let mut upf: [pseudo_upf; 2] = Default::default();
    for (is, (filein, upf)) in (1..).zip(filein.iter_mut().zip(&mut upf)) {
        ask(
            stdout,
            "('  Input PP file # ',i2,' in UPF format > ')",
            &[is],
        )?;
        match filename_record(input) {
            Ok(name) => *filein = name,
            Err(_) => upf_error(b"virtual.x", b"error reading pseudo file", is)?,
        }
        let name = filein.trimmed_bytes();
        if !filename_path(name)?.exists() {
            upf_error(b"virtual_v2.x: ", &[name, b" not found"].concat(), 5)?;
        }
        let Some((ierr, data)) = read_pseudo(name, stdout)? else {
            return Ok(());
        };
        writeln!(stdout, " ")?;
        if ierr > 0 {
            return Err(format!("virtual_v2: status {ierr} of the reader").into());
        }
        if need(data.typ, "typ")?.trimmed_bytes() == b"PAW" {
            upf_error(b"virtual_v2.x: ", b"Use of PAW is not implemented", 1)?;
        }
        *upf = data;
    }
    let cautions = [
        (
            upf[0].zp != upf[1].zp,
            "You are mixing pseudos with different number of electrons in valence",
        ),
        (
            upf[0].lmax != upf[1].lmax,
            " You are mixing pseudos that  act on different angular momenta ",
        ),
        (
            upf[0].nbeta != upf[1].nbeta,
            " You are mixing pseudos with a different number of projectors ",
        ),
    ];
    for (different, caution) in cautions {
        if different {
            writeln!(stdout, " CAUTION !!! {caution}")?;
        }
    }

    // Choose mixing parameter x
    stdout.write_all(b" New Pseudo = ")?;
    stdout.write_all(&mixture(&filein))?;
    writeln!(stdout)?;
    let x = loop {
        prompt(stdout, b" mixing parameter x [0<x<1] = ")?;
        let [x] = reals(input)?;
        if (0.0..=1.0).contains(&x) {
            break x;
        }
    };

    // compute virtual crystal approximation and write it to file
    let upf_vca = compute_virtual(x, &filein, &upf, stdout)?;
    output_upf("NewPseudo.UPF", &upf_vca, stdout)?;
    writeln!(stdout, "Pseudopotential successfully written")?;
    writeln!(stdout, "Please review the content of the PP_INFO fields")?;
    writeln!(stdout, "*** Please TEST BEFORE USING !!! ***")?;
    Ok(())
}

fn mixture([first, second]: &[FChar<256>; 2]) -> Vec<u8> {
    let (first, second) = (first.trimmed_bytes(), second.trimmed_bytes());
    [b"x ".as_slice(), first, b" + (1-x) ", second].concat()
}

/// The radial grids of the second and of the first potential.
struct Grids<'a> {
    interpolate: bool,
    old: &'a [f64],
    new: &'a [f64],
}

impl Grids<'_> {
    /// A function of the second potential on the grid of the first one.
    fn transfer(
        &self,
        function: &[f64],
        message: &str,
        stdout: &mut impl Write,
    ) -> Result<Vec<f64>> {
        if !self.interpolate {
            return Ok(function.to_vec());
        }
        writeln!(stdout, " {message}")?;
        // The original calls dosplineint for an array with one row.
        let mut aux1 = vec![0.0; self.new.len()];
        dosplineint_1D(self.old, function, self.new, &mut aux1)?;
        Ok(aux1)
    }
}

/// The values of both potentials for each of their projectors.
fn joined(
    upf: &[pseudo_upf; 2],
    slot: impl Fn(&pseudo_upf) -> &Option<FArray<f64, 1>>,
) -> Result<Option<FArray<f64, 1>>> {
    let mut values = Vec::new();
    for upf in upf {
        values.extend_from_slice(column(slot(upf), need(upf.nbeta, "nbeta")?, [1])?);
    }
    Ok(array([values.len() as i32], values)?)
}

/// The mixture of the potentials `upf`, which are those of the files
/// `filein`, on the grid of the first one.
fn compute_virtual(
    x: f64,
    filein: &[FChar<256>; 2],
    upf: &[pseudo_upf; 2],
    stdout: &mut impl Write,
) -> Result<pseudo_upf> {
    let [first, second] = upf;
    let mut upf_vca = first.clone();

    // pp_info and pp_header
    upf_vca.generated = Some("Generated using virtual.x code".into());
    upf_vca.author = Some("virtual_v2".into());
    upf_vca.date = Some(date_and_time()?.as_str().into());
    let xlabel = formatted("(f5.3)", &[], &[x]);
    let with_x = [b", with x=".as_slice(), xlabel.trim_end().as_bytes()].concat();
    let comment = [b"Pseudo = ".to_vec(), mixture(filein), with_x].concat();
    upf_vca.comment = Some(FChar::from_bytes(&comment));
    upf_vca.psd = Some("Xx".into());
    let mut uspp = false;
    for upf in upf {
        uspp |= matches(need(upf.typ, "typ")?.as_bytes(), b"USPP");
    }
    upf_vca.typ = Some(if uspp { "USPP" } else { "NC" }.into());
    let (dft1, dft2) = (need(first.dft, "dft")?, need(second.dft, "dft")?);
    if dft1 != dft2 {
        writeln!(stdout, "  DFT1={dft1}, DFT2={dft2}")?;
        writeln!(stdout, "  BEWARE! CHECK THAT THEY ARE THE SAME!")?;
    }
    upf_vca.lmax = first.lmax.max(second.lmax);
    upf_vca.nlcc = Some(need(first.nlcc, "nlcc")? || need(second.nlcc, "nlcc")?);
    let old_zp = need(second.zp, "zp")?;
    upf_vca.zp = Some(x * need(first.zp, "zp")? + (1.0 - x) * old_zp);

    // pp_mesh
    let (mesh, old_mesh) = (need(first.mesh, "mesh")?, need(second.mesh, "mesh")?);
    let (new, old) = (
        column(&first.r, mesh, [1])?,
        column(&second.r, old_mesh, [1])?,
    );
    let ends = [element(&first.r, [mesh])?, element(&second.r, [old_mesh])?];
    let mut interpolate = mesh != old_mesh;
    if interpolate {
        writeln!(stdout, "  pseudopotentials have different mesh ")?;
        let sizes = [mesh, old_mesh].map(|mesh| list_integer(mesh as usize));
        writeln!(stdout, "{}", sizes.concat())?;
        for radii in [[new[0], old[0]], ends] {
            writeln!(stdout, "{}", radii.map(list_number).concat())?;
        }
    }
    // Beyond the second grid its numbers count as zero.
    let old_rab = column(&second.rab, old_mesh, [1])?;
    let points = old
        .iter()
        .zip(old_rab)
        .chain(std::iter::repeat((&0.0, &0.0)));
    let mut capel = 0.0;
    for ((r1, rab1), (r2, rab2)) in new.iter().zip(column(&first.rab, mesh, [1])?).zip(points) {
        capel = capel + (r1 - r2).abs() + (rab1 - rab2).abs();
    }
    if capel > 1.0e-6 {
        writeln!(stdout, "  pseudopotentials have different mesh ")?;
        writeln!(stdout, " capel = {}", list_number(capel))?;
        interpolate = true;
    }
    writeln!(
        stdout,
        " INTERPOLATE =  {}",
        if interpolate { "T" } else { "F" }
    )?;
    let grids = Grids {
        interpolate,
        old,
        new,
    };
    let mix = |first: &[f64], second: &[f64]| -> Vec<f64> {
        let pairs = first.iter().zip(second);
        pairs.map(|(f1, f2)| x * f1 + (1.0 - x) * f2).collect()
    };

    // pp_nlcc
    let rho_atc = column(&second.rho_atc, old_mesh, [1])?;
    let aux1 = grids.transfer(rho_atc, "interpolate rho_atc", stdout)?;
    upf_vca.rho_atc = array([mesh], mix(column(&first.rho_atc, mesh, [1])?, &aux1))?;
    if interpolate {
        writeln!(stdout, "  done")?;
    }

    // pp_local
    let vloc = column(&second.vloc, old_mesh, [1])?;
    let mut aux1 = grids.transfer(vloc, " interpolate vloc0", stdout)?;
    if interpolate {
        // For radii greater than the maximum radius of the second atom its
        // local potential is (-2)*Z/r instead of the extrapolated value.
        for (aux1, &r) in aux1.iter_mut().zip(new) {
            if r > ends[1] {
                *aux1 = -(2.0 * old_zp) / r;
            }
        }
    }
    upf_vca.vloc = array([mesh], mix(column(&first.vloc, mesh, [1])?, &aux1))?;

    // pp_beta
    let (nbeta, old_nbeta) = (need(first.nbeta, "nbeta")?, need(second.nbeta, "nbeta")?);
    let upf_nbeta = add(nbeta, old_nbeta)?;
    let mut projectors = Projectors::new(mesh, upf_nbeta);
    for i in 1..=nbeta {
        let (els, lll) = (element(&first.els_beta, [i])?, element(&first.lll, [i])?);
        let beta = column(&first.beta, mesh, [1, i])?.to_vec();
        projectors.push(els, lll, element(&first.kbeta, [i])?, beta)?;
    }
    for i in 1..=old_nbeta {
        let beta = column(&second.beta, old_mesh, [1, i])?;
        let beta = grids.transfer(beta, " interpolate betar", stdout)?;
        let mut kbeta = element(&second.kbeta, [i])?;
        if interpolate {
            let end = element(&second.r, [kbeta])?;
            let j = new.iter().position(|&r| r >= end);
            kbeta = j.ok_or("virtual_v2: a projector ends beyond the first grid")? as i32 + 1;
        }
        let (els, lll) = (element(&second.els_beta, [i])?, element(&second.lll, [i])?);
        projectors.push(els, lll, kbeta, beta)?;
    }
    for (i, upf) in (1..).zip(upf) {
        let lll = column(&upf.lll, need(upf.nbeta, "nbeta")?, [1])?;
        let lll: String = lll.iter().map(|&l| list_integer(l as usize)).collect();
        writeln!(stdout, " upf({i})%lll = {lll}")?;
    }

    // pp_dij
    for (upf, factor, start) in [(first, x, 0), (second, 1.0 - x, nbeta)] {
        for i in 1..=need(upf.nbeta, "nbeta")? {
            for j in 1..=need(upf.nbeta, "nbeta")? {
                let dion = factor * element(&upf.dion, [i, j])?;
                projectors.couple(extent(start + i - 1), extent(start + j - 1), dion);
            }
        }
    }
    writeln!(stdout, " pp_dij completed.")?;

    if uspp {
        augmentation(upf)?;
    }

    // pp_pswfc
    let nwfc = need(first.nwfc, "nwfc")?;
    let average = first.nwfc == second.nwfc;
    let mut chi = Vec::new();
    if average {
        // The wavefunctions are calculated to be the average of the
        // wavefunctions of the two atoms.
        for i in 1..=nwfc {
            let aux1 = column(&second.chi, old_mesh, [1, i])?;
            let aux1 = grids.transfer(aux1, " interpolate chi", stdout)?;
            chi.append(&mut mix(column(&first.chi, mesh, [1, i])?, &aux1));
        }
    } else {
        let message = "Number of wavefunctions not the same for the two pseudopotentials";
        writeln!(stdout, " {message}")?;
    }

    // pp_rhoatm
    let rho_at = column(&second.rho_at, old_mesh, [1])?;
    let aux1 = grids.transfer(rho_at, " interpolate rho_at", stdout)?;
    upf_vca.rho_at = array([mesh], mix(column(&first.rho_at, mesh, [1])?, &aux1))?;
    if interpolate {
        writeln!(stdout, "  done")?;
    }

    // pp_spin_orb
    if need(first.has_so, "has_so")? {
        writeln!(stdout, "  this pseudopotential has spin orbit coupling!")?;
        upf_vca.jjj = joined(upf, |upf| &upf.jjj)?;
    }

    if uspp || need(first.tvanp, "tvanp")? || need(second.tvanp, "tvanp")? {
        return Err("virtual_v2: unsupported ultrasoft augmentation charges".into());
    }
    if !average && nwfc > 0 {
        return Err("virtual_v2: the original has no wavefunctions for this mixture".into());
    }
    upf_vca.chi = array([mesh, nwfc], chi)?;
    upf_vca.nbeta = Some(upf_nbeta);
    projectors.store(&mut upf_vca)?;
    upf_vca.qqq = None; // without values in the original
    upf_vca.kkbeta = column(&upf_vca.kbeta, upf_nbeta, [1])?
        .iter()
        .max()
        .copied();
    upf_vca.rcut = joined(upf, |upf| &upf.rcut)?;
    upf_vca.rcutus = joined(upf, |upf| &upf.rcutus)?;
    Ok(upf_vca)
}

/// Check the input before the unsupported augmentation calculation.
fn augmentation([first, second]: &[pseudo_upf; 2]) -> Result<()> {
    let upf_nqf = need(first.nqf, "nqf")?;
    if upf_nqf != need(second.nqf, "nqf")? {
        upf_error(b"Virtual", b"different nqf are not implemented (yet)", 1)?;
    }
    let upf_nqlc = need(first.nqlc, "nqlc")?;
    if upf_nqlc != need(second.nqlc, "nqlc")? {
        upf_error(b"Virtual", b"different nqlc are not implemented (yet)", 1)?;
    }
    // The UPF v.2 reader leaves rinner undefined when nqf is zero. Other
    // readers can set it. Only two defined radii can establish a mismatch.
    let rinner = |upf: &pseudo_upf, i| -> Result<f64> {
        let value = opt(allocated(&upf.rinner)?, [i])?;
        value.ok_or_else(|| format!("rinner({i}) is undefined (nqf={upf_nqf})").into())
    };
    for i in 1..=upf_nqlc {
        if rinner(first, i)? != rinner(second, i)? {
            let message = b"different rinner are not implemented (yet)";
            upf_error(b"Virtual", message, i)?;
        }
    }
    let q_with_l = need(first.q_with_l, "q_with_l")?;
    if q_with_l != need(second.q_with_l, "q_with_l")? {
        let message = b"Augmentation charges are written using uncompatible formats";
        upf_error(b"virtual.x: ", message, 1)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{error::UpfStop, write_upf_new::tests::hydrogen};
    use super::*;

    /// One projector and one wavefunction, whose functions are 4*r and
    /// whose potential is -4*r.
    fn potential(r: [f64; 3]) -> pseudo_upf {
        let function = r.map(|r| 4.0 * r).to_vec();
        pseudo_upf {
            mesh: Some(3),
            r: array([3], r.to_vec()).unwrap(),
            rab: array([3], vec![0.25; 3]).unwrap(),
            rho_atc: array([3], function.clone()).unwrap(),
            rho_at: array([3], function.clone()).unwrap(),
            vloc: array([3], r.map(|r| -4.0 * r).to_vec()).unwrap(),
            chi: array([3, 1], function.clone()).unwrap(),
            beta: array([3, 1], function).unwrap(),
            ..hydrogen()
        }
    }

    fn mixed(x: f64, upf: &[pseudo_upf; 2]) -> Result<(pseudo_upf, String)> {
        let mut stdout = Vec::new();
        let upf_vca = compute_virtual(x, &["a".into(), "b".into()], upf, &mut stdout)?;
        Ok((upf_vca, String::from_utf8(stdout)?))
    }

    #[test]
    fn the_result_has_the_projectors_of_both_potentials() {
        let mut upf = [potential([0.25, 0.5, 1.0]), potential([0.25, 0.5, 1.0])];
        upf[1].vloc = array([3], vec![-2.0, -4.0, -8.0]).unwrap();
        upf[1].zp = Some(3.0);
        upf[1].lll = array([1], vec![1]).unwrap();
        let (upf_vca, messages) = mixed(0.25, &upf).unwrap();
        assert_eq!(
            messages,
            " INTERPOLATE =  F\n upf(1)%lll =            0\n upf(2)%lll =            1\n \
             pp_dij completed.\n"
        );
        assert_eq!(upf_vca.vloc, array([3], vec![-1.75, -3.5, -7.0]).unwrap());
        assert_eq!((upf_vca.zp, upf_vca.nbeta), (Some(2.5), Some(2)));
        let dion = array([2, 2], vec![1.0, 0.0, 0.0, 3.0]).unwrap();
        assert_eq!(upf_vca.dion, dion);
        assert_eq!(upf_vca.lll, array([2], vec![0, 1]).unwrap());
        assert_eq!(upf_vca.rcut, array([2], vec![0.5; 2]).unwrap());
        assert_eq!(upf_vca.chi, upf[0].chi);
        let comment = "Pseudo = x a + (1-x) b, with x=0.250";
        assert_eq!(upf_vca.comment, Some(comment.into()));
    }

    #[test]
    fn another_grid_is_interpolated() {
        // Linear functions remain linear, and 4*r is 8 at the last point.
        let mut upf = [potential([0.25, 0.5, 2.0]), potential([0.25, 0.5, 1.0])];
        upf[1].kbeta = array([1], vec![3]).unwrap();
        let (upf_vca, messages) = mixed(0.5, &upf).unwrap();
        let start = "  pseudopotentials have different mesh \n capel =    1.0000000000000000     \n \
                     INTERPOLATE =  T\n interpolate rho_atc\n  done\n  interpolate vloc0\n";
        assert!(messages.starts_with(start), "{messages}");
        // The potential of the charge 1 is -2/r beyond the second grid.
        assert_eq!(upf_vca.vloc, array([3], vec![-1.0, -2.0, -4.5]).unwrap());
        assert_eq!(upf_vca.rho_at, upf[0].rho_at);
        let beta = vec![1.0, 2.0, 8.0, 1.0, 2.0, 8.0];
        assert_eq!(upf_vca.beta, array([3, 2], beta).unwrap());
        assert_eq!(upf_vca.kbeta, array([2], vec![2, 3]).unwrap());
    }

    #[test]
    fn ultrasoft_data_have_no_result() {
        let mut upf = [potential([0.25, 0.5, 1.0]), potential([0.25, 0.5, 1.0])];
        (upf[0].typ, upf[0].tvanp) = (Some("US".into()), Some(true));
        assert!(mixed(0.5, &upf).is_err());
        upf.swap(0, 1);
        assert!(mixed(0.5, &upf).is_err());
    }

    #[test]
    fn undefined_inner_radii_stop_the_mixture_at_the_first_comparison() {
        let uspp = pseudo_upf {
            typ: Some("USPP".into()),
            tvanp: Some(true),
            nqf: Some(0),
            nqlc: Some(1),
            rinner: Some(FArray::uninitialized([1], [1]).unwrap()),
            ..potential([0.25, 0.5, 1.0])
        };
        let error = mixed(0.5, &[uspp.clone(), uspp]).unwrap_err();
        assert_eq!(error.to_string(), "rinner(1) is undefined (nqf=0)");
    }

    #[test]
    fn a_defined_radius_mismatch_precedes_a_later_undefined_radius() {
        let mut first = hydrogen();
        first.nqlc = Some(3);
        first.rinner = array([3], vec![0.25, 0.5, 0.75]).unwrap();
        let mut second = first.clone();
        let rinner = second.rinner.as_mut().unwrap();
        rinner.set([2], 0.625).unwrap();
        rinner.set_undefined([3]).unwrap();
        let error = augmentation(&[first, second]).unwrap_err();
        let stop = error.downcast_ref::<UpfStop>().unwrap();
        assert_eq!(stop.code, 2);
        assert_eq!(stop.message, b"different rinner are not implemented (yet)");
    }

    #[test]
    fn a_missing_file_stops_with_the_original_message() {
        let mut stdout = Vec::new();
        let error = virtual_test(&mut b"no such file\n".as_slice(), &mut stdout).unwrap_err();
        let stop = error.downcast_ref::<UpfStop>().unwrap();
        assert_eq!(
            (stop.message.as_slice(), stop.code),
            (b"no such file not found".as_slice(), 5)
        );
        assert!(stdout.ends_with(b" \n  Input PP file #  1 in UPF format > "));
    }
}
