//! Input of the phonon program, QE 7.6.
//! PHonon/PH/phq_readin.f90, Copyright (C) 2001-2020 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The options of the Raman tensor, the Hubbard and electron-phonon terms,
//! images and restarts are rejected.

use super::geometry::Cartesian;
use super::io_dyn_mat::has_xml;
use super::phonon::maxter;
use super::response::{generate_k_along_lines, generate_k_in_plane};
use crate::fortran::list_read::ListValue;
use crate::fortran::stream::{integers, read_list, reals};
use crate::pw::electrons::Result;
use crate::pw::nonlocal::dimension;
use crate::pw::read_namelists_module::{Section, records};

/// The title, the INPUTPH settings used here and the q point.
#[derive(Clone)]
pub struct PhononInput {
    pub title: String,
    pub tr2_ph: f64,
    /// Threshold of the linear systems of the bare electric field.
    pub eth_rps: f64,
    pub alpha_mix: Vec<f64>,
    pub niter_ph: usize,
    pub nmix_ph: usize,
    /// Compute the dielectric tensor, and with zeu the effective charges
    /// from the response to the field.
    pub epsil: bool,
    pub zeu: bool,
    /// Compute the effective charges from the response to displacements.
    pub zue: bool,
    pub search_sym: bool,
    /// Name of the file for the dynamical matrices, without the suffix of
    /// an XML file.
    pub fildyn: String,
    pub xmldyn: bool,
    /// Atomic masses in amu, one per species.
    pub amass: Vec<f64>,
    /// Treat the points from start_q to last_q of a grid of q points with
    /// the divisions nq1, nq2 and nq3 instead of xq.
    pub ldisp: bool,
    pub nq: [i32; 3],
    /// The list of q points that replaces the grid with qplot.
    pub x_q: Option<Vec<Cartesian>>,
    pub start_q: i32,
    pub last_q: i32,
    /// Keep the general algorithm at the zone center for a single k point.
    pub nogg: bool,
    /// Wave vector in units of 2 pi / alat.
    pub xq: [f64; 3],
    pub lgamma: bool,
    /// nk1, nk2, nk3, k1, k2 and k3 of a new grid of k points, zero to keep
    /// the points of the ground state.
    pub new_grid: [i32; 6],
}

/// Read the list of q points that follows the namelist with qplot. With q2d
/// it defines a mesh in a plane and with q_in_band_form the ends of lines.
fn read_q_list(unit: &mut &[u8], q2d: bool, q_in_band_form: bool) -> Result<Vec<Cartesian>> {
    let [nqaux] = integers(unit)?;
    let (mut xqaux, mut wqaux) = (Vec::new(), Vec::new());
    for _ in 0..nqaux {
        let mut values = [None; 3].map(ListValue::Real).to_vec();
        values.push(ListValue::Integer(None));
        read_list(unit, &mut values)?;
        let [
            ListValue::Real(Some(x)),
            ListValue::Real(Some(y)),
            ListValue::Real(Some(z)),
            ListValue::Integer(Some(wq)),
        ] = values[..]
        else {
            return Err("missing component of a q point".into());
        };
        xqaux.push([x, y, z]);
        wqaux.push(wq);
    }
    if q2d {
        Ok(generate_k_in_plane(&xqaux, &wqaux)?.0)
    } else if q_in_band_form {
        Ok(generate_k_along_lines(&xqaux, &wqaux)?.0)
    } else {
        Ok(xqaux)
    }
}

/// Read the title line, the INPUTPH namelist and the q point or the list
/// that follows it, which a grid of q points does not need. amass holds the
/// masses of the ground state, which positive INPUTPH values replace.
pub fn phq_readin(text: &str, amass: &[f64]) -> Result<PhononInput> {
    let (first, tail) = text.split_once('\n').unwrap_or((text, ""));
    // A first line that already holds the namelist name is not a title.
    let (title, body) = if first.to_ascii_lowercase().contains("&inputph") {
        ("default".to_owned(), text)
    } else {
        (first.trim_end().to_owned(), tail)
    };
    let clean = records(body)?;
    let mut rest = clean.as_str();
    let mut inputph = Section::read(&mut rest, "inputph")?;
    let tr2_ph = inputph.optional_real("tr2_ph", 1.0e-12)?;
    let eth_rps = inputph.optional_real("eth_rps", 1.0e-9)?;
    let mut amass_input = vec![0.0; amass.len()];
    inputph.indexed_reals("amass", &mut amass_input)?;
    let mut alpha_mix = vec![0.0; maxter];
    alpha_mix[0] = 0.7;
    inputph.indexed_reals("alpha_mix", &mut alpha_mix)?;
    let niter_ph = inputph.optional_integer("niter_ph", dimension(maxter)?)?;
    let nmix_ph = inputph.optional_integer("nmix_ph", 4)?;
    let mut new_grid = [0; 6];
    for (value, key) in new_grid
        .iter_mut()
        .zip(["nk1", "nk2", "nk3", "k1", "k2", "k3"])
    {
        *value = inputph.optional_integer(key, 0)?;
    }
    let ldisp = inputph.logical("ldisp", false)?;
    let trans = inputph.logical("trans", true)? || ldisp;
    let epsil = inputph.logical("epsil", false)?;
    let search_sym = inputph.logical("search_sym", true)?;
    let recover = inputph.logical("recover", false)?;
    let nogg = inputph.logical("nogg", false)?;
    // The effective charges dP/du need the response to the field.
    let zeu = inputph.logical("zeu", true)? && epsil;
    let zue = inputph.logical("zue", false)?;
    let mut nq = [0; 3];
    for (value, key) in nq.iter_mut().zip(["nq1", "nq2", "nq3"]) {
        *value = inputph.optional_integer(key, 0)?;
    }
    let qplot = inputph.logical("qplot", false)?;
    let q_in_band_form = inputph.logical("q_in_band_form", false)?;
    let q2d = inputph.logical("q2d", false)?;
    let start_q = inputph.optional_integer("start_q", 1)?;
    let last_q = inputph.optional_integer("last_q", -1000)?;
    // They choose where the original keeps its files.
    for key in ["reduce_io", "lqdir"] {
        inputph.logical(key, false)?;
    }
    // The ground state arrives in memory instead of a save directory.
    for key in ["prefix", "outdir"] {
        inputph.0.remove(key);
    }
    let mut fildyn = inputph
        .0
        .remove("fildyn")
        .unwrap_or_else(|| "matdyn".to_owned());
    inputph.end()?;
    if tr2_ph <= 0.0 {
        return Err("phq_readin:  Wrong tr2_ph ".into());
    }
    if eth_rps <= 0.0 {
        return Err("phq_readin:  Wrong eth_rps".into());
    }
    for iter in 0..maxter {
        if alpha_mix[iter] < 0.0 || alpha_mix[iter] > 1.0 {
            return Err(format!("phq_readin:  Wrong alpha_mix  ({})", iter + 1).into());
        }
    }
    if niter_ph < 0 || niter_ph > dimension(maxter)? {
        return Err("phq_readin:  Wrong niter_ph ".into());
    }
    if nmix_ph < 1 {
        return Err("phq_readin: nmix_ph must be positive".into());
    }
    if fildyn.trim().is_empty() {
        return Err("phq_readin:  Wrong fildyn ".into());
    }
    let xmldyn = has_xml(&mut fildyn);
    if !trans {
        return Err("phq_readin: trans=.false. is not ported".into());
    }
    if recover {
        return Err("phq_readin: recover is not ported".into());
    }
    if start_q <= 0 {
        return Err("phq_readin: wrong start_q".into());
    }
    // The list-directed reads start on the record after the namelist.
    let (_, tail) = rest.split_once('\n').unwrap_or_default();
    let mut unit = tail.as_bytes();
    let reading = |error| format!("phq_readin: reading xq: {error}");
    let mut xq = [0.0; 3];
    let mut lgamma = false;
    let mut x_q = None;
    if qplot {
        if !ldisp {
            // The original replaces the list by one undefined q point.
            return Err("phq_readin: qplot needs ldisp=.true.".into());
        }
        x_q = Some(read_q_list(&mut unit, q2d, q_in_band_form).map_err(reading)?);
    } else if ldisp {
        if nq.iter().any(|&n| n <= 0) {
            return Err("phq_readin: nq1, nq2, and nq3 must be greater than 0".into());
        }
    } else {
        xq = reals(&mut unit).map_err(reading)?;
        lgamma = xq == [0.0; 3];
        if !lgamma && (epsil || zue) {
            return Err("phq_readin: gamma is needed for elec.field".into());
        }
    }
    let mut amass = amass.to_vec();
    for it in 0..amass.len() {
        if amass_input[it] < 0.0 {
            return Err("phq_readin: masses from the periodic table are not ported".into());
        }
        if amass_input[it] > 0.0 {
            amass[it] = amass_input[it];
        }
        if amass[it] <= 0.0 {
            return Err(format!("phq_readin: Wrong masses ({})", it + 1).into());
        }
    }
    Ok(PhononInput {
        title,
        tr2_ph,
        eth_rps,
        alpha_mix,
        niter_ph: usize::try_from(niter_ph)?,
        nmix_ph: usize::try_from(nmix_ph)?,
        epsil,
        zeu,
        zue,
        search_sym,
        fildyn,
        xmldyn,
        amass,
        ldisp,
        nq,
        x_q,
        start_q,
        last_q,
        nogg,
        xq,
        lgamma,
        new_grid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const INPUT: &str = "phonons at the zone center\n &inputph\n  prefix='crystal', \
        outdir='./', fildyn='dyn.xml',\n  tr2_ph=1.0d-14, alpha_mix(1)=0.5, amass(2)=3.0\n /\n\
        0.0 0.0 0.0\n";

    #[test]
    fn title_namelist_defaults_and_the_q_point_are_read_in_order() {
        let input = phq_readin(INPUT, &[28.0, 16.0]).unwrap();
        assert_eq!(input.title, "phonons at the zone center");
        assert_eq!(input.tr2_ph, 1.0e-14);
        assert_eq!(input.alpha_mix.len(), maxter);
        assert_eq!(input.alpha_mix[..2], [0.5, 0.0]);
        assert_eq!((input.niter_ph, input.nmix_ph), (maxter, 4));
        assert!(input.search_sym && input.lgamma);
        // zeu alone does not request the field.
        assert!(!input.epsil && !input.zeu && !input.zue);
        assert!(!input.ldisp && !input.nogg);
        assert_eq!((input.start_q, input.last_q), (1, -1000));
        assert_eq!(input.eth_rps, 1.0e-9);
        assert_eq!((input.fildyn.as_str(), input.xmldyn), ("dyn", true));
        assert_eq!(input.amass, [28.0, 3.0]);
        assert_eq!((input.xq, input.new_grid), ([0.0; 3], [0; 6]));
    }

    #[test]
    fn a_missing_title_falls_back_to_the_default_and_keeps_the_namelist() {
        let text = "&INPUTPH tr2_ph=1.0e-10, nk1=2, nk2=3, nk3=4, k3=1 /\n0.5, 0.0 0.0\n";
        let input = phq_readin(text, &[1.0]).unwrap();
        assert_eq!(input.title, "default");
        assert_eq!(input.tr2_ph, 1.0e-10);
        assert_eq!((input.fildyn.as_str(), input.xmldyn), ("matdyn", false));
        assert_eq!(input.xq, [0.5, 0.0, 0.0]);
        assert!(!input.lgamma);
        assert_eq!(input.new_grid, [2, 3, 4, 0, 0, 1]);
    }

    #[test]
    fn invalid_settings_and_unported_branches_are_rejected() {
        let with = |setting: &str| format!("title\n&inputph {setting} /\n0 0 0\n");
        for setting in [
            "tr2_ph=0.0",
            "alpha_mix(3)=1.5",
            "niter_ph=151",
            "nmix_ph=0",
            "fildyn=' '",
            "trans=.false.",
            "epsil=.true., eth_rps=0.0",
            "ldisp=.true.",
            "ldisp=.true., nq1=2, nq2=2",
            "start_q=0",
            "recover=.true.",
            "amass(1)=-1.0",
            "qplot=.true.",
            "ldisp=.true., qplot=.true.",
        ] {
            assert!(phq_readin(&with(setting), &[1.0]).is_err(), "{setting}");
        }
        // A species without a mass in either input.
        assert!(phq_readin(&with("tr2_ph=1.0e-12"), &[0.0]).is_err());
        assert!(phq_readin("title\n&inputph /\n0 0\n", &[1.0]).is_err());
    }

    #[test]
    fn the_electric_field_is_read_at_the_zone_center_only() {
        for (setting, zeu) in [("", true), (", zeu=.false.", false), (", zeu=.true.", true)] {
            let text = format!("title\n&inputph epsil=.true.{setting} /\n0 0 0\n");
            let input = phq_readin(&text, &[1.0]).unwrap();
            assert!(input.epsil);
            assert_eq!(input.zeu, zeu, "{setting}");
            assert!(phq_readin(&text.replace("0 0 0", "0 0 0.5"), &[1.0]).is_err());
        }
        let text = "title\n&inputph zue=.true. /\n0 0 0\n";
        let input = phq_readin(text, &[1.0]).unwrap();
        assert!(input.zue && !input.epsil && !input.zeu);
        assert!(phq_readin(&text.replace("0 0 0", "0 0 0.5"), &[1.0]).is_err());
    }

    #[test]
    fn a_grid_needs_no_q_point_and_always_moves_the_atoms() {
        let text = "title\n&inputph\n ldisp=.true., nq1=4, nq2=4, nq3=2, start_q=2,\n \
            trans=.false., lqdir=.true.\n/\n";
        let input = phq_readin(text, &[1.0]).unwrap();
        assert!(input.ldisp && !input.lgamma);
        assert_eq!((input.nq, input.x_q), ([4, 4, 2], None));
        assert_eq!((input.start_q, input.last_q), (2, -1000));
    }

    #[test]
    fn a_list_of_q_points_is_used_as_it_is_or_defines_lines_or_a_plane() {
        let read = |form: &str, list: &str| {
            let text = format!("title\n&inputph ldisp=.true., qplot=.true.{form} /\n{list}\n");
            phq_readin(&text, &[1.0]).map(|input| input.x_q.unwrap())
        };
        let ends = "2\n0.5 0.0, 0.0 2\n0.0 0.0 1.0 1";
        let last = [0.0, 0.0, 1.0];
        assert_eq!(read("", ends).unwrap(), [[0.5, 0.0, 0.0], last]);
        let line = read(", q_in_band_form=.true.", ends).unwrap();
        assert_eq!(line, [[0.5, 0.0, 0.0], [0.25, 0.0, 0.5], last]);
        let corners = "3\n0 0 0 1\n1 0 0 2\n0 1 0 3";
        let plane = read(", q2d=.true.", corners).unwrap();
        assert_eq!(
            (plane.len(), plane[1], plane[5]),
            (6, [0.0, 0.5, 0.0], [1.0, 1.0, 0.0])
        );
        for list in ["", "2\n0 0 0 1", "1\n0 0 0", "1\n0 0 0 1.5"] {
            assert!(read("", list).is_err(), "{list}");
        }
    }
}
