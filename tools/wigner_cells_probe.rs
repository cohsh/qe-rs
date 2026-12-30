//! EPW and Wannier90 lattice searches and pair-dependent postw90 interpolation.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, parse_values, vectors, word_record};
use qe_rs::constants::tpi;
use qe_rs::epw::wigner::{wigner_seitz_wrap, wigner_seitzg};
use qe_rs::fortran::FArray;
use qe_rs::w90_hamiltonian::hamiltonian_wigner_seitz;
use qe_rs::w90_postw90_common::*;
use qe_rs::w90_utility::{utility_frac_to_cart, utility_metric, utility_recip_lattice};
use qe_rs::w90_ws_distance::{Cell, Distances};

const GRID: [i32; 3] = [2, 2, 1];

/// Keep all occupied entries. The original driver checks the same record capacities.
fn pad(out: &mut Vec<f64>, end: usize) -> probe_values::ProbeResult {
    if out.len() > end {
        return Err("cell record too short".into());
    }
    out.resize(end, 0.);
    Ok(())
}

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let v = parse_values(
            fields::<54>(line).ok_or("expected lattice, sites, vectors and matrices")?,
        )?;
        let at = vectors(&v, 0);
        let mut recip_lattice = [[0.; 3]; 3];
        let mut metric = recip_lattice;
        utility_recip_lattice(&at, &mut recip_lattice, &mut 0.)?;
        utility_metric(&at, &recip_lattice, &mut metric, &mut [[0.; 3]; 3]);
        let bg = recip_lattice.map(|row| row.map(|x| x / tpi));
        let positions =
            |start: usize| FArray::from_vec([3, 2], [1; 2], v[start..start + 6].to_vec());
        let mut centres = positions(9)?;
        let mut tau = positions(15)?;
        let cells = wigner_seitz_wrap(GRID, GRID, &at, &bg, &mut centres, &mut tau)?;
        let unsorted = wigner_seitzg(GRID, &at, &bg, &mut centres, &mut tau, false)?;
        let groups = [&cells.k, &cells.q, &cells.g, &unsorted];
        let mut out = Vec::new();
        out.extend(groups.map(|group| group.irvec.len() as f64));
        for group in groups {
            out.extend(group.irvec.iter().flatten().copied().map(f64::from));
            out.extend(
                group
                    .ndegen
                    .as_defined_slice()?
                    .iter()
                    .copied()
                    .map(f64::from),
            );
        }
        pad(&mut out, 900)?;
        for group in groups {
            out.extend_from_slice(&group.wslen);
        }
        pad(&mut out, 900 + 128)?;

        let cell = Cell {
            real_lattice: at,
            recip_lattice,
            mp_grid: GRID,
            ws_search_size: [1; 3],
            ws_distance_tol: 1e-5,
        };
        let hamiltonian = |count| {
            hamiltonian_wigner_seitz(
                GRID,
                &metric,
                cell.ws_search_size,
                cell.ws_distance_tol,
                count,
            )
        };
        let post = |count| wigner_seitz(GRID, &metric, count);
        for (counted, points) in [
            (hamiltonian(true)?, hamiltonian(false)?),
            (post(true)?, post(false)?),
        ] {
            out.extend([
                counted.nrpts as f64,
                points.nrpts as f64,
                points.rpt_origin.ok_or("missing origin")? as f64,
            ]);
            let base = out.len();
            out.extend(points.irvec.into_iter().flatten().map(f64::from));
            pad(&mut out, base + 72)?;
            out.extend(points.ndegen.into_iter().map(f64::from));
            pad(&mut out, base + 96)?;
        }
        let [r, origin, kpt] = vectors(&v, 21);
        let nearest = cell.R_wz_sc(r, origin)?;
        out.push(nearest.ndeg as f64);
        out.extend(nearest.shifts.into_iter().flatten().map(f64::from));
        out.extend(nearest.R_out.into_iter().flatten());

        let irvec = [[0; 3], [1, 0, 0], [-1, 1, 0]];
        let mut crvec = [[0.; 3]; 3];
        for (&indices, cart) in irvec.iter().zip(&mut crvec) {
            utility_frac_to_cart(&indices.map(f64::from), cart, &at);
        }
        let space = RealSpace {
            irvec: &irvec,
            crvec: &crvec,
            ndegen: &[1, 2, 2],
        };
        let mut cache = Distances::default();
        cache.ws_translate_dist(&cell, &irvec, &vectors(&v, 9)[..2], true)?;
        let mut indices = Vec::new();
        let mut cartesian = Vec::new();
        for ir in 0..3 {
            for j in 0..2 {
                for i in 0..2 {
                    let images = cache.pair(ir, i, j)?;
                    out.push(images.len() as f64);
                    let end = indices.len() + 24;
                    for image in images {
                        indices.extend(image.irdist_ws.map(f64::from));
                        cartesian.extend(image.crdist_ws);
                    }
                    pad(&mut indices, end)?;
                    pad(&mut cartesian, end)?;
                }
            }
        }
        out.extend(indices);
        out.extend(cartesian);
        let operators = complex_pairs::<f64>(&v[30..])
            .chunks_exact(4)
            .map(|m| FArray::from_vec([2; 2], [1; 2], m.to_vec()))
            .collect::<Result<Vec<_>, _>>()?;
        let corrected = || space.with_distances(&cache);
        for alpha in 0..=3 {
            let matrix = pw90common_fourier_R_to_k(corrected(), kpt, &operators, alpha)?;
            out.extend(complex_words(matrix.as_defined_slice()?));
        }
        for transform in [
            pw90common_fourier_R_to_k_new(corrected(), kpt, &operators)?,
            pw90common_fourier_R_to_k_new_second_d(corrected(), kpt, &operators)?,
        ] {
            for matrix in std::iter::once(transform.value)
                .chain(transform.first)
                .chain(transform.second)
            {
                out.extend(complex_words(matrix.as_defined_slice()?));
            }
        }
        cache.clean_ws_translate();
        word_record(output, out)?;
        Ok(())
    })
}
