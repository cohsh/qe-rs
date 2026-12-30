//! Postw90 operator interpolation in a serial, nondegenerate two-band model.
pub mod probe_values;
use probe_values::{complex_pairs, complex_words, fields, parse_values, word_record};
use qe_rs::fortran::{ArrayError, Complex64 as Z, FArray};
use qe_rs::w90_boltzwann::{MinusFermiDerivative, TDF_kpt};
use qe_rs::w90_dos::{EnergyGrid, Smearing, dos_get_k, dos_get_levelspacing};
use qe_rs::w90_get_oper::{Gauge, fourier_q_to_R, get_gauge_overlap_matrix, get_win_min};
use qe_rs::w90_kmesh::{kmesh_get_bvectors, kmesh_supercell_sort};
use qe_rs::w90_postw90_common::*;
use qe_rs::w90_spin::{SpinOperators, spin_get_S, spin_get_nk};
use qe_rs::w90_wan_ham::{wham_get_D_h, wham_get_D_h_P_value, wham_get_D_h_a, wham_get_eig_deleig};

type Matrix = FArray<Z, 2>;
fn square(n: usize, data: &[Z]) -> Result<Matrix, ArrayError> {
    Matrix::from_vec([n; 2], [1; 2], data.to_vec())
}

fn matrices(out: &mut Vec<f64>, items: &[Matrix]) -> Result<(), ArrayError> {
    for item in items {
        out.extend(complex_words(item.as_defined_slice()?));
    }
    Ok(())
}

fn components(out: &mut Vec<f64>, values: &[[f64; 3]]) {
    for axis in 0..3 {
        out.extend(values.iter().map(|row| row[axis]));
    }
}

fn main() -> probe_values::ProbeResult {
    let recip = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let points = [[0., 0., 0.], [1. / 3., 0., 0.], [2. / 3., 0., 0.]];
    let labels = kmesh_supercell_sort(&recip);
    let neighbours = kmesh_get_bvectors(6, 1, 1., &labels, &recip, &points, 1e-6)?;
    let window = FArray::from_vec(
        [3, 3],
        [1; 2],
        vec![false, true, true, true, true, false, true, true, true],
    )?;
    let energy = FArray::from_vec([3, 3], [1; 2], [-2., -0.5, 1.5].repeat(3))?;
    let zero = Z::default();
    let one = Z::from_real(1.);
    let u1 = square(2, &[one, zero, zero, Z { re: 0., im: 1. }])?;
    let u2 = square(2, &[zero, one, Z::from_real(-1.), zero])?;
    let energy_array: [f64; 17] = std::array::from_fn(|i| -2. + i as f64 * 0.25);
    let mesh = [4, 5, 6];

    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<79>(line).ok_or("expected 79 interpolation inputs")?)?;
        let kpt = v[..3].try_into()?;
        let ef = v[5];
        let width = v[7];
        let degen_thr = (v[8] != 0.).then_some(1e-7);
        let spin_decomp = v[9] != 0.;
        let lwindow = (v[11] != 0.).then_some(&window);
        let ndeg = v[12] as i32;
        let space = RealSpace {
            irvec: &[[0; 3], [1, -1, 1], [-1, 1, -1]],
            crvec: &[[0.; 3], [1.2, -1., 0.8], [-1.2, 1., -0.8]],
            ndegen: &[1, ndeg, ndeg],
        };
        let z = complex_pairs::<f64>(&v[13..]);
        let blocks = z[..24]
            .chunks_exact(4)
            .map(|item| square(2, item))
            .collect::<Result<Vec<_>, _>>()?;
        let overlap = square(3, &z[24..])?;
        let hh_r = fourier_q_to_R(&blocks[..3], &points, space.irvec)?;
        let bands = wham_get_eig_deleig(&space, kpt, &hh_r, degen_thr)?;
        let mut out = Vec::with_capacity(737);
        out.extend(labels[..7].iter().flatten().copied().map(f64::from));
        out.extend(neighbours.iter().flatten().copied());
        for i in 1..=2 {
            out.push(f64::from(get_win_min(i, lwindow)?.ok_or("empty window")?));
        }
        out.extend(pw90common_get_occ(&bands.eig, ef));
        let spacing = dos_get_levelspacing(&bands.del_eig, mesh, &recip);
        out.extend([
            kmesh_spacing_singleinteger(&recip, 7),
            kmesh_spacing_mesh(&recip, mesh),
        ]);
        out.extend_from_slice(&spacing);
        matrices(&mut out, &hh_r)?;
        matrices(&mut out, std::slice::from_ref(&bands.HH))?;
        matrices(&mut out, &bands.delHH)?;
        for combined in [
            pw90common_fourier_R_to_k_new(&space, kpt, &hh_r)?,
            pw90common_fourier_R_to_k_new_second_d(&space, kpt, &hh_r)?,
        ] {
            matrices(&mut out, &[combined.value])?;
            matrices(&mut out, &combined.first)?;
            matrices(&mut out, &combined.second)?;
        }
        let (s, h) = get_gauge_overlap_matrix(
            Gauge {
                ik: 1,
                ns: 2,
                v_matrix: &u1,
            },
            Gauge {
                ik: 2,
                ns: 2,
                v_matrix: &u2,
            },
            &overlap,
            lwindow,
            &energy,
        )?;
        matrices(&mut out, &[s, h])?;
        out.extend_from_slice(&bands.eig);
        components(&mut out, &bands.del_eig);
        let da = wham_get_D_h_a(&bands.delHH[0], &u1, &bands.eig, ef)?;
        matrices(&mut out, &[da])?;
        matrices(&mut out, &wham_get_D_h(&bands.delHH, &u1, &bands.eig)?)?;
        matrices(
            &mut out,
            &wham_get_D_h_P_value(&bands.delHH, &u1, &bands.eig, 0.125)?,
        )?;

        let blank = square(2, &[zero; 4])?;
        let spin_r: [[_; 3]; 3] =
            std::array::from_fn(|i| [blocks[3 + i].clone(), blank.clone(), blank.clone()]);
        let spin = SpinOperators::at_k(
            &space,
            kpt,
            &bands.UU,
            spin_r.each_ref().map(|s| s.as_slice()),
        )?;
        components(&mut out, &spin_get_S(&spin)?);
        let projection = spin_get_nk(&spin, v[3], v[4])?;
        out.extend_from_slice(&projection);
        out.extend(bands.eig.iter().map(|&e| MinusFermiDerivative(e, ef, v[6])));
        let grid = EnergyGrid {
            energy_array: &energy_array,
            eig_k: &bands.eig,
            smr_index: 0,
            num_elec_per_state: 1,
            spn_nk: spin_decomp.then_some(projection.as_slice()),
        };
        let indices = &[2, 1][..v[10] as usize];
        let fixed = Smearing::Fixed(width);
        let adaptive = Smearing::Adaptive {
            levelspacing_k: &spacing,
            adpt_smr_fac: 16.,
            adpt_smr_max: 0.75,
        };
        let mut append = |values: Vec<f64>, len: usize| {
            assert_eq!(values.len(), if spin_decomp { len } else { len / 3 });
            let end = out.len() + len;
            out.extend(values);
            out.resize(end, 0.);
        };
        for scheme in [fixed, adaptive] {
            append(dos_get_k(&grid, scheme, Some((indices, &bands.UU)))?, 51);
        }
        append(TDF_kpt(&grid, &bands.del_eig, width, 3.)?, 306);
        word_record(output, out)?;
        Ok(())
    })
}
