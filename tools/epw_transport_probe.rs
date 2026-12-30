//! Serial EPW screening, self-energy and field derivatives for a two-temperature mesh.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, parse_values, word_record};
use qe_rs::epw::low_lvl::{degen_sort, eqvect_strict, rotate_cart, s_crystocart};
use qe_rs::epw::screening::{H_eps, Screening};
use qe_rs::epw::selfen::{Phonon, get_eps_mahan, get_vbm_cbm};
use qe_rs::epw::transport_mag::{Fields, Neighbours, Symmetry, select_k, unfold_k};
use qe_rs::epw::utilities::{Bands, Broadening, compute_dos};
use qe_rs::fortran::{ArrayError, Complex64 as Z, FArray};

const AT: [[f64; 3]; 3] = [[1., 0., 0.], [0.25, 1., 0.], [0., 0., 1.]];
const BG: [[f64; 3]; 3] = [[1., -0.25, 0.], [0., 1., 0.], [0., 0., 1.]];
const MESH: [i32; 3] = [3, 2, 1];
const TEMPERATURE: [f64; 2] = [0.0078125, 0.03125];
const SYMMETRIES: [[[i32; 3]; 3]; 2] = [
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
];

fn velocity<const D: usize>(shape: [usize; D], values: &[f64]) -> Result<FArray<Z, D>, ArrayError> {
    let mut matrix = FArray::uninitialized(shape, [1; D])?;
    matrix.fill(Z::default());
    for (v, column) in values.chunks_exact(3).enumerate() {
        let offset = 27 * (v / 3) + 12 * (v % 3);
        for (i, &x) in column.iter().enumerate() {
            matrix.set_linear(offset + i, Z::from_real(x))?;
        }
    }
    Ok(matrix)
}

fn thermal(v: &[f64], out: &mut Vec<f64>) -> probe_values::ProbeResult {
    let mp_mesh_k = v[2] > 0.;
    let inv_tau = FArray::from_vec(
        [2, 3, 2],
        [1; 3],
        vec![1., 2., 0., 0., 3., 4., 5., 6., 7., 8., 0., 0.],
    )?;
    let selected = select_k(&inv_tau)?;
    let mapping = FArray::from_vec([2, 3], [1; 2], (1..=6).collect())?;
    let expanded = unfold_k(&selected, &mapping, 6)?;
    for list in [
        selected.nkpt_ibztau.as_slice(),
        selected.kpt_ibztau2ibz.as_defined_slice()?,
        expanded.kpt_ibztau2bz.as_defined_slice()?,
        expanded.kpt_bz2bztau.as_defined_slice()?,
        expanded.kpt_bztau2bz.as_defined_slice()?,
    ] {
        out.extend(list.iter().copied().map(f64::from));
    }
    let input = Fields {
        etf_all: &FArray::from_vec([2, 3], [1; 2], v[12..18].to_vec())?,
        vkk_all: &FArray::from_vec([3, 2, 3], [1; 3], v[24..42].to_vec())?,
        inv_tau: &inv_tau,
        f_serta: &FArray::from_vec([3, 2, 3, 2], [1; 4], v[117..].to_vec())?,
        spin_fac: 2.,
        mesh: MESH,
    };
    let sym = Symmetry {
        map: &expanded,
        s_bztoibz: &[1, 2, 1, 2, 1, 2],
        s: &SYMMETRIES,
        at: &AT,
        bg: &BG,
    };
    let unfolded = input.unfold_all(&selected, &sym)?;
    for data in [&input.create_all(&selected)?, &unfolded] {
        out.extend_from_slice(data.etf_all_b.as_defined_slice()?);
        out.extend_from_slice(data.vkk_all_b.as_defined_slice()?);
        out.extend_from_slice(data.inv_tau_b.as_defined_slice()?);
        out.extend_from_slice(data.f_serta_b.as_defined_slice()?);
        out.extend_from_slice(&data.wkf_all_b);
    }
    let labels: Vec<i32> = (1..=4)
        .flat_map(|i| {
            if mp_mesh_k {
                [i, i + 1, i + 2, 0, 6, i]
            } else {
                [i, i % 4 + 1, (i + 1) % 4 + 1, 0, 4, i]
            }
        })
        .collect();
    let adjacent = Neighbours {
        map_neigh: &FArray::from_vec([6, 4, 2], [1; 3], labels.repeat(2))?,
        kpt_bz2bztau: mp_mesh_k.then_some(&expanded.kpt_bz2bztau),
        lfast_kmesh: mp_mesh_k,
        alat: 4.,
    };
    let f = &unfolded.f_serta_b;
    for derivative in [
        adjacent.k_derivative_cart(f, [0.25, 0.5, 0.125])?,
        adjacent.k_derivative_crys(f, MESH, &AT)?,
    ] {
        out.extend_from_slice(derivative.df_in.as_defined_slice()?);
    }
    Ok(())
}

fn main() -> probe_values::ProbeResult {
    let wkf = FArray::from_vec([4], [1], vec![0.5, 0., 0.5, 0.])?;
    let screening = Screening {
        at: &AT,
        bg: &BG,
        alat: 4.,
        omega: 64.,
        nel: 2.,
        fermi_diff: 0.875,
        epsil: &[[4., 0., 0.], [0., 3., 0.], [0., 0., 2.]],
    };
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<153>(line).ok_or("expected EPW transport data")?)?;
        let mut out = Vec::new();
        let order = v[5] as i32;
        let xqf: [f64; 3] = v[6..9].try_into()?;
        let wq = &v[9..12];
        let etf = FArray::from_vec([3, 4], [1; 2], v[12..24].to_vec())?;
        let bands = Bands {
            etf: &etf,
            vmef: &velocity([3, 3, 3, 4], &v[24..60])?,
            ibndmin: 2,
            nbndfst: 2,
        };
        let vmefp = velocity([3, 3, 3], &v[60..69])?;
        let epf17 = FArray::from_vec([2, 2, 3, 2], [1; 4], complex_pairs(&v[69..117]))?;
        let (repeated, labels) = degen_sort(etf.as_defined_slice()?);
        out.push(f64::from(repeated as u8));
        out.extend(labels.into_iter().map(f64::from));
        out.push(f64::from(eqvect_strict(xqf, [0.; 3], 1.0e-5) as u8));
        out.extend(rotate_cart(xqf, &SYMMETRIES[1], &AT, &BG));
        out.extend(s_crystocart(&SYMMETRIES[1], &AT, &BG).into_iter().flatten());
        for width in [0., 0.03125] {
            out.push(compute_dos(order, width, 0., &etf, &wkf)?);
        }
        let (evbm, ecbm) = get_vbm_cbm(&etf, 0.)?;
        out.extend([evbm, ecbm, get_eps_mahan(xqf[0], 0.75, 1.25)]);
        let widths = |mesh| Broadening {
            alat: 4.,
            bg: &BG,
            mesh,
        };
        out.extend_from_slice(
            widths([4, 3, 2])
                .broadening(&bands, 1, wq, &vmefp)?
                .as_defined_slice()?,
        );
        out.extend(widths(MESH).broadening_imp(&bands, 1)?);
        let mut qtf = [0.; 2];
        for (value, temp) in qtf.iter_mut().zip(TEMPERATURE) {
            for ctype in [-1, 1] {
                screening.calc_qtf2_therm(temp, 0., 0.03125, ctype, &etf, &wkf, value)?;
            }
        }
        let mut q = xqf;
        let mut w = wq.to_vec();
        out.extend(qtf);
        out.extend(screening.calc_epstf_therm(&mut q, &qtf)?);
        out.extend(complex_words(&screening.tf_epsilon(&mut q, 3)?));
        out.extend(complex_words(&screening.rpa_epsilon(
            &mut q,
            &mut w,
            0.75,
            0.125,
            v[3] > 0.,
        )?));
        out.extend(complex_words(&[H_eps(Z {
            re: q[0],
            im: 0.125,
        })?]));
        out.extend(q);
        out.extend(w);
        let phonon = |gtemp| Phonon {
            bands: &bands,
            wkf: &wkf,
            epf17: &epf17,
            xqf,
            wq,
            shortrange: v[0] > 0.,
            eps_acoustic: 1.0e-6,
            ef: 0.,
            fsthick: v[4],
            ef0: 0.,
            gtemp,
            degaussw0: 0.03125,
        };
        let results = TEMPERATURE
            .into_iter()
            .map(|temp| {
                phonon(temp).selfen_phon_q(order, 0.0625, order, v[1] > 0., &[0., 0.0625, 0.125])
            })
            .collect::<Result<Vec<_>, _>>()?;
        for field in 0..4 {
            for response in &results {
                out.extend(
                    response
                        .modes
                        .iter()
                        .map(|m| [m.lambda, m.lambda_v, m.gamma, m.gamma_v][field]),
                );
            }
        }
        out.extend(results[1].modes.iter().map(|m| m.pi_0));
        for (i, m) in results[1].modes.iter().enumerate() {
            out.push(phonon(TEMPERATURE[1]).omega_dyn_sc(i, m.pi_0)?);
        }
        for imaginary in [false, true] {
            for response in &results {
                let spectrum = if imaginary {
                    &response.gammai_all
                } else {
                    &response.pir_all
                };
                out.extend_from_slice(spectrum.as_defined_slice()?);
            }
        }
        thermal(&v, &mut out)?;
        word_record(output, out)?;
        Ok(())
    })
}
