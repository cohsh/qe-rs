//! Isotropic pairing and Coulomb kernel observations.
pub mod probe_values;
use probe_values::{complex_pairs, complex_words, fields, parse_values, word_record};
use qe_rs::epw::{
    longrange::{Slab, compute_umn_f, find_gmin, find_min_qG},
    low_lvl::{create_interval, find_minimum, fractrasl},
    supercond::{crit_temp_solver, gamma_acont, gen_freqgrid_raxis},
    supercond_iso::Spectrum,
};
use qe_rs::fortran::{Complex64, FArray};
fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<101>(line).ok_or("invalid EPW controls")?)?;
        let dwsph = v[0];
        let wsph = gen_freqgrid_raxis(6, dwsph);
        let ws = gen_freqgrid_raxis(5, dwsph);
        let spectrum = Spectrum {
            wsph: &wsph,
            dwsph,
            a2f_tmp: &v[10..16],
        };
        let mut values = ws.clone();
        values.extend(spectrum.kernel_iso_iaxis(&[0, 1, 2, 3], v[1])?);
        let (d, z) = spectrum.kernel_iso_analytic_cont(&ws, &v[16..20], &v[20..24], v[2])?;
        values.extend(d);
        values.extend(z);
        let mut gammas = Vec::new();
        for &omega in &ws {
            for (j, &omegap) in ws.iter().enumerate() {
                let (p, m) = spectrum.kernel_raxis(omega, omegap, &v[24..30], v[30 + j])?;
                values.extend(complex_words(&[p, m]));
                let (gp, gm) = gamma_acont(omega, omegap, v[1])?;
                gammas.extend([gp, gm]);
            }
        }
        values.extend(gammas);
        let (eigen, niter) = crit_temp_solver(3, &v[35..44], 100, 1.0e-10)?;
        values.extend([eigen, niter as f64]);
        let bg = [[1., -0.25, 0.], [0., 1., 0.], [0., 0., 0.5]];
        let q = v[7..10].try_into()?;
        values.extend(find_min_qG(q, &bg)?.map(f64::from));
        let (igmin, qqcut) = find_gmin(q, &bg)?;
        values.extend(igmin.map(f64::from));
        values.push(qqcut);
        let layer = Slab {
            at33: 2.,
            alat: 4.,
            thickn_2d: v[3],
            epsi_2d: v[4],
            tz_ref: v[5],
            alph: v[6],
        };
        let (kern, dkern) = layer.kernel_2d(q, v[19])?;
        values.extend(complex_words(&[kern, dkern]));
        let kk = FArray::from_vec([2; 2], [1; 2], complex_pairs(&v[44..52]))?;
        let kq = FArray::from_vec([2; 2], [1; 2], complex_pairs(&v[52..60]))?;
        let overlap = compute_umn_f(&kk, &kq)?;
        values.extend(complex_words(overlap.as_defined_slice()?));
        let mut evc = complex_pairs(&v[60..92]);
        let npol = v[100] as usize;
        fractrasl(
            4,
            npol,
            &[3, 2, 4],
            &mut evc[..8 * npol],
            &complex_pairs(&v[92..100]),
            Complex64 { re: 0.5, im: 0.125 },
        )?;
        values.extend(complex_words(&evc));
        let grid = [1, 3, 4, 6, 18, 90, 170, 191, 210];
        let (val, pos) = create_interval(&grid[..7 + npol], 4)?;
        values.push(find_minimum(spectrum.a2f_tmp).ok_or("empty spectrum")? as f64);
        values.extend(val.into_iter().map(f64::from));
        values.extend(pos.into_iter().map(|x| x as f64));
        word_record(out, values)?;
        Ok(())
    })
}
