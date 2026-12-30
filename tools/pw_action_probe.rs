//! Serial plane-wave action. Each record supplies a mesh and a block of bands.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, integer_fields, parse_values, word_record};
use qe_rs::fortran::{Complex64, FArray};
use qe_rs::pw::{FftDimensions, geometry::kpoint_grid, hamiltonian::PlaneWaveBasis};

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, lines, out| {
        let v = parse_values(line.split_whitespace())?;
        if v.len() != 12 {
            return Err("missing plane-wave controls".into());
        }
        let [nr1, nr2, nr3, ngm, nk1, k1, ik, m, lda] = integer_fields(&v[..9])?;
        let (gcutm, gcutw, tpiba2) = (v[9], v[10], v[11]);
        let at = FArray::from_vec([3, 3], [1, 1], vec![1., 0., 0., 0., 1., 0., 0., 0., 1.])?;
        let bg = probe_values::vectors(at.as_defined_slice()?, 0);
        let s = bg.map(|col| col.map(|x| x as i32));
        let grid = kpoint_grid(1, true, false, &[s], &[0], &bg, nk1, k1, 0, 0, nk1, 1, 1, 0)?;
        let basis = PlaneWaveBasis::new(
            &at,
            &at,
            gcutm,
            gcutw,
            FftDimensions { nr1, nr2, nr3 },
            ngm,
            grid,
        )?;
        let h = basis.at_k(ik, tpiba2)?;
        let n = h.g2kin().len();
        let (lda, m) = (usize::try_from(lda)?, usize::try_from(m)?);
        let nnr = basis.nnr();
        let size = lda
            .checked_mul(m)
            .and_then(|rows| rows.checked_mul(2))
            .and_then(|count| count.checked_add(nnr))
            .ok_or("invalid band dimensions")?;
        let values = probe_values::read_values(lines, size)?;
        let (potential, bands) = values.split_at(nnr);
        let psi = complex_pairs::<f64>(bands);
        let mut hpsi = vec![Complex64 { re: -7.0, im: 13.0 }; psi.len()];
        h.h_psi(lda, m, &psi, potential, &mut hpsi)?;
        let list = basis.klist();
        let mut words = vec![f64::from(list.nks), f64::from(basis.npwx()), n as f64];
        let indices = list.igk_k.as_ref().ok_or("missing igk")?;
        for ig in 1..=n as i32 {
            words.push(f64::from(*indices.get([ig, ik])?));
        }
        words.extend(h.g2kin());
        words.extend(h.wave().grid_indices().map(|i| i as f64));
        words.extend(basis.g().as_defined_slice()?);
        for axis in 1..=3 {
            words.push(*list.xk.get([axis, ik])?);
        }
        words.push(*list.wk.as_ref().ok_or("missing weights")?.get([ik])?);
        let mut f = vec![Complex64::default(); nnr];
        let mut band = vec![Complex64::default(); n];
        h.wave().wave_g2r(&psi[..n], &mut f)?;
        words.extend(complex_words(&f));
        h.wave().wave_r2g(&mut f, &mut band)?;
        words.extend(complex_words(&band));
        for column in psi.chunks_exact(lda) {
            h.local_band(&column[..n], potential, &mut f, &mut band)?;
            words.extend(complex_words(&band));
        }
        words.extend(complex_words(&hpsi));
        word_record(out, words)?;
        Ok(())
    })
}
