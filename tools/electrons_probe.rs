//! Complete serial NC fixed-field observations in QE column order.
pub mod probe_values;

mod nc_probe;
use probe_values::complex_words;

fn main() -> probe_values::ProbeResult {
    nc_probe::run(|ions, psi, ethr, words| {
        let n = ions.basis.npwx() as usize;
        let h = ions.basis.at_k(1, ions.tpiba2)?;
        words.extend([n as f64, ions.points[0].projectors.nkb as f64, ions.nelec]);
        words.extend(
            ions.basis
                .klist()
                .igk_k
                .as_ref()
                .ok_or("no G indices")?
                .as_defined_slice()?
                .iter()
                .map(|&j| f64::from(j)),
        );
        words.extend(h.g2kin());
        words.extend(&ions.dvan);
        words.extend(complex_words(&ions.points[0].projectors.vkb));
        words.push(ions.v_of_0);
        words.extend(&ions.vltot);
        let potential = ions.bare_potential()?;
        let (h_diag, s_diag) = ions.diagonals(1, &potential)?;
        words.extend(h_diag);
        words.extend(s_diag);
        words.extend(complex_words(&ions.apply(&potential, &psi)?[0]));
        ions.fixed(psi, &potential, ethr)
    })
}
