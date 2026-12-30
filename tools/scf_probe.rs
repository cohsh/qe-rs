//! One-history scalar SCF, all energy components and the converged density.
mod nc_probe;
pub mod probe_values;
use qe_rs::pw::self_consistency::ScfControl;

fn main() -> probe_values::ProbeResult {
    nc_probe::run(|ions, psi, ethr, words| {
        let control = ScfControl {
            ethr,
            tr2: 1.0e-10,
            alphamix: 0.3,
            electron_maxstep: 100,
        };
        let scf = ions.electrons_scf(psi, control)?;
        if !scf.converged {
            return Err("unconverged SCF".into());
        }
        words.push(scf.iterations.len() as f64);
        for e in &scf.iterations {
            words.extend([
                e.eband, e.etxc, e.ehart, e.ewld, e.deband, e.descf, e.etot, e.dr2,
            ]);
        }
        words.resize(1 + 8 * control.electron_maxstep, 0.);
        words.extend([scf.potential.vtxc, scf.potential.charge]);
        words.extend(&scf.potential.v);
        Ok(scf.state)
    })
}
