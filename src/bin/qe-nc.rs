//! Diagnostic single-k calculation. This is not the pw.x input interface.
use qe_rs::fortran::Complex64;
use qe_rs::pw::electrons::{CubicCell, Result};
use qe_rs::pw::self_consistency::ScfControl;
use qe_rs::xc::glibc_random::{GlibcRandomHost, RAND_MAX, rand};
use std::{env, path::Path};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let mode = args
        .next()
        .ok_or("usage: qe-nc fixed|scf INPUT.upf [--density]")?;
    let path = args.next().ok_or("missing UPF input")?;
    let density = match args.next() {
        None => false,
        Some(s) if s == "--density" && args.next().is_none() => true,
        _ => return Err("unexpected argument".into()),
    };
    let ions = CubicCell::diagnostic().prepare(Path::new(&path))?;
    let n = ions.basis.npwx() as usize;
    let nbnd = (ions.nelec / 2.) as usize;
    // Shared deterministic generator for these trial vectors only.
    let host = GlibcRandomHost::default();
    let component = || 2. * f64::from(rand(&host)) / f64::from(RAND_MAX) - 1.;
    let evc = (0..n * nbnd)
        .map(|_| Complex64 {
            re: component(),
            im: component(),
        })
        .collect();
    println!("diagnostic cubic cell, {n} plane waves, {nbnd} occupied bands, one complex k point");
    let ethr = 1.0e-13;
    let state = if mode == "fixed" {
        ions.fixed(evc, &ions.bare_potential()?, ethr)?
    } else if mode == "scf" {
        println!("Explicit Slater/PZ LDA override, uniform starting density");
        let scf = ions.electrons_scf(
            evc,
            ScfControl {
                ethr,
                tr2: 1.0e-10,
                alphamix: 0.3,
                electron_maxstep: 100,
            },
        )?;
        for (i, e) in scf.iterations.iter().enumerate() {
            println!(
                "step {}  energy_Ry {:.15e}  dr2_Ry {:.15e}",
                i + 1,
                e.etot,
                e.dr2
            );
        }
        if !scf.converged {
            return Err("SCF iteration limit reached".into());
        }
        scf.state
    } else {
        return Err("expected fixed or scf".into());
    };
    println!("eigenvalues_Ry {:?}", state.solver.e);
    println!("occupations {:?}", state.wg);
    println!("band_energy_Ry {:.15e}", state.eband);
    println!("electrons {:.15e}", state.charge);
    if density {
        println!("density_electrons_per_bohr3 {:?}", state.rho.of_r);
    }
    Ok(())
}
