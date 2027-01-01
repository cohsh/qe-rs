//! Independent checks of the ground state with an ultrasoft potential.
use qe_rs::fortran::Complex64 as Z;
use qe_rs::pw::electrons::{Result, StationaryIons};
use qe_rs::pw::read_cards_module::read_cards;
use qe_rs::pw::read_namelists_module::split_input;
use qe_rs::pw::self_consistency::ScfResult;
use std::path::Path;

/// Two gold atoms without symmetry, the second one displaced along x by a
/// distance in bohr. The cutoffs are far below convergence. The error of a
/// force is of first order in the error of the density, which requires a
/// lower threshold than the energy alone.
fn dimer(dx: f64) -> Result<(StationaryIons, ScfResult)> {
    let text = format!(
        "&CONTROL
           calculation='scf', pseudo_dir='.', tprnfor=.true.
         /
         &SYSTEM
           ibrav=1, celldm(1)=7.0, nat=2, ntyp=1, nbnd=16,
           ecutwfc=4.0, ecutrho=32.0, input_dft='PZ', nosym=.true., noinv=.true.,
           occupations='smearing', smearing='gaussian', degauss=0.05
         /
         &ELECTRONS
           conv_thr=1.0d-13, diago_thr_init=1.0d-6, diago_full_acc=.true.,
           mixing_beta=0.3, mixing_ndim=8
         /
         ATOMIC_SPECIES
         Au 196.96657 Au.pz-rrkjus_aewfc.UPF
         ATOMIC_POSITIONS bohr
         Au 0.0 0.0 0.0
         Au {:.6} 2.8 2.6
         K_POINTS tpiba
         1
         0.25 0.125 0.0625 1.0
        ",
        3.1 + dx
    );
    let (params, cards) = split_input(&text)?;
    let ions = read_cards(&cards, &params, Path::new("tests/fixtures/upf"))?;
    let scf = ions.crystal_scf(params.control, params.mixing_ndim)?;
    assert!(scf.converged);
    Ok((ions, scf))
}

fn overlap(a: &[Z], b: &[Z]) -> Z {
    a.iter().zip(b).fold(Z::default(), |sum, (a, b)| Z {
        re: sum.re + a.re * b.re + a.im * b.im,
        im: sum.im + a.re * b.im - a.im * b.re,
    })
}

#[test]
fn augmentation_charges_complete_the_norm_the_charge_and_the_force() -> Result<()> {
    let (ions, scf) = dimer(0.0)?;
    let state = &scf.state;
    assert!(ions.okvan() && ions.basis.doublegrid());
    assert_eq!(ions.nelec, 22.0);
    // The bands are orthonormal with S and not without it.
    let lda = ions.basis.npwx() as usize;
    let mut largest = 0.0_f64;
    for (i, evc) in state.evc.chunks_exact(lda).enumerate() {
        for (j, spsi) in state.spsi.chunks_exact(lda).enumerate() {
            let z = overlap(evc, spsi);
            let one = if i == j { 1.0 } else { 0.0 };
            assert!((z.re - one).abs() + z.im.abs() < 1.0e-9, "{i} {j} {z:?}");
        }
        largest = largest.max((overlap(evc, evc).re - 1.0).abs());
    }
    assert!(largest > 1.0e-2, "{largest}");
    // Their density holds all electrons, a part of them in the
    // augmentation charges.
    assert!((state.charge - ions.nelec).abs() < 1.0e-8);
    let mean = state.rho.of_r.iter().sum::<f64>() / state.rho.of_r.len() as f64;
    assert!((mean * ions.omega - ions.nelec).abs() < 1.0e-8);
    // The force on an atom, before the net force of the cell is removed,
    // is the negative derivative of the free energy. Simpson's rule
    // integrates it over the displacement without an error of second order
    // in the step.
    let force = |ions: &StationaryIons, scf: &ScfResult| -> Result<f64> {
        let parts = ions.forces(scf)?;
        let terms = [parts.forcelc, parts.forcenl, parts.forceion, parts.forcescc];
        Ok(terms.iter().map(|term| term[1][0]).sum())
    };
    let step = 5.0e-3;
    let energy =
        |scf: &ScfResult| -> Result<f64> { Ok(scf.iterations.last().ok_or("no iteration")?.etot) };
    let (backward, forward) = (dimer(-step)?, dimer(step)?);
    let central = (energy(&backward.1)? - energy(&forward.1)?) / (2.0 * step);
    let forces = [
        force(&backward.0, &backward.1)?,
        force(&ions, &scf)?,
        force(&forward.0, &forward.1)?,
    ];
    let mean = (forces[0] + 4.0 * forces[1] + forces[2]) / 6.0;
    // The difference quotient must exceed the allowed difference by far.
    assert!(central.abs() > 1.0e-3, "{central}");
    assert!((mean - central).abs() < 2.0e-5, "{forces:?} {central}");
    Ok(())
}
