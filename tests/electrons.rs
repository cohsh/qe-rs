//! Invariants of the restricted PW calculation, independent of the QE comparison.
use qe_rs::constants::{e2, fpi};
use qe_rs::fortran::Complex64 as Z;
use qe_rs::pw::electrons::{CubicCell, Density, StationaryIons};
use qe_rs::pw::mix::Mixer;
use qe_rs::pw::self_consistency::ScfControl;
use std::path::Path;

fn ion() -> StationaryIons {
    CubicCell::diagnostic()
        .prepare(Path::new("tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf"))
        .unwrap()
}

#[test]
fn scalar_field_retains_charge_and_removes_the_hartree_zero_mode() {
    let ions = ion();
    let grid = ions.basis.density_grid().unwrap();
    let r = vec![ions.nelec / ions.omega; ions.basis.nnr()];
    let g = grid.rho_r2g_1spin(&r).unwrap();
    assert_eq!(g[0].re, ions.nelec / ions.omega);
    assert!(g[1..].iter().all(|z| *z == Z::default()));
    assert_eq!(grid.rho_g2r_1spin(&g).unwrap(), r);
    let (vh, ehart, charge) = ions.v_h(&g).unwrap();
    assert_eq!((ehart, charge), (0., ions.nelec));
    assert!(vh.iter().all(|v| *v == 0.));
    let (vxc, etxc, vtxc) = ions.v_xc(&r).unwrap();
    assert!(etxc < 0. && vtxc < etxc);
    assert!((vtxc - ions.nelec * vxc[0]).abs() < 1.0e-12);
    assert!(grid.rho_r2g_1spin(&r[1..]).is_err());
    assert!(grid.rho_g2r_1spin(&g[1..]).is_err());
}

#[test]
fn one_history_mixing_uses_the_unmixed_pair_and_resets_after_convergence() {
    let ions = ion();
    let mut mix = Mixer::default();
    let mut g = vec![Z::default(); ions.basis.gg().len()];
    g[0].re = ions.nelec / ions.omega;
    let mut out = g.clone();
    out[1].im = 0.125;
    let density = |of_g: &[Z]| Density {
        of_g: of_g.to_vec(),
        ..Default::default()
    };
    let step = |mix: &mut Mixer, input: &[Z], output: &[Z], minimum: f64| {
        let (input, output) = (density(input), density(output));
        mix.mix_rho(&ions, &input, &output, 0.25, 1.0e-12, minimum)
            .unwrap()
    };
    let retry = step(&mut mix, &g, &out, 1.0e6);
    assert!(retry.next.is_none());
    let first = step(&mut mix, &g, &out, 0.);
    assert_eq!(
        first.dr2,
        0.125f64.powi(2) * e2 * fpi / ions.tpiba2 * ions.omega * 0.5
    );
    let next = first.next.unwrap().of_g;
    assert_eq!(next[1].im, 0.03125);
    let second = step(&mut mix, &next, &out, 0.);
    assert!((second.next.unwrap().of_g[1].im - 0.125).abs() < 1.0e-14);
    let last = step(&mut mix, &out, &out, 0.);
    assert!(last.next.is_none());
    assert_eq!(last.dr2, 0.);
    assert_eq!(step(&mut mix, &g, &out, 0.).next.unwrap().of_g, next);
}

#[test]
fn malformed_subspaces_and_empty_scf_requests_fail_before_iteration() {
    let ions = ion();
    let zeros = vec![Z::default(); 4 * ions.basis.npwx() as usize];
    let bare = ions.bare_potential().unwrap();
    assert_eq!(bare.vrs, ions.vltot);
    assert_eq!(bare.deeq, ions.dvan);
    assert!(ions.fixed(zeros[1..].to_vec(), &bare, 1.0e-13).is_err());
    assert!(ions.fixed(zeros.clone(), &bare, f64::NAN).is_err());
    let mut short = [bare.clone(), bare];
    short[0].vrs.pop().unwrap();
    short[1].deeq.pop().unwrap();
    for potential in &short {
        assert!(ions.fixed(zeros.clone(), potential, 1.0e-13).is_err());
    }
    assert!(
        ions.electrons_scf(
            zeros,
            ScfControl {
                ethr: 1.0e-13,
                tr2: 1.0e-10,
                alphamix: 0.3,
                electron_maxstep: 0
            }
        )
        .is_err()
    );
}
