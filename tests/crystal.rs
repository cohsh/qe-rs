//! Regression tests of the serial crystal path with a bundled NC potential.
use qe_rs::pw::electrons::{Result, StationaryIons};
use qe_rs::pw::read_cards_module::read_cards;
use qe_rs::pw::read_namelists_module::split_input;
use std::path::Path;

const INPUT: &str = include_str!("pw/ar.in");

fn prepare(text: &str) -> Result<StationaryIons> {
    let (params, cards) = split_input(text)?;
    read_cards(&cards, &params, Path::new("tests/fixtures/upf"))
}

#[test]
fn cutoff_and_atom_input_set_the_actual_distinct_k_bases() -> Result<()> {
    let ions = prepare(INPUT)?;
    let basis = &ions.basis;
    assert_eq!(ions.points.len(), 2);
    let ngk: Vec<_> = ions.points.iter().map(|point| point.h_diag.len()).collect();
    assert_ne!(ngk[0], ngk[1]);
    assert_eq!(basis.npwx() as usize, *ngk.iter().max().unwrap());
    let wk = basis.klist().wk.as_ref().unwrap().as_defined_slice()?;
    assert_eq!(wk, &[2. / 3., 4. / 3.]);
    let density = ions.potinit()?;
    assert!((ions.nelec - density.of_g[0].re * ions.omega).abs() < 1.0e-12);
    let larger = prepare(&INPUT.replace("ecutwfc = 2.6", "ecutwfc = 4.2"))?;
    assert!(larger.basis.nnr() > basis.nnr() && larger.basis.gg().len() > basis.gg().len());
    Ok(())
}

#[test]
fn explicit_cell_and_lattice_coordinates_select_the_same_operators() -> Result<()> {
    let free =
        INPUT.replace("ibrav = 1", "ibrav = 0") + "\nCELL_PARAMETERS alat\n1 0 0\n0 1 0\n0 0 1\n";
    let (a, b) = (prepare(INPUT)?, prepare(&free)?);
    assert_eq!(a.basis.gg(), b.basis.gg());
    assert_eq!(a.vltot, b.vltot);
    assert_eq!(a.points[1].projectors.vkb, b.points[1].projectors.vkb);
    Ok(())
}

#[test]
fn spectral_gradient_and_divergence_obey_integration_by_parts() -> Result<()> {
    let ions = prepare(&INPUT.replace("'PZ'", "'PBE'"))?;
    let rho = ions.potinit()?;
    let gradient = ions.fft_gradient_g2r(&rho.of_g)?;
    let laplacian = ions.fft_graddot(&gradient)?;
    let norm: f64 = gradient.iter().flatten().map(|v| v * v).sum();
    let dot: f64 = rho.of_r.iter().zip(&laplacian).map(|(a, b)| a * b).sum();
    assert!(norm > 0. && (norm + dot).abs() < 1.0e-12 * norm);
    assert!(ions.fft_graddot(&gradient[1..]).is_err());
    assert!(ions.fft_gradient_g2r(&rho.of_g[1..]).is_err());
    Ok(())
}

#[test]
fn unsupported_settings_and_overlapping_atoms_are_rejected() {
    for (key, value) in [
        ("ntyp = 1", "ntyp = 2"),
        ("occupations = 'fixed'", "occupations = 'smearing'"),
        ("0.45 0.40 0.37", "0 0 1"),
        ("'PZ'", "'unsupported'"),
        ("nosym = .true.", "nosym = .false."),
        ("ecutwfc = 2.6", "ecutwfc = 2.6, ecutrho = 16"),
        ("nat = 2", "nat=2, nspin=2"),
    ] {
        assert!(prepare(&INPUT.replace(key, value)).is_err(), "{key}");
    }
}
