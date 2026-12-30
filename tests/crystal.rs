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

#[test]
fn repeated_potential_in_two_species_matches_the_single_species_limit() -> Result<()> {
    // Reverse species order relative to atom order. The projector blocks
    // must still act on the same sites, including for the nonlocal force.
    let two = INPUT
        .replace("ntyp = 1", "ntyp = 2")
        .replace(
            "ATOMIC_SPECIES",
            "ATOMIC_SPECIES\nAr2 39.948 Ar_ONCV_PBE-1.0.upf",
        )
        .replace("Ar 0.45", "Ar2 0.45");
    let a = prepare(INPUT)?;
    let b = prepare(&two)?;
    assert_eq!(b.cell.ityp, [1, 0]);
    assert_eq!(a.nelec, b.nelec);
    let psi = a.init_wfc(1)?;
    let nb = a.basis.npwx() as usize;
    for (x, y) in a
        .apply(&a.vltot, &psi[..nb])?
        .iter()
        .zip(b.apply(&b.vltot, &psi[..nb])?)
    {
        assert!((x.re - y.re).abs() + (x.im - y.im).abs() < 1.0e-12);
    }
    assert!((a.ewald()? - b.ewald()?).abs() < 1.0e-12);
    assert_eq!(
        a.force_us(&psi, &[0.25, 0.75])?,
        b.force_us(&psi, &[0.25, 0.75])?
    );
    assert!(prepare(&two.replace("Ar2 39.948", "Ar 39.948")).is_err());
    Ok(())
}

#[test]
fn metallic_input_uses_the_weighted_spectrum_in_ry() -> Result<()> {
    for (name, ngauss) in [("gaussian", 0), ("mp", 1), ("cold", -1), ("fd", -99)] {
        let input = INPUT.replace(
            "occupations = 'fixed'",
            &format!("occupations='smearing', smearing='{name}', degauss=0.05, nbnd=10"),
        );
        let ions = prepare(&input)?;
        let smear = ions.smearing.unwrap();
        assert_eq!((ions.nbnd, smear.ngauss, smear.degauss), (10, ngauss, 0.05));
        let levels: Vec<_> = (0..20).map(|i| 0.02 * (i % 10) as f64).collect();
        let (wg, ef, demet) = ions.weights(&levels)?;
        assert!((wg.iter().sum::<f64>() - ions.nelec).abs() < 1.0e-10);
        assert!(ef.is_finite() && demet.is_finite());
        assert_eq!(wg[7] * 2., wg[17]);
        assert!(ions.weights(&levels[1..]).is_err());
    }
    Ok(())
}
