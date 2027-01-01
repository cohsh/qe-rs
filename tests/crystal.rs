//! Regression tests of the serial crystal path with a bundled NC potential.
use qe_rs::pw::compute_becsum::Becsum;
use qe_rs::pw::electrons::{Result, StationaryIons};
use qe_rs::pw::random_numbers::RandomNumbers;
use qe_rs::pw::read_cards_module::read_cards;
use qe_rs::pw::read_namelists_module::{StartingWfc, split_input};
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
    let ngk: Vec<_> = ions.points.iter().map(|point| point.npw).collect();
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
fn listed_points_unfold_by_the_lattice_rotations_missing_in_the_crystal() -> Result<()> {
    // The two atoms leave only the identity of the 48 cubic rotations. The
    // stars of the two points have 24 and 48 members.
    let ions = prepare(&INPUT.replace("nosym = .true.", "nosym = .false."))?;
    assert_eq!(ions.points.len(), 72);
    let wk = ions.basis.klist().wk.as_ref().unwrap().as_defined_slice()?;
    assert_eq!(wk.len(), 72);
    assert!(wk.iter().all(|w| (w - 1. / 36.).abs() < 1.0e-14));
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
        ("ecutwfc = 2.6", "ecutwfc = 2.6, ecutrho = 8"),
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
    let mut random = RandomNumbers::default();
    let psi = [
        a.init_wfc(1, 1, &mut random)?,
        a.init_wfc(2, 1, &mut random)?,
    ]
    .concat();
    let nb = a.basis.npwx() as usize;
    let hpsi = |ions: &StationaryIons| -> Result<_> {
        let [hpsi, spsi] = ions.apply(&ions.bare_potential()?, &psi[..nb])?;
        assert_eq!(spsi, psi[..nb]);
        Ok(hpsi)
    };
    for (x, y) in hpsi(&a)?.iter().zip(hpsi(&b)?) {
        assert!((x.re - y.re).abs() + (x.im - y.im).abs() < 1.0e-12);
    }
    assert!((a.ewald()? - b.ewald()?).abs() < 1.0e-12);
    let force = |ions: &StationaryIons| {
        let (vr, becsum) = (vec![0.; ions.basis.nnr()], Becsum::default());
        let bands = [&[0.25, 0.75][..], &[0.; 2]];
        ions.force_us(&psi, bands, &ions.bare_potential()?, &vr, &becsum)
    };
    assert_eq!(force(&a)?, force(&b)?);
    assert!(prepare(&two.replace("Ar2 39.948", "Ar 39.948")).is_err());
    Ok(())
}

#[test]
fn starting_orbitals_default_to_randomized_atomic_ones() -> Result<()> {
    let setting = "startingwfc = 'random',";
    assert!(INPUT.contains(setting));
    for (text, expected) in [
        (setting, StartingWfc::Random),
        ("startingwfc = 'atomic',", StartingWfc::Atomic),
        ("startingwfc = 'atomic+random',", StartingWfc::AtomicRandom),
        ("", StartingWfc::AtomicRandom),
    ] {
        let ions = prepare(&INPUT.replace(setting, text))?;
        assert_eq!(ions.starting_wfc, expected);
    }
    let saved = INPUT.replace(setting, "startingwfc = 'file',");
    assert!(split_input(&saved).is_err());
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

#[test]
fn collinear_spin_uses_two_ordered_k_blocks_and_density_records() -> Result<()> {
    let spin_input = INPUT.replace(
        "occupations = 'fixed'",
        "occupations='smearing', degauss=0.05, nspin=2, starting_magnetization(1)=0.25, nbnd=10",
    );
    let ions = prepare(&spin_input)?;
    assert_eq!(ions.nspin, 2);
    assert_eq!(ions.points.len(), 4);
    for i in 0..2 {
        assert!(std::rc::Rc::ptr_eq(&ions.points[i], &ions.points[i + 2]));
    }
    let weights = ions.basis.klist().wk.as_ref().unwrap().as_defined_slice()?;
    assert_eq!(weights, [1. / 3., 2. / 3., 1. / 3., 2. / 3.]);
    let rho = ions.potinit()?;
    let (magtot, absmag) = ions.compute_magnetization(&rho)?;
    assert!((magtot - 0.25 * ions.nelec).abs() < 1.0e-6);
    assert!(absmag >= magtot.abs());
    let mut data = Vec::new();
    ions.write_rhog(&mut data, &rho)?;
    let copy = ions.read_rhog(&mut data.as_slice())?;
    assert_eq!(rho.of_g, copy.of_g);
    assert_eq!(rho.of_r, copy.of_r);
    assert!(ions.read_rhog(&mut &data[..data.len() - 1]).is_err());
    assert!(prepare(INPUT)?.read_rhog(&mut data.as_slice()).is_err());
    let split = prepare(&spin_input.replace("=0.25, nbnd", "=2.0, nbnd"))?;
    assert_eq!(rho.of_g, split.potinit()?.of_g);
    let mut invalid = rho;
    let mut out = Vec::new();
    invalid.of_g[0].re = 0.;
    assert!(ions.write_rhog(&mut out, &invalid).is_err());
    invalid.of_g[0] = copy.of_g[0];
    let spin_zero = ions.basis.gg().len();
    invalid.of_g[spin_zero].im = 1.;
    assert!(ions.write_rhog(&mut out, &invalid).is_err());
    invalid.of_g[spin_zero] = copy.of_g[spin_zero];
    invalid.of_g[spin_zero + 1].re = f64::NAN;
    assert!(ions.write_rhog(&mut out, &invalid).is_err());
    assert!(out.is_empty());
    Ok(())
}

#[test]
fn fixed_cell_control_rejects_unimplemented_solver_branches() -> Result<()> {
    let relax = INPUT.replace("'scf'", "'relax'").replace(
        "ATOMIC_SPECIES",
        "&IONS ion_dynamics='bfgs' /\nATOMIC_SPECIES",
    );
    let (params, _) = split_input(&relax)?;
    assert!(params.relax.is_some());
    for replacement in [
        "ion_dynamics='damp'",
        "bfgs_ndim=3",
        "trust_radius_min=-1",
        "wfc_extrapolation='first_order'",
    ] {
        assert!(split_input(&relax.replace("ion_dynamics='bfgs'", replacement)).is_err());
    }
    Ok(())
}

#[test]
fn reject_impossible_species_and_full_mesh_counts_before_allocating() {
    let too_many = INPUT.replace("nat = 2, ntyp = 1", "nat = 11, ntyp = 11");
    assert!(split_input(&too_many).is_err());
    let full_mesh = INPUT.split_once("K_POINTS").unwrap().0.to_owned()
        + "K_POINTS automatic\n401 100 1 0 0 0\n";
    assert!(prepare(&full_mesh).is_err());
}
