use qe_rs::lattice::{RgenError, recips, rgen};

const I: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[test]
fn cubic_first_shell_includes_the_radius_and_preserves_equal_length_order() {
    let mut r = [[71.0; 3]; 12];
    let mut r2 = [72.0; 12];
    let count = rgen([0.0; 3], 1.0, 12, I, I, &mut r, &mut r2).unwrap();
    assert_eq!(count, 6);
    assert_eq!(
        &r[..count],
        &[
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0]
        ]
    );
    assert_eq!(&r2[..count], &[1.0; 6]);
    assert_eq!(r[6], [71.0; 3]);
    assert_eq!(r2[6], 72.0);
}

#[test]
fn second_shell_reorders_vectors_and_distances_together() {
    let mut r = [[0.0; 3]; 32];
    let mut r2 = [0.0; 32];
    let count = rgen([0.0; 3], 2.0_f64.sqrt(), 32, I, I, &mut r, &mut r2).unwrap();
    assert_eq!(count, 18);
    assert_eq!(&r2[..6], &[1.0; 6]);
    assert_eq!(&r2[6..count], &[2.0; 12]);
    for (vector, squared) in r[..count].iter().zip(&r2[..count]) {
        assert_eq!(vector.iter().map(|x| x * x).sum::<f64>(), *squared);
    }
}

#[test]
fn skew_cell_matches_independent_brute_force_geometry() {
    let at = [[1.2, 0.1, 0.2], [0.0, 1.6, 0.3], [0.1, 0.0, 1.9]];
    let bg = recips(at[0], at[1], at[2]);
    let dtau = [0.15, 0.2, 0.25];
    let mut expected = Vec::new();
    for i in -4..=4 {
        for j in -4..=4 {
            for k in -4..=4 {
                let vector: [f64; 3] = std::array::from_fn(|p| {
                    f64::from(i) * at[0][p] + f64::from(j) * at[1][p] + f64::from(k) * at[2][p]
                        - dtau[p]
                });
                let squared: f64 = vector.iter().map(|x| x * x).sum();
                if squared <= 6.25 && squared > 1.0e-10 {
                    expected.push((vector, squared));
                }
            }
        }
    }
    expected.sort_by(|a, b| a.1.total_cmp(&b.1));
    let mut r = [[0.0; 3]; 128];
    let mut r2 = [0.0; 128];
    let count = rgen(dtau, 2.5, 128, at, bg, &mut r, &mut r2).unwrap();
    assert_eq!(count, expected.len());
    for ((actual, squared), (wanted, wanted_squared)) in
        r[..count].iter().zip(&r2[..count]).zip(expected)
    {
        for p in 0..3 {
            assert!((actual[p] - wanted[p]).abs() < 1.0e-14);
        }
        assert!((squared - wanted_squared).abs() < 1.0e-13);
    }
}

#[test]
fn integer_lattice_translations_and_half_ties_keep_the_shell() {
    let mut first = [[0.0; 3]; 32];
    let mut second = first;
    let mut first2 = [0.0; 32];
    let mut second2 = first2;
    let n = rgen([0.5, -0.5, 0.0], 1.0, 32, I, I, &mut first, &mut first2).unwrap();
    let m = rgen(
        [1000.5, -2000.5, 100.0],
        1.0,
        32,
        I,
        I,
        &mut second,
        &mut second2,
    )
    .unwrap();
    assert_eq!(n, m);
    assert_eq!(&first[..n], &second[..m]);
    assert_eq!(&first2[..n], &second2[..m]);
}

#[test]
fn negative_radii_keep_the_original_index_estimate_behavior() {
    let mut r = [[0.0; 3]; 12];
    let mut r2 = [0.0; 12];
    assert_eq!(rgen([0.0; 3], -1.0, 12, I, I, &mut r, &mut r2), Ok(6));
    assert_eq!(rgen([0.0; 3], -2.0, 12, I, I, &mut r, &mut r2), Ok(0));
    assert_eq!(rgen([0.0; 3], -3.0, 12, I, I, &mut r, &mut r2), Ok(0));
}

#[test]
fn overflow_keeps_enumerated_prefix_before_fatal_error() {
    let mut r = [[71.0; 3]; 2];
    let mut r2 = [72.0; 2];
    let error = rgen([0.0; 3], 1.0, 2, I, I, &mut r, &mut r2).unwrap_err();
    assert!(
        matches!(error, RgenError::Qe(ref error) if error.code == 3 && error.routine == "rgen" && error.message == "too many r-vectors")
    );
    assert_eq!(r, [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]);
    assert_eq!(r2, [1.0; 2]);
}

#[test]
fn zero_radius_returns_before_bounds_and_nan_position_yields_no_neighbors() {
    assert_eq!(rgen([f64::NAN; 3], -0.0, 0, I, I, &mut [], &mut []), Ok(0));
    let mut r = [[71.0; 3]; 8];
    let mut r2 = [72.0; 8];
    assert_eq!(
        rgen([f64::NAN, 0.0, 0.0], 1.0, 8, I, I, &mut r, &mut r2),
        Ok(0)
    );
    assert_eq!(r, [[71.0; 3]; 8]);
}

#[test]
fn undefined_reference_domains_are_safe_errors_without_output_mutations() {
    let mut r = [[71.0; 3]; 8];
    let mut r2 = [72.0; 8];
    assert!(matches!(
        rgen([0.0; 3], 1.0, 0, I, I, &mut r, &mut r2),
        Err(RgenError::Bounds { .. })
    ));
    for radius in [f64::NAN, f64::INFINITY, 2147483648.0] {
        assert!(matches!(
            rgen([0.0; 3], radius, 8, I, I, &mut r, &mut r2),
            Err(RgenError::IntegerRange { axis: 1 })
        ));
    }
    assert_eq!(r, [[71.0; 3]; 8]);
    assert_eq!(r2, [72.0; 8]);
}
