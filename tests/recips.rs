use qe_rs::lattice::recips;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[test]
fn identity_has_no_extra_two_pi_factor() {
    assert_eq!(recips(IDENTITY[0], IDENTITY[1], IDENTITY[2]), IDENTITY);
}

#[test]
fn skew_lattice_vectors_are_reciprocal() {
    let a = [[2.0, 1.0, -1.0], [0.0, 3.0, 2.0], [1.0, -2.0, 4.0]];
    let b = recips(a[0], a[1], a[2]);
    for (i, direct) in a.into_iter().enumerate() {
        for (j, reciprocal) in b.into_iter().enumerate() {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((dot(direct, reciprocal) - expected).abs() < 8.0 * f64::EPSILON);
        }
    }
}

#[test]
fn left_handed_cell_preserves_determinant_sign() {
    let a = [[-2.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 8.0]];
    let b = recips(a[0], a[1], a[2]);
    assert_eq!(b[0][0], -0.5);
    assert_eq!(b[1][1], 0.25);
    assert_eq!(b[2][2], 0.125);
    // Ordinary zero numerators divided by the negative determinant give -0.
    assert_eq!(b[0][1].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn direct_lattice_scaling_inverts_reciprocal_scaling() {
    let a = [[2.0, 1.0, 0.0], [0.0, 4.0, 1.0], [1.0, 0.0, 8.0]];
    let original = recips(a[0], a[1], a[2]);
    for scale in [0.125, 2.0, -4.0] {
        let scaled = a.map(|v| v.map(|component| component * scale));
        let result = recips(scaled[0], scaled[1], scaled[2]);
        for (actual, expected) in result
            .into_iter()
            .flatten()
            .zip(original.into_iter().flatten())
        {
            assert_eq!(actual, expected / scale);
        }
    }
}

#[test]
fn zero_cell_retains_ieee_nan_results() {
    let b = recips([0.0; 3], [0.0; 3], [0.0; 3]);
    assert!(b.into_iter().flatten().all(f64::is_nan));
}

#[test]
fn rank_two_cell_retains_ieee_infinities_and_nans() {
    let b = recips([0.0; 3], IDENTITY[1], IDENTITY[2]);
    assert_eq!(b[0][0], f64::INFINITY);
    assert!(b.into_iter().flatten().skip(1).all(f64::is_nan));
}

#[test]
fn determinant_underflow_follows_reference_instead_of_rescaling() {
    let tiny = 2.0_f64.powi(-400);
    let b = recips([tiny, 0.0, 0.0], [0.0, tiny, 0.0], [0.0, 0.0, tiny]);
    assert_eq!(b[0][0], f64::INFINITY);
    assert!(b[0][1].is_nan());
}
