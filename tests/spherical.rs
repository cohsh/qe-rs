use qe_rs::constants::{fpi, pi};
use qe_rs::upf::spherical::{YlmError, ylmr2};

fn norm(g: [f64; 3]) -> f64 {
    g[0] * g[0] + g[1] * g[1] + g[2] * g[2]
}

fn eval(l: i32, g: [f64; 3]) -> Vec<f64> {
    let mut out = vec![0.0; ((l + 1) * (l + 1)) as usize];
    ylmr2((l + 1) * (l + 1), 1, &[g], &[norm(g)], &mut out).unwrap();
    out
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 2.0e-13 + 2.0e-13 * expected.abs(),
        "{actual} != {expected}"
    );
}

#[test]
fn l_zero_is_constant_even_with_invalid_norms() {
    let mut out = [9.0; 4];
    ylmr2(1, 3, &[[f64::NAN; 3]; 3], &[f64::NAN, -1.0, 0.0], &mut out).unwrap();
    for value in &out[..3] {
        assert_eq!(*value, (1.0 / fpi).sqrt());
    }
    assert_eq!(out[3], 9.0);
}

#[test]
fn no_work_dimensions_preserve_output_before_all_validation() {
    for (lmax2, ng) in [(2, 0), (2, -1), (0, 3), (-1, 3), (i32::MIN, i32::MAX)] {
        let mut out = [f64::from_bits(0x7ff0_0000_0000_0001), -0.0];
        let bits = out.map(f64::to_bits);
        ylmr2(lmax2, ng, &[], &[], &mut out).unwrap();
        assert_eq!(out.map(f64::to_bits), bits);
    }
}

#[test]
fn invalid_lmax_returns_the_upstream_diagnostic_before_bounds() {
    for lmax2 in [2, 3, 8, 440, 442, 484, i32::MAX] {
        let mut out = [13.0];
        let error = ylmr2(lmax2, 1, &[], &[], &mut out).unwrap_err();
        let YlmError::Upf(error) = error else {
            panic!("expected UPF diagnostic")
        };
        assert_eq!(error.routine, " ylmr2");
        assert_eq!(
            error.message,
            "l too large, or wrong number of Ylm required"
        );
        assert_eq!(error.code, 21);
        assert_eq!(out, [13.0]);
    }
}

#[test]
fn rust_bounds_fail_without_partially_writing_output() {
    let mut out = [17.0; 8];
    for (g, gg, ng, lmax2) in [
        (&[][..], &[1.0][..], 1, 4),
        (&[[1.0, 0.0, 0.0]][..], &[][..], 1, 4),
        (&[[1.0, 0.0, 0.0]][..], &[1.0][..], 1, 9),
    ] {
        assert!(matches!(
            ylmr2(lmax2, ng, g, gg, &mut out),
            Err(YlmError::Bounds(_))
        ));
        assert_eq!(out, [17.0; 8]);
    }
}

#[test]
fn first_order_phase_normalization_and_component_order_are_preserved() {
    let g = [2.0, -3.0, 4.0];
    let out = eval(1, g);
    let c = (3.0 / fpi).sqrt() / norm(g).sqrt();
    close(out[0], 1.0 / fpi.sqrt());
    close(out[1], c * g[2]);
    close(out[2], -c * g[0]);
    close(out[3], -c * g[1]);
}

#[test]
fn second_order_harmonics_match_cartesian_polynomials() {
    let g = [-2.0, 3.0, 4.0];
    let out = eval(2, g);
    let r2 = norm(g);
    close(
        out[4],
        (5.0 / (16.0 * pi)).sqrt() * (3.0 * g[2] * g[2] / r2 - 1.0),
    );
    close(out[5], -(15.0 / fpi).sqrt() * g[0] * g[2] / r2);
    close(out[6], -(15.0 / fpi).sqrt() * g[1] * g[2] / r2);
    close(
        out[7],
        (15.0 / (16.0 * pi)).sqrt() * (g[0] * g[0] - g[1] * g[1]) / r2,
    );
    close(out[8], (15.0 / fpi).sqrt() * g[0] * g[1] / r2);
}

#[test]
fn addition_theorem_holds_for_every_l_through_twenty() {
    for g in [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [2.0, -3.0, 5.0],
        [-7.0, -2.0, 3.0],
    ] {
        let out = eval(20, g);
        for l in 0..=20 {
            let sum: f64 = out[l * l..(l + 1) * (l + 1)].iter().map(|x| x * x).sum();
            close(sum, (2 * l + 1) as f64 / fpi);
        }
    }
}

#[test]
fn positive_scaling_with_consistent_norm_keeps_all_harmonics() {
    let g = [2.0, -3.0, 5.0];
    let original = eval(20, g);
    for scale in [0.125, 2.0, 1024.0] {
        let scaled = eval(20, g.map(|x| x * scale));
        for (actual, expected) in scaled.into_iter().zip(&original) {
            close(actual, *expected);
        }
    }
}

#[test]
fn column_major_output_keeps_vector_and_harmonic_axes_distinct() {
    let g = [[1.0, 2.0, 3.0], [-3.0, 1.0, 2.0]];
    let mut out = [91.0; 20];
    ylmr2(9, 2, &g, &g.map(norm), &mut out).unwrap();
    for (ig, vector) in g.into_iter().enumerate() {
        for (lm, expected) in eval(2, vector).into_iter().enumerate() {
            close(out[ig + 2 * lm], expected);
        }
    }
    assert_eq!(out[18..], [91.0, 91.0]);
}

#[test]
fn norm_and_angular_thresholds_are_used_without_repairing_inputs() {
    let g = [[1.0, 0.0, 10.0]];
    let mut out = [0.0; 4];
    ylmr2(4, 1, &g, &[1.0], &mut out).unwrap();
    close(out[1], (3.0 / fpi).sqrt() * 10.0);
    assert_eq!(out[2], -0.0);
    ylmr2(4, 1, &g, &[0.0], &mut out).unwrap();
    assert_eq!(out[1], 0.0);
    let at_threshold = eval(1, [1.0e-9, 1.0, 1.0]);
    let above_threshold = eval(1, [f64::from_bits(1.0e-9_f64.to_bits() + 1), 1.0, 1.0]);
    assert_ne!(at_threshold[2].to_bits(), above_threshold[2].to_bits());
}

#[test]
fn fortran_sign_transfers_negative_zero_into_phi() {
    let positive = eval(1, [0.0, 0.0, 0.0]);
    let negative = eval(1, [0.0, -0.0, 0.0]);
    assert_eq!(positive[3], -negative[3]);
    assert!(positive[3].is_sign_negative());
    assert!(negative[3].is_sign_positive());
}
