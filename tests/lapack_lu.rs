use qe_rs::lapack::{LapackError, lu::*};

#[test]
fn machine_parameters_and_case() {
    let expected = [
        (b'E', f64::EPSILON * 0.5),
        (b'S', f64::MIN_POSITIVE),
        (b'B', 2.0),
        (b'P', f64::EPSILON),
        (b'N', 53.0),
        (b'R', 1.0),
        (b'M', -1021.0),
        (b'U', f64::MIN_POSITIVE),
        (b'L', 1024.0),
        (b'O', f64::MAX),
    ];
    for (c, v) in expected {
        assert_eq!(DLAMCH(c).to_bits(), v.to_bits());
        assert_eq!(DLAMCH(c.to_ascii_lowercase()).to_bits(), v.to_bits());
    }
    assert_eq!(DLAMCH(b'?'), 0.0);
    assert_eq!(DLAMC3(-0.0, -0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(DLAMC3(f64::MAX, f64::MAX), f64::INFINITY);
    assert!(DLAMC3(f64::NAN, 1.0).is_nan());
}

#[test]
fn swaps_unrolled_boundary_reverse_stride_and_padding() {
    for n in [0, 1, 31, 32, 33, 63, 64, 65] {
        for incx in [1, 2, -1, -2] {
            let lda = 6;
            let mut a: Vec<_> = (0..lda * (n + 1)).map(|i| i as f64).collect();
            let mut expected = a.clone();
            let piv = [1, 5, 2, 6, 3, 4, 1, 5];
            let mut ix = if incx > 0 { 2 } else { 2 + (2 - 4) * incx };
            let rows: Vec<_> = if incx > 0 {
                (2..=4).collect()
            } else {
                (2..=4).rev().collect()
            };
            for i in rows {
                let p = piv[(ix - 1) as usize];
                for j in 0..n {
                    expected.swap((i - 1) as usize + j * lda, (p - 1) as usize + j * lda);
                }
                ix += incx;
            }
            DLASWP(n as i32, &mut a, lda as i32, 2, 4, &piv, incx).unwrap();
            assert_eq!(a, expected);
        }
    }
    DLASWP(i32::MAX, &mut [], 0, i32::MAX, i32::MIN, &[], 0).unwrap();
    assert!(matches!(
        DLASWP(1, &mut [], 1, i32::MAX, i32::MIN, &[], -2),
        Err(LapackError::IntegerOverflow)
    ));
}

#[test]
fn scalar_validation_precedes_quick_return_and_storage() {
    for f in [DGETRF, DGETRF2] {
        for (m, n, lda, expected) in [(-1, -1, 0, -1), (0, -1, 0, -2), (0, 0, 0, -4)] {
            assert!(
                matches!(f(m,n,&mut[],lda,&mut[]),Err(LapackError::Xerbla{info,..})if info==expected)
            );
        }
        assert_eq!(f(0, 99, &mut [], 1, &mut []).unwrap(), 0);
        assert_eq!(f(99, 0, &mut [], 99, &mut []).unwrap(), 0);
    }
}

#[test]
fn single_row_only_sets_pivot_and_zero_info() {
    for f in [DGETRF, DGETRF2] {
        for first in [0.0, -0.0, 2.0, f64::NAN] {
            let mut a = [first, 97.0, 3.0, 98.0];
            let before = a.map(f64::to_bits);
            let mut p = [-7, 88];
            assert_eq!(f(1, 2, &mut a, 2, &mut p).unwrap(), i32::from(first == 0.0));
            assert_eq!(a.map(f64::to_bits), before);
            assert_eq!(p, [1, 88]);
        }
    }
}

#[test]
fn safe_minimum_direct_division_and_pivot_ties() {
    let tiny = f64::from_bits(1);
    for f in [DGETRF, DGETRF2] {
        let mut a = [tiny, tiny, 0.0, 91.0];
        let mut p = [0];
        assert_eq!(f(3, 1, &mut a, 4, &mut p).unwrap(), 0);
        assert_eq!(p, [1]);
        assert_eq!(a, [tiny, 1.0, 0.0, 91.0]);
        let mut a = [tiny, 2.0 * tiny, -tiny, 91.0];
        assert_eq!(f(3, 1, &mut a, 4, &mut p).unwrap(), 0);
        assert_eq!(p, [2]);
        assert_eq!(a, [2.0 * tiny, 0.5, -0.5, 91.0]);
        let mut a = [-3.0, 3.0, 2.0];
        f(3, 1, &mut a, 3, &mut p).unwrap();
        assert_eq!(p, [1]);
    }
}

#[test]
fn nan_first_pivot_and_singular_continuation() {
    for f in [DGETRF, DGETRF2] {
        let mut a = [f64::NAN, 5.0, 6.0];
        let mut p = [0];
        assert_eq!(f(3, 1, &mut a, 3, &mut p).unwrap(), 0);
        assert_eq!(p, [1]);
        assert!(a.iter().all(|v| v.is_nan()));
        let mut a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0];
        let mut p = [0; 3];
        assert_eq!(f(3, 3, &mut a, 3, &mut p).unwrap(), 2);
        assert_eq!(p, [1, 2, 3]);
        assert_eq!(a[8], 3.0);
    }
}

// Analytic dyadic matrices exercise recursion, the 64-column block transition,
// rectangular factors and pivot application without adding a residual tolerance.
#[test]
fn exact_factorization_invariant_and_padding() {
    for (m, n) in [
        (1, 5),
        (5, 1),
        (3, 5),
        (5, 3),
        (63, 63),
        (64, 64),
        (65, 65),
        (67, 65),
        (65, 67),
    ] {
        for f in [DGETRF, DGETRF2] {
            let lda = m + 2;
            let mut original = vec![0.0; lda * n + 3];
            for j in 0..n {
                for i in 0..m {
                    original[i + j * lda] = if i == j {
                        4.0
                    } else if i + 1 == j {
                        0.25
                    } else {
                        0.0
                    };
                }
            }
            for j in 0..n {
                original[m + j * lda] = 77.0;
                original[m + 1 + j * lda] = 78.0;
            }
            original[lda * n..].fill(79.0);
            // A single row permutation forces a nontrivial first pivot.
            if m > 1 {
                for j in 0..n {
                    original.swap(j * lda, (m - 1) + j * lda);
                }
            }
            let mut a = original.clone();
            let k = m.min(n);
            let mut p = vec![-7; k + 2];
            assert_eq!(
                f(m as i32, n as i32, &mut a, lda as i32, &mut p).unwrap(),
                0
            );
            let mut pa = original.clone();
            for (i, &pivot) in p.iter().enumerate().take(k) {
                for j in 0..n {
                    pa.swap(i + j * lda, (pivot - 1) as usize + j * lda);
                }
            }
            for j in 0..n {
                for i in 0..m {
                    let mut lu = 0.0;
                    for t in 0..k {
                        let l = if i == t {
                            1.0
                        } else if i > t {
                            a[i + t * lda]
                        } else {
                            0.0
                        };
                        let u = if t <= j { a[t + j * lda] } else { 0.0 };
                        lu += l * u;
                    }
                    assert_eq!(lu, pa[i + j * lda], "{m}x{n} ({i},{j})");
                }
            }
            for j in 0..n {
                assert_eq!(a[m + j * lda], 77.0);
                assert_eq!(a[m + 1 + j * lda], 78.0);
            }
            assert_eq!(&a[lda * n..], &[79.0; 3]);
            assert_eq!(&p[k..], &[-7; 2]);
        }
    }
}

#[test]
fn insufficient_storage_is_separate_from_original_info() {
    assert!(matches!(
        DGETRF(2, 2, &mut [1.0], 2, &mut [0; 2]),
        Err(LapackError::Dense(_) | LapackError::Blas(_))
    ));
    assert!(matches!(
        DGETRF2(2, 2, &mut [1.0; 4], 2, &mut [0]),
        Err(LapackError::InsufficientStorage { array: "ipiv", .. })
    ));
}
