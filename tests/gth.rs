use qe_rs::constants::eps8;
use qe_rs::fortran::{ArrayError, FArray, PointerError};
use qe_rs::upf::m_gth::{GthError, GthState, atmlength, gth_grid_for_rho};
use qe_rs::upf::pseudo_types::pseudo_upf;

fn fixture(channels: &[i32], pspcod: i32, pspxc: i32, cc: &[f64], radius: f64) -> Vec<u8> {
    let lmax = channels.len() as i32 - 1;
    let mut s = format!(
        "synthetic GTH\n6 4 0\n{pspcod} {pspxc} {lmax} {} 0 0\n{radius} {}",
        lmax + 1,
        cc.len()
    );
    for c in cc {
        s.push_str(&format!(" {c}"))
    }
    s.push_str("\n17 ignored nnonloc\n");
    for (ll, &n) in channels.iter().enumerate() {
        s.push_str(&format!("{} {n}", 0.5 + ll as f64 / 8.0));
        for j in 1..=n {
            s.push_str(&format!(" {}", if j == 1 { 4.0 } else { j as f64 / 8.0 }))
        }
        s.push('\n');
        for i in 2..=n {
            for j in i..=n {
                s.push_str(&format!(
                    " {}",
                    if i == j {
                        4.0 + i as f64
                    } else {
                        j as f64 / 8.0
                    }
                ))
            }
            s.push('\n')
        }
        if ll > 0 {
            for i in 1..=n {
                for _ in i..=n {
                    s.push_str(" 0")
                }
                s.push('\n')
            }
        }
    }
    if pspcod == 12 {
        s.push_str("0.5 0.25\n")
    }
    s.into_bytes()
}
fn load(channels: &[i32]) -> (GthState, pseudo_upf) {
    let mut state = GthState::default();
    let mut p = pseudo_upf::default();
    assert_eq!(
        state
            .readgth(
                Some(&fixture(channels, 10, 11, &[1.0, 2.0, 3.0, 4.0], 0.25)),
                1,
                &mut p
            )
            .unwrap(),
        0
    );
    (state, p)
}
fn input(v: &[f64]) -> FArray<f64, 1> {
    FArray::from_vec([v.len()], [-3], v.to_vec()).unwrap()
}
fn output(n: usize) -> FArray<f64, 1> {
    FArray::from_vec([n], [7], vec![99.0; n]).unwrap()
}

#[test]
fn read_keeps_channel_blocks_and_definedness_separate() {
    let (state, p) = load(&[2, 1]);
    assert!(state.stdout.is_empty());
    assert_eq!(state.ierr, Some(0));
    assert_eq!(p.nwfc, Some(0));
    assert_eq!(p.nbeta, Some(3));
    assert_eq!(p.lchi.as_ref().unwrap().shape(), [0]);
    assert!(p.beta.is_none());
    assert!(p.chi.is_none());
    assert_eq!(
        p.lll.as_ref().unwrap().as_defined_slice().unwrap(),
        &[0, 0, 1]
    );
    assert_eq!(
        p.els_beta
            .as_ref()
            .unwrap()
            .as_defined_slice()
            .unwrap()
            .iter()
            .map(|c| c.as_bytes())
            .collect::<Vec<_>>(),
        vec![b"1S", b"2S", b"1P"]
    );
    let d = p.dion.as_ref().unwrap();
    assert_eq!(*d.get([1, 1]).unwrap(), 2.0);
    assert_eq!(*d.get([2, 2]).unwrap(), 3.0);
    assert_eq!(*d.get([1, 2]).unwrap(), 0.125);
    assert_eq!(*d.get([2, 1]).unwrap(), 0.125);
    for idx in [[1, 3], [3, 1], [2, 3], [3, 2]] {
        assert!(matches!(
            d.get(idx),
            Err(ArrayError::UndefinedElement { .. })
        ));
    }
    assert_eq!(
        state.entries().unwrap()[0]
            .rrl
            .borrow()
            .unwrap()
            .lower_bounds(),
        [0]
    );
}

#[test]
fn local_only_hydrogen_shape_and_dft_branches() {
    for (code, dft) in [
        (1, b"PZ".as_slice()),
        (7, b"PW".as_slice()),
        (11, b"PBE".as_slice()),
        (18, b"BLYP".as_slice()),
        (-101130, b"PBE".as_slice()),
    ] {
        let mut s = GthState::default();
        let mut p = pseudo_upf::default();
        let bytes = fixture(&[], 10, code, &[], 0.25);
        assert_eq!(s.readgth(Some(&bytes), 4, &mut p).unwrap(), 0);
        assert_eq!(p.nbeta, Some(0));
        assert_eq!(p.lmax, Some(-1));
        assert_eq!(p.dion.as_ref().unwrap().shape(), [0, 0]);
        assert_eq!(p.dft.unwrap().trimmed_bytes(), dft);
        assert_eq!(s.entries().unwrap()[0].cc, [Some(0.0); 4]);
        assert_eq!(s.position, Some(bytes.split(|b| *b == b'\n').count() - 1));
        assert!(s.entries().unwrap()[0].rrl.associated().unwrap());
    }
}

#[test]
fn failure_appends_before_open_and_does_not_erase_prior_targets() {
    let (mut s, _) = load(&[1]);
    let alias = s.entries().unwrap()[0].rrl.clone();
    let mut p = pseudo_upf::default();
    assert_eq!(s.readgth(None, 2, &mut p).unwrap(), 1);
    assert_eq!(s.entries().unwrap().len(), 2);
    assert_eq!(s.position, None);
    assert_eq!(s.ierr, Some(1));
    assert_eq!(s.stdout, b"     readgth: pseudo file is empty or wrong\n");
    assert_eq!(p.is_gth, Some(true));
    assert_eq!(p.lchi.unwrap().len(), 0);
    assert!(matches!(
        s.entries().unwrap()[1].lll.associated(),
        Err(PointerError::UndefinedAssociation)
    ));
    let mut out = output(1);
    s.mk_ffnl_gth(1, 1, 1, 1.0, &input(&[0.0]), &mut out)
        .unwrap();
    assert!(out.defined()[0]);
    assert_eq!(alias.get([0]).unwrap(), 0.5);
    assert!(matches!(
        s.deallocate_gth(true),
        Err(GthError::Pointer(PointerError::UndefinedAssociation))
    ));
    assert!(!s.entries().unwrap()[0].lll.associated().unwrap());
    assert!(matches!(alias.get([0]), Err(PointerError::DanglingTarget)));
}

#[test]
fn append_shallow_pointer_lifetime_duplicate_first_match_and_cleanup() {
    let (mut s, _) = load(&[1]);
    let alias = s.entries().unwrap()[0].rrl.clone();
    let mut first = output(2);
    s.vloc_gth(1, 4.0, 1.0, 2, &input(&[0.0, 1.0]), 1.0, &mut first)
        .unwrap();
    let mut p = pseudo_upf::default();
    assert_eq!(
        s.readgth(Some(&fixture(&[1], 10, 11, &[9.0], 0.75)), 1, &mut p)
            .unwrap(),
        0
    );
    assert_eq!(s.entries().unwrap().len(), 2);
    assert_eq!(alias.get([0]).unwrap(), 0.5);
    let mut second = output(2);
    s.vloc_gth(1, 4.0, 1.0, 2, &input(&[0.0, 1.0]), 1.0, &mut second)
        .unwrap();
    assert_eq!(
        first.as_defined_slice().unwrap(),
        second.as_defined_slice().unwrap()
    );
    s.deallocate_gth(false).unwrap();
    assert_eq!(s.entries().unwrap().len(), 2);
    s.deallocate_gth(true).unwrap();
    assert!(s.entries().is_none());
    assert!(matches!(alias.get([0]), Err(PointerError::DanglingTarget)));
    s.deallocate_gth(true).unwrap();
}

#[test]
fn whole_actual_output_is_undefined_before_errors_and_suffix_stays_undefined() {
    let (s, _) = load(&[1]);
    let mut out = output(4);
    s.mk_ffnl_gth(1, 1, 2, 1.0, &input(&[0.0, 0.5, 77.0]), &mut out)
        .unwrap();
    assert_eq!(out.defined(), &[true, true, false, false]);
    let result = s.mk_ffnl_gth(1, 0, 2, 1.0, &input(&[0.0, 0.5]), &mut out);
    assert!(matches!(result, Err(GthError::Pointer(_))));
    assert_eq!(out.defined(), &[false; 4]);
    let zero = GthState::default();
    assert!(matches!(
        zero.vloc_gth(1, 1.0, 1.0, 2, &input(&[0.0, 1.0]), 1.0, &mut out),
        Err(GthError::Pointer(PointerError::Disassociated))
    ));
    assert_eq!(out.defined(), &[false; 4]);
}

#[test]
fn all_nine_projectors_keep_parity_and_derivative_origin_structure() {
    let (s, _) = load(&[3, 3, 2, 1]);
    let q = input(&[-0.5, 0.0, 0.5]);
    let qs = input(&[0.25, 0.0, 0.25]);
    let mut ibeta = 0;
    for (ll, count) in [3, 3, 2, 1].iter().enumerate() {
        for _ in 0..*count {
            ibeta += 1;
            let mut out = output(3);
            s.mk_ffnl_gth(1, ibeta, 3, 8.0, &q, &mut out).unwrap();
            let v = out.as_defined_slice().unwrap();
            assert_eq!(v[0], if ll % 2 == 0 { v[2] } else { -v[2] });
            if ll > 0 {
                assert_eq!(v[1], 0.0)
            }
            let mut d = output(3);
            s.mk_dffnl_gth(1, ibeta, 3, 8.0, 1.0, &qs, &mut d).unwrap();
            assert!(d.as_defined_slice().unwrap().iter().all(|v| v.is_finite()));
            if ll != 1 {
                assert_eq!(d.data()[1], 0.0)
            } else {
                assert!(d.data()[1] > 0.0)
            }
        }
    }
    assert_eq!(ibeta, 9);
}

#[test]
fn volume_scaling_is_exact_for_safe_dyadic_volumes() {
    let (s, _) = load(&[1]);
    let q = input(&[0.0, 0.25, 0.5]);
    let mut a = output(3);
    let mut b = output(3);
    s.mk_ffnl_gth(1, 1, 3, 4.0, &q, &mut a).unwrap();
    s.mk_ffnl_gth(1, 1, 3, 16.0, &q, &mut b).unwrap();
    for (i, j) in a.data().iter().zip(b.data()) {
        assert_eq!(*i, 2.0 * j)
    }
    s.vloc_gth(1, 4.0, 1.0, 3, &q, 4.0, &mut a).unwrap();
    s.vloc_gth(1, 4.0, 1.0, 3, &q, 8.0, &mut b).unwrap();
    for (i, j) in a.data().iter().zip(b.data()) {
        assert_eq!(*i, 2.0 * j)
    }
}

#[test]
fn local_and_local_derivative_intentionally_handle_zero_positions_differently() {
    let (s, _) = load(&[1]);
    let q = input(&[1.0, 0.0, -1.0]);
    let mut out = output(3);
    s.vloc_gth(1, 4.0, 1.0, 3, &q, 1.0, &mut out).unwrap();
    assert_eq!(out.data()[1], out.data()[2]);
    s.dvloc_gth(1, 4.0, 1.0, 3, &q, 1.0, &mut out).unwrap();
    assert!(out.data()[1].is_infinite());
    assert!(out.data()[2].is_nan());
    s.dvloc_gth(1, 4.0, 1.0, 1, &input(&[0.0]), 1.0, &mut out)
        .unwrap();
    assert_eq!(out.data()[0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(out.defined(), &[true, false, false]);
    assert!(matches!(
        s.dvloc_gth(1, 4.0, 1.0, 0, &input(&[0.0]), 1.0, &mut out),
        Err(GthError::Array(_))
    ));
    assert_eq!(out.defined(), &[false; 3]);
}

#[test]
fn g_zero_threshold_is_strict_and_applied_to_every_local_element() {
    let (s, _) = load(&[]);
    let below = f64::from_bits(eps8.to_bits() - 1);
    let mut out = output(3);
    s.vloc_gth(1, 4.0, 1.0, 3, &input(&[0.0, below, eps8]), 1.0, &mut out)
        .unwrap();
    assert_eq!(out.data()[0], out.data()[1]);
    assert_ne!(out.data()[1], out.data()[2]);
}

#[test]
fn projector_limits_and_error_info_zero_do_not_get_repaired() {
    let (s, _) = load(&[1]);
    let mut out = output(1);
    assert!(matches!(
        s.mk_ffnl_gth(0, 1, 1, 1.0, &input(&[0.0]), &mut out),
        Err(GthError::Array(ArrayError::IndexOutOfBounds {
            index: 0,
            ..
        }))
    ));
    assert!(
        matches!(s.mk_ffnl_gth(7,1,1,1.0,&input(&[0.0]),&mut out),Err(GthError::FortranStop(ref e))if e.code==7)
    );
    let (s, _) = load(&[0, 0, 3]);
    assert!(
        matches!(s.mk_ffnl_gth(1,3,1,1.0,&input(&[0.0]),&mut out),Err(GthError::FortranStop(ref e))if e.code==3)
    );
    let (s, _) = load(&[0, 0, 0, 2]);
    assert!(
        matches!(s.mk_dffnl_gth(1,2,1,1.0,1.0,&input(&[0.0]),&mut out),Err(GthError::FortranStop(ref e))if e.code==2)
    );
    let (s, _) = load(&[0, 0, 0, 0, 1]);
    assert!(
        matches!(s.mk_ffnl_gth(1,1,1,1.0,&input(&[0.0]),&mut out),Err(GthError::FortranStop(ref e))if e.code==4)
    );
}

#[test]
fn nlcc_is_separate_from_scalar_projectors_and_fills_density() {
    let mut s = GthState::default();
    let mut p = pseudo_upf::default();
    assert_eq!(
        s.readgth(Some(&fixture(&[1, 1], 12, 11, &[1.0], 0.25)), 1, &mut p)
            .unwrap(),
        0
    );
    assert_eq!(p.nlcc, Some(true));
    assert_eq!(p.has_so, Some(false));
    assert!(p.author.unwrap().trimmed_bytes().ends_with(b"/Saha"));
    assert!(
        p.rho_atc
            .as_ref()
            .unwrap()
            .as_defined_slice()
            .unwrap()
            .iter()
            .all(|v| *v >= 0.0 && v.is_finite())
    );
}

#[test]
fn truncated_input_io_error_and_open_failure_have_distinct_control() {
    let mut s = GthState::default();
    let mut p = pseudo_upf::default();
    assert_eq!(s.readgth(Some(b""), 1, &mut p).unwrap(), 1);
    assert!(s.stdout.ends_with(b"pseudo file is empty or wrong\n"));
    let mut s = GthState::default();
    let mut p = pseudo_upf::default();
    assert!(matches!(
        s.readgth(Some(b"header\n"), 1, &mut p),
        Err(GthError::UntrappedRead { iostat: -1 })
    ));
    assert!(s.stdout.is_empty());
    assert_eq!(p.zp, None);
    let mut s = GthState::default();
    let mut p = pseudo_upf::default();
    assert_eq!(s.readgth(Some(b"header\nbad 4 0\n"), 1, &mut p).unwrap(), 1);
    assert_eq!(p.zp, None);
    let mut s = GthState::default();
    let mut p = pseudo_upf::default();
    assert_eq!(s.readgth(Some(b"header\n6 0 0\n"), 1, &mut p).unwrap(), 1);
    assert_eq!(s.stdout, b"     readgth: Wrong zp \n");
    assert!(p.r.is_none());
}

#[test]
fn preexisting_array_stops_after_entry_append_and_reset() {
    let mut s = GthState::default();
    let mut p = pseudo_upf {
        lchi: Some(FArray::from_vec([0], [1], vec![]).unwrap()),
        ..pseudo_upf::default()
    };
    assert!(matches!(
        s.readgth(None, 4, &mut p),
        Err(GthError::AlreadyAllocated("lchi"))
    ));
    assert_eq!(s.entries().unwrap().len(), 1);
    assert_eq!(p.is_gth, Some(true));
    assert!(s.stdout.is_empty());
}

#[test]
fn decay_length_all_core_groups_defaults_and_exact_threshold() {
    for (core, first, default, n) in [
        (0.0, 0.6, 0.2, 5.0),
        (1.0, 1.8, 0.3, 9.0),
        (3.0, 2.0, 0.6, 11.0),
        (11.0, 1.9, 0.5, 11.0),
        (13.0, 2.0, 0.6, 13.0),
        (19.0, 1.5, 0.7, 15.0),
        (29.0, 2.0, 0.7, 13.0),
        (37.0, 2.0, 0.8, 13.0),
    ] {
        assert_eq!(atmlength(0.0, 1.0, 1.0 + core).unwrap(), first);
        assert_eq!(atmlength(0.0, n, n + core).unwrap(), default);
    }
    assert_eq!(atmlength(eps8, 1.0, 1.0).unwrap(), 0.6);
    let above = f64::from_bits(eps8.to_bits() + 1);
    assert_eq!(atmlength(above, 1.0, 1.0).unwrap(), above);
    assert_eq!(atmlength(-above, 1.0, 1.0).unwrap(), -above);
    assert_eq!(atmlength(0.0, 0.4, 1.0).unwrap(), 0.0);
    assert_eq!(atmlength(0.0, 0.5, 0.5).unwrap(), 0.6);
    assert!(matches!(atmlength(0.0, -0.5, 1.0), Err(GthError::Array(_))));
    assert!(matches!(
        atmlength(0.0, f64::NAN, 1.0),
        Err(GthError::UndefinedIntegerConversion)
    ));
}

#[test]
fn logarithmic_grid_is_odd_monotone_and_rejects_undefined_integer_conversion() {
    let mut p = pseudo_upf {
        zp: Some(4.0),
        ..pseudo_upf::default()
    };
    gth_grid_for_rho(&mut p, 6.0).unwrap();
    let n = p.mesh.unwrap();
    assert_eq!(n % 2, 1);
    assert_eq!(p.xmin, Some(-7.0));
    assert_eq!(p.rmax, Some(100.0));
    let r = p.r.as_ref().unwrap().as_defined_slice().unwrap();
    assert!(r.windows(2).all(|v| v[1] > v[0]));
    assert!(
        p.rho_at
            .as_ref()
            .unwrap()
            .as_defined_slice()
            .unwrap()
            .iter()
            .all(|v| *v >= 0.0 && v.is_finite())
    );
    let mut p = pseudo_upf {
        zp: Some(4.0),
        ..pseudo_upf::default()
    };
    assert!(matches!(
        gth_grid_for_rho(&mut p, -1.0),
        Err(GthError::UndefinedIntegerConversion)
    ));
    assert!(p.r.is_none());
}

#[test]
fn counted_read_null_and_slash_keep_exact_seeded_values() {
    let text = String::from_utf8(fixture(&[1, 1], 10, 11, &[1.0, 2.0, 3.0, 4.0], 0.25)).unwrap();
    let text = text
        .replace("0.25 4 1 2 3 4", "0.25 4 1 2 /")
        .replace("0.625 1 4", ", , 4");
    let mut state = GthState::default();
    let mut p = pseudo_upf::default();
    assert_eq!(state.readgth(Some(text.as_bytes()), 1, &mut p).unwrap(), 0);
    let entry = &state.entries().unwrap()[0];
    assert_eq!(entry.cc, [Some(1.0), Some(2.0), Some(0.0), Some(0.0)]);
    assert_eq!(entry.rrl.get([0]).unwrap(), 0.5);
    assert_eq!(entry.rrl.get([1]).unwrap(), 0.5);
}

#[test]
fn metadata_diagnostics_and_local_angular_branch_keep_source_order() {
    for (code, xc, message) in [
        (9, 11, b"     readgth: unknown/invalid pspcod\n".as_slice()),
        (
            10,
            99,
            b"     readgth: unknown/invalid pspxc code\n".as_slice(),
        ),
    ] {
        let mut state = GthState::default();
        let mut p = pseudo_upf::default();
        assert_eq!(
            state
                .readgth(Some(&fixture(&[1], code, xc, &[1.0], 0.25)), 1, &mut p)
                .unwrap(),
            1
        );
        assert_eq!(state.stdout, message);
        assert!(p.r.is_some());
        assert!(matches!(
            state.entries().unwrap()[0].rrl.associated(),
            Err(PointerError::UndefinedAssociation)
        ));
    }
    let text = String::from_utf8(fixture(&[1], 10, 11, &[1.0], 0.25))
        .unwrap()
        .replace("10 11 0 1 0 0", "10 11 0 0 0 0");
    let mut state = GthState::default();
    let mut p = pseudo_upf::default();
    assert_eq!(state.readgth(Some(text.as_bytes()), 0, &mut p).unwrap(), 0);
    assert_eq!(p.lmax, Some(-1));
    assert_eq!(p.lloc, Some(0));
    let mut out = output(1);
    state
        .mk_ffnl_gth(0, 1, 1, 1.0, &input(&[0.0]), &mut out)
        .unwrap();
    assert!(out.defined()[0]);
    let mut state = GthState::default();
    let mut p = pseudo_upf::default();
    assert!(
        matches!(state.readgth(Some(&fixture(&[0;7],10,11,&[1.0],0.25)),1,&mut p),Err(GthError::FortranStop(ref e))if e.code==5)
    );
    assert!(p.r.is_some());
    assert_eq!(state.entries().unwrap()[0].lmax, None);
}
