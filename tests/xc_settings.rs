// SPDX-License-Identifier: GPL-2.0-or-later
use qe_rs::fortran::FChar;
use qe_rs::xc::dft_setting_routines::{XcSettings, XcSettingsError, capital};
use qe_rs::xc::xclib_utils_and_para::{MPI_COMM_NULL, MPI_COMM_SELF, MPI_COMM_WORLD, stdout};

#[test]
fn declarations_distinguish_initialized_values_and_undefined_real_scalars() {
    let s = XcSettings::new();
    assert_eq!(s.params.dft, FChar::from("not set"));
    assert_eq!(s.get_screening_parameter(), None);
    assert_eq!(s.get_gau_parameter(), None);
    assert_eq!(s.params.libxc_initialized, [false; 6]);
    assert_eq!(s.params.rho_threshold_lda.to_bits(), 1e-10_f64.to_bits());
    assert_eq!(s.xclib_get_finite_size_cell_volume(), (false, -1.0));
    assert_eq!(
        (MPI_COMM_WORLD, MPI_COMM_NULL, MPI_COMM_SELF, stdout),
        (0, -1, -2, 6)
    );
    assert_eq!(
        s.utils.error_msg[2].trimmed_bytes(),
        b"wgga_analy_erfc: not coded Wcx part"
    );
}

#[test]
fn reset_preserves_every_field_omitted_by_the_original_reset() {
    let mut s = XcSettings::new();
    s.params.screening_parameter = Some(-0.0);
    s.params.gau_parameter = Some(0.42);
    s.params.discard_input_dft = true;
    s.params.exx_term = 6;
    s.params.libxc_initialized = [true; 6];
    s.params.is_libxc = [true; 6];
    s.params.exx_fraction = 0.4;
    s.params.beeftype = 3;
    s.params.beefvdw = 19;
    s.utils.nowarning = true;
    s.stdout.extend(b"earlier output");
    s.tables.dft_full[0].name.assign(b"mutated");
    s.xclib_reset_dft();
    assert_eq!(
        s.params.screening_parameter.unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(s.params.gau_parameter, Some(0.42));
    assert!(s.params.discard_input_dft);
    assert_eq!(s.params.exx_term, 6);
    assert_eq!(s.params.libxc_initialized, [true; 6]);
    assert_eq!(s.params.is_libxc, [false; 6]);
    assert_eq!((s.params.beeftype, s.params.beefvdw), (-1, 0));
    assert_eq!(s.params.exx_fraction, 0.0);
    assert_eq!(s.tables.dft_full[0].name, FChar::from("mutated"));
    assert!(s.utils.nowarning);
    assert_eq!(s.stdout, b"earlier output");
}

#[test]
fn name_setting_does_not_automatically_apply_auxiliary_flags() {
    let mut s = XcSettings::new();
    s.xclib_set_dft_from_name(b"hse   ").unwrap();
    assert_eq!(
        (s.params.iexch, s.params.icorr, s.params.igcx, s.params.igcc),
        (1, 4, 12, 4)
    );
    assert_eq!(s.params.dft, FChar::from("HSE"));
    assert!(!s.params.ishybrid);
    assert_eq!(s.params.screening_parameter, None);
    s.xclib_set_auxiliary_flags(false).unwrap();
    assert!(s.params.ishybrid);
    assert!(s.params.isgradient);
    assert_eq!(s.params.exx_fraction, 0.25);
    assert_eq!(s.params.screening_parameter, Some(0.106));
    s.xclib_set_dft_IDs([1, 4, 3, 4, 0, 0]);
    s.xclib_set_auxiliary_flags(false).unwrap();
    assert!(s.params.ishybrid);
    assert_eq!(s.params.exx_fraction, 0.25);
    assert_eq!(s.params.screening_parameter, Some(0.106));
    assert_eq!(s.params.dft, FChar::from("HSE"));
}

#[test]
fn no_libxc_placeholders_stop_before_name_storage_or_backend_initialization() {
    for name in [
        b"SCAN".as_slice(),
        b"TB09",
        b"SCAN0",
        b"RSCAN",
        b"R2SCAN",
        b"BEEF_LXC",
    ] {
        let mut s = XcSettings::new();
        let XcSettingsError::Stop(stop) = s.xclib_set_dft_from_name(name).unwrap_err() else {
            panic!("expected source STOP")
        };
        assert_eq!(stop.code, 2);
        assert_eq!(s.params.dft, FChar::from("not set"));
        assert_eq!(s.params.libxc_initialized, [false; 6]);
        assert!(s.stdout.ends_with(b"     stopping ...\n"));
    }
}

#[test]
fn xc_id_syntax_and_source_defined_no_libxc_behaviors_remain_distinct() {
    let mut s = XcSettings::new();
    s.xclib_set_dft_from_name(b"XC-001I-004I-003I-004I-000I-000I")
        .unwrap();
    assert_eq!(s.xclib_get_dft_short().unwrap(), FChar::from("PBE"));
    let mut s = XcSettings::new();
    assert!(matches!(
        s.xclib_set_dft_from_name(b"XC-001L"),
        Err(XcSettingsError::Stop(_))
    ));
    let mut s = XcSettings::new();
    s.xclib_set_dft_from_name(b"XC-").unwrap();
    assert_eq!(s.xclib_get_ID(b"LDA", b"EXCH").unwrap(), Some(0));
    let mut s = XcSettings::new();
    assert!(matches!(
        s.xclib_set_dft_from_name(b"XC-abcI"),
        Err(XcSettingsError::OriginalIo { .. })
    ));
}

#[test]
fn raw_unknown_names_are_accepted_here_and_full_funct_validation_is_separate() {
    let mut s = XcSettings::new();
    s.xclib_set_dft_from_name(b"unrecognized-label").unwrap();
    assert_eq!(s.params.dft, FChar::from("UNRECOGNIZED-LABEL"));
    assert_eq!(s.xclib_get_ID(b"GGA", b"CORR").unwrap(), Some(0));
    assert!(s.stdout.is_empty());
}

#[test]
fn get_id_undefined_result_differs_from_get_name_caller_preservation() {
    let mut s = XcSettings::new();
    s.xclib_set_dft_IDs([1, 4, 3, 4, 2, 19]);
    assert_eq!(s.xclib_get_ID(b"MGGA", b"OTHER").unwrap(), None);
    assert_eq!(s.xclib_get_ID(b"MGGA", b"CORRELATION").unwrap(), Some(19));
    let mut name = b"\0\xffXYtail".to_vec();
    s.xclib_get_name(b"MGGA", b"CORR", &mut name).unwrap();
    assert_eq!(name, b"\0\xffXYtail");
    s.tables.dft_LDAx_name[1].assign(b"\xffA\0 ");
    s.xclib_get_name(b"lda   ", b"EXCHANGE", &mut name).unwrap();
    assert_eq!(name, b"\xffA\0 tail");
    assert!(matches!(
        s.xclib_get_ID(b"GGA", b"EX"),
        Err(XcSettingsError::Bounds { .. })
    ));
}

#[test]
fn optional_any_query_is_case_sensitive_while_present_kind_is_capitalized() {
    let mut s = XcSettings::new();
    s.params.is_libxc[3] = true;
    assert!(s.xclib_dft_is_libxc(b"ANY ", None).unwrap());
    assert!(!s.xclib_dft_is_libxc(b"any", None).unwrap());
    assert!(!s.xclib_dft_is_libxc(b"???", None).unwrap());
    assert!(s.xclib_dft_is_libxc(b"gga", Some(b"corr")).unwrap());
    assert!(!s.xclib_dft_is_libxc(b"gga", Some(b"xxxx")).unwrap());
}

#[test]
fn hybrid_force_exchanges_caller_flag_and_start_stop_check_current_hybrid_flag() {
    let mut s = XcSettings::new();
    assert!(matches!(s.start_exx(), Err(XcSettingsError::Stop(_))));
    assert!(!s.exx_is_active());
    let mut requested = true;
    s.dft_force_hybrid(Some(&mut requested));
    assert!(!requested);
    assert!(s.params.ishybrid);
    s.start_exx().unwrap();
    assert!(s.exx_is_active());
    s.stop_exx().unwrap();
    assert!(!s.exx_is_active());
    s.dft_force_hybrid(Some(&mut requested));
    assert!(requested);
    assert!(!s.params.ishybrid);
    s.dft_force_hybrid(None);
    assert!(s.params.ishybrid);
}

#[test]
fn no_libxc_init_finalize_are_noops_and_ext_param_indices_are_not_prevalidated() {
    let mut s = XcSettings::new();
    s.params.libxc_initialized = [true; 6];
    s.params.is_libxc = [true; 6];
    let before = s.params.clone();
    s.xclib_init_libxc(i32::MIN, true);
    s.xclib_finalize_libxc();
    assert_eq!(s.params, before);
    s.set_libxc_ext_param(i32::MIN, i32::MAX, f64::NAN);
    assert_eq!(s.get_libxc_ext_param(i32::MAX, i32::MIN), 0.0);
    assert!(s.stdout.windows(12).any(|part| part == b"parameterwas"));
}

#[test]
fn scalar_setters_keep_signed_zero_and_gau_warning_does_not_replace_input() {
    let mut s = XcSettings::new();
    s.xclib_set_exx_fraction(-0.0).unwrap();
    assert_eq!(s.params.exx_fraction.to_bits(), (-0.0_f64).to_bits());
    s.set_gau_parameter(0.125).unwrap();
    assert_eq!(s.params.gau_parameter, Some(0.125));
    s.xclib_set_dft_IDs([1, 4, 3, 4, 0, 0]);
    s.set_screening_parameter(0.125).unwrap();
    assert_eq!(s.params.screening_parameter, Some(0.0));
    s.set_screening_parameter(-0.0).unwrap();
    assert_eq!(
        s.params.screening_parameter.unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
}

#[test]
fn finite_volume_takes_default_real_before_double_precision_storage() {
    let mut s = XcSettings::new();
    assert!(matches!(
        s.xclib_set_finite_size_volume(1.0),
        Err(XcSettingsError::Stop(_))
    ));
    s.xclib_set_dft_IDs([8, 10, 0, 0, 0, 0]);
    s.xclib_set_auxiliary_flags(false).unwrap();
    assert!(s.dft_has_finite_size_correction());
    let volume = f32::from_bits(0x3f80_0001);
    s.xclib_set_finite_size_volume(volume).unwrap();
    assert_eq!(
        s.xclib_get_finite_size_cell_volume(),
        (true, 1.0000001192092896)
    );
    assert!(matches!(
        s.xclib_set_finite_size_volume(-0.0),
        Err(XcSettingsError::Stop(_))
    ));
    assert_eq!(s.params.finite_size_cell_volume, f64::from(volume));
    s.xclib_set_finite_size_volume(f32::NAN).unwrap();
    assert!(s.params.finite_size_cell_volume.is_nan());
}

#[test]
fn threshold_optional_values_are_preserved_without_squaring_or_validation() {
    let mut s = XcSettings::new();
    s.xclib_set_threshold(b"mgga ", -1.0, Some(-0.125), Some(3.0))
        .unwrap();
    s.xclib_set_threshold(b"MGGA", 2.0, None, None).unwrap();
    assert_eq!(s.params.rho_threshold_mgga, 2.0);
    assert_eq!(s.params.grho2_threshold_mgga, -0.125);
    assert_eq!(s.params.tau_threshold_mgga, 3.0);
    let before = s.params.clone();
    s.xclib_set_threshold(b"", 40.0, Some(50.0), Some(60.0))
        .unwrap();
    assert_eq!(s.params, before);
}

#[test]
fn character_limits_depend_on_len_trim_and_discard_precedes_validation() {
    let mut s = XcSettings::new();
    let mut padded = vec![b' '; 151];
    padded[..3].copy_from_slice(b"PBE");
    s.xclib_set_dft_from_name(&padded).unwrap();
    s.params.is_libxc = [true; 6];
    assert!(matches!(
        s.xclib_set_dft_from_name(&[b'x'; 151]),
        Err(XcSettingsError::Bounds { .. })
    ));
    assert_eq!(s.params.is_libxc, [false; 6]);
    s.params.discard_input_dft = true;
    s.params.is_libxc = [true; 6];
    s.xclib_set_dft_from_name(&[b'x'; 151]).unwrap();
    assert_eq!(s.params.is_libxc, [true; 6]);
}

#[test]
fn source_term_matching_exceptions_and_first_match_mutations_are_preserved() {
    let mut s = XcSettings::new();
    s.xclib_set_dft_from_name(b"REVX").unwrap();
    assert_eq!(s.params.igcx, 4);
    let mut s = XcSettings::new();
    s.xclib_set_dft_from_name(b"B88X").unwrap();
    assert_eq!(s.params.igcx, 42);
    let mut s = XcSettings::new();
    s.tables.dft_full[0].name.assign(b"CUSTOM");
    s.tables.dft_full[1].name.assign(b"CUSTOM");
    s.xclib_set_dft_from_name(b"custom").unwrap();
    assert_eq!((s.params.iexch, s.params.icorr), (1, 1));
}

#[test]
fn short_and_long_names_keep_fortran_fields_and_their_distinct_bounds() {
    let mut s = XcSettings::new();
    assert_eq!(
        s.xclib_get_dft_short().unwrap(),
        FChar::from("XC-***I-***I-***I-***I-***I-***I")
    );
    assert!(matches!(
        s.xclib_get_dft_long(),
        Err(XcSettingsError::Bounds { .. })
    ));
    s.xclib_set_dft_IDs([1, 1, 0, 0, 0, 0]);
    let expected = [b" SLA ".as_slice(), b" PZ  ", b" NOGX", b" NOGC", b"     "].concat();
    assert_eq!(
        s.xclib_get_dft_long().unwrap().as_bytes().as_slice(),
        expected
    );
    s.xclib_set_dft_IDs([0, 0, 0, 0, 1, 0]);
    assert_eq!(&s.xclib_get_dft_long().unwrap().as_bytes()[20..], b"TPSS ");
    s.xclib_set_dft_IDs([1, 11, 0, 0, 0, 0]);
    assert_eq!(s.xclib_get_dft_short().unwrap(), FChar::from("xxxx"));
    assert_eq!(capital(b'q'), b'Q');
    assert_eq!(capital(0xff), 0xff);
}

#[test]
fn conflicts_keep_source_ordered_partial_state_until_structured_stop() {
    let mut s = XcSettings::new();
    s.xclib_set_dft_from_name(b"PBE").unwrap();
    let XcSettingsError::Stop(stop) = s.xclib_set_dft_from_name(b"PZ").unwrap_err() else {
        panic!("expected source STOP")
    };
    assert_eq!(stop.code, 3);
    assert_eq!(s.params.dft, FChar::from("PZ"));
    assert_eq!((s.params.iexch, s.params.icorr, s.params.igcx), (1, 1, 0));
    assert!(
        s.stdout
            .windows(32)
            .any(|part| part == b" conflicting values for icorr\n %")
    );
}
