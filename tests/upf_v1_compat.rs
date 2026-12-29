use qe_rs::fortran::FChar;
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_upf_v1_module::{
    V1Compatibility, V1Error, V1RecoveryError, V1RecoveryEvent, read_upf_v1_bytes,
    read_upf_v1_compatible_bytes,
};

const C: &[u8] = include_bytes!("fixtures/upf/C.UPF");
const RH: &[u8] = include_bytes!("fixtures/upf/Rh.pbe-rrkjus_lb.UPF");

#[test]
fn explicit_info_data_recovers_missing_tails_without_changing_the_strict_reader() {
    for (input, labels, radii, ultrasoft) in [
        (C, vec![b"2s", b"2p"], vec![0.0, 0.0], false),
        (RH, vec![b"5P", b"4D", b"4D"], vec![2.5, 2.2, 2.2], true),
    ] {
        assert!(read_upf_v1_bytes(input, &mut pseudo_upf::default()).is_err());
        let mut upf = pseudo_upf::default();
        let result = read_upf_v1_compatible_bytes(
            input,
            &mut upf,
            V1Compatibility::MissingBetaTailFromPpInfo,
        )
        .unwrap();
        assert_eq!(result.read.ierr, Some(0));
        assert!(result.read.events.is_empty());
        assert_eq!(upf.tvanp, Some(ultrasoft));
        assert_eq!(result.recovery.len(), labels.len() * 2);
        assert_eq!(
            upf.rcutus.as_ref().unwrap().as_defined_slice().unwrap(),
            radii
        );
        assert_eq!(
            upf.els_beta.as_ref().unwrap().as_defined_slice().unwrap(),
            labels
                .into_iter()
                .map(|label| FChar::from_bytes(label))
                .collect::<Vec<_>>()
        );
        for event in &result.recovery {
            match event {
                V1RecoveryEvent::MissingBetaTail { closing_record, .. } => {
                    assert_eq!(
                        input
                            .split(|&b| b == b'\n')
                            .nth(closing_record - 1)
                            .unwrap()
                            .trim_ascii(),
                        b"</PP_BETA>"
                    );
                }
                V1RecoveryEvent::RecoveredFromPpInfo { record, .. } => {
                    assert!(*record >= 8 && *record <= 10);
                }
            }
        }
    }
}

#[test]
fn incomplete_info_table_commits_no_recovered_radii_and_retains_history() {
    let mut input = String::from_utf8(C.to_vec()).unwrap();
    input = input.replacen("2p  0  1  2.00", "2pbad  1  2.00", 1);
    let mut upf = pseudo_upf::default();
    let error = read_upf_v1_compatible_bytes(
        input.as_bytes(),
        &mut upf,
        V1Compatibility::MissingBetaTailFromPpInfo,
    )
    .unwrap_err();
    assert!(matches!(
        error.source,
        V1Error::Recovery(V1RecoveryError::InvalidInfoRow { projector: 2, .. })
    ));
    assert_eq!(error.recovery.len(), 2);
    assert_eq!(upf.rcut.as_ref().unwrap().defined(), &[false, false]);
    assert_eq!(upf.rcutus.as_ref().unwrap().defined(), &[false, false]);
    assert!(error.messages.is_empty());
}

#[test]
fn mixed_present_and_missing_tails_are_not_silently_repaired() {
    let input =
        String::from_utf8(C.to_vec())
            .unwrap()
            .replacen("</PP_BETA>", "1.5 2.0\n2s\n</PP_BETA>", 1);
    let error = read_upf_v1_compatible_bytes(
        input.as_bytes(),
        &mut pseudo_upf::default(),
        V1Compatibility::MissingBetaTailFromPpInfo,
    )
    .unwrap_err();
    assert!(matches!(
        error.source,
        V1Error::Recovery(V1RecoveryError::MixedBetaTails)
    ));
    assert_eq!(error.recovery.len(), 1);
}

#[test]
fn absent_or_ambiguous_info_tables_are_explicit_recovery_errors() {
    let source = String::from_utf8(C.to_vec()).unwrap();
    for (input, expected) in [
        (
            source.replace("Rcut", "Gone"),
            V1RecoveryError::MissingRcutTable,
        ),
        (
            source.replace("</PP_INFO>", "Rcut\n</PP_INFO>"),
            V1RecoveryError::AmbiguousRcutTable,
        ),
        (
            source.replace("<PP_INFO>", ""),
            V1RecoveryError::MissingInfoBlock,
        ),
        (
            source.replace("<PP_INFO>", "<PP_INFO>\n<PP_INFO>"),
            V1RecoveryError::AmbiguousInfoBlock,
        ),
        (
            source.replacen(
                "<PP_INFO>",
                "<PP_INFO> trailing-text\n</PP_INFO>\n<PP_INFO>",
                1,
            ),
            V1RecoveryError::AmbiguousInfoBlock,
        ),
        (
            source.replace("</PP_INFO>", ""),
            V1RecoveryError::MissingInfoEnd,
        ),
    ] {
        let error = read_upf_v1_compatible_bytes(
            input.as_bytes(),
            &mut pseudo_upf::default(),
            V1Compatibility::MissingBetaTailFromPpInfo,
        )
        .unwrap_err();
        assert!(matches!(error.source, V1Error::Recovery(actual) if actual == expected));
        assert_eq!(error.recovery.len(), 2);
    }
}
