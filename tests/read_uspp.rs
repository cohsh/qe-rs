use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::pseudo_upf;
use qe_rs::upf::read_uspp_module::{ReadUspp, UsppError, dftname_qe, herman_skillman_grid};

fn e(values: &[f64]) -> String {
    let mut out = String::new();
    for row in values.chunks(4) {
        for v in row {
            out.push_str(&format!("{v:19.11E}"));
        }
        out.push('\n');
    }
    if values.is_empty() {
        out.push('\n');
    }
    out
}
fn van(version: (i32, i32, i32), nlcc: bool, nbeta: i32) -> Vec<u8> {
    let (major, minor, patch) = version;
    let mut s = format!(
        "{major} {minor} {patch} 1 1 1\n{:<20}{:15.9}{:15.9}{:15.9}\n{:5}{:5}{:19.11E}\n{:5}{:15.9}{:15.9}\n{:5}{:5}{:15.9}\n",
        "He synthetic",
        2.0,
        2.0,
        5.0,
        1,
        3,
        -1.0,
        100,
        2.0,
        -0.5,
        3,
        i32::from(nlcc),
        0.125
    );
    if major >= 3 {
        s.push_str(&format!(
            "{:5}{:5}{:9.5}{:5}{:5}{:9.5}\n",
            1, 0, 0.0, 0, 1, 0.0
        ));
    }
    if major * 10 + minor >= 51 {
        s.push_str("0.125\n");
    }
    if major >= 4 {
        s.push_str("    0\n");
    }
    s.push_str(&e(&[0.25]));
    s.push_str(&format!("{nbeta:5}{:5}\n", 2));
    for _ in 0..nbeta {
        s.push_str("    0\n");
        s.push_str(&e(&[-0.5, 1.0, 2.0]));
        s.push_str(&e(&[1.5, 9.0, 0.125, 0.25, 0.5, 0.75]));
    }
    if major * 10 + minor >= 72 {
        s.push_str(if nbeta == 0 { "\n" } else { "    0\n" });
        s.push_str(&format!("{:5}{:15.9}\n", 0, 0.0));
    }
    s.push_str(&e(&[0.25, 0.0, 2.0, 6.0]));
    if nlcc {
        if major >= 7 {
            s.push_str(&e(&[0.0]));
        }
        s.push_str(&e(&[1.0, 2.0, 3.0]));
    }
    s.push_str(&e(&[0.0, 0.0, 0.0]));
    s.push_str(&e(&[0.0, 1.0, 0.0]));
    s.push_str(&e(&[0.0, 0.5, 1.0]));
    s.push_str(&e(&[0.5, 0.5, 0.5]));
    if major >= 7 {
        s.push_str("1\n");
    }
    if major >= 6 {
        s.push_str("0 1 0\n");
    }
    s.into_bytes()
}
fn rrkj(pseudotype: i32, nbeta: i32, oc: f64) -> Vec<u8> {
    let mut s = format!(
        "      He synthetic\n{pseudotype:5}\n{:>5}{:>5}\n{:5}{:5}{:5}{:5}\n{:17.11E}{:17.11E}{:5}\n{:17.11E}{:17.11E}{:17.11E}{:17.11E}{:5}\n{:5}{nbeta:5}\n",
        "F", "T", 1, 4, 3, 4, 2.0, -1.0, 0, -2.0, 0.0, 2.0, 0.125, 3, 1
    );
    s.push_str(&e(&[0.0]));
    s.push_str(&e(&[0.0]));
    s.push_str(&format!("{:2}{:3}{:3}{oc:6.2}\n", "1s", 1, 0));
    for nb in 1..=nbeta {
        s.push_str("     2\n");
        s.push_str(&e(&[1.0, 2.0]));
        for _ in 1..=nb {
            s.push_str(&e(&[1.5]));
            if pseudotype == 3 {
                s.push_str(&e(&[0.125]));
                s.push_str(&e(&[0.25, 0.5, 0.0]));
            }
        }
    }
    s.push_str(&e(&[0.0, -2.0, -1.0, 0.0]));
    s.push_str(&e(&[0.0, 1.0, 0.0]));
    s.push_str(&e(&[1.0, 2.0, 3.0]));
    s.push_str(&e(&[0.0, 1.0, 0.0]));
    s.into_bytes()
}

#[test]
fn vanderbilt_latest_sets_values_suffixes_and_exact_report_structure() {
    let mut p = pseudo_upf::default();
    let mut reader = ReadUspp::from_bytes(&van((7, 3, 2), true, 1));
    assert_eq!(reader.readvan(&mut p).unwrap(), 0);
    assert_eq!(reader.ierr, Some(0));
    assert_eq!(p.lmax, Some(0));
    assert_eq!(p.mesh, Some(3));
    assert_eq!(p.nqf, Some(1));
    assert_eq!(
        p.vloc.as_ref().unwrap().as_defined_slice().unwrap(),
        &[4.0, 4.0, 6.0]
    );
    assert_eq!(
        p.beta.as_ref().unwrap().as_defined_slice().unwrap(),
        &[1.0, 2.0, 0.0]
    );
    assert_eq!(
        p.qfunc.as_ref().unwrap().as_defined_slice().unwrap(),
        &[0.25, 0.5, 0.0]
    );
    assert_eq!(
        p.chi.as_ref().unwrap().as_defined_slice().unwrap(),
        &[0.0, 1.0, 0.0]
    );
    assert!(
        reader
            .stdout
            .starts_with(b"\n    ============================================================\n")
    );
    assert!(
        reader
            .stdout
            .ends_with(b"    ============================================================\n")
    );
    assert!(reader.stdout.windows(8).any(|v| v == b"rinner ="));
}

#[test]
fn vanderbilt_old_unwritten_chi_and_rinner_do_not_become_zero() {
    let mut p = pseudo_upf::default();
    let mut reader = ReadUspp::from_bytes(&van((3, 0, 0), false, 1));
    assert!(matches!(reader.readvan(&mut p), Err(UsppError::Format(_))));
    assert_eq!(reader.ierr, Some(0));
    assert_eq!(p.chi.as_ref().unwrap().defined(), &[false, false, false]);
    assert_eq!(p.rinner.as_ref().unwrap().defined(), &[false]);
    assert!(!reader.stdout.is_empty());
}

#[test]
fn van_reset_does_not_deallocate_and_stops_at_original_allocation() {
    let mut p = pseudo_upf {
        oc: Some(FArray::from_vec([1], [1], vec![99.0]).unwrap()),
        mesh: Some(123),
        ..pseudo_upf::default()
    };
    let mut reader = ReadUspp::from_bytes(&van((7, 3, 2), false, 1));
    assert!(matches!(
        reader.readvan(&mut p),
        Err(UsppError::AlreadyAllocated("oc"))
    ));
    assert_eq!(p.mesh, Some(3));
    assert_eq!(*p.oc.as_ref().unwrap().get([1]).unwrap(), 99.0);
}

#[test]
fn rrkj_preserves_nonreset_metadata_and_defines_nc_q() {
    let mut p = pseudo_upf {
        lmax: Some(4),
        etotps: Some(77.0),
        author: Some(FChar::from_bytes(b"kept")),
        ..pseudo_upf::default()
    };
    let mut reader = ReadUspp::from_bytes(&rrkj(2, 1, -0.25));
    assert_eq!(reader.readrrkj(&mut p).unwrap(), 0);
    assert_eq!(p.lmax, Some(4));
    assert_eq!(p.etotps, Some(77.0));
    assert_eq!(p.author.unwrap().trimmed_bytes(), b"kept");
    assert_eq!(p.is_multiproj, Some(true));
    assert_eq!(p.tvanp, Some(false));
    assert_eq!(p.nqlc, Some(1));
    assert_eq!(p.oc.as_ref().unwrap().as_defined_slice().unwrap(), &[-1.0]);
    assert_eq!(p.qqq.as_ref().unwrap().as_defined_slice().unwrap(), &[0.0]);
    assert!(
        p.qfunc
            .as_ref()
            .unwrap()
            .as_defined_slice()
            .unwrap()
            .iter()
            .all(|v| *v == 0.0)
    );
    assert_eq!(p.dft.unwrap().trimmed_bytes(), b"INDEX: 1 4 3 4 0 0");
    assert!(reader.stdout.is_empty());
}

#[test]
fn rrkj_projector_suffix_and_nonpositive_occupations() {
    for oc in [-1.0, 0.0, 0.5] {
        let mut p = pseudo_upf::default();
        let mut reader = ReadUspp::from_bytes(&rrkj(3, 1, oc));
        assert_eq!(reader.readrrkj(&mut p).unwrap(), 0);
        assert_eq!(
            p.beta.as_ref().unwrap().as_defined_slice().unwrap(),
            &[1.0, 2.0, 0.0]
        );
        assert_eq!(
            *p.oc.as_ref().unwrap().get([1]).unwrap(),
            if oc <= 0.0 { -1.0 } else { oc }
        );
        assert_eq!(
            p.qfcoef.as_ref().unwrap().as_defined_slice().unwrap(),
            &[0.0]
        );
    }
}

#[test]
fn io_error_eof_and_untrapped_read_are_distinct() {
    let mut p = pseudo_upf::default();
    let mut r = ReadUspp::from_bytes(b"bad\n");
    assert_eq!(r.readvan(&mut p).unwrap(), 1);
    assert_eq!(r.stdout, b"     readvan: error reading pseudo file\n");
    let mut p = pseudo_upf::default();
    let mut r = ReadUspp::from_bytes(b"");
    assert!(matches!(r.readvan(&mut p), Err(UsppError::Format(_))));
    assert!(r.stdout.is_empty());
    let bytes = b"      He\n    3\n    F    F\n    1    1    1    1\n";
    let mut p = pseudo_upf::default();
    let mut r = ReadUspp::from_bytes(bytes);
    assert!(matches!(
        r.readrrkj(&mut p),
        Err(UsppError::UntrappedRead { iostat: -1, .. })
    ));
    assert_eq!(p.zp, None);
}

#[test]
fn hs_grid_keeps_intent_inout_suffix_and_rab_origin() {
    let mut r = FArray::from_vec([85], [-7], vec![99.0; 85]).unwrap();
    let mut rab = FArray::from_vec([85], [-9], vec![77.0; 85]).unwrap();
    herman_skillman_grid(83, 8.0, &mut r, &mut rab).unwrap();
    assert_eq!(r.data()[0], 0.0);
    assert_eq!(rab.data()[0], 77.0);
    assert_eq!(&r.data()[81..], &[99.0; 4]);
    assert_eq!(&rab.data()[81..], &[77.0; 4]);
    assert!(r.data()[1..81].windows(2).all(|x| x[1] > x[0]));
    assert_eq!(rab.data()[41], 2.0 * rab.data()[1]);
    let mut a = FArray::<f64, 1>::uninitialized([40], [1]).unwrap();
    let mut b = a.clone();
    assert!(matches!(
        herman_skillman_grid(40, 1.0, &mut a, &mut b),
        Err(UsppError::Array(_))
    ));
    assert!(a.defined().iter().all(|v| *v));
    assert!(!b.defined()[0]);
    let mut a = FArray::<f64, 1>::uninitialized([0], [1]).unwrap();
    let mut b = a.clone();
    assert!(herman_skillman_grid(0, 1.0, &mut a, &mut b).is_err());
}

#[test]
fn all_dft_mapping_entries_and_unknown_diagnostic() {
    for (i, name) in [
        (-6, "PW91"),
        (-5, "BP"),
        (-3, "GL"),
        (-2, "HL"),
        (-1, "WIG"),
        (0, "PZ"),
        (1, "BLYP"),
        (2, "B88"),
        (3, "BP"),
        (4, "PW91"),
        (5, "PBE"),
        (6, "TPSS"),
    ] {
        let (dft, stdout) = dftname_qe(i);
        assert_eq!(dft.trimmed_bytes(), name.as_bytes());
        assert!(stdout.is_empty());
    }
    for i in [-4, 7, i32::MIN, i32::MAX] {
        let (dft, stdout) = dftname_qe(i);
        assert_eq!(dft.trimmed_bytes(), b"UNKNOWN");
        assert_eq!(stdout, b"dftname_qe: unknown DFT name\n");
    }
}
