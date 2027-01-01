use qe_rs::fortran::{FArray, FChar};
use qe_rs::upf::pseudo_types::{paw_in_upf, pseudo_upf, reset_upf};
use qe_rs::upf::read_ps::{LegacyReader, ReadPs, ReadPsError, ReadPsStage};
use qe_rs::upf::read_psml_module::PsmlError;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "qe-rs-read-ps-{}-{}",
            std::process::id(),
            NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: impl AsRef<Path>, input: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, input).unwrap();
        path
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bytes(path: &Path) -> &[u8] {
    path.as_os_str().as_encoded_bytes()
}

fn minimal_v2() -> &'static [u8] {
    b"<UPF version=\"2.0.1\">\n\
<PP_HEADER element=\"He\" pseudo_type=\"NC\" z_valence=\"2.0D0\" mesh_size=\"2\" number_of_wfc=\"0\" number_of_proj=\"0\"/>\n\
<PP_MESH mesh=\"2\">\n<PP_R>\n0.0 0.5\n</PP_R>\n\
<PP_RAB>\n0.5 0.5\n</PP_RAB>\n</PP_MESH>\n\
<PP_LOCAL>\n-4.0 -2.0\n</PP_LOCAL>\n\
<PP_PSWFC>\n</PP_PSWFC>\n\
<PP_RHOATOM>\n1.0 2.0\n</PP_RHOATOM>\n</UPF>\n"
}

fn failed_v1_header() -> &'static [u8] {
    b"<PP_HEADER>\n0 version\nH element\nBAD\n"
}

fn minimal_v1() -> &'static [u8] {
    b"<PP_HEADER>\n0 version\nH element\n1/r\nF nlcc\nPBE\n\
1.0 z\n-0.5 energy\n10 20\n0 lmax\n2 mesh\n0 0 counts\nWavefunctions\n\
</PP_HEADER>\n<PP_MESH>\n<PP_R>\n0.1 0.2\n</PP_R>\n\
<PP_RAB>\n0.01 0.02\n</PP_RAB>\n</PP_MESH>\n\
<PP_PSWFC>\n</PP_PSWFC>\n<PP_RHOATOM>\n4.0 5.0\n</PP_RHOATOM>\n"
}

#[test]
fn intent_out_initializes_declarations_deallocates_recursively_and_leaves_paw_undefined() {
    let files = Files::new();
    let missing = files.0.join("absent-parent/pseudo.upf");
    let mut upf = pseudo_upf {
        generated: Some(FChar::from_bytes(b"old generator")),
        psd: Some(FChar::from_bytes(b"Fe")),
        rel: Some(FChar::from_bytes(b"full")),
        MD5_cksum: Some(FChar::from_bytes(b"old checksum")),
        mesh: Some(11),
        r: Some(FArray::from_vec([2], [1], vec![91.0; 2]).unwrap()),
        jjj: Some(FArray::from_vec([1], [1], vec![99.0]).unwrap()),
        paw: paw_in_upf {
            raug: Some(8.0),
            iraug: Some(9),
            core_energy: Some(10.0),
            pfunc: Some(FArray::from_vec([1, 1, 1], [1, 1, 1], vec![7.0]).unwrap()),
            ..paw_in_upf::default()
        },
        ..pseudo_upf::default()
    };
    let mut expected = pseudo_upf::default();
    reset_upf(&mut expected);
    let mut reader = ReadPs::new();
    assert_eq!(
        reader.read_ps_new(bytes(&missing), &mut upf, true).unwrap(),
        81
    );
    assert_eq!(upf, expected);
    assert_eq!(reader.ierr, Some(81));
    assert_eq!(reader.attempts, [ReadPsStage::New]);
    assert_eq!(
        reader.stdout,
        [
            b"read_ps_new: file ".as_slice(),
            bytes(&missing),
            b" could not be opened\n"
        ]
        .concat()
    );
    assert!(!reader.fallback_connected());
}

#[test]
fn successful_v2_precedes_filename_suffix_and_printout_only_adds_format_record() {
    let files = Files::new();
    let path = files.write("valid.GTH", minimal_v2());
    for printout in [false, true] {
        let mut reader = ReadPs::default();
        let mut upf = pseudo_upf::default();
        assert_eq!(
            reader
                .read_ps_new(bytes(&path), &mut upf, printout)
                .unwrap(),
            -2
        );
        assert_eq!(reader.ierr, Some(-2));
        assert_eq!(reader.attempts, [ReadPsStage::New]);
        assert_eq!(upf.psd.unwrap().trimmed_bytes(), b"He");
        assert_eq!(upf.r.unwrap().as_defined_slice().unwrap(), &[0.0, 0.5]);
        assert_eq!(upf.paw.raug, None);
        assert_eq!(
            reader.stdout,
            if printout {
                b"file format is UPF v.2\n".as_slice()
            } else {
                b"".as_slice()
            }
        );
    }
}

#[test]
fn missing_writable_leaf_is_created_and_read_as_an_empty_file() {
    let files = Files::new();
    let path = files.0.join("newly-created.upf");
    let mut reader = ReadPs::new();
    let mut upf = pseudo_upf::default();
    let ierr = reader.read_ps_new(bytes(&path), &mut upf, true).unwrap();
    assert!(ierr > 0);
    assert_eq!(std::fs::read(&path).unwrap(), b"");
    assert_eq!(reader.ierr, Some(ierr));
    assert_eq!(
        reader.attempts,
        [ReadPsStage::New, ReadPsStage::V1, ReadPsStage::Ncpp]
    );
    assert!(reader.stdout.ends_with(b" could not be read\n"));
    assert!(!reader.fallback_connected());
}

#[test]
fn the_status_of_the_new_reader_remains_for_a_file_without_a_v1_header() {
    let files = Files::new();
    let path = files.write("untagged.gth", b"He Pade\n2\n0.25 1 -1.0\n0\n");
    let mut reader = ReadPs::new();
    assert_eq!(
        reader
            .read_ps_new(bytes(&path), &mut pseudo_upf::default(), true)
            .unwrap(),
        -7
    );
    assert_eq!(reader.ierr, Some(-7));
    assert!(!reader.fallback_connected());
    assert!(reader.stdout.ends_with(b"Goedecker-Teter-Hutter)\n"));
}

#[test]
fn successful_v1_rewrites_only_zero_status_and_preserves_its_arrays() {
    let files = Files::new();
    let path = files.write("valid.psml", minimal_v1());
    let mut reader = ReadPs::new();
    let mut upf = pseudo_upf::default();
    assert_eq!(
        reader.read_ps_new(bytes(&path), &mut upf, true).unwrap(),
        -1
    );
    assert_eq!(reader.ierr, Some(-1));
    assert_eq!(reader.attempts, [ReadPsStage::New, ReadPsStage::V1]);
    assert!(!reader.v1_connected());
    assert_eq!(upf.tcoulombp, Some(true));
    assert_eq!(upf.rho_at.unwrap().as_defined_slice().unwrap(), &[4.0, 5.0]);
    assert!(reader.stdout.ends_with(b"file format is UPF v.1\n"));
}

#[test]
fn negative_new_reader_status_does_not_enter_v1_detection() {
    let files = Files::new();
    let path = files.write("self-closing.van", b"<qe_pp:pseudo/>\n");
    let mut reader = ReadPs::new();
    assert_eq!(
        reader
            .read_ps_new(bytes(&path), &mut pseudo_upf::default(), true)
            .unwrap(),
        -1
    );
    assert_eq!(reader.attempts, [ReadPsStage::New]);
    assert_eq!(reader.stdout, b"file format is UPF v.1\n");
}

#[test]
fn v1_reset_preserves_allocations_written_by_an_unsuccessful_new_reader() {
    let files = Files::new();
    let input = String::from_utf8(minimal_v2().to_vec())
        .unwrap()
        .replace("<PP_LOCAL>\n-4.0 -2.0\n</PP_LOCAL>\n", "");
    let input = [input.as_bytes(), failed_v1_header()].concat();
    let path = files.write("partial.gth", &input);
    let mut reader = ReadPs::new();
    let mut upf = pseudo_upf::default();
    assert_eq!(
        reader.read_ps_new(bytes(&path), &mut upf, false).unwrap(),
        -7
    );
    assert_eq!(upf.mesh, Some(0));
    assert_eq!(upf.psd.unwrap().trimmed_bytes(), b"H");
    assert_eq!(upf.r.unwrap().as_defined_slice().unwrap(), &[0.0, 0.5]);
    assert_eq!(upf.vloc.unwrap().as_defined_slice().unwrap(), &[0.0; 2]);
    assert_eq!(upf.rho_atc.unwrap().as_defined_slice().unwrap(), &[0.0; 2]);
}

#[test]
fn repeated_normal_calls_accumulate_stdout_and_reset_only_the_upf_argument() {
    let files = Files::new();
    let valid = files.write("valid.upf", minimal_v2());
    let missing = files.0.join("absent-parent/no-file");
    let mut reader = ReadPs::new();
    let mut upf = pseudo_upf::default();
    assert_eq!(
        reader.read_ps_new(bytes(&valid), &mut upf, true).unwrap(),
        -2
    );
    assert_eq!(
        reader.read_ps_new(bytes(&missing), &mut upf, true).unwrap(),
        81
    );
    assert!(upf.r.is_none());
    assert_eq!(upf.psd.unwrap().trimmed_bytes(), b"");
    assert_eq!(
        reader.read_ps_new(bytes(&valid), &mut upf, true).unwrap(),
        -2
    );
    assert_eq!(
        reader.attempts,
        [ReadPsStage::New, ReadPsStage::New, ReadPsStage::New]
    );
    assert_eq!(
        reader.stdout,
        [
            b"file format is UPF v.2\nread_ps_new: file ".as_slice(),
            bytes(&missing),
            b" could not be opened\nfile format is UPF v.2\n"
        ]
        .concat()
    );
    assert_eq!(upf.psd.unwrap().trimmed_bytes(), b"He");
}

#[test]
fn both_gth_suffixes_close_the_dispatcher_unit_and_defer_gth_reading() {
    let files = Files::new();
    for name in ["invalid.gth", "invalid.GTH"] {
        let path = files.write(name, failed_v1_header());
        let mut reader = ReadPs::new();
        let mut upf = pseudo_upf::default();
        assert_eq!(
            reader.read_ps_new(bytes(&path), &mut upf, true).unwrap(),
            -7
        );
        assert_eq!(
            reader.attempts,
            [ReadPsStage::New, ReadPsStage::V1, ReadPsStage::Gth]
        );
        assert_eq!(reader.ierr, Some(-7));
        assert_eq!(upf.psd.unwrap().trimmed_bytes(), b"H");
        assert_eq!(upf.is_gth, Some(false));
        assert!(upf.r.is_none());
        assert!(reader.legacy_reader.is_none());
        assert!(!reader.fallback_connected());
        assert!(
            reader
                .stdout
                .ends_with(b"file format is GTH (Goedecker-Teter-Hutter)\n")
        );
    }
}

#[test]
fn suffix_comparisons_are_case_sensitive_and_legacy_failures_return_before_printout() {
    let files = Files::new();
    for (name, stage) in [
        ("invalid.vdb", ReadPsStage::Van),
        ("invalid.van", ReadPsStage::Van),
        ("invalid.RRKJ3", ReadPsStage::Rrkj),
        ("invalid.VDB", ReadPsStage::Ncpp),
        ("invalid.VAN", ReadPsStage::Ncpp),
        ("invalid.rrkj3", ReadPsStage::Ncpp),
        ("invalid.PSML", ReadPsStage::Ncpp),
        ("invalid.Gth", ReadPsStage::Ncpp),
        ("gth", ReadPsStage::Ncpp),
        ("x", ReadPsStage::Ncpp),
    ] {
        let path = files.write(name, failed_v1_header());
        let mut reader = ReadPs::new();
        let status = reader
            .read_ps_new(bytes(&path), &mut pseudo_upf::default(), true)
            .unwrap();
        assert_eq!(status, 1, "{name}");
        assert_eq!(reader.ierr, Some(1), "{name}");
        assert_eq!(reader.attempts.last(), Some(&stage), "{name}");
        assert!(!reader.fallback_connected(), "{name}");
        assert!(
            reader
                .stdout
                .ends_with(&[bytes(&path), b" could not be read\n"].concat()),
            "{name}"
        );
        assert!(!reader.stdout.windows(15).any(|s| s == b"file format is "));
        assert!(matches!(
            (stage, &reader.legacy_reader),
            (
                ReadPsStage::Van | ReadPsStage::Rrkj,
                Some(LegacyReader::Uspp(_))
            ) | (ReadPsStage::Ncpp, Some(LegacyReader::Ncpp(_)))
        ));
    }
}

#[test]
fn psml_bare_stop_preserves_diagnostic_and_open_dispatcher_connection() {
    let files = Files::new();
    let path = files.write("invalid.psml", failed_v1_header());
    let mut reader = ReadPs::new();
    assert!(matches!(
        reader.read_ps_new(bytes(&path), &mut pseudo_upf::default(), true),
        Err(ReadPsError::Psml(PsmlError::OriginalStop { ierr: 1, .. }))
    ));
    assert_eq!(reader.ierr, Some(1));
    assert_eq!(reader.attempts.last(), Some(&ReadPsStage::Psml));
    assert!(reader.fallback_connected());
    assert!(reader.new_reader.xml.active_unit() < -1);
    assert_eq!(reader.psml_reader.xml.active_unit(), -1);
    assert!(
        reader
            .stdout
            .ends_with(b" read_psml: error reading tag psml\n")
    );
    assert!(!reader.stdout.ends_with(b" could not be read\n"));
}

#[test]
fn fixed_256_byte_dummy_truncates_before_opening() {
    let files = Files::new();
    let prefix_size = bytes(&files.0).len() + 1;
    let name = "a".repeat(256 - prefix_size);
    let path = files.write(&name, minimal_v2());
    assert_eq!(bytes(&path).len(), 256);
    let argument = [bytes(&path), b".different-file"].concat();
    let mut reader = ReadPs::new();
    assert_eq!(
        reader
            .read_ps_new(&argument, &mut pseudo_upf::default(), false)
            .unwrap(),
        -2
    );
    assert_eq!(reader.attempts, [ReadPsStage::New]);
}

#[test]
fn filename_trimming_removes_only_trailing_spaces() {
    let files = Files::new();
    for name in ["  leading.upf", "trailing-tab.upf\t"] {
        let path = files.write(name, minimal_v2());
        let argument = [bytes(&path), b"   "].concat();
        assert_eq!(
            ReadPs::new()
                .read_ps_new(&argument, &mut pseudo_upf::default(), false)
                .unwrap(),
            -2
        );
    }
}

#[cfg(unix)]
#[test]
fn filename_and_dispatcher_diagnostics_preserve_non_utf8_bytes() {
    use std::os::unix::ffi::OsStringExt;
    let files = Files::new();
    let path = files
        .0
        .join(std::ffi::OsString::from_vec(b"raw-\xff.gth".to_vec()));
    // Linux filesystems commonly accept invalid UTF-8, while APFS may reject
    // creation. Both cases must retain the original bytes in the dispatcher.
    if std::fs::write(&path, failed_v1_header()).is_ok() {
        assert_eq!(
            ReadPs::new()
                .read_ps_new(bytes(&path), &mut pseudo_upf::default(), false)
                .unwrap(),
            -7
        );
    }
    let missing = files
        .0
        .join(std::ffi::OsString::from_vec(b"\xff/no-file".to_vec()));
    let mut reader = ReadPs::new();
    assert_eq!(
        reader
            .read_ps_new(bytes(&missing), &mut pseudo_upf::default(), true)
            .unwrap(),
        81
    );
    assert!(reader.stdout.contains(&0xff));
    assert!(!reader.stdout.windows(3).any(|s| s == b"\xef\xbf\xbd"));
}
