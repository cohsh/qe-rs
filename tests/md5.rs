use qe_rs::clib_wrappers::md5_from_file;
use qe_rs::md5::{
    Md5Error, Md5FileError, fatal, get_md5, md5_append, md5_finish, md5_init, md5_process,
    md5_state_t, readFile, xcmalloc,
};
use std::io::{Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);
struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "qe-rs-md5-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, data: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, data).unwrap();
        path
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
fn digest(input: &[u8], chunk: usize) -> String {
    let mut state = md5_state_t::new();
    for bytes in input.chunks(chunk) {
        md5_append(&mut state, bytes, i32::try_from(bytes.len()).unwrap()).unwrap();
    }
    hex(&md5_finish(&mut state).unwrap())
}

#[test]
fn rfc_messages_and_million_a_match_under_different_segmentation() {
    for (input, expected) in [
        ("", "d41d8cd98f00b204e9800998ecf8427e"),
        ("a", "0cc175b9c0f1b6a831c399e269772661"),
        ("abc", "900150983cd24fb0d6963f7d28e17f72"),
        ("message digest", "f96b697d7cb7938d525a2f31aaf161d0"),
        (
            "abcdefghijklmnopqrstuvwxyz",
            "c3fcd3d76192e4007dfb496cca67e13b",
        ),
        (
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789",
            "d174ab98d277d9f5a5611c2c9f419d9f",
        ),
        (
            "12345678901234567890123456789012345678901234567890123456789012345678901234567890",
            "57edf4a22be3c955ac49da2e2107b67a",
        ),
    ] {
        for chunk in [1, 7, 55, 64, 65, 1024] {
            assert_eq!(digest(input.as_bytes(), chunk), expected);
        }
    }
    assert_eq!(
        digest(&vec![b'a'; 1_000_000], 117),
        "7707d6ae4e027c70eea2a935c2296f21"
    );
}

#[test]
fn initialization_keeps_stale_buffer_and_definition_state() {
    let mut state = md5_state_t::new();
    assert_eq!(state.buf_defined, [false; 64]);
    md5_append(&mut state, b"abc", 3).unwrap();
    let buffer = state.buf;
    let mask = state.buf_defined;
    md5_init(&mut state);
    assert_eq!(state.count, [0, 0]);
    assert_eq!(state.buf, buffer);
    assert_eq!(state.buf_defined, mask);
}

#[test]
fn nonpositive_counts_ignore_data_and_positive_bounds_are_safe_errors() {
    let mut state = md5_state_t::new();
    md5_append(&mut state, b"abc", 3).unwrap();
    let original = state.clone();
    for count in [i32::MIN, -65536, -1, 0] {
        md5_append(&mut state, &[], count).unwrap();
        assert_eq!(state, original);
    }
    assert!(matches!(
        md5_append(&mut state, b"a", 2),
        Err(Md5Error::InputBounds {
            requested: 2,
            available: 1
        })
    ));
    assert_eq!(state, original);
}

#[test]
fn full_blocks_do_not_replace_stale_buffer_and_process_does_not_update_count() {
    let mut state = md5_state_t::new();
    state.buf = [0xa5; 64];
    state.buf_defined = [true; 64];
    md5_append(&mut state, &[0x7f; 64], 64).unwrap();
    assert_eq!(state.buf, [0xa5; 64]);
    assert_eq!(state.count, [512, 0]);
    let saved = state.count;
    md5_process(&mut state, &[0xff; 64]);
    assert_eq!(state.count, saved);
    assert_eq!(state.buf, [0xa5; 64]);
}

#[test]
fn count_carry_wraps_and_a_forged_partial_block_requires_defined_bytes() {
    let mut state = md5_state_t::new();
    state.count = [0xfffffff8, u32::MAX];
    state.buf_defined = [true; 64];
    md5_append(&mut state, b"x", 1).unwrap();
    assert_eq!(state.count, [0, 0]);
    let mut state = md5_state_t::new();
    state.count = [504, 0];
    assert!(matches!(
        md5_append(&mut state, b"x", 1),
        Err(Md5Error::UndefinedBuffer { offset: 0 })
    ));
    assert_eq!(state.count, [512, 0]);
    assert_eq!(state.buf[63], b'x');
    assert!(state.buf_defined[63]);
}

#[test]
fn finish_mutates_state_and_repeated_finish_is_not_a_cached_digest() {
    let mut state = md5_state_t::new();
    md5_append(&mut state, b"abc", 3).unwrap();
    assert_eq!(
        hex(&md5_finish(&mut state).unwrap()),
        "900150983cd24fb0d6963f7d28e17f72"
    );
    assert_eq!(state.count, [512, 0]);
    assert_eq!(state.buf[56..64], [24, 0, 0, 0, 0, 0, 0, 0]);
    let previous = state.clone();
    assert_ne!(
        hex(&md5_finish(&mut state).unwrap()),
        "900150983cd24fb0d6963f7d28e17f72"
    );
    assert_ne!(state, previous);
}

#[test]
fn c_file_helper_hashes_only_before_nul_and_never_changes_caller_err() {
    let files = Files::new();
    let path = files.write("nul.data", b"abc\0ignored tail");
    let argument = [path.as_os_str().as_encoded_bytes(), b"\0ignored filename"].concat();
    let answer = get_md5(Some(&argument), 73).unwrap();
    assert_eq!(answer.output, b"900150983cd24fb0d6963f7d28e17f72\0");
    assert_eq!(answer.caller_err, 73);
    let path = files.write("first-nul.data", b"\0anything");
    assert_eq!(
        get_md5(Some(path.as_os_str().as_encoded_bytes()), -19)
            .unwrap()
            .output,
        b"d41d8cd98f00b204e9800998ecf8427e\0"
    );
}

#[test]
fn empty_file_is_the_original_read_exit_not_the_empty_digest() {
    let files = Files::new();
    let path = files.write("empty.data", b"");
    assert!(matches!(
        get_md5(Some(path.as_os_str().as_encoded_bytes()), 7),
        Err(Md5FileError::OriginalExit(ref exit)) if exit.code == 1 && exit.stderr == b"Read error!"
    ));
    assert!(matches!(
        readFile(None),
        Err(Md5FileError::OriginalExit(ref exit)) if exit.code == 1 && exit.stderr.is_empty()
    ));
}

#[test]
fn c_errors_keep_33_message_bytes_and_nul_while_fortran_copies_only_32() {
    let null = get_md5(None, 123).unwrap();
    assert_eq!(null.output, b"Not computed, file name is empty\n\0");
    assert_eq!(null.output.len(), 34);
    assert_eq!(
        null.fixed_output().as_bytes(),
        b"Not computed, file name is empty"
    );
    assert_eq!(null.caller_err, 123);
    let missing = get_md5(Some(b""), -123).unwrap();
    assert_eq!(missing.output, b"Not computed, couldn't open file\n\0");
    assert_eq!(
        missing.fixed_output().as_bytes(),
        b"Not computed, couldn't open file"
    );
    assert_eq!(missing.caller_err, -123);
}

#[test]
fn fortran_wrapper_trims_spaces_but_keeps_leading_spaces_and_tabs() {
    let files = Files::new();
    for name in [" leading-name", "tab-name\t"] {
        let path = files.write(name, b"abc");
        let argument = [path.as_os_str().as_encoded_bytes(), b"   "].concat();
        assert_eq!(
            md5_from_file(&argument).unwrap().as_bytes(),
            b"900150983cd24fb0d6963f7d28e17f72"
        );
    }
}

#[test]
fn read_file_rewinds_and_retains_c_terminator_and_stream_cursor() {
    let files = Files::new();
    let path = files.write("bytes.data", &[0, 255, b'x']);
    let mut stream = std::fs::File::open(path).unwrap();
    stream.seek(SeekFrom::Start(2)).unwrap();
    let mut result = readFile(Some(stream)).unwrap();
    assert_eq!(result.data, [0, 255, b'x', 0]);
    assert_eq!(result.file.stream_position().unwrap(), 3);
}

#[test]
fn allocation_and_fatal_helpers_preserve_zero_fill_and_messages() {
    assert_eq!(xcmalloc(17).unwrap(), [0; 17]);
    assert_eq!(fatal(b"\0tail").stderr, b"fatal: Oops!");
    assert_eq!(fatal(b"problem\0tail").stderr, b"fatal: problem");
    assert_eq!(fatal(b"problem").code, -1);
    assert!(matches!(
        xcmalloc(usize::MAX),
        Err(Md5FileError::OriginalExit(ref exit)) if exit.code == -1 && exit.stderr == b"fatal: md5_from_file: virtual memory exhausted"
    ));
}
