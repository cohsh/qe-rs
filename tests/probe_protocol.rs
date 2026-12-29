//! Exercise the complete separate-process matrix frame, including inactive words.
#![cfg(all(
    feature = "oracle-probe",
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64"
))]

use std::fmt::Write;
use std::io::Write as _;
use std::process::{Command, Output, Stdio};

fn run(binary: &str, input: &str) -> Output {
    let mut child = Command::new(binary)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The probe checks EOF before it starts writing results.
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.as_bytes())
        .unwrap();
    child.wait_with_output().unwrap()
}

#[test]
fn matrix_frames_preserve_guards_and_reject_a_bad_last_id_before_output() {
    const ONE: &str = "3FF0000000000000 0000000000000000";
    const ZERO: &str = "0000000000000000 0000000000000000";
    const RAW: &str = "7FF0000000000001 8000000000000000";
    for (program, name, count, routines) in [
        (
            env!("CARGO_BIN_EXE_complex_symmetric_probe"),
            "COMPLEX_SYMMETRIC",
            1566,
            ["ZSYMM", "ZSYRK", "ZSYR2K"],
        ),
        (
            env!("CARGO_BIN_EXE_complex-hermitian-level3-probe"),
            "COMPLEX_HERMITIAN_LEVEL3",
            1418,
            ["ZHEMM", "ZHERK", "ZHER2K"],
        ),
    ] {
        let mut input = format!("{name}_INPUT_V1 {count}\n");
        let mut expected = format!("{name}_RESULTS_V1 {count}\n");
        for id in 0..count {
            let routine = routines[id % 3];
            let flags = if id % 3 == 0 { "76 85" } else { "85 78" };
            let header = format!("CASE {id} {routine} 1 1 1 0 0 1 1 1 {flags} 2 1 5 2 1 5 2 1 5");
            let guard = format!("{RAW} {RAW}");
            let b = if id % 3 == 1 { RAW } else { ONE };
            let operands = format!(
                "COEFFICIENTS {ONE} {ZERO}\nAWORDS {guard} {ONE} {guard}\nBWORDS {guard} {b} {guard}"
            );
            let tail = format!("{guard}\nEND_CASE {id}");
            writeln!(input, "{header}\n{operands}\nCWORDS {guard} {ZERO} {tail}").unwrap();
            // With unit matrices, rank-two updates add two unit contributions.
            let value = if id % 3 == 2 {
                "4000000000000000 0000000000000000"
            } else {
                ONE
            };
            writeln!(
                expected,
                "{header}\nRESULT VOID\n{operands}\nCWORDS {guard} {value} {tail}"
            )
            .unwrap();
        }
        writeln!(input, "END_INPUT {count}").unwrap();
        writeln!(expected, "END_RESULTS {count}").unwrap();
        let output = run(program, &input);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let actual = String::from_utf8(output.stdout).unwrap();
        assert_eq!(actual.len(), expected.len());
        for (i, (got, want)) in actual.lines().zip(expected.lines()).enumerate() {
            assert_eq!(got, want, "{name} line {}", i + 1);
        }

        let last = input.rfind("END_CASE ").unwrap() + "END_CASE ".len();
        input.replace_range(last..last + 1, "9");
        let output = run(program, &input);
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
    }
}
