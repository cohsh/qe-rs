//! Separate-process validation of wrapper output; not a QE executable.

use qe_rs::cell::{self, CellOutputEvent};
use qe_rs::diagnostics::{InfoMessage, QeError};
use std::io::{self, Read, Write};

fn hex(text: &str) -> String {
    text.bytes().map(|byte| format!("{byte:02x}")).collect()
}

fn print_info(message: InfoMessage) {
    println!("@INFO {}:{}", message.routine, message.message);
}

fn values_record(prefix: &str, tag: &str, values: impl IntoIterator<Item = f64>) {
    let values: Vec<_> = values.into_iter().collect();
    eprint!("{prefix} {tag} {}", values.len());
    for value in values {
        eprint!(" {:016x}", value.to_bits());
    }
    eprintln!();
}

fn fatal(error: QeError, partial: impl IntoIterator<Item = f64>) -> ! {
    // These mutations are observable in Rust, but have no successful Fortran
    // return. Record them separately without treating them as oracle outputs.
    values_record("@RUST_PARTIAL", "UNVERIFIED", partial);
    eprintln!(
        "@RESULT ERR {} {}",
        error.code,
        hex(&format!("{}:{}", error.routine, error.message))
    );
    io::stdout().flush().expect("flush captured output");
    // The numerical API returns an error. Only this test harness maps it to the
    // same process exit code as the Fortran diagnostic-capture shim.
    std::process::exit(86);
}

fn main_result() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let words: Vec<_> = input.split_whitespace().collect();
    if words.len() < 2 {
        return Err("expected operation and ibrav".into());
    }
    let operation = words[0];
    let ibrav: i32 = words[1].parse()?;
    let values: Vec<_> = words[2..]
        .iter()
        .map(|word| u64::from_str_radix(word, 16).map(f64::from_bits))
        .collect::<Result<_, _>>()?;
    let expected = match operation {
        "latgen" => 15,
        "remake" => 10,
        _ => return Err("unknown operation".into()),
    };
    if values.len() != expected {
        return Err("unexpected input value count".into());
    }
    let vectors =
        |offset| std::array::from_fn(|i| std::array::from_fn(|j| values[offset + 3 * i + j]));
    match operation {
        "latgen" => {
            let mut celldm = std::array::from_fn(|i| values[i]);
            let mut a = vectors(6);
            match cell::latgen(ibrav, &mut celldm, &mut a) {
                Err(error) => fatal(error, celldm.into_iter().chain(a.into_iter().flatten())),
                Ok(output) => {
                    for message in output.messages {
                        print_info(message);
                    }
                    values_record(
                        "@RESULT OK",
                        "LATGEN",
                        celldm
                            .into_iter()
                            .chain(a.into_iter().flatten())
                            .chain([output.omega]),
                    );
                }
            }
        }
        "remake" => {
            let mut a = vectors(1);
            let output = cell::remake_cell(ibrav, values[0], &mut a);
            for event in output.events {
                match event {
                    CellOutputEvent::Info(message) => print_info(message),
                    CellOutputEvent::GlobalStdout(text) | CellOutputEvent::DefaultStdout(text) => {
                        print!("{text}")
                    }
                }
            }
            if let Some(error) = output.error {
                fatal(error, a.into_iter().flatten());
            }
            match output.new_alat {
                Some(alat) => {
                    values_record("@RESULT OK", "SET", a.into_iter().flatten().chain([alat]))
                }
                None => values_record("@RESULT OK", "NA", a.into_iter().flatten()),
            }
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn main() {
    if let Err(error) = main_result() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
