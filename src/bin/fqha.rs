//! Interactive QE phonon DOS to free energy conversion.
use std::io;
use std::process::ExitCode;

fn main() -> ExitCode {
    match qe_rs::ph::fqha::fqha(
        &mut io::stdin().lock(),
        &mut io::stdout().lock(),
        &mut io::stderr().lock(),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("fqha: {error}");
            ExitCode::from(2)
        }
    }
}
