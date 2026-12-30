//! Serial stream and exit handling for the interactive QE utilities.
use qe_rs::diagnostics::QeError;
use std::io::{self, StderrLock, StdinLock, StdoutLock};
use std::process::ExitCode;

pub fn run(
    name: &str,
    program: impl FnOnce(
        &mut StdinLock<'_>,
        &mut StdoutLock<'_>,
        &mut StderrLock<'_>,
    ) -> Result<(), Box<dyn std::error::Error>>,
) -> ExitCode {
    match program(
        &mut io::stdin().lock(),
        &mut io::stdout().lock(),
        &mut io::stderr().lock(),
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if let Some(qe) = error.downcast_ref::<QeError>() {
                match qe.serial_stop(&mut io::stdout().lock(), &mut io::stderr().lock()) {
                    Ok(code) => return ExitCode::from(code),
                    Err(failure) => eprintln!("{name}: {failure}"),
                }
            } else {
                eprintln!("{name}: {error}");
            }
            ExitCode::from(2)
        }
    }
}
