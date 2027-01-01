//! Serial stream and exit handling for the interactive QE utilities.
use qe_rs::diagnostics::{QeError, Stop};
use qe_rs::upf::error::UpfStop;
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
    let mut output = io::stdout().lock();
    let mut diagnostics = io::stderr().lock();
    match program(&mut io::stdin().lock(), &mut output, &mut diagnostics) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let stopped = if let Some(qe) = error.downcast_ref::<QeError>() {
                qe.serial_stop(&mut output, &mut diagnostics)
            } else if let Some(stop) = error.downcast_ref::<UpfStop>() {
                stop.serial_stop(&mut output, &mut diagnostics)
            } else if let Some(stop) = error.downcast_ref::<Stop>() {
                if !stop.0.is_empty() {
                    eprintln!("{stop}");
                }
                Ok(0)
            } else {
                eprintln!("{name}: {error}");
                Ok(2)
            };
            match stopped {
                Ok(code) => ExitCode::from(code),
                Err(failure) => {
                    eprintln!("{name}: {failure}");
                    ExitCode::from(2)
                }
            }
        }
    }
}
