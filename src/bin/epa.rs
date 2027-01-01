//! Entry for QE 7.6 PHonon/PH/epa.f90, Copyright (C) 2018 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2027-01-01.
mod driver;

fn main() -> std::process::ExitCode {
    // EPA also has a numeric STOP with its own diagnostic and no CRASH file.
    let mut status = None;
    let result = driver::run("epa", |input, output, diagnostics| {
        status = Some(qe_rs::ph::epa::epa(input, output, diagnostics)?);
        Ok(())
    });
    status.map(std::process::ExitCode::from).unwrap_or(result)
}
