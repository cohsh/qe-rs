//! Interactive QE phonon DOS to free energy conversion.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("fqha", |input, output, diagnostics| {
        qe_rs::ph::fqha::fqha(input, output, diagnostics)
    })
}
