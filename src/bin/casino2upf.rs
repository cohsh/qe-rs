//! Convert a CASINO pseudopotential with the QE program casino2upf.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("casino2upf", |input, output, diagnostics| {
        qe_rs::upf::casino2upf::casino2upf(input, output, diagnostics)
    })
}
