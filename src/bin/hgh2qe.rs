//! Convert a dual-space Gaussian pseudopotential with the QE program hgh2qe.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("hgh2qe", |_, output, diagnostics| {
        qe_rs::upf::hgh2qe::hgh2qe(std::path::Path::new(""), output, diagnostics)
    })
}
