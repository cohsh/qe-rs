//! Integrate the phonon electron-phonon coupling files.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("lambda", |input, output, _| {
        qe_rs::ph::lambda::elph(input, output)
    })
}
