//! Modes of a dynamical matrix with infrared and Raman activities.
mod driver;

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    driver::run("dynmat", |input, output, _| {
        qe_rs::ph::dynamical::dynmat(&args, input, output)
    })
}
