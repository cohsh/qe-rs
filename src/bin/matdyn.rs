//! Interpolate phonon frequencies with the QE program matdyn.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("matdyn", |input, output, _| {
        qe_rs::ph::matdyn::matdyn(
            &std::env::args_os().skip(1).collect::<Vec<_>>(),
            input,
            output,
        )
    })
}
