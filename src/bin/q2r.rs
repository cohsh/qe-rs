//! Compute interatomic force constants with the QE program q2r.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("q2r", |input, output, _| {
        qe_rs::ph::do_q2r::q2r(
            &std::env::args_os().skip(1).collect::<Vec<_>>(),
            input,
            output,
        )
    })
}
