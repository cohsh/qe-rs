//! Solve an atom with the QE program ld1.
mod driver;

fn main() -> std::process::ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    driver::run("ld1", |input, output, _| {
        qe_rs::atomic::ld1::ld1(&args, input, output)
    })
}
