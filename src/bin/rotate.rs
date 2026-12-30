//! Run the serial QE rotate utility.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("rotate", |input, output, _| {
        qe_rs::tools::rotate::rotate(input, output)
    })
}
