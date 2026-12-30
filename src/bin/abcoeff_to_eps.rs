//! Run the serial QE abcoeff_to_eps utility.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("abcoeff_to_eps", |input, output, _| {
        qe_rs::tools::abcoeff_to_eps::series(input, output)
    })
}
