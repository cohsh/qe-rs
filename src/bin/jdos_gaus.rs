//! Run the serial QE jdos_gaus utility.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("jdos_gaus", |input, _, _| {
        qe_rs::tools::jdos_gaus::JDOS_gaus(input)
    })
}
