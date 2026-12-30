//! Run the serial QE memory_pw4gww utility.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("memory_pw4gww", |input, output, _| {
        qe_rs::tools::memory_pw4gww::memory_pw4gww(input, output)
    })
}
