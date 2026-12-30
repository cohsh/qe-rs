//! Convert a preprocessed PW or reaction path input to XSF.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("pwi2xsf", |input, output, _| {
        qe_rs::cell::pwi2xsf::pwi2xsf(input, output)
    })
}
