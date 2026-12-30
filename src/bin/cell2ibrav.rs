//! Identify the Bravais lattice and recover conventional QE parameters.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("cell2ibrav", |input, output, _| {
        qe_rs::cell::cell2ibrav::cell2ibrav(input, output)
    })
}
