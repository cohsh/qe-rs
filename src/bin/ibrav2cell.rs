//! Generate a primitive cell and apply optional Cartesian rotations.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("ibrav2cell", |input, output, _| {
        qe_rs::cell::ibrav2cell::ibrav2cell(input, output)
    })
}
