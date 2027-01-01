//! Serial entry for special_points in QE 7.6 PW/tools/kpoints.f90.
//! Copyright (C) 2010 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2027-01-01.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("kpoints", |input, output, _| {
        qe_rs::tools::kpoints::special_points(input, output)
    })
}
