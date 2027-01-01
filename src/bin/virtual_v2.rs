//! Mix two pseudopotentials with the QE program virtual_v2.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("virtual_v2", |input, output, _| {
        qe_rs::upf::virtual_v2::virtual_test(input, output)
    })
}
