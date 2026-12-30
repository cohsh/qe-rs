//! Sum projected densities of states in command-line order.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("sumpdos", |_, output, diagnostics| {
        qe_rs::sumpdos::sumpdos(std::env::args_os().skip(1), output, diagnostics)
    })
}
