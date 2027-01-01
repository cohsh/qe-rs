//! Convert a pseudopotential file with the QE program upfconv.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("upfconv", |_, output, diagnostics| {
        qe_rs::upf::upfconv::upfconv(
            &std::env::args_os().skip(1).collect::<Vec<_>>(),
            output,
            diagnostics,
        )
    })
}
