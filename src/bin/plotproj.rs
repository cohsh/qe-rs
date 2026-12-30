//! Run the serial QE plotproj utility.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("plotproj", |input, output, diagnostics| {
        qe_rs::tools::plotproj::plotproj(
            &std::env::args_os().skip(1).collect::<Vec<_>>(),
            input,
            output,
            diagnostics,
        )
    })
}
