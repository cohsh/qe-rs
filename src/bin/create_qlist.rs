//! Run the serial QE create_qlist utility.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("create_qlist", |input, output, _| {
        qe_rs::tools::create_qlist::qpoint_gen(input, output)
    })
}
