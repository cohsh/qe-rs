//! Run the serial QE kpoints_band_str_unfold utility.
mod driver;

fn main() -> std::process::ExitCode {
    driver::run("kpoints_band_str_unfold", |input, output, _| {
        qe_rs::tools::kpoints_band_str_unfold::kpoints_unfold(input, output)
    })
}
