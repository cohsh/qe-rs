//! Padded, strided RZ matrices and explicit compact products.
pub mod paired_probe;
pub mod probe_values;
mod rz_case;
fn main() -> probe_values::ProbeResult {
    paired_probe::compare::<161, 5>(|ctrl, v, out| rz_case::observe(ctrl, v, out, false))
}
