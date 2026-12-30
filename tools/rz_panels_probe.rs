//! Trapezoidal panels above the pinned unblocked crossover.
pub mod paired_probe;
pub mod probe_values;
mod rz_case;
fn main() -> probe_values::ProbeResult {
    paired_probe::variable::<5>(|ctrl, v, out| rz_case::observe(ctrl, v, out, true))
}
