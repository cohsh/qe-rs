//! LAPACK workspace queries, block factors and both multiplication sides.
pub mod paired_probe;
pub mod probe_values;
pub mod reflector_case;
mod unitary_case;

fn main() -> probe_values::ProbeResult {
    reflector_case::run(|dims, controls, v, result| {
        unitary_case::observe(dims, controls, v, result, false)
    })
}
