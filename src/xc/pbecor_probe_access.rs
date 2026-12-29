// Additional validation-only child access to the original private C helper.
// No original procedure, expression, visibility or pointer behavior is changed.
use super::{PbecorPointerError, gcor2};
use std::cell::Cell;

/// Execute the real private production helper for separate oracle validation.
#[allow(
    clippy::too_many_arguments,
    reason = "Forward the original C argument list"
)]
pub fn call_gcor2(
    a: f64,
    a1: f64,
    b1: f64,
    b2: f64,
    b3: f64,
    b4: f64,
    rtrs: f64,
    gg: Option<&Cell<f64>>,
    ggrs: Option<&Cell<f64>>,
) -> Result<(), PbecorPointerError> {
    gcor2(a, a1, b1, b2, b3, b4, rtrs, gg, ggrs)
}
