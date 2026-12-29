//! Additional validation-only access to the private BEEF header translation.
//!
//! These wrappers are not original C declarations or a C ABI. They forward to
//! the production functions/tables without polynomial expressions or copied
//! coefficients. The parent declares this module only with `oracle-probe`.
use super as beefleg;
use super::nmax;
use std::cell::Cell;

/// Public validation metadata; the original internal safety type stays private.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BeefLegendreProbeAccess {
    Load,
    Store,
}

/// Additional validation metadata for reached NULL/bounds accesses.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum BeefLegendreProbeError {
    Null {
        routine: &'static str,
        argument: &'static str,
        access: BeefLegendreProbeAccess,
    },
    Bounds {
        routine: &'static str,
        argument: &'static str,
        index: usize,
        length: usize,
    },
}

impl From<beefleg::BeefLegendreError> for BeefLegendreProbeError {
    fn from(error: beefleg::BeefLegendreError) -> Self {
        match error {
            beefleg::BeefLegendreError::Null {
                routine,
                argument,
                access,
            } => Self::Null {
                routine,
                argument,
                access: match access {
                    beefleg::BeefLegendreAccess::Load => BeefLegendreProbeAccess::Load,
                    beefleg::BeefLegendreAccess::Store => BeefLegendreProbeAccess::Store,
                },
            },
            beefleg::BeefLegendreError::Bounds {
                routine,
                argument,
                index,
                length,
            } => Self::Bounds {
                routine,
                argument,
                index,
                length,
            },
        }
    }
}

/// Forward the original ordered dot-product loop, including nonpositive n.
pub fn call_ddot1(
    v: Option<&[f64]>,
    u: Option<&[f64]>,
    n: i32,
) -> Result<f64, BeefLegendreProbeError> {
    beefleg::ddot1(v, u, n).map_err(Into::into)
}

/// Dispatch the original Ln function table, retaining its 0-based order.
/// A table subscript outside 0..30 is additional Rust safety, not a C result.
pub fn call_Ln(n: usize, x: f64) -> Result<f64, BeefLegendreProbeError> {
    let function = beefleg::Ln.get(n).ok_or(BeefLegendreProbeError::Bounds {
        routine: "Ln",
        argument: "n",
        index: n,
        length: beefleg::Ln.len(),
    })?;
    Ok(function(x))
}

/// Dispatch the original LdLn function table, with immediate aliasable stores.
pub fn call_LdLn(
    n: usize,
    x: f64,
    y: Option<&Cell<f64>>,
    z: Option<&Cell<f64>>,
) -> Result<(), BeefLegendreProbeError> {
    let function = beefleg::LdLn.get(n).ok_or(BeefLegendreProbeError::Bounds {
        routine: "LdLn",
        argument: "n",
        index: n,
        length: beefleg::LdLn.len(),
    })?;
    function(x, y, z).map_err(Into::into)
}

/// Forward the original switch: invalid bo remains successful with no stores.
pub fn call_LdLnACC(
    t: f64,
    fx: Option<&Cell<f64>>,
    dl: Option<&Cell<f64>>,
    bo: i32,
) -> Result<(), BeefLegendreProbeError> {
    beefleg::LdLnACC(t, fx, dl, bo).map_err(Into::into)
}

pub fn call_sq(x: f64) -> f64 {
    beefleg::sq(x)
}

/// Borrow the actual immutable coefficient storage, without a second copy.
pub fn original_mi() -> &'static [f64] {
    &beefleg::mi
}

pub fn original_beefmat() -> &'static [f64] {
    &beefleg::beefmat
}

/// Reach the actual full recurrence macro with the original beefxpot_ backing.
/// The source initializes L[0] to 1 and the remaining backing to zero.
pub fn call_calcleg(t: f64) -> [f64; nmax as usize] {
    let mut L = [0.0; nmax as usize];
    L[0] = 1.0;
    calcleg!(L, t);
    L
}

/// Reach the actual full derivative macro with the original beefx_ backing.
pub fn call_calclegdleg(t: f64) -> ([f64; nmax as usize], [f64; nmax as usize]) {
    let mut L = [0.0; nmax as usize];
    let mut dL = [0.0; nmax as usize];
    L[0] = 1.0;
    dL[1] = 1.0;
    calclegdleg!(L, dL, t);
    (L, dL)
}

/// Additional validation metadata forwarding actual original integer macros.
/// No mutable BEEF state or unimplemented name is represented here.
pub fn original_integer_metadata() -> [(&'static str, i32); 3] {
    [
        ("nsamples", beefleg::nsamples),
        ("nmax", beefleg::nmax),
        ("defaultseed", beefleg::defaultseed),
    ]
}

/// Additional validation metadata forwarding actual original string macros.
pub fn original_string_metadata() -> [(&'static str, &'static str); 4] {
    [
        ("PACKAGE", beefleg::PACKAGE),
        ("VERSION", beefleg::VERSION),
        ("output_spacing", beefleg::output_spacing),
        ("output_marker", beefleg::output_marker),
    ]
}

/// Additional validation metadata forwarding actual original real macros.
/// In particular beefpbecfrac is the production constant expression, not a
/// separately rounded decimal or a recomputed validation formula.
pub fn original_real_metadata() -> [(&'static str, f64); 4] {
    [
        ("beefldacfrac", beefleg::beefldacfrac),
        ("beefpbecfrac", beefleg::beefpbecfrac),
        ("pix", beefleg::pix),
        ("r2e", beefleg::r2e),
    ]
}

/// Additional validation access to the actual RNG constant bindings.
pub fn original_rng_constants() -> (f64, i32) {
    (beefleg::M_PI, beefleg::RAND_MAX)
}
