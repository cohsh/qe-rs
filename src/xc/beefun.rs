// QE 7.6 XClib/beefun.c, fixed commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// BEEF authors: Johannes Voss and Chris P. O'Grady.
// Attribution and LGPLv3 distribution text: XClib/README.BEEF in QE.
//
// Source translation: six deterministic compute bodies, two state/stdout
// setters and three shared-provider seed/ensemble entries. Build, naming and
// numerical acceptance are recorded separately in reference/port-map.json.
// This Rust namespace is not an original Fortran module. It uses the real
// translated header, provider, reference BLAS and pbecor implementations.
//
// BeefState owns the two original C static settings for one library instance.
// It is not a replacement for the distinct Fortran beeftype/SAVE settings, a
// per-thread copy, or an automatic reset. Host-only execution does not implement
// the original OpenACC copyin/update-device synchronization.
//
// Shared optional Cells preserve same-type pointer aliases and statement-local
// reads/stores. None fails only when the source actually dereferences it. An
// invalid type is a defined no-store path, except for correlation's preceding
// nonnegative-order zero path. No input-domain clipping is added.
//
// RNG expressions use one shared GNU TYPE3 host and an explicit draw-role
// selection. FP/ensemble numerical acceptance, compiler draw-role evidence,
// other provider configurations, Fortran wrappers and upper integration remain
// pending. No implicit seed/reset or private per-BEEF generator is supplied.
#![allow(
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    unused_mut,
    unused_variables,
    unused_assignments,
    reason = "Preserve original C procedure, argument, local and constant spelling"
)]
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::single_match,
    clippy::too_many_arguments,
    reason = "Retain source expressions, statement order and reached pointer accesses"
)]

use std::cell::Cell;
use std::io::Write;

use super::beefleg::{
    BeefLegendreAccess, BeefLegendreError, LdLnACC, Ln, PACKAGE, VERSION, beefpbecfrac, calcleg,
    calclegdleg, ddot1, mi, nmax, output_marker, output_spacing, pix, r2e, sq,
};
use super::pbecor::{PbecorPointerError, corpbe, corpbespin, invpi075tothird, r2k};
// The original C extern name is an ABI spelling of the separately translated
// reference-BLAS DDOT, not the scalar ddot1 in beefleg.h. The argument values
// below are the original fixed n/i1/i2; no external BLAS or C ABI is invoked.
use crate::blas::{DDOT as ddot_, VectorError};

// Shared-provider RNG declarations were integrated from the source-reviewed
// seed/ensemble candidate. These public reexports keep one canonical host type.
pub use super::beefleg::{BeefNormrandDrawOrder, normrand, unirandex0, unirandinc0};
pub use super::glibc_random::GlibcRandomHost;

use super::beefleg::{beefmat, defaultseed, nsamples};
use super::glibc_random::srandom;
use crate::blas::matrix::{DGEMV as dgemv_, MatrixError};

/// Additional Rust owner of beefleg.h's two distinct C static declarations.
/// One instance belongs to one original linked BEEF library instance. Cell
/// permits original integer-pointer aliases and makes shared unsynchronized
/// access from different threads unavailable in safe Rust.
#[derive(Debug)]
pub struct BeefState {
    pub beeforder: Cell<i32>,
    pub beeftype: Cell<i32>,
}

impl Default for BeefState {
    fn default() -> Self {
        Self {
            beeforder: Cell::new(-1),
            beeftype: Cell::new(0),
        }
    }
}

/// Additional safety metadata, outside the original defined C calculations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BeefPointerAccess {
    Load,
    Store,
}

#[derive(Debug)]
pub enum BeefSafetyError {
    Null {
        routine: &'static str,
        argument: &'static str,
        access: BeefPointerAccess,
    },
    Bounds {
        routine: &'static str,
        argument: &'static str,
        index: usize,
        length: usize,
    },
    UnassignedLocal {
        routine: &'static str,
        variable: &'static str,
    },
    TableIndex {
        routine: &'static str,
        table: &'static str,
        index: i32,
        length: usize,
    },
    Pbecor(PbecorPointerError),
    Blas(VectorError),
}

impl std::fmt::Display for BeefSafetyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BEEF source access/effect: {self:?}")
    }
}

impl std::error::Error for BeefSafetyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Pbecor(error) => Some(error),
            Self::Blas(error) => Some(error),
            _ => None,
        }
    }
}

impl From<PbecorPointerError> for BeefSafetyError {
    fn from(error: PbecorPointerError) -> Self {
        Self::Pbecor(error)
    }
}

impl From<VectorError> for BeefSafetyError {
    fn from(error: VectorError) -> Self {
        Self::Blas(error)
    }
}

impl From<BeefLegendreError> for BeefSafetyError {
    fn from(error: BeefLegendreError) -> Self {
        match error {
            BeefLegendreError::Null {
                routine,
                argument,
                access,
            } => Self::Null {
                routine,
                argument,
                access: match access {
                    BeefLegendreAccess::Load => BeefPointerAccess::Load,
                    BeefLegendreAccess::Store => BeefPointerAccess::Store,
                },
            },
            BeefLegendreError::Bounds {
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

// The following helpers are additional Rust safety/effect machinery. They do
// not validate an unused argument, cache original input pointers, or roll back
// a previously completed source store.
fn beef_load<T: Copy>(
    routine: &'static str,
    argument: &'static str,
    pointer: Option<&Cell<T>>,
) -> Result<T, BeefSafetyError> {
    pointer.map(Cell::get).ok_or(BeefSafetyError::Null {
        routine,
        argument,
        access: BeefPointerAccess::Load,
    })
}

fn beef_store(
    routine: &'static str,
    argument: &'static str,
    pointer: Option<&Cell<f64>>,
    value: f64,
) -> Result<(), BeefSafetyError> {
    pointer
        .ok_or(BeefSafetyError::Null {
            routine,
            argument,
            access: BeefPointerAccess::Store,
        })?
        .set(value);
    Ok(())
}

fn beef_local_load(
    routine: &'static str,
    variable: &'static str,
    value: &Cell<f64>,
    assigned: bool,
) -> Result<f64, BeefSafetyError> {
    if assigned {
        Ok(value.get())
    } else {
        Err(BeefSafetyError::UnassignedLocal { routine, variable })
    }
}

fn beef_stdout_write<W: Write + ?Sized>(stdout: &mut W, bytes: &[u8]) {
    // Like the source puts/printf calls, a failed stdio event does not prevent
    // later source events or change the function's eventual integer return.
    let _ = stdout.write_all(bytes);
}

// XClib/beefun.c 18..72: evaluate bee exchange energy and derivatives.
pub fn beefx_(
    state: &BeefState,
    r: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    dr: Option<&Cell<f64>>,
    dg: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefSafetyError> {
    let mut s2: f64;
    let mut t: f64;
    let mut r43: f64;
    let mut r83: f64;
    let mut s: f64;
    let mut sx: f64;
    let mut dx: f64;
    // Backing values are not source-defined initial values. In the standard
    // expansion both cells are stored before use. The basis path below records
    // whether the real LdLnACC selector stored them before the first read.
    let fx: Cell<f64> = Cell::new(0.0);
    let dl: Cell<f64> = Cell::new(0.0);
    let mut dfx: f64;
    const n: i32 = nmax;

    let mut L: [f64; nmax as usize] = [0.0; nmax as usize];
    L[0] = 1.0;
    let mut dL: [f64; nmax as usize] = [0.0; nmax as usize];
    dL[1] = 1.0;

    match state.beeftype.get() {
        0 => {
            r43 = beef_load("beefx_", "r", r)?.powf(4.0 / 3.0);
            r83 = r43 * r43;
            sx = r2e * r43;
            dx = 4.0 / 3.0 * sx / beef_load("beefx_", "r", r)?;

            s2 = beef_load("beefx_", "g", g)? * pix / r83;
            s = s2.sqrt();
            t = 2.0 * s2 / (4.0 + s2) - 1.0;

            if state.beeforder.get() == -1 {
                calclegdleg!(L, dL, t);
                if beef_load("beefx_", "addlda", addlda)? == 0 {
                    fx.set(ddot1(Some(&mi), Some(&L), n)? - 1.0);
                } else {
                    fx.set(ddot1(Some(&mi), Some(&L), n)?);
                }

                dl.set(ddot1(Some(&mi), Some(&dL), n)?);
                dfx = dl.get() * (4.0 * s / (4.0 + s2) - 4.0 * s2 * s / sq(4.0 + s2));
                beef_store(
                    "beefx_",
                    "dr",
                    dr,
                    dx * fx.get() - 4.0 / 3.0 * s2 / (s * beef_load("beefx_", "r", r)?) * sx * dfx,
                )?;
                beef_store("beefx_", "dg", dg, sx * dfx * pix / (s * r83))?;
                beef_store("beefx_", "e", e, sx * fx.get())?;
                return Ok(());
            }

            if state.beeforder.get() >= 0 {
                // LdLnACC's original invalid selector is still a no-store
                // call. The parent then reads dl, which was uninitialized in
                // C. Preserve that distinction from an initialized direct
                // LdLnACC call; do not return a zero/default basis result.
                let beef_local_selector = state.beeforder.get();
                LdLnACC(t, Some(&fx), Some(&dl), beef_local_selector)?;
                let beef_local_assigned = (0..nmax).contains(&beef_local_selector);
                dfx = beef_local_load("beefx_", "dl", &dl, beef_local_assigned)?
                    * (4.0 * s / (4.0 + s2) - 4.0 * s2 * s / sq(4.0 + s2));
                beef_store(
                    "beefx_",
                    "dr",
                    dr,
                    dx * fx.get() - 4.0 / 3.0 * s2 / (s * beef_load("beefx_", "r", r)?) * sx * dfx,
                )?;
                beef_store("beefx_", "dg", dg, sx * dfx * pix / (s * r83))?;
                beef_store("beefx_", "e", e, sx * fx.get())?;
            } else {
                beef_store("beefx_", "dr", dr, 0.0)?;
                beef_store("beefx_", "dg", dg, 0.0)?;
                beef_store("beefx_", "e", e, 0.0)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// XClib/beefun.c 77..131: local correlation energy and derivatives.
pub fn beeflocalcorr_(
    state: &BeefState,
    r: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    dr: Option<&Cell<f64>>,
    dg: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefSafetyError> {
    let mut rs: f64;
    // Real pbecor output cells, never caller-visible zero answers. ldac/ldadr
    // are unconditionally assigned by corpbe. pbec is assigned for lgga!=0;
    // pbedr/pbed2rho additionally require lpot!=0. Only those source branches
    // read each local below; backing zeros in other locals remain unobserved.
    let ldac: Cell<f64> = Cell::new(0.0);
    let ldadr: Cell<f64> = Cell::new(0.0);
    let pbec: Cell<f64> = Cell::new(0.0);
    let pbedr: Cell<f64> = Cell::new(0.0);
    let pbed2rho: Cell<f64> = Cell::new(0.0);

    if state.beeforder.get() >= 0 {
        beef_store("beeflocalcorr_", "e", e, 0.0)?;
        beef_store("beeflocalcorr_", "dr", dr, 0.0)?;
        beef_store("beeflocalcorr_", "dg", dg, 0.0)?;
        return Ok(());
    }

    match state.beeftype.get() {
        0 => {
            rs = invpi075tothird / beef_load("beeflocalcorr_", "r", r)?.powf(1.0 / 3.0);
            corpbe(
                rs,
                0.5 / r2k * (beef_load("beeflocalcorr_", "g", g)? * rs).sqrt()
                    / beef_load("beeflocalcorr_", "r", r)?,
                i32::from(state.beeforder.get() > -3),
                1,
                Some(&ldac),
                Some(&ldadr),
                Some(&pbec),
                Some(&pbedr),
                Some(&pbed2rho),
            )?;

            if state.beeforder.get() == -1 {
                if beef_load("beeflocalcorr_", "addlda", addlda)? == 0 {
                    beef_store(
                        "beeflocalcorr_",
                        "e",
                        e,
                        beefpbecfrac * pbec.get() * beef_load("beeflocalcorr_", "r", r)?,
                    )?;
                    beef_store("beeflocalcorr_", "dr", dr, beefpbecfrac * pbedr.get())?;
                } else {
                    beef_store(
                        "beeflocalcorr_",
                        "e",
                        e,
                        (beefpbecfrac * pbec.get() + ldac.get())
                            * beef_load("beeflocalcorr_", "r", r)?,
                    )?;
                    beef_store(
                        "beeflocalcorr_",
                        "dr",
                        dr,
                        beefpbecfrac * pbedr.get() + ldadr.get(),
                    )?;
                }
                beef_store(
                    "beeflocalcorr_",
                    "dg",
                    dg,
                    beefpbecfrac * pbed2rho.get() / beef_load("beeflocalcorr_", "r", r)?,
                )?;
                return Ok(());
            }

            if state.beeforder.get() == -2 {
                beef_store(
                    "beeflocalcorr_",
                    "e",
                    e,
                    pbec.get() * beef_load("beeflocalcorr_", "r", r)?,
                )?;
                beef_store("beeflocalcorr_", "dr", dr, pbedr.get())?;
                beef_store(
                    "beeflocalcorr_",
                    "dg",
                    dg,
                    pbed2rho.get() / beef_load("beeflocalcorr_", "r", r)?,
                )?;
            } else if state.beeforder.get() == -3 {
                beef_store(
                    "beeflocalcorr_",
                    "e",
                    e,
                    ldac.get() * beef_load("beeflocalcorr_", "r", r)?,
                )?;
                beef_store("beeflocalcorr_", "dr", dr, ldadr.get())?;
                beef_store("beeflocalcorr_", "dg", dg, 0.0)?;
            } else {
                beef_store("beeflocalcorr_", "e", e, 0.0)?;
                beef_store("beeflocalcorr_", "dr", dr, 0.0)?;
                beef_store("beeflocalcorr_", "dg", dg, 0.0)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// XClib/beefun.c 134..168: exchange energy-only, with real BLAS DDOT.
pub fn beefxpot_(
    state: &BeefState,
    r: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefSafetyError> {
    let mut s2: f64;
    let mut t: f64;
    let mut r43: f64;
    const n: i32 = nmax;
    const i1: i32 = 1;
    const i2: i32 = 1;

    let mut L: [f64; nmax as usize] = [0.0; nmax as usize];
    L[0] = 1.0;

    match state.beeftype.get() {
        0 => {
            r43 = beef_load("beefxpot_", "r", r)?.powf(4.0 / 3.0);
            s2 = beef_load("beefxpot_", "g", g)? * pix / (r43 * r43);
            t = 2.0 * s2 / (4.0 + s2) - 1.0;

            if state.beeforder.get() == -1 {
                calcleg!(L, t);
                if beef_load("beefxpot_", "addlda", addlda)? == 0 {
                    beef_store(
                        "beefxpot_",
                        "e",
                        e,
                        (ddot_(n, &mi, i1, &L, i2)? - 1.0) * r2e * r43,
                    )?;
                } else {
                    beef_store("beefxpot_", "e", e, ddot_(n, &mi, i1, &L, i2)? * r2e * r43)?;
                }
                return Ok(());
            }

            if state.beeforder.get() >= 0 {
                let beef_local_index = state.beeforder.get();
                let beef_local_function =
                    Ln.get(beef_local_index as usize)
                        .ok_or(BeefSafetyError::TableIndex {
                            routine: "beefxpot_",
                            table: "Ln",
                            index: beef_local_index,
                            length: Ln.len(),
                        })?;
                beef_store("beefxpot_", "e", e, beef_local_function(t) * r2e * r43)?;
            } else {
                beef_store("beefxpot_", "e", e, 0.0)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// XClib/beefun.c 171..205: local correlation, energy only.
pub fn beeflocalcorrpot_(
    state: &BeefState,
    r: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefSafetyError> {
    let mut rs: f64;
    let ldac: Cell<f64> = Cell::new(0.0);
    let ldadr: Cell<f64> = Cell::new(0.0);
    let pbec: Cell<f64> = Cell::new(0.0);
    let pbedr: Cell<f64> = Cell::new(0.0);
    let pbed2rho: Cell<f64> = Cell::new(0.0);

    if state.beeforder.get() >= 0 {
        beef_store("beeflocalcorrpot_", "e", e, 0.0)?;
        return Ok(());
    }

    match state.beeftype.get() {
        0 => {
            rs = invpi075tothird / beef_load("beeflocalcorrpot_", "r", r)?.powf(1.0 / 3.0);
            corpbe(
                rs,
                0.5 / r2k * (beef_load("beeflocalcorrpot_", "g", g)? * rs).sqrt()
                    / beef_load("beeflocalcorrpot_", "r", r)?,
                i32::from(state.beeforder.get() > -3),
                0,
                Some(&ldac),
                Some(&ldadr),
                Some(&pbec),
                Some(&pbedr),
                Some(&pbed2rho),
            )?;

            if state.beeforder.get() == -1 {
                if beef_load("beeflocalcorrpot_", "addlda", addlda)? == 0 {
                    beef_store(
                        "beeflocalcorrpot_",
                        "e",
                        e,
                        beefpbecfrac * pbec.get() * beef_load("beeflocalcorrpot_", "r", r)?,
                    )?;
                } else {
                    beef_store(
                        "beeflocalcorrpot_",
                        "e",
                        e,
                        (beefpbecfrac * pbec.get() + ldac.get())
                            * beef_load("beeflocalcorrpot_", "r", r)?,
                    )?;
                }
                return Ok(());
            }

            if state.beeforder.get() == -2 {
                beef_store(
                    "beeflocalcorrpot_",
                    "e",
                    e,
                    pbec.get() * beef_load("beeflocalcorrpot_", "r", r)?,
                )?;
            } else if state.beeforder.get() == -3 {
                beef_store(
                    "beeflocalcorrpot_",
                    "e",
                    e,
                    ldac.get() * beef_load("beeflocalcorrpot_", "r", r)?,
                )?;
            } else {
                beef_store("beeflocalcorrpot_", "e", e, 0.0)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// XClib/beefun.c 211..273: spin local correlation and derivatives.
pub fn beeflocalcorrspin_(
    state: &BeefState,
    r: Option<&Cell<f64>>,
    z: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    drup: Option<&Cell<f64>>,
    drdown: Option<&Cell<f64>>,
    dg: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefSafetyError> {
    let mut rs: f64;
    let ldac: Cell<f64> = Cell::new(0.0);
    let ldadrup: Cell<f64> = Cell::new(0.0);
    let ldadrdown: Cell<f64> = Cell::new(0.0);
    let pbec: Cell<f64> = Cell::new(0.0);
    let pbedrup: Cell<f64> = Cell::new(0.0);
    let pbedrdown: Cell<f64> = Cell::new(0.0);
    let pbed2rho: Cell<f64> = Cell::new(0.0);

    if state.beeforder.get() >= 0 {
        beef_store("beeflocalcorrspin_", "e", e, 0.0)?;
        beef_store("beeflocalcorrspin_", "drup", drup, 0.0)?;
        beef_store("beeflocalcorrspin_", "drdown", drdown, 0.0)?;
        beef_store("beeflocalcorrspin_", "dg", dg, 0.0)?;
        return Ok(());
    }

    match state.beeftype.get() {
        0 => {
            rs = invpi075tothird / beef_load("beeflocalcorrspin_", "r", r)?.powf(1.0 / 3.0);
            corpbespin(
                rs,
                0.5 / r2k * (beef_load("beeflocalcorrspin_", "g", g)? * rs).sqrt()
                    / beef_load("beeflocalcorrspin_", "r", r)?,
                beef_load("beeflocalcorrspin_", "z", z)?,
                i32::from(state.beeforder.get() > -3),
                1,
                Some(&ldac),
                Some(&ldadrup),
                Some(&ldadrdown),
                Some(&pbec),
                Some(&pbedrup),
                Some(&pbedrdown),
                Some(&pbed2rho),
            )?;

            if state.beeforder.get() == -1 {
                if beef_load("beeflocalcorrspin_", "addlda", addlda)? == 0 {
                    beef_store(
                        "beeflocalcorrspin_",
                        "e",
                        e,
                        beefpbecfrac * pbec.get() * beef_load("beeflocalcorrspin_", "r", r)?,
                    )?;
                    beef_store(
                        "beeflocalcorrspin_",
                        "drup",
                        drup,
                        beefpbecfrac * pbedrup.get(),
                    )?;
                    beef_store(
                        "beeflocalcorrspin_",
                        "drdown",
                        drdown,
                        beefpbecfrac * pbedrdown.get(),
                    )?;
                } else {
                    beef_store(
                        "beeflocalcorrspin_",
                        "e",
                        e,
                        (beefpbecfrac * pbec.get() + ldac.get())
                            * beef_load("beeflocalcorrspin_", "r", r)?,
                    )?;
                    beef_store(
                        "beeflocalcorrspin_",
                        "drup",
                        drup,
                        beefpbecfrac * pbedrup.get() + ldadrup.get(),
                    )?;
                    beef_store(
                        "beeflocalcorrspin_",
                        "drdown",
                        drdown,
                        beefpbecfrac * pbedrdown.get() + ldadrdown.get(),
                    )?;
                }
                beef_store(
                    "beeflocalcorrspin_",
                    "dg",
                    dg,
                    beefpbecfrac * pbed2rho.get() / beef_load("beeflocalcorrspin_", "r", r)?,
                )?;
                return Ok(());
            }

            if state.beeforder.get() == -2 {
                beef_store(
                    "beeflocalcorrspin_",
                    "e",
                    e,
                    pbec.get() * beef_load("beeflocalcorrspin_", "r", r)?,
                )?;
                beef_store("beeflocalcorrspin_", "drup", drup, pbedrup.get())?;
                beef_store("beeflocalcorrspin_", "drdown", drdown, pbedrdown.get())?;
                beef_store(
                    "beeflocalcorrspin_",
                    "dg",
                    dg,
                    pbed2rho.get() / beef_load("beeflocalcorrspin_", "r", r)?,
                )?;
            } else if state.beeforder.get() == -3 {
                beef_store(
                    "beeflocalcorrspin_",
                    "e",
                    e,
                    ldac.get() * beef_load("beeflocalcorrspin_", "r", r)?,
                )?;
                beef_store("beeflocalcorrspin_", "drup", drup, ldadrup.get())?;
                beef_store("beeflocalcorrspin_", "drdown", drdown, ldadrdown.get())?;
                beef_store("beeflocalcorrspin_", "dg", dg, 0.0)?;
            } else {
                beef_store("beeflocalcorrspin_", "e", e, 0.0)?;
                beef_store("beeflocalcorrspin_", "drup", drup, 0.0)?;
                beef_store("beeflocalcorrspin_", "drdown", drdown, 0.0)?;
                beef_store("beeflocalcorrspin_", "dg", dg, 0.0)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// XClib/beefun.c 276..311: spin local correlation, energy only.
pub fn beeflocalcorrpotspin_(
    state: &BeefState,
    r: Option<&Cell<f64>>,
    z: Option<&Cell<f64>>,
    g: Option<&Cell<f64>>,
    e: Option<&Cell<f64>>,
    addlda: Option<&Cell<i32>>,
) -> Result<(), BeefSafetyError> {
    let mut rs: f64;
    let ldac: Cell<f64> = Cell::new(0.0);
    let ldadrup: Cell<f64> = Cell::new(0.0);
    let ldadrdown: Cell<f64> = Cell::new(0.0);
    let pbec: Cell<f64> = Cell::new(0.0);
    let pbedrup: Cell<f64> = Cell::new(0.0);
    let pbedrdown: Cell<f64> = Cell::new(0.0);
    let pbed2rho: Cell<f64> = Cell::new(0.0);

    if state.beeforder.get() >= 0 {
        beef_store("beeflocalcorrpotspin_", "e", e, 0.0)?;
        return Ok(());
    }

    match state.beeftype.get() {
        0 => {
            rs = invpi075tothird / beef_load("beeflocalcorrpotspin_", "r", r)?.powf(1.0 / 3.0);
            corpbespin(
                rs,
                0.5 / r2k * (beef_load("beeflocalcorrpotspin_", "g", g)? * rs).sqrt()
                    / beef_load("beeflocalcorrpotspin_", "r", r)?,
                beef_load("beeflocalcorrpotspin_", "z", z)?,
                i32::from(state.beeforder.get() > -3),
                0,
                Some(&ldac),
                Some(&ldadrup),
                Some(&ldadrdown),
                Some(&pbec),
                Some(&pbedrup),
                Some(&pbedrdown),
                Some(&pbed2rho),
            )?;

            if state.beeforder.get() == -1 {
                if beef_load("beeflocalcorrpotspin_", "addlda", addlda)? == 0 {
                    beef_store(
                        "beeflocalcorrpotspin_",
                        "e",
                        e,
                        beefpbecfrac * pbec.get() * beef_load("beeflocalcorrpotspin_", "r", r)?,
                    )?;
                } else {
                    beef_store(
                        "beeflocalcorrpotspin_",
                        "e",
                        e,
                        (beefpbecfrac * pbec.get() + ldac.get())
                            * beef_load("beeflocalcorrpotspin_", "r", r)?,
                    )?;
                }
                return Ok(());
            }

            if state.beeforder.get() == -2 {
                beef_store(
                    "beeflocalcorrpotspin_",
                    "e",
                    e,
                    pbec.get() * beef_load("beeflocalcorrpotspin_", "r", r)?,
                )?;
            } else if state.beeforder.get() == -3 {
                beef_store(
                    "beeflocalcorrpotspin_",
                    "e",
                    e,
                    ldac.get() * beef_load("beeflocalcorrpotspin_", "r", r)?,
                )?;
            } else {
                beef_store("beeflocalcorrpotspin_", "e", e, 0.0)?;
            }
        }
        _ => {}
    }
    Ok(())
}

// XClib/beefun.c 320..324. The host assignment is real. OpenACC's following
// update-device action requires the still-pending accelerator backend.
pub fn beefsetmode_(state: &BeefState, mode: Option<&Cell<i32>>) -> Result<(), BeefSafetyError> {
    state
        .beeforder
        .set(beef_load("beefsetmode_", "mode", mode)?);
    Ok(())
}

// XClib/beefun.c 367..392. Stdio return codes are ignored, as in C. Failed
// writes do not skip later source events, the final flush, or the original
// integer return. A caller-supplied sink can observe partial bytes and failures.
// A supported type prints five source events and then flushes. An unsupported
// type with nonzero ionode prints only the first two and returns zero without
// flushing. ionode==0 prints nothing and returns one even for an invalid type.
pub fn beef_set_type_<W: Write + ?Sized>(
    state: &BeefState,
    tbeef: Option<&Cell<i32>>,
    ionode: Option<&Cell<i32>>,
    stdout: &mut W,
) -> Result<i32, BeefSafetyError> {
    state
        .beeftype
        .set(beef_load("beef_set_type_", "tbeef", tbeef)?);

    if beef_load("beef_set_type_", "ionode", ionode)? != 0 {
        beef_stdout_write(
            stdout,
            format!("\n{output_spacing}{output_marker}\n").as_bytes(),
        );
        beef_stdout_write(
            stdout,
            format!("{output_spacing}Initializing {PACKAGE} V{VERSION} ").as_bytes(),
        );

        match state.beeftype.get() {
            0 => {
                beef_stdout_write(stdout, b"with the BEEF-vdW functional.\n");
                beef_stdout_write(
                    stdout,
                    format!(
                        "{output_spacing}Citation: Wellendorff et al., PRB 85, 235149 (2012).\n"
                    )
                    .as_bytes(),
                );
            }
            _ => return Ok(0),
        }

        beef_stdout_write(
            stdout,
            format!("{output_spacing}{output_marker}\n\n").as_bytes(),
        );
        let _ = stdout.flush();
    }

    Ok(1)
}

/// Additional safe-API errors; no corresponding original C return value.
#[derive(Debug)]
pub enum BeefRngSafetyError {
    Source(BeefSafetyError),
    Matrix(MatrixError),
}

impl std::fmt::Display for BeefRngSafetyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "BEEF RNG source access: {self:?}")
    }
}

impl std::error::Error for BeefRngSafetyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Source(error) => Some(error),
            Self::Matrix(error) => Some(error),
        }
    }
}

impl From<BeefSafetyError> for BeefRngSafetyError {
    fn from(error: BeefSafetyError) -> Self {
        Self::Source(error)
    }
}

impl From<MatrixError> for BeefRngSafetyError {
    fn from(error: MatrixError) -> Self {
        Self::Matrix(error)
    }
}

impl From<VectorError> for BeefRngSafetyError {
    fn from(error: VectorError) -> Self {
        Self::Source(BeefSafetyError::Blas(error))
    }
}

fn beef_rng_load<T: Copy>(
    routine: &'static str,
    argument: &'static str,
    pointer: Option<&Cell<T>>,
) -> Result<T, BeefSafetyError> {
    pointer.map(Cell::get).ok_or(BeefSafetyError::Null {
        routine,
        argument,
        access: BeefPointerAccess::Load,
    })
}

// Additional disjoint BLAS input adaptation. For this actual DDOT32/unitstride
// call, the reference remainder2 and subsequent five-term blocks reach input
// cells in order0..31. No caller store or callback occurs during that DDOT.
// Copy only now, after this sample's random draws/DGEMV/vec31 store; never copy
// once at entry or cache across samples. Missing cells fail at the first access.
fn beef_rng_ddot_input(
    beefxc: Option<&[Cell<f64>]>,
) -> Result<[f64; (nmax + 2) as usize], BeefSafetyError> {
    let mut values: [f64; (nmax + 2) as usize] = [0.0; (nmax + 2) as usize];
    for (index, destination) in values.iter_mut().enumerate() {
        let source = beefxc.ok_or(BeefSafetyError::Null {
            routine: "beefensemble_",
            argument: "beefxc",
            access: BeefPointerAccess::Load,
        })?;
        *destination = source
            .get(index)
            .ok_or(BeefSafetyError::Bounds {
                routine: "beefensemble_",
                argument: "beefxc",
                index,
                length: source.len(),
            })?
            .get();
    }
    Ok(values)
}

fn beef_rng_store(
    ensemble: Option<&[Cell<f64>]>,
    index: usize,
    value: f64,
) -> Result<(), BeefSafetyError> {
    let ensemble = ensemble.ok_or(BeefSafetyError::Null {
        routine: "beefensemble_",
        argument: "ensemble",
        access: BeefPointerAccess::Store,
    })?;
    ensemble
        .get(index)
        .ok_or(BeefSafetyError::Bounds {
            routine: "beefensemble_",
            argument: "ensemble",
            index,
            length: ensemble.len(),
        })?
        .set(value);
    Ok(())
}

/// beefun.c 327..330: read the original unsigned seed then reseed the shared
/// host provider. None is a reached-access safety error before any state change.
pub fn beefrandinit_(
    host: &GlibcRandomHost,
    seed: Option<&Cell<u32>>,
) -> Result<(), BeefRngSafetyError> {
    srandom(beef_rng_load("beefrandinit_", "seed", seed)?, host);
    Ok(())
}

/// beefun.c 333..336: source defaultseed is exactly1, not clock-derived.
pub fn beefrandinitdef_(host: &GlibcRandomHost) {
    srandom(defaultseed as u32, host);
}

/// beefun.c 339..361: actual2000 samples, each31 fresh Gaussian draws, real
/// transposed31x31 DGEMV, vec31=-vec30, then real reference-DDOT32/store.
/// The original two pointer arguments may refer to overlapping shared Cells.
pub fn beefensemble_(
    host: &GlibcRandomHost,
    draw_order: BeefNormrandDrawOrder,
    beefxc: Option<&[Cell<f64>]>,
    ensemble: Option<&[Cell<f64>]>,
) -> Result<(), BeefRngSafetyError> {
    // Backing zeros are not original initialized values or outputs. Every
    // randvec entry is assigned by normrand before DGEMV reads it; beta0 DGEMV
    // writes vec0..30 before reading them, then source assigns vec31 explicitly.
    let mut vec: [f64; (nmax + 2) as usize] = [0.0; (nmax + 2) as usize];
    let mut randvec: [f64; (nmax + 1) as usize] = [0.0; (nmax + 1) as usize];
    const alpha: f64 = 1.0;
    const beta: f64 = 0.0;
    const m: i32 = nmax + 1;
    const n: i32 = nmax + 1;
    const la: i32 = nmax + 1;
    const ix: i32 = 1;
    const iy: i32 = 1;
    const n2: i32 = nmax + 2;

    let mut i: i32 = 0;
    let mut j: i32 = 0;
    i = 0;
    while i < nsamples {
        j = 0;
        while j < nmax + 1 {
            randvec[j as usize] = normrand(host, draw_order);
            j += 1;
        }
        dgemv_(
            b'T', m, n, alpha, &beefmat, la, &randvec, ix, beta, &mut vec, iy,
        )?;
        vec[(nmax + 1) as usize] = -vec[nmax as usize];

        let beefxc_read = beef_rng_ddot_input(beefxc)?;
        let result = ddot_(n2, &vec, ix, &beefxc_read, iy)?;
        beef_rng_store(ensemble, i as usize, result)?;
        i += 1;
    }
    Ok(())
}
