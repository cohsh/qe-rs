// QE 7.6 XClib/pbecor.c and pbecor.h, fixed commit
// 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// Original source: K. Burke; f2c version 20090411, with the additional
// derivative with respect to absolute gradient divided by absolute gradient.
// BEEF attribution and distribution license: XClib/README.BEEF in QE.
// Numerical acceptance and incomplete configurations are tracked in reference/port-map.json.
//
// An output pointer is an optional shared Cell: None models C NULL and multiple
// Some values can reference the same Cell. Only an actually reached pointer
// access can fail; an early-return path accepts any unused None arguments.
// Every pointer load/store occurs in its original statement. No output tuple,
// clipping, zero fill, or eager validation of untouched pointers is added.
#![allow(
    non_snake_case,
    non_upper_case_globals,
    dead_code,
    unused_mut,
    unused_variables,
    unused_assignments,
    reason = "Preserve original C macro, argument, local and procedure spelling"
)]
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::needless_late_init,
    clippy::assign_op_pattern,
    clippy::too_many_arguments,
    reason = "Retain original literal kinds, expressions, statements and pointer aliases"
)]

use std::cell::Cell;

/// Rust-only description of an undefined C access to a null output pointer.
/// This is additional safety information, not an original C numerical output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PbecorPointerAccess {
    Load,
    Store,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PbecorPointerError {
    pub routine: &'static str,
    pub argument: &'static str,
    pub access: PbecorPointerAccess,
}

impl std::fmt::Display for PbecorPointerError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "undefined C null pointer {:?} in {} argument {}",
            self.access, self.routine, self.argument
        )
    }
}
impl std::error::Error for PbecorPointerError {}

// Additional Rust-only access helpers. No pointer is checked before its original
// dereference, and stores already performed remain observable on a later error.
fn pbecor_load(
    routine: &'static str,
    argument: &'static str,
    pointer: Option<&Cell<f64>>,
) -> Result<f64, PbecorPointerError> {
    pointer.map(Cell::get).ok_or(PbecorPointerError {
        routine,
        argument,
        access: PbecorPointerAccess::Load,
    })
}

fn pbecor_store(
    routine: &'static str,
    argument: &'static str,
    pointer: Option<&Cell<f64>>,
    value: f64,
) -> Result<(), PbecorPointerError> {
    let pointer = pointer.ok_or(PbecorPointerError {
        routine,
        argument,
        access: PbecorPointerAccess::Store,
    })?;
    pointer.set(value);
    Ok(())
}

const c_b3: f64 = 0.0310907;
const c_b4: f64 = 0.2137;
const c_b5: f64 = 7.5957;
const c_b6: f64 = 3.5876;
const c_b7: f64 = 1.6382;
const c_b8: f64 = 0.49294;
const c_b9: f64 = 0.01554535;
const c_b10: f64 = 0.20548;
const c_b11: f64 = 14.1189;
const c_b12: f64 = 6.1977;
const c_b13: f64 = 3.3662;
const c_b14: f64 = 0.62517;
const c_b15: f64 = 0.0168869;
const c_b16: f64 = 0.11125;
const c_b17: f64 = 10.357;
const c_b18: f64 = 3.6231;
const c_b19: f64 = 0.88026;
const c_b20: f64 = 0.49671;

// pbecor.c lines 34..51. The source static helper remains private.
fn gcor2(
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
    let mut q0: f64;
    let mut q1: f64;
    let mut q2: f64;
    let mut q3: f64;

    q0 = a * -2.0 * (a1 * rtrs * rtrs + 1.0);
    q1 = a * 2.0 * rtrs * (b1 + rtrs * (b2 + rtrs * (b3 + b4 * rtrs)));
    q2 = (1.0 / q1 + 1.0).ln();
    pbecor_store("gcor2", "gg", gg, q0 * q2)?;
    q3 = a * (b1 / rtrs + b2 * 2.0 + rtrs * (b3 * 3.0 + b4 * 4.0 * rtrs));
    pbecor_store(
        "gcor2",
        "ggrs",
        ggrs,
        a * -2.0 * a1 * q2 - q0 * q3 / (q1 * (q1 + 1.0)),
    )?;
    Ok(())
}

const gamma: f64 = 0.03109069086965489503494086371273;
const beta: f64 = 0.06672455060314922;
const delta: f64 = beta / gamma;
const phi: f64 = 0.409240950261429630406974844266531;
const GAM: f64 = 0.5198420997897463295344212145565;
const fzz: f64 = 8.0 / (9.0 * GAM);

// Header constants used by the original callers in beefun.c.
pub(crate) const invpi075tothird: f64 = 0.620350490899400016668006812047780;
pub(crate) const r2k: f64 = 1.56318528359354405905402280568002;

// pbecor.c lines 66..165. OUT cells can alias each other; no distinctness
// precondition is imposed. lgga==0 makes no store through h__/dvc/dv2rho;
// lpot==0 makes no store through dvc/dv2rho. Aliasing can still change those
// cells through another output argument. Retained seeds are not computed outputs.
pub fn corpbe(
    rs: f64,
    t: f64,
    lgga: i32,
    lpot: i32,
    ec: Option<&Cell<f64>>,
    vc: Option<&Cell<f64>>,
    h__: Option<&Cell<f64>>,
    dvc: Option<&Cell<f64>>,
    dv2rho: Option<&Cell<f64>>,
) -> Result<(), PbecorPointerError> {
    let mut b: f64;
    let mut b2: f64;
    let mut q4: f64;
    let mut t2: f64;
    let mut q5: f64;
    let mut t4: f64;
    // Rust-only backing initialization: gcor2 unconditionally writes both
    // original local outputs before either initial value can be observed.
    let eu: Cell<f64> = Cell::new(0.0);
    let mut pon: f64;
    let eurs: Cell<f64> = Cell::new(0.0);
    let mut rtrs: f64;
    let mut tmp1: f64;
    let mut tmp2: f64;
    let mut tmp3: f64;

    rtrs = rs.sqrt();
    gcor2(
        c_b3,
        c_b4,
        c_b5,
        c_b6,
        c_b7,
        c_b8,
        rtrs,
        Some(&eu),
        Some(&eurs),
    )?;
    pbecor_store("corpbe", "ec", ec, eu.get())?;
    pbecor_store("corpbe", "vc", vc, eu.get() - rs * eurs.get() / 3.0)?;
    if lgga == 0 {
        return Ok(());
    }
    pon = -eu.get() / gamma;
    b = delta / (pon.exp() - 1.0);
    b2 = b * b;
    t2 = t * t;
    t4 = t2 * t2;
    q4 = b * t2 + 1.0;
    q5 = b * t2 + 1.0 + b2 * t4;
    pbecor_store(
        "corpbe",
        "h__",
        h__,
        gamma * (q4 * delta * t2 / q5 + 1.0).ln(),
    )?;
    if lpot == 0 {
        return Ok(());
    }
    tmp1 = q4 / q5;
    tmp2 = b2 * t4 * (1.0 + q4) / (q5 * q5);
    tmp3 = 1.0 / (1.0 + delta * t2 * tmp1);
    pbecor_store(
        "corpbe",
        "dvc",
        dvc,
        pbecor_load("corpbe", "h__", h__)?
            - beta
                * t2
                * (7.0 / 3.0 * tmp1
                    + tmp2
                        * ((b + delta) * (pbecor_load("corpbe", "vc", vc)? - eu.get()) / beta
                            - 7.0 / 3.0))
                * tmp3,
    )?;
    pbecor_store(
        "corpbe",
        "dv2rho",
        dv2rho,
        0.5 * beta * phi * rs * (tmp1 - tmp2) * tmp3,
    )?;
    Ok(())
}

// pbecor.c lines 172..293. Output pointer reads are deliberately not cached:
// e.g. an earlier dvcup store can change a later h__/vcdown load when aliased.
pub fn corpbespin(
    rs: f64,
    mut t: f64,
    zet: f64,
    lgga: i32,
    lpot: i32,
    ec: Option<&Cell<f64>>,
    vcup: Option<&Cell<f64>>,
    vcdown: Option<&Cell<f64>>,
    h__: Option<&Cell<f64>>,
    dvcup: Option<&Cell<f64>>,
    dvcdown: Option<&Cell<f64>>,
    dv2rho: Option<&Cell<f64>>,
) -> Result<(), PbecorPointerError> {
    let mut b: f64;
    let mut b2: f64;
    let mut q4: f64;
    let mut t2: f64;
    let mut q5: f64;
    let mut t4: f64;
    let ep: Cell<f64> = Cell::new(0.0);
    let eu: Cell<f64> = Cell::new(0.0);
    let mut pon: f64;
    let alfm: Cell<f64> = Cell::new(0.0);
    let eprs: Cell<f64> = Cell::new(0.0);
    let eurs: Cell<f64> = Cell::new(0.0);
    let mut rtrs: f64;
    let mut f: f64;
    let mut z4: f64;
    let mut ecrs: f64;
    let mut fz: f64;
    let mut eczet: f64;
    let mut comm: f64;
    let mut g: f64;
    let mut g2: f64;
    let mut g3: f64;
    let mut dg: f64;
    let mut tmp1: f64;
    let mut tmp2: f64;
    let mut tmp3: f64;
    let mut tmp4: f64;
    let alfrsm: Cell<f64> = Cell::new(0.0);

    rtrs = rs.sqrt();
    gcor2(
        c_b3,
        c_b4,
        c_b5,
        c_b6,
        c_b7,
        c_b8,
        rtrs,
        Some(&eu),
        Some(&eurs),
    )?;
    gcor2(
        c_b9,
        c_b10,
        c_b11,
        c_b12,
        c_b13,
        c_b14,
        rtrs,
        Some(&ep),
        Some(&eprs),
    )?;
    gcor2(
        c_b15,
        c_b16,
        c_b17,
        c_b18,
        c_b19,
        c_b20,
        rtrs,
        Some(&alfm),
        Some(&alfrsm),
    )?;
    z4 = zet * zet * zet * zet;
    f = ((1.0 + zet).powf(4.0 / 3.0) + (1.0 - zet).powf(4.0 / 3.0) - 2.0) / GAM;
    pbecor_store(
        "corpbespin",
        "ec",
        ec,
        eu.get() * (1.0 - f * z4) + ep.get() * f * z4 - alfm.get() * f * (1.0 - z4) / fzz,
    )?;
    ecrs = eurs.get() * (1.0 - f * z4) + eprs.get() * f * z4 - alfrsm.get() * f * (1.0 - z4) / fzz;
    fz = 4.0 / 3.0 * ((1.0 + zet).powf(1.0 / 3.0) - (1.0 - zet).powf(1.0 / 3.0)) / GAM;
    // C pow(zet,3) converts its integer exponent to double; retain powf.
    eczet = 4.0 * zet.powf(3.0) * f * (ep.get() - eu.get() + alfm.get() / fzz)
        + fz * (z4 * ep.get() - z4 * eu.get() - (1.0 - z4) * alfm.get() / fzz);
    comm = pbecor_load("corpbespin", "ec", ec)? - rs * ecrs / 3.0 - zet * eczet;
    pbecor_store("corpbespin", "vcup", vcup, comm + eczet)?;
    pbecor_store("corpbespin", "vcdown", vcdown, comm - eczet)?;
    if lgga == 0 {
        return Ok(());
    }
    g = 0.5 * ((1.0 + zet).powf(2.0 / 3.0) + (1.0 - zet).powf(2.0 / 3.0));
    g2 = g * g;
    g3 = g2 * g;
    dg = (1.0 / 3.0) * ((1.0 + zet).powf(-1.0 / 3.0) - (1.0 - zet).powf(-1.0 / 3.0));
    pon = -pbecor_load("corpbespin", "ec", ec)? / (g3 * gamma);
    b = delta / (pon.exp() - 1.0);
    t /= g;
    b2 = b * b;
    t2 = t * t;
    t4 = t2 * t2;
    q4 = b * t2 + 1.0;
    q5 = b * t2 + 1.0 + b2 * t4;
    pbecor_store(
        "corpbespin",
        "h__",
        h__,
        g3 * gamma * (q4 * delta * t2 / q5 + 1.0).ln(),
    )?;
    if lpot == 0 {
        return Ok(());
    }
    tmp1 = q4 / q5;
    tmp2 = b2 * t4 * (1.0 + q4) / (q5 * q5);
    tmp3 = 1.0 / (1.0 + delta * t2 * tmp1);
    tmp4 = dg
        * (3.0 * pbecor_load("corpbespin", "h__", h__)? / g
            - beta
                * t2
                * g2
                * (2.0 * tmp1
                    - tmp2
                        * (3.0 * (b + delta) * pbecor_load("corpbespin", "ec", ec)?
                            / (beta * g3)
                            + 2.0))
                * tmp3);
    pbecor_store(
        "corpbespin",
        "dvcup",
        dvcup,
        pbecor_load("corpbespin", "h__", h__)?
            - beta
                * g3
                * t2
                * (7.0 / 3.0 * tmp1
                    + tmp2
                        * ((b + delta)
                            * (pbecor_load("corpbespin", "vcup", vcup)?
                                - pbecor_load("corpbespin", "ec", ec)?)
                            / (beta * g3)
                            - 7.0 / 3.0))
                * tmp3
            + tmp4 * (1.0 - zet),
    )?;
    pbecor_store(
        "corpbespin",
        "dvcdown",
        dvcdown,
        pbecor_load("corpbespin", "h__", h__)?
            - beta
                * g3
                * t2
                * (7.0 / 3.0 * tmp1
                    + tmp2
                        * ((b + delta)
                            * (pbecor_load("corpbespin", "vcdown", vcdown)?
                                - pbecor_load("corpbespin", "ec", ec)?)
                            / (beta * g3)
                            - 7.0 / 3.0))
                * tmp3
            - tmp4 * (1.0 + zet),
    )?;
    pbecor_store(
        "corpbespin",
        "dv2rho",
        dv2rho,
        0.5 * beta * g * phi * rs * (tmp1 - tmp2) * tmp3,
    )?;
    Ok(())
}

// Additional validation-only access; original procedure visibility is unchanged.
#[cfg(feature = "oracle-probe")]
#[path = "pbecor_probe_access.rs"]
pub mod validation_access;
