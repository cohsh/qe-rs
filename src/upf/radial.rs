//! Direct port of the complete QE 7.6 `upflib/radial_grids.f90` module.
//! Copyright (C) 2004 PWSCF group. GPL-2.0-or-later; see License.
//! Reference: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
//!
//! Fortran 2018 19.5.2.5(15) makes non-default-initialized pointer components
//! undefined at INTENT(OUT) entry. `do_mesh` therefore reaches the original
//! undefined ASSOCIATED inquiry. `do_mesh_gnu_reference` is separately marked
//! observation of GNU retaining known incoming physical pointer associations.
//! `radial_grid_type` is the actual translated derived type, with the
//! original component names. `radial_grid_COPY(X,Y)` preserves declarations.
//! Fortran local `fn` uses the unavoidable Rust raw identifier `r#fn`.
//! RadialError/GridProvenance, undefined-state methods, need/fatal/extent/
//! storage/workspace/mesh_parameters/populate_mesh/do_mesh_gnu_reference,
//! Option scalar state, pointer wrappers, grouped pointer pairs and their
//! borrowed aliases, cached extents/grid fields/denominators/series arrays,
//! and format closures are Rust safety/storage additions. They do not declare
//! new upstream symbols. Original allocation STAT ierr is represented by
//! fallible workspace allocation; LAPACK OUT ierr retains its source binding.

use crate::diagnostics::QeError;
use crate::fortran::extent;
use crate::fortran::{FPointer, PointerError};
use crate::lapack::{DPTSV, LapackError};
use crate::upf::upf_const::eps8;
use std::{cell::Ref, fmt};
pub const ndmx: i32 = 3500;
/// Clone copies pointer associations; radial_grid_COPY explicitly deep-copies.
/// Default scalar values and pointer association statuses are undefined.
#[derive(Clone, Debug, Default)]
pub struct radial_grid_type {
    pub mesh: Option<i32>,
    pub r: FPointer<f64, 1>,
    pub r2: FPointer<f64, 1>,
    pub rab: FPointer<f64, 1>,
    pub sqr: FPointer<f64, 1>,
    pub rm1: FPointer<f64, 1>,
    pub rm2: FPointer<f64, 1>,
    pub rm3: FPointer<f64, 1>,
    pub xmin: Option<f64>,
    pub rmax: Option<f64>,
    pub zmesh: Option<f64>,
    pub dx: Option<f64>,
}
/// Defined mesh prefixes. A calculation may shorten the grid without
/// reallocating its seven pointer targets.
pub(crate) type Points<'a> = MeshArrays<Ref<'a, [f64]>>;

pub(crate) struct MeshArrays<T> {
    pub mesh: i32,
    pub r: T,
    pub r2: T,
    pub rab: T,
    pub sqr: T,
    pub rm1: T,
    pub rm2: T,
    pub rm3: T,
}

impl radial_grid_type {
    pub(crate) fn points(&self) -> Result<Points<'_>, RadialError> {
        fn prefix(p: &FPointer<f64, 1>, n: usize) -> Result<Ref<'_, [f64]>, PointerError> {
            let values = p.borrow()?;
            values.section(values.lower_bounds(), n)?;
            Ok(Ref::map(values, |a| &a.data()[..n]))
        }
        let mesh = need(self.mesh, "mesh")?;
        let n = extent(mesh);
        let [r, r2, rab, sqr, rm1, rm2, rm3] = [
            &self.r, &self.r2, &self.rab, &self.sqr, &self.rm1, &self.rm2, &self.rm3,
        ]
        .map(|p| prefix(p, n));
        Ok(Points {
            mesh,
            r: r?,
            r2: r2?,
            rab: rab?,
            sqr: sqr?,
            rm1: rm1?,
            rm2: rm2?,
            rm3: rm3?,
        })
    }

    pub fn undefine_intent_out(&mut self) {
        self.mesh = None;
        self.xmin = None;
        self.rmax = None;
        self.zmesh = None;
        self.dx = None;
        self.r.undefine();
        self.r2.undefine();
        self.rab.undefine();
        self.sqr.undefine();
        self.rm1.undefine();
        self.rm2.undefine();
        self.rm3.undefine();
    }
    fn undefine_scalars(&mut self) {
        self.mesh = None;
        self.xmin = None;
        self.rmax = None;
        self.zmesh = None;
        self.dx = None;
    }
}
#[derive(Clone, Debug, PartialEq)]
pub enum RadialError {
    Pointer(PointerError),
    Qe(QeError),
    Lapack(LapackError),
    OriginalStop {
        stdout: Vec<u8>,
    },
    UndefinedScalar(&'static str),
    InsufficientStorage {
        array: &'static str,
        required: usize,
        actual: usize,
    },
    IntegerOverflow,
    UndefinedIntegerConversion,
    AllocationFailure,
}
impl fmt::Display for RadialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Radial grid: {self:?}")
    }
}
impl std::error::Error for RadialError {}
crate::diagnostics::wrap_errors!(RadialError, Pointer(PointerError), Lapack(LapackError));
fn need<T: Copy>(value: Option<T>, name: &'static str) -> Result<T, RadialError> {
    super::storage::need(value, name).map_err(|error| RadialError::UndefinedScalar(error.0))
}
fn fatal(routine: &'static str, message: &'static str, code: i32) -> RadialError {
    RadialError::Qe(QeError {
        routine,
        message,
        code,
    })
}
fn storage(name: &'static str, actual: usize, required: usize) -> Result<(), RadialError> {
    if actual < required {
        Err(RadialError::InsufficientStorage {
            array: name,
            required,
            actual,
        })
    } else {
        Ok(())
    }
}
fn workspace(mesh: i32) -> Result<Vec<f64>, RadialError> {
    super::storage::workspace(extent(mesh), RadialError::AllocationFailure)
}
pub fn allocate_radial_grid(grid: &mut radial_grid_type, mesh: i32) -> Result<(), RadialError> {
    if mesh > ndmx {
        return Err(fatal("allocate_radial_grid", "mesh>ndmx", 1));
    }
    for p in [
        &mut grid.r,
        &mut grid.r2,
        &mut grid.rab,
        &mut grid.sqr,
        &mut grid.rm1,
        &mut grid.rm2,
        &mut grid.rm3,
    ] {
        p.allocate([extent(mesh)], [1])?;
    }
    grid.mesh = Some(mesh);
    Ok(())
}
pub fn nullify_radial_grid(grid: &mut radial_grid_type) {
    for p in [
        &mut grid.r,
        &mut grid.r2,
        &mut grid.rab,
        &mut grid.sqr,
        &mut grid.rm1,
        &mut grid.rm2,
        &mut grid.rm3,
    ] {
        p.nullify();
    }
    grid.mesh = Some(-1);
}
pub fn deallocate_radial_grid_s(grid: &mut radial_grid_type) -> Result<(), RadialError> {
    for p in [
        &mut grid.r,
        &mut grid.r2,
        &mut grid.rab,
        &mut grid.sqr,
        &mut grid.rm1,
        &mut grid.rm2,
        &mut grid.rm3,
    ] {
        if p.associated()? {
            p.deallocate()?;
        }
    }
    grid.mesh = Some(0);
    nullify_radial_grid(grid);
    Ok(())
}
pub fn deallocate_radial_grid_v(grid: &mut [radial_grid_type]) -> Result<(), RadialError> {
    for g in grid {
        deallocate_radial_grid_s(g)?;
    }
    Ok(())
}
pub fn radial_grid_COPY(X: &radial_grid_type, Y: &mut radial_grid_type) -> Result<(), RadialError> {
    deallocate_radial_grid_s(Y)?;
    let n = need(X.mesh, "mesh")?;
    allocate_radial_grid(Y, n)?;
    for (s, d) in [
        (&X.r, &Y.r),
        (&X.r2, &Y.r2),
        (&X.rab, &Y.rab),
        (&X.sqr, &Y.sqr),
        (&X.rm1, &Y.rm1),
        (&X.rm2, &Y.rm2),
        (&X.rm3, &Y.rm3),
    ] {
        drop(s.borrow()?);
        for i in 1..=n {
            d.set([i], s.get([i])?)?;
        }
    }
    Y.xmin = Some(need(X.xmin, "xmin")?);
    Y.rmax = Some(need(X.rmax, "rmax")?);
    Y.zmesh = Some(need(X.zmesh, "zmesh")?);
    Y.dx = Some(need(X.dx, "dx")?);
    Ok(())
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridProvenance {
    UsedGnuPointerRetention,
}

/// Truncate before rounding up to an odd number of points for Simpson integration.
fn odd_mesh(real_mesh: f64) -> Option<i32> {
    let mesh = crate::fortran::integer_conversion(real_mesh, false)?;
    // Twice the truncated half is at most i32::MAX - 1.
    Some((mesh / 2) * 2 + 1)
}

/// One-based indices and radii, independent of the storage of each reader.
pub(super) fn logarithmic_radii(
    mesh: i32,
    xmin: f64,
    dx: f64,
    zmesh: f64,
) -> impl Iterator<Item = (i32, f64)> {
    (1..=mesh).map(move |i| {
        let x = xmin + f64::from(i - 1) * dx;
        (i, x.exp() / zmesh)
    })
}

/// xmin, dx and the nominal rmax in gth, hgh2qe and read_cpmd.
pub(super) const ANALYTICAL_GRID: [f64; 3] = [-7.0, 0.0125, 100.0];

/// The converters use a fixed xmin and have no ndmx check.
pub(super) fn analytical_mesh(z: f64) -> Option<(i32, impl Iterator<Item = (i32, f64)>)> {
    let [xmin, dx, rmax] = ANALYTICAL_GRID;
    let mesh = odd_mesh(1.0 + ((z * rmax).ln() - xmin) / dx)?;
    Some((mesh, logarithmic_radii(mesh, xmin, dx, z)))
}

fn mesh_parameters(
    rmax: f64,
    zmesh: f64,
    xmin: &mut f64,
    dx: f64,
    ibound: i32,
) -> Result<i32, RadialError> {
    let xmax = (rmax * zmesh).ln();
    let real_mesh = (xmax - *xmin) / dx + 1.;
    let mesh = odd_mesh(real_mesh).ok_or(RadialError::UndefinedIntegerConversion)?;
    if mesh.checked_add(1).ok_or(RadialError::IntegerOverflow)? > ndmx {
        return Err(fatal("do_mesh", "ndmx is too small", 1));
    }
    if ibound == 1 {
        *xmin = xmax - dx * f64::from(mesh.checked_sub(1).ok_or(RadialError::IntegerOverflow)?);
    }
    Ok(mesh)
}
fn populate_mesh(
    rmax: f64,
    zmesh: f64,
    xmin: f64,
    dx: f64,
    mesh: i32,
    grid: &mut radial_grid_type,
) -> Result<(), RadialError> {
    deallocate_radial_grid_s(grid)?;
    allocate_radial_grid(grid, mesh)?;
    for (i, r) in logarithmic_radii(mesh, xmin, dx, zmesh) {
        grid.r.set([i], r)?;
        grid.r2.set([i], r * r)?;
        grid.rab.set([i], r * dx)?;
        grid.sqr.set([i], r.sqrt())?;
        grid.rm1.set([i], 1. / r)?;
        grid.rm2.set([i], 1. / r.powi(2))?;
        grid.rm3.set([i], 1. / r.powi(3))?;
    }
    grid.mesh = Some(mesh);
    grid.dx = Some(dx);
    grid.xmin = Some(xmin);
    grid.rmax = Some(rmax);
    grid.zmesh = Some(zmesh);
    Ok(())
}
pub fn do_mesh(
    rmax: f64,
    zmesh: f64,
    xmin: &mut f64,
    dx: f64,
    ibound: i32,
    grid: &mut radial_grid_type,
) -> Result<(), RadialError> {
    grid.undefine_intent_out();
    let mesh = mesh_parameters(rmax, zmesh, xmin, dx, ibound)?;
    populate_mesh(rmax, zmesh, *xmin, dx, mesh, grid)
}
/// GNU observation mode; this does not assert portable Fortran-defined behavior.
pub fn do_mesh_gnu_reference(
    rmax: f64,
    zmesh: f64,
    xmin: &mut f64,
    dx: f64,
    ibound: i32,
    grid: &mut radial_grid_type,
) -> Result<GridProvenance, RadialError> {
    for p in [
        &grid.r, &grid.r2, &grid.rab, &grid.sqr, &grid.rm1, &grid.rm2, &grid.rm3,
    ] {
        p.associated()?;
    }
    grid.undefine_scalars();
    let mesh = mesh_parameters(rmax, zmesh, xmin, dx, ibound)?;
    populate_mesh(rmax, zmesh, *xmin, dx, mesh, grid)?;
    Ok(GridProvenance::UsedGnuPointerRetention)
}
pub fn check_mesh(grid: &radial_grid_type) -> Result<(), RadialError> {
    let mesh = need(grid.mesh, "mesh")?;
    if mesh < 0 {
        return Err(fatal("check_mesh", "grid%mesh < 0 ", 1));
    }
    for i in 1..=mesh {
        if (grid.r2.get([i])? / grid.r.get([i])?.powi(2) - 1.).abs() > eps8 {
            return Err(fatal("check_mesh", " r2(i) is different ", i));
        }
        if (grid.sqr.get([i])? / grid.r.get([i])?.sqrt() - 1.).abs() > eps8 {
            return Err(fatal("check_mesh", " sqr(i) is different ", i));
        }
        if (grid.rab.get([i])? / (grid.r.get([i])? * need(grid.dx, "dx")?) - 1.).abs() > eps8 {
            return Err(fatal("check_mesh", " rab(i) is different ", i));
        }
    }
    Ok(())
}
pub fn series(f: &[f64], r: &[f64], r2: &[f64], b: &mut [f64]) -> Result<(), RadialError> {
    for (name, n) in [
        ("f", f.len()),
        ("r", r.len()),
        ("r2", r2.len()),
        ("b", b.len()),
    ] {
        storage(name, n, 4)?;
    }
    let dr21 = r[1] - r[0];
    let dr31 = r[2] - r[0];
    let dr32 = r[2] - r[1];
    let dr41 = r[3] - r[0];
    let dr42 = r[3] - r[1];
    let dr43 = r[3] - r[2];
    let df21 = (f[1] - f[0]) / dr21;
    let df32 = (f[2] - f[1]) / dr32;
    let df43 = (f[3] - f[2]) / dr43;
    let ddf42 = (df43 - df32) / dr42;
    let ddf31 = (df32 - df21) / dr31;
    b[3] = (ddf42 - ddf31) / dr41;
    b[2] = ddf31 - b[3] * (r[0] + r[1] + r[2]);
    b[1] = df21 - b[2] * (r[1] + r[0]) - b[3] * (r2[0] + r2[1] + r[0] * r[1]);
    b[0] = f[0] - r[0] * (b[1] + r[0] * (b[2] + r[0] * b[3]));
    Ok(())
}
/// Only the mesh-element output prefix is accessed, as an explicit Fortran
/// prefix-section actual argument. The supplied slice suffix is untouched.
pub fn hartree(
    k: i32,
    nst: i32,
    mesh: i32,
    grid: &radial_grid_type,
    f: &[f64],
    vh: &mut [f64],
) -> Result<(), RadialError> {
    if mesh != need(grid.mesh, "mesh")? {
        return Err(fatal("hartree", " grid dimension mismatch", 1));
    }
    let mut d = workspace(mesh)?;
    let mut e = workspace(mesh)?;
    let k21 = k
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or(RadialError::IntegerOverflow)?;
    let nk1 = nst
        .checked_sub(k)
        .and_then(|v| v.checked_sub(1))
        .ok_or(RadialError::IntegerOverflow)?;
    if nk1 <= 0 {
        let field = |v: i32| {
            if (-99..=999).contains(&v) {
                format!("{v:3}")
            } else {
                "***".into()
            }
        };
        return Err(RadialError::OriginalStop {
            stdout: format!(
                "     stop in \"hartree\": k={}  nst={}\n",
                field(k),
                field(nst)
            )
            .into_bytes(),
        });
    }
    let n = extent(mesh);
    storage("f", f.len(), n)?;
    storage("vh", vh.len(), n)?;
    let (c2, c3) = if nk1 >= 3 {
        (0., 0.)
    } else {
        storage("series workspace", n, usize::try_from(nk1).unwrap() + 3)?;
        storage("f", f.len(), 4)?;
        e[0] = 0.;
        let mut r = [0.; 4];
        let mut r2 = [0.; 4];
        for i in 0..4 {
            r[i] = grid.r.get([(i + 1) as i32])?;
            r2[i] = grid.r2.get([(i + 1) as i32])?;
            d[i] = -f64::from(k21) * f[i] / r[i].powi(nst);
        }
        series(&d, &r, &r2, &mut e[(nk1 - 1) as usize..])?;
        let denominator2 = 4.0 * f64::from(k) + 6.0;
        let denominator3 = 6.0 * f64::from(k) + 12.0;
        (e[0] / denominator2, e[1] / denominator3)
    };
    storage("hartree workspace", n, 3)?;
    let dx = need(grid.dx, "dx")?;
    let ch = dx * dx / 12.;
    let xkh2 = ch * (f64::from(k) + 0.5).powi(2);
    let ei = 1. - xkh2;
    let di = -(2. + 10. * xkh2);
    for i in 1..n {
        d[i] = -di;
        e[i] = -ei;
        vh[i] = f64::from(k21) * ch * grid.sqr.get([(i + 1) as i32])? * f[i];
    }
    let f1 = (grid.sqr.get([1])? / grid.sqr.get([2])?).powi(k21);
    d[1] -= ei * f1;
    let r#fn = (grid.sqr.get([mesh - 1])? / grid.sqr.get([mesh])?).powi(k21);
    d[n - 2] -= ei * r#fn;
    let mut vhim1 = f64::from(k21) * ch * grid.sqr.get([1])? * f[0];
    for i in 1..n - 1 {
        let vhi = vh[i];
        vh[i] = vhim1 + 10. * vhi + vh[i + 1];
        vhim1 = vhi;
    }
    vh[1] -= ei
        * grid.sqr.get([1])?.powi(k21)
        * (c2 * (grid.r2.get([2])? - grid.r2.get([1])?)
            + c3 * (grid.r.get([2])?.powi(3) - grid.r.get([1])?.powi(3)));
    let ierr = DPTSV(
        mesh - 2,
        1,
        &mut d[1..],
        &mut e[1..],
        &mut vh[1..],
        mesh - 2,
    )?;
    if ierr != 0 {
        return Err(fatal("hartree", "error in lapack", ierr));
    }
    let c0 = vh[1] / grid.sqr.get([2])?.powi(k21)
        - c2 * grid.r2.get([2])?
        - c3 * grid.r.get([2])? * grid.r2.get([2])?;
    vh[0] = grid.sqr.get([1])?.powi(k21)
        * (c0 + c2 * grid.r2.get([1])? + c3 * grid.r.get([1])?.powi(3));
    vh[n - 1] = vh[n - 2] * r#fn;
    for (i, value) in vh[..n].iter_mut().enumerate() {
        *value /= grid.sqr.get([(i + 1) as i32])?;
    }
    Ok(())
}
