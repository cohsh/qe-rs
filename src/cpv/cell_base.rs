//! QE 7.6 Modules/cell_base.f90, Copyright (C) 2002-2011 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Cell states and velocities for serial variable-cell dynamics. Outer
//! indices of all matrices select Fortran columns.
use crate::{
    basic_algebra_routines::Result,
    cell::{dot, matmul, transpose},
    constants::{K_BOLTZMANN_AU, eps8},
    diagnostics::QeError,
    ph::symmetry::cartesian,
    pw::geometry::inverse3,
    w90_utility::utility_det3,
};

pub type Vector = [f64; 3];
pub type Matrix = [Vector; 3];
pub type Flags = [[i32; 3]; 3];

#[allow(non_camel_case_types, reason = "Original QE derived type")]
#[derive(Clone, Copy, Debug)]
pub struct boxdimensions {
    pub a: Matrix,
    pub m1: Matrix,
    pub omega: f64,
    pub g: Matrix,
    pub gvel: Matrix,
    pub pail: Matrix,
    pub paiu: Matrix,
    pub hmat: Matrix,
    pub hvel: Matrix,
    pub hinv: Matrix,
    pub deth: f64,
    /// Not assigned by cell_init_ht or cell_init_a.
    pub perd: Option<[i32; 3]>,
}

pub(super) fn elements(mut f: impl FnMut(usize, usize) -> f64) -> Matrix {
    std::array::from_fn(|j| std::array::from_fn(|i| f(i, j)))
}
pub fn get_volume(hmat: Matrix) -> f64 {
    utility_det3(&transpose(hmat))
}

fn gethinv(a: Matrix) -> Result<(Matrix, Matrix, f64)> {
    let omega = get_volume(a);
    if omega.abs() < 1.0e-10 {
        return Err(QeError {
            routine: " invmat ",
            message: " singular matrix ",
            code: 1,
        }
        .into());
    }
    let m1 = inverse3(a)?;
    Ok((m1, transpose(m1), omega))
}

pub fn cell_init_ht(what: u8, hval: Matrix) -> Result<boxdimensions> {
    let (a, hmat) = if what.eq_ignore_ascii_case(&b't') {
        (hval, transpose(hval))
    } else {
        (transpose(hval), hval)
    };
    let (m1, hinv, omega) = gethinv(a)?;
    let g = matmul(a, hmat);
    let zero = [[0.; 3]; 3];
    Ok(boxdimensions {
        a,
        m1,
        omega,
        g,
        gvel: zero,
        pail: zero,
        paiu: zero,
        hmat,
        hvel: zero,
        hinv,
        deth: omega,
        perd: None,
    })
}
pub fn cell_init_a(alat: f64, at: Matrix) -> Result<boxdimensions> {
    cell_init_ht(b'h', at.map(|v| v.map(|x| x * alat)))
}

pub fn get_cell_param(cell: &boxdimensions) -> (Vector, Vector) {
    let h = cell.hmat;
    let cell = h.map(|v| dot(v, v).sqrt());
    let ang = [(0, 1), (0, 2), (1, 2)].map(|(j, k)| (dot(h[j], h[k]) / (cell[j] * cell[k])).acos());
    (cell, ang)
}

pub fn set_h_ainv(alat: f64, at: Matrix, bg: Matrix) -> (Matrix, Matrix) {
    (
        at.map(|v| v.map(|x| x * alat)),
        transpose(bg).map(|v| v.map(|x| x / alat)),
    )
}

pub fn pbc(vect: Vector, at: Matrix, bg: Matrix, alat: f64) -> Vector {
    let scaled = bg.map(|v| dot(vect, v) / alat);
    cartesian(&at, scaled.map(|x| x - x.round())).map(|x| x * alat)
}

// Preserve the zero-initialized, three-term reduction in these coordinate
// transforms. Direct and inverse transforms differ only in their matrix.
fn mapped(point: Vector, h: &Matrix) -> Vector {
    std::array::from_fn(|i| (0..3).fold(0., |sum, j| sum + point[j] * h[j][i]))
}
fn mapped_many(points: &[Vector], h: &Matrix) -> Vec<Vector> {
    points.iter().map(|&point| mapped(point, h)).collect()
}

crate::precision::precision_entries! {
    pub fn r_to_s1b(r:Vector,hinv:&Matrix) -> Vector { mapped }
    pub fn s_to_r1b(s:Vector,h:&Matrix) -> Vector { mapped }
    pub fn r_to_s3(r:&[Vector],hinv:&Matrix) -> Vec<Vector> { mapped_many }
    pub fn s_to_r3(s:&[Vector],h:&Matrix) -> Vec<Vector> { mapped_many }
}

pub fn r_to_s1(r: Vector, cell: &boxdimensions) -> Vector {
    r_to_s1b(r, &cell.hinv)
}

pub fn s_to_r1(s: Vector, cell: &boxdimensions) -> Vector {
    s_to_r1b(s, &cell.hmat)
}

fn trace_mean(fcell: &Matrix) -> f64 {
    (fcell[0][0] + fcell[1][1] + fcell[2][2]) / 3.
}

#[allow(non_snake_case, reason = "QE optional mass argument")]
pub fn cell_force(
    ainv: &Matrix,
    stress: &Matrix,
    omega: f64,
    press: f64,
    wmassIN: Option<f64>,
    isotropic: bool,
) -> Result<Matrix> {
    let wmass = wmassIN.unwrap_or(1.);
    if wmass < eps8 {
        return Err(QeError {
            routine: " movecell ",
            message: " cell mass is less than 0 ! ",
            code: 1,
        }
        .into());
    }
    let mut fcell = elements(|i, j| {
        let force = dot(ainv.map(|c| c[j]), stress.map(|c| c[i]));
        omega * (force - ainv[i][j] * press) / wmass
    });
    if isotropic {
        let fiso = trace_mean(&fcell);
        for (j, c) in fcell.iter_mut().enumerate() {
            c[j] = fiso;
        }
    }
    Ok(fcell)
}

/// Ionic and cell Verlet steps use the same friction coefficients.
pub(super) fn verlet_coefficients(delt: f64, friction: f64) -> [f64; 3] {
    let verl1 = 2. / (1. + friction);
    [verl1, 1. - verl1, delt * delt / (1. + friction)]
}

pub struct CellStep<'a> {
    pub h: &'a Matrix,
    pub delt: f64,
    pub iforceh: &'a Flags,
    pub fcell: &'a Matrix,
    pub isotropic: bool,
}
impl CellStep<'_> {
    fn active_force(&self) -> Matrix {
        if self.isotropic {
            [[trace_mean(self.fcell); 3]; 3]
        } else {
            *self.fcell
        }
    }
    pub fn cell_hmove(&self) -> Matrix {
        let fac = 0.5 * self.delt * self.delt;
        elements(|i, j| self.h[j][i] + fac * f64::from(self.iforceh[j][i]) * self.fcell[j][i])
    }
    fn cell_steepest(&self) -> Matrix {
        let dt2 = self.delt * self.delt;
        let active = self.active_force();
        elements(|i, j| self.h[j][i] + dt2 * active[j][i] * f64::from(self.iforceh[j][i]))
    }
    fn cell_verlet(&self, hold: &Matrix, frich: f64, hnos: Option<Matrix>) -> Matrix {
        let [verl1, verl2, verl3] =
            verlet_coefficients(self.delt, if hnos.is_some() { 0. } else { frich });
        let active = self.active_force();
        let htmp = hnos.unwrap_or([[0.; 3]; 3]);
        elements(|i, j| {
            let v1 = (verl1 - 1.) * self.h[j][i];
            let v2 = verl2 * hold[j][i];
            let v3 = verl3 * (active[j][i] - htmp[j][i]);
            self.h[j][i] + (v1 + v2 + v3) * f64::from(self.iforceh[j][i])
        })
    }
    pub fn cell_move(
        &self,
        hold: &Matrix,
        frich: f64,
        vnhh: Option<&Matrix>,
        velh: &Matrix,
        tsdc: bool,
    ) -> Matrix {
        if tsdc {
            self.cell_steepest()
        } else {
            let hnos = vnhh.map(|v| elements(|i, j| v[j][i] * velh[j][i]));
            self.cell_verlet(hold, frich, hnos)
        }
    }
}

pub fn cell_gamma(ainv: Matrix, h: Matrix, velh: Matrix) -> Matrix {
    let gm1 = matmul(ainv, transpose(ainv));
    let a = matmul(transpose(velh), h);
    let b = matmul(transpose(h), velh);
    matmul(gm1, elements(|i, j| a[j][i] + b[j][i]))
}

pub fn cell_update_vel(
    htp: &mut boxdimensions,
    ht0: &mut boxdimensions,
    htm: &boxdimensions,
    delt: f64,
) -> Matrix {
    let change =
        |new: &Matrix, old: &Matrix| elements(|i, j| (new[j][i] - old[j][i]) / (2. * delt));
    ht0.hvel = change(&htp.hmat, &htm.hmat);
    htp.gvel = change(&htp.g, &htm.g);
    ht0.hvel
}

pub fn cell_kinene(wmass: f64, velh: &Matrix) -> (f64, Matrix) {
    let mut ekinh = 0.;
    let temphh = elements(|i, j| {
        let v = velh[j][i];
        ekinh += 0.5 * wmass * v * v;
        wmass * v * v / K_BOLTZMANN_AU
    });
    (ekinh, temphh)
}
