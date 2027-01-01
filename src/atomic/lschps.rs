//! QE 7.6 atomic/src/lschps.f90, Copyright (C) 2004-2010 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//! Restored the scaling of cf before matching in lschps, 2027-01-01.
//!
//! The scalar-relativistic radial equation. The point i of the original has
//! the index i-1, also in the arguments nin and j. What lschps and
//! lschps_meta have in common is written once: Equation, Bounds, fss_gamma
//! and the iterations in converge_e. The function estimatealpha, which
//! nothing calls, is not included.

use super::int_0_inf_dr::int_0_inf_dr;
use super::ld1inc::points;
use crate::diagnostics::Stop;
use crate::fortran::stream::Result;
use crate::precision::square;
use crate::upf::radial_grids::radial_grid_type;

/// The equation for u in the potential v with the angular momentum l, and
/// sls = l*(l+1). Its coefficients belong to one energy. The derivatives up
/// and upp of u are those with respect to log(r), multiplied by al.
struct Equation<'a> {
    al: f64,
    r: &'a [f64],
    v: &'a [f64],
    sls: f64,
    /// coefficient array for u in differential eq.
    cf: Vec<f64>,
    /// relativistic coefficient array for u
    fr: Vec<f64>,
    /// relativistic coefficient array for up
    frp: Vec<f64>,
    up: Vec<f64>,
    upp: Vec<f64>,
}

impl<'a> Equation<'a> {
    fn new(al: f64, r: &'a [f64], v: &'a [f64], l: i32) -> Self {
        let zeros = || vec![0.0; r.len()];
        Self {
            al,
            r,
            v,
            sls: f64::from(l * (l + 1)),
            cf: zeros(),
            fr: zeros(),
            frp: zeros(),
            up: zeros(),
            upp: zeros(),
        }
    }

    /// lschps uses the same cf for matching and integration. lschps_meta
    /// first matches with an unscaled cf and then replaces it for integration.
    fn set_cf<V: Version>(&mut self, e: f64) {
        let als = square(self.al);
        for i in 0..self.r.len() {
            let cf = self.sls + (self.v[i] - e) * square(self.r[i]);
            self.cf[i] = if V::SCALE_MATCHING_CF { als * cf } else { cf };
        }
    }

    /// The classical turning point for matching.
    fn turning_point(&self) -> Option<usize> {
        (1..self.cf.len())
            .rev()
            .find(|&i| self.cf[i - 1] <= 0.0 && self.cf[i] > 0.0)
    }

    fn set_upp(&mut self, i: usize, u: &[f64]) {
        self.upp[i] = d2u(
            self.al,
            self.cf[i],
            self.fr[i],
            self.frp[i],
            u[i],
            self.up[i],
        );
    }

    /// outward integration using predictor once, corrector twice. The result
    /// is the number of nodes.
    fn adams_outward(&mut self, mch: usize, u: &mut [f64]) -> i32 {
        let mut node = 0;
        for i in 3..mch {
            u[i + 1] = u[i] + aeo(&self.up, i);
            self.up[i + 1] = self.up[i] + aeo(&self.upp, i);
            for _ in 0..2 {
                self.set_upp(i + 1, u);
                self.up[i + 1] = self.up[i] + aio(&self.upp, i);
                u[i + 1] = u[i] + aio(&self.up, i);
            }
            if u[i + 1] * u[i] <= 0.0 {
                node += 1;
            }
        }
        node
    }

    /// The last point nin for the inward integration, at 10*classical
    /// turning point.
    fn last_point(&self, mch: usize) -> usize {
        let mmax = self.r.len();
        let nin = ((mch + 1) as f64 + 2.3 / self.al) as usize - 1;
        if nin + 5 > mmax { mmax - 5 } else { nin }
    }

    /// inward integration from nin to mch, which starts with a simple
    /// exponential. The result is upin.
    fn adams_inward(&mut self, xkap: f64, nin: usize, mch: usize, uout: f64, u: &mut [f64]) -> f64 {
        let (al, r) = (self.al, self.r);
        for i in nin..=nin + 4 {
            u[i] = (-xkap * (r[i] - r[nin])).exp();
            self.up[i] = -r[i] * al * xkap * u[i];
            self.set_upp(i, u);
        }
        //
        // integrate inward
        //
        for i in (mch + 1..=nin).rev() {
            u[i - 1] = u[i] + aei(&self.up, i);
            self.up[i - 1] = self.up[i] + aei(&self.upp, i);
            for _ in 0..2 {
                self.set_upp(i - 1, u);
                self.up[i - 1] = self.up[i] + aii(&self.upp, i);
                u[i - 1] = u[i] + aii(&self.up, i);
            }
        }
        //
        // scale outside wf for continuity
        //
        let sc = uout / u[mch];
        for i in mch..=nin {
            self.up[i] = sc * self.up[i];
            u[i] = sc * u[i];
        }
        self.up[mch]
    }
}

/// The bounds of the energy, which the iterations narrow.
struct Bounds {
    emin: f64,
    emax: f64,
}

impl Bounds {
    /// Estimated bounds for e, which moves between them for a bound state.
    /// They have no meaning for a fixed energy.
    fn new(mode: i32, sls: f64, e: &mut f64, v: &[f64], r: &[f64]) -> Self {
        let (mut emin, mut emax) = (0.0_f64, 0.0);
        if mode == 1 || mode == 2 {
            let mmax = r.len();
            emax = v[mmax - 1] + sls / square(r[mmax - 1]);
            for i in 0..mmax {
                emin = emin.min(v[i] + sls / square(r[i]));
            }
            if *e > emax {
                *e = 1.25 * emax;
            }
            if *e < emin {
                *e = 0.75 * emin;
            }
            if *e > emax {
                *e = 0.5 * (emax + emin);
            }
        } else if mode == 4 {
            emax = *e + 10.0;
            emin = *e - 10.0;
        }
        Self { emin, emax }
    }

    /// The next energy after the shift de from perturbation theory.
    fn shift(&mut self, de: f64, e: &mut f64) {
        if de > 0.0 {
            self.emin = *e;
        } else {
            self.emax = *e;
        }
        *e += de;
        if *e > self.emax || *e < self.emin {
            *e = 0.5 * (self.emax + self.emin);
        }
    }

    /// The next energy after a function with too few or too many nodes.
    fn bisect(&mut self, too_few: bool, e: &mut f64) {
        if too_few {
            self.emin = *e;
        } else {
            self.emax = *e;
        }
        *e = 0.5 * (self.emin + self.emax);
    }
}

/// The square fss of the fine structure constant, or `absent` without
/// relativistic terms, and gamma: u(r)=r^gamma is the asymptotic behavior of
/// u(r) for r->0.
fn fss_gamma(mode: i32, z: f64, l: i32, cau_fact: f64, absent: f64) -> (f64, f64) {
    if mode != 1 && mode != 3 {
        // non-relativistic calculation
        return (absent, f64::from(l + 1));
    }
    // relativistic calculation
    let fss = square(1.0 / cau_fact);
    let gamma = if l == 0 {
        (1.0 - fss * square(z)).sqrt()
    } else {
        let root = |l: i32| f64::from(l) * (f64::from(l * l) - fss * square(z)).sqrt();
        (root(l) + root(l + 1)) / f64::from(2 * l + 1)
    };
    (fss, gamma)
}

/// The parts of the calculation that lschps and lschps_meta do differently.
trait Version {
    const SCALE_MATCHING_CF: bool;

    /// The coefficients cf, fr and frp at the point i for the energy e.
    fn coefficients(&self, e: f64, i: usize, equation: &Equation<'_>) -> [f64; 3];

    /// The values of u and up at the first four points from a series.
    fn series(&self, equation: &Equation<'_>) -> [[f64; 2]; 4];

    /// The decay of the exponential from which the inward integration starts.
    fn xkap(&self, e: f64, nin: usize, equation: &Equation<'_>) -> f64;

    /// The normalization sum without its last three points.
    fn norm(&self, nin: usize, equation: &Equation<'_>, u: &[f64]) -> Result<f64>;
}

/// The iterations for the energy and the wavefunction. The modes, the other
/// arguments and the result are those of lschps.
fn converge_e<V: Version>(
    mode: i32,
    eps: f64,
    version: &V,
    mut equation: Equation<'_>,
    nin: &mut usize,
    n: i32,
    l: i32,
    e: &mut f64,
    u: &mut [f64],
) -> Result<i32> {
    const maxter: i32 = 60;
    let uld = 0.0;
    let find_e = mode == 1 || mode == 2;
    let fixed_e = mode == 3 || mode == 5;
    let (al, r) = (equation.al, equation.r);
    let mut bounds = Bounds::new(mode, equation.sls, e, equation.v, r);
    //
    //     starting of loop on energy for bound state
    //
    for _ in 1..=maxter {
        //
        // find classical turning point for matching
        //
        equation.set_cf::<V>(*e);
        let mch = if find_e {
            let Some(mch) = equation.turning_point() else {
                *e = 0.0;
                u.fill(0.0);
                return Ok(1);
            };
            mch
        } else {
            *nin
        };
        for i in 0..r.len() {
            [equation.cf[i], equation.fr[i], equation.frp[i]] =
                version.coefficients(*e, i, &equation);
        }
        //
        // start wavefunction with series
        //
        for (i, [value, slope]) in version.series(&equation).into_iter().enumerate() {
            u[i] = value;
            equation.up[i] = slope;
            equation.set_upp(i, u);
        }
        let node = equation.adams_outward(mch, u);
        //
        let mut uout = u[mch];
        let mut upout = equation.up[mch];
        //
        if node - n + l + 1 == 0 || fixed_e {
            //
            let mut upin = if find_e {
                //
                // good number of nodes: start inward integration
                // at 10*classical turning point with simple exponential
                //
                *nin = equation.last_point(mch);
                let xkap = version.xkap(*e, *nin, &equation);
                equation.adams_inward(xkap, *nin, mch, uout, u)
            } else {
                //
                // this is used only in fixed-logarithmic-derivative calculation
                //
                uld * uout
            };
            let nin = *nin;
            //
            // perform normalization sum
            //
            let mut sn = version.norm(nin, &equation, u)?;
            sn += al
                * (23.0 * r[nin - 2] * square(u[nin - 2])
                    + 28.0 * r[nin - 1] * square(u[nin - 1])
                    + 9.0 * r[nin] * square(u[nin]))
                / 24.0;
            //
            // normalize u
            //
            let cn = 1.0 / sn.sqrt();
            uout *= cn;
            upout *= cn;
            upin *= cn;
            for u in &mut u[..=nin] {
                *u *= cn;
            }
            u[nin + 1..].fill(0.0);
            //
            // exit for fixed-energy calculation
            //
            if fixed_e {
                return Ok(0);
            }
            //
            // perturbation theory for energy shift
            let de = uout * (upout - upin) / (al * r[mch]);
            //
            // convergence test and possible exit
            //
            if de.abs() < e.abs().max(0.2) * eps {
                return Ok(0);
            }
            bounds.shift(de, e);
        } else {
            bounds.bisect(node - n + l + 1 < 0, e);
        }
        //
        // loop back to converge e
        //
    }
    u.fill(0.0);
    Ok(1)
}

/// The equation of lschps with the derivative dv of the potential.
struct Pauli {
    fss: f64,
    gamma: f64,
    dv: Vec<f64>,
}

impl Version for Pauli {
    const SCALE_MATCHING_CF: bool = true;

    fn coefficients(&self, e: f64, i: usize, equation: &Equation<'_>) -> [f64; 3] {
        let (al, fss, dv) = (equation.al, self.fss, self.dv[i]);
        let (r, v, als) = (equation.r[i], equation.v[i], square(al));
        let mass = 1.0 + 0.25 * fss * (e - v);
        [
            equation.cf[i],
            als * square(r) * 0.25 * (-fss * square(v - e) + fss * dv / (r * mass)),
            -al * r * 0.25 * fss * dv / mass,
        ]
    }

    fn series(&self, equation: &Equation<'_>) -> [[f64; 2]; 4] {
        std::array::from_fn(|i| {
            let u = equation.r[i].powf(self.gamma);
            [u, equation.al * self.gamma * u]
        })
    }

    fn xkap(&self, e: f64, nin: usize, equation: &Equation<'_>) -> f64 {
        (equation.sls / square(equation.r[nin]) + 2.0 * (equation.v[nin] - e)).sqrt()
    }

    fn norm(&self, nin: usize, equation: &Equation<'_>, u: &[f64]) -> Result<f64> {
        let (al, r, gamma) = (equation.al, equation.r, self.gamma);
        let ro = r[0] * (-0.5 * al).exp();
        let mut sn = ro.powf(2.0 * gamma + 1.0) / (2.0 * gamma + 1.0);
        for i in 0..=nin - 3 {
            sn += al * r[i] * square(u[i]);
        }
        Ok(sn)
    }
}

/// Integrates radial pauli-type scalar-relativistic equation on a
/// logarithmic grid. Modified routine to be used in finding norm-conserving
/// pseudopotential.
///
/// - mode = 1 find energy and wavefunction of bound states,
///   scalar-relativistic (all-electron)
/// - mode = 2 find energy and wavefunction of bound state,
///   nonrelativistic (pseudopotentials)
/// - mode = 3 fixed-energy calculation, for logarithmic derivatives
/// - mode = 4 find energy which produces a specified logarithmic
///   derivative (nonrelativistic, pseudopotentials)
/// - mode = 5 is for pseudopotential to produce wavefunction beyond
///   radius used for pseudopotential construction
///
/// z is the atomic number. The eigenvalue is considered converged if its
/// correction is smaller than eps times its magnitude. n and l are the main
/// and angular quantum numbers, e the starting estimate of the energy
/// (mode=1,2) or the fixed energy, and v the self-consistent potential. nin
/// is the last point of the integration, on input for the modes 3, 4 and 5.
/// The function u is the radial part multiplied by r. The result is nstop: 0
/// if regular termination, 1 otherwise.
pub fn lschps(
    mode: i32,
    z: f64,
    eps: f64,
    grid: &radial_grid_type,
    nin: &mut usize,
    n: i32,
    l: i32,
    e: &mut f64,
    v: &[f64],
    u: &mut [f64],
    cau_fact: f64,
) -> Result<i32> {
    let grid = points(grid)?;
    let (al, mmax) = (grid.dx, grid.mesh);
    let (fss, gamma) = fss_gamma(mode, z, l, cau_fact, 1.0e-20);
    //
    // calculate dv/dr for darwin correction
    //
    let mut dv = vec![0.0; mmax];
    derV(mmax, al, &grid.r, v, &mut dv);
    let equation = Equation::new(al, &grid.r, v, l);
    let version = Pauli { fss, gamma, dv };
    converge_e(mode, eps, &version, equation, nin, n, l, e, &mut u[..mmax])
}

/// The equation of lschps_meta with the meta-GGA potential vtau and the
/// derivatives dv and dvtau of both potentials.
struct MetaPauli<'a> {
    fss: f64,
    gamma: f64,
    z: f64,
    l: i32,
    grid: &'a radial_grid_type,
    vtau: &'a [f64],
    dv: Vec<f64>,
    dvtau: Vec<f64>,
}

impl Version for MetaPauli<'_> {
    const SCALE_MATCHING_CF: bool = false;

    fn coefficients(&self, e: f64, i: usize, equation: &Equation<'_>) -> [f64; 3] {
        let mvt = 1.0 / (1.0 + 0.5 * self.vtau[i]);
        let (r, v, dvtau) = (equation.r[i], equation.v[i], self.dvtau[i]);
        let mm = 1.0 + 0.25 * self.fss * (e - v);
        let fac1 = r * self.fss * 0.25 * self.dv[i] * mvt / mm;
        let (al, als) = (equation.al, square(equation.al));
        [
            als * (equation.sls + mvt * (mm * (v - e) * square(r) + r * 0.5 * dvtau)),
            als * fac1,
            -al * (0.5 * mvt * r * dvtau + fac1),
        ]
    }

    fn series(&self, equation: &Equation<'_>) -> [[f64; 2]; 4] {
        let (z, r, vtau) = (self.z, equation.r, self.vtau);
        let l1 = f64::from(self.l) + 1.0;
        let mut fac1 = 1.0 + 0.5 * vtau[0];
        let mut alpha = -z / l1 / fac1 * r[0];
        let fact2 = -f64::from(self.l) / (2.0 * l1);
        let mut first = [[0.0; 2]; 4];
        for i in 0..4 {
            let u = r[i].powf(self.gamma) * alpha.exp() * (1.0 + 0.5 * vtau[i]).powf(fact2);
            let up = equation.al * (self.gamma + (fact2 - z / l1) * r[i] / fac1) * u;
            first[i] = [u, up];
            fac1 = 1.0 + 0.5 * vtau[i + 1];
            alpha -= z / l1 / fac1 * (r[i + 1] - r[i]);
        }
        first
    }

    fn xkap(&self, e: f64, nin: usize, equation: &Equation<'_>) -> f64 {
        let (r, v) = (equation.r[nin], equation.v[nin]);
        let (vtau, dvtau) = (self.vtau[nin], self.dvtau[nin]);
        let mm = 1.0 + 0.25 * self.fss * (e - v);
        let fac1 = 0.5 * dvtau / (1.0 + mm * 0.5 * vtau);
        let fact2 = 0.5 * dvtau / r;
        let alpha = 1.0 + mm * 0.5 * vtau;
        let sls = equation.sls;
        let xkap = (square(fac1) + 4.0 * (sls / square(r) + (v - e + fact2) / alpha)).sqrt();
        (-fac1 + xkap) / 2.0
    }

    fn norm(&self, nin: usize, _: &Equation<'_>, u: &[f64]) -> Result<f64> {
        //
        // integral over dr (includes series expansion for r->0) ...
        // assumes u(r)=r^(l+1) behaviour at the origin. The number of
        // the points up to nin-3 is nin-2.
        //
        let upp: Vec<_> = u[..=nin].iter().map(|&u| square(u)).collect();
        int_0_inf_dr(&upp, self.grid, nin - 2, 2 * self.l + 2)
    }
}

/// Meta-GGA version of lschps with the potentials v and vtau, where vtau is
/// the meta-GGA potential.
pub fn lschps_meta(
    mode: i32,
    z: f64,
    eps: f64,
    grid: &radial_grid_type,
    nin: &mut usize,
    n: i32,
    l: i32,
    e: &mut f64,
    (v, vtau): (&[f64], &[f64]),
    u: &mut [f64],
    cau_fact: f64,
) -> Result<i32> {
    if !(1..=5).contains(&mode) {
        return Err(Stop("lschps: wrong mode").into());
    }
    let radial = points(grid)?;
    let (al, mmax, r) = (radial.dx, radial.mesh, &*radial.r);
    let (fss, gamma) = fss_gamma(mode, z, l, cau_fact, 0.0);
    //
    // calculate dv = dv/dr for darwin correction
    // calculate dvtau = d tau / dr
    //
    let (mut dv, mut dvtau) = (vec![0.0; mmax], vec![0.0; mmax]);
    derV(mmax, al, r, v, &mut dv);
    derV(mmax, al, r, vtau, &mut dvtau);
    let version = MetaPauli {
        fss,
        gamma,
        z,
        l,
        grid,
        vtau,
        dv,
        dvtau,
    };
    let (equation, u) = (Equation::new(al, r, v, l), &mut u[..mmax]);
    converge_e(mode, eps, &version, equation, nin, n, l, e, u)
}

/// second derivative from radial KS equation
pub fn d2u(al: f64, cf: f64, fr: f64, frp: f64, u: f64, up: f64) -> f64 {
    (al + frp) * up + (cf + fr) * u
}

pub fn aei(y: &[f64], j: usize) -> f64 {
    -4.16666666667e-2 * (55.0 * y[j] - 59.0 * y[j + 1] + 37.0 * y[j + 2] - 9.0 * y[j + 3])
}

// adams extrapolation and interpolation formulas for
// outward and inward integration, abramowitz and stegun, p. 896
pub fn aeo(y: &[f64], j: usize) -> f64 {
    4.16666666667e-2 * (55.0 * y[j] - 59.0 * y[j - 1] + 37.0 * y[j - 2] - 9.0 * y[j - 3])
}

pub fn aii(y: &[f64], j: usize) -> f64 {
    -4.16666666667e-2 * (9.0 * y[j - 1] + 19.0 * y[j] - 5.0 * y[j + 1] + y[j + 2])
}

pub fn aio(y: &[f64], j: usize) -> f64 {
    4.16666666667e-2 * (9.0 * y[j + 1] + 19.0 * y[j] - 5.0 * y[j - 1] + y[j - 2])
}

/// dv = dv/dr
pub fn derV(mmax: usize, al: f64, r: &[f64], v: &[f64], dv: &mut [f64]) {
    for i in 0..mmax {
        let (sum, factor) = five_points(&v[..mmax], i);
        dv[i] = sum / (factor * al * r[i]);
    }
}

/// The sum for the derivative of v with respect to the index at the point i,
/// and its denominator. grad_log has the same formula in the original.
pub(super) fn five_points(v: &[f64], i: usize) -> (f64, f64) {
    let mmax = v.len();
    if i == 0 {
        let sum = -50.0 * v[0] + 96.0 * v[1] - 72.0 * v[2] + 32.0 * v[3] - 6.0 * v[4];
        (sum, 24.0)
    } else if i == 1 {
        let sum = -6.0 * v[0] - 20.0 * v[1] + 36.0 * v[2] - 12.0 * v[3] + 2.0 * v[4];
        (sum, 24.0)
    } else if i < mmax - 2 {
        let sum = 2.0 * v[i - 2] - 16.0 * v[i - 1] + 16.0 * v[i + 1] - 2.0 * v[i + 2];
        (sum, 24.0)
    } else if i == mmax - 2 {
        let sum = 3.0 * v[i + 1] + 10.0 * v[i] - 18.0 * v[i - 1] + 6.0 * v[i - 2] - v[i - 3];
        (sum, 12.0)
    } else {
        let sum =
            25.0 * v[i] - 48.0 * v[i - 1] + 36.0 * v[i - 2] - 16.0 * v[i - 3] + 3.0 * v[i - 4];
        (sum, 12.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomic::ld1inc::tests::nucleus;

    #[test]
    fn only_lschps_scales_cf_before_matching() {
        // At r = 1 the smallest positive value rounds to zero when
        // multiplied by log(2)**2, which is less than one half.
        let r = [0.5, 1.0, 2.0];
        let v = [-4.0, f64::from_bits(1), 0.25];
        let mut equation = Equation::new(std::f64::consts::LN_2, &r, &v, 0);
        equation.set_cf::<Pauli>(0.0);
        assert_eq!(equation.turning_point(), Some(2));
        equation.set_cf::<MetaPauli<'_>>(0.0);
        assert_eq!(equation.turning_point(), Some(1));
    }

    /// The energy and the norm of a bound state of the charge z.
    fn bound_state(meta: bool, mode: i32, z: f64, n: i32, l: i32) -> (f64, f64) {
        const cau_fact: f64 = 137.0;
        let (grid, v) = nucleus(z);
        let mesh = v.len();
        let vtau = vec![0.0; mesh];
        let (mut e, mut nin, mut u) = (-square(z / f64::from(n)) * 0.9, 0, vec![0.0; mesh]);
        let nstop = if meta {
            let potentials = (&*v, &*vtau);
            lschps_meta(
                mode, z, 1.0e-10, &grid, &mut nin, n, l, &mut e, potentials, &mut u, cau_fact,
            )
        } else {
            lschps(
                mode, z, 1.0e-10, &grid, &mut nin, n, l, &mut e, &v, &mut u, cau_fact,
            )
        };
        assert_eq!(nstop.unwrap(), 0);
        let square: Vec<_> = u.iter().map(|u| u * u).collect();
        (e, int_0_inf_dr(&square, &grid, mesh, 2 * l + 2).unwrap())
    }

    #[test]
    fn the_coulomb_levels_follow_from_the_two_equations() {
        // lschps neglects z*r(1) = 9e-4 in the first points, which enters the
        // energy in the second order. lschps_meta includes this term.
        for (meta, tolerance) in [(false, 1.0e-5), (true, 1.0e-7)] {
            // The nonrelativistic levels are -z**2 / n**2.
            for (z, n, l) in [(1.0, 1, 0), (2.0, 2, 1), (3.0, 3, 0)] {
                let (e, norm) = bound_state(meta, 2, z, n, l);
                let exact = -square(z / f64::from(n));
                assert!((e / exact - 1.0).abs() < tolerance, "{e} {exact}");
                assert!((norm - 1.0).abs() < 1.0e-6);
            }
            // Without spin-orbit coupling the 1s level is that of Dirac.
            let (e, _) = bound_state(meta, 1, 20.0, 1, 0);
            let c = 137.0_f64;
            let exact = 2.0 * c * c * ((1.0 - square(20.0 / c)).sqrt() - 1.0);
            assert!((e / exact - 1.0).abs() < tolerance, "{e} {exact}");
        }
    }

    #[test]
    fn the_differences_are_exact_for_low_powers_of_the_index() {
        // The formulas of Adams integrate and derV differentiates cubic
        // polynomials of the index exactly.
        let y: Vec<_> = (0..12).map(|i| f64::from(i).powi(3)).collect();
        let integral = |a: f64, b: f64| (b.powi(4) - a.powi(4)) / 4.0;
        for (sum, exact) in [
            (aeo(&y, 5), integral(5.0, 6.0)),
            (aio(&y, 5), integral(5.0, 6.0)),
            (aei(&y, 5), integral(5.0, 4.0)),
            (aii(&y, 5), integral(5.0, 4.0)),
        ] {
            // The factor 1/24 has twelve digits.
            assert!((sum / exact - 1.0).abs() < 1.0e-11, "{sum} {exact}");
        }
        let (r, mut dv) = (vec![1.0; 12], vec![0.0; 12]);
        derV(12, 1.0, &r, &y, &mut dv);
        for (i, dv) in (0..).zip(dv) {
            assert!((dv - 3.0 * square(f64::from(i))).abs() < 1.0e-10);
        }
    }
}
