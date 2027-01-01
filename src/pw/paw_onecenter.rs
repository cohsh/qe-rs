//! QE 7.6 PW/src/paw_onecenter.f90, Copyright (C) 2007-2010 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One-center potential, energy and linear response of the PAW method for
//! collinear spin. Densities and potentials are expanded in real spherical
//! harmonics up to lmax_rho. The functional is evaluated along directions,
//! whose data belong to `paw_radial_integrator`. Arrays F_lm have the
//! dimensions (mesh,l**2,nspin) and arrays F_rad (mesh,nx,nspin).
//!
//! One process treats all atoms and directions. Terms that depend only on a
//! pair of projectors or only on the ground state are computed once, where
//! the original repeats them for every spin or perturbation. Noncollinear
//! magnetization with the small component of the partial waves, meta-GGA
//! functionals and exact exchange are refused.

#![allow(non_snake_case, reason = "Keep the original names")]

use super::addusdens::pairs;
use super::compute_becsum::Becsum;
use super::electrons::Result;
use super::fft_scalar_FFTW::storage;
use super::nonlocal::{AtomicProjectors, ProjectorError, dimension};
use super::paw_variables::{Paw, PawAtoms, paw_info, paw_radial_integrator, radial_grad_style};
use super::uspp::ClebschGordan;
use crate::blas::{DAXPY, DGEMM};
use crate::cell::dot;
use crate::constants::{e2, eps12, eps24, fpi, pi};
use crate::fortran::{Complex64, FArray, FPointer, extent};
use crate::upf::quadrature::simpson;
use crate::upf::radial_gradients::radial_gradient;
use crate::upf::radial_grids::{hartree, radial_grid_type};
use crate::upf::upf_to_internal::{array, need};
use crate::xc::dft_setting_params::DftSettingParams;
use crate::xc::wrapper_d_gga::dgcxc;
use crate::xc::wrapper_d_lda::dmxc;
use crate::xc::wrapper_gga::xc_gcx;
use crate::xc::wrapper_lda::xc;

/// One-center contributions to the Hamiltonian and to the energy.
#[derive(Clone, Debug)]
pub struct PawPotential {
    /// The coefficients D1-~D1 of the Hartree and xc potentials.
    pub d: Becsum,
    /// All-electron minus pseudized energy of all atoms.
    pub energy: f64,
    /// The contribution of each atom, first the Hartree and then the xc
    /// energy, each with the all-electron and the pseudized term.
    pub e_cmp: Vec<[[f64; 2]; 2]>,
}

/// The radial mesh of one species.
struct RadialMesh {
    mesh: i32,
    r: Vec<f64>,
    r2: Vec<f64>,
    rab: Vec<f64>,
    rm2: Vec<f64>,
    rm3: Vec<f64>,
}

impl RadialMesh {
    fn new(grid: &radial_grid_type) -> Result<Self> {
        let mesh = need(grid.mesh, "mesh")?;
        let copy = |values: &FPointer<f64, 1>| -> Result<Vec<f64>> {
            let values = values.borrow()?;
            Ok(column::<1>(&values, [1], extent(mesh))?.to_vec())
        };
        Ok(Self {
            mesh,
            r: copy(&grid.r)?,
            r2: copy(&grid.r2)?,
            rab: copy(&grid.rab)?,
            rm2: copy(&grid.rm2)?,
            rm3: copy(&grid.rm3)?,
        })
    }
}

/// One PAW atom with everything that its terms need.
struct OneCenter<'a> {
    i: paw_info,
    /// Number of harmonics of the density, l**2.
    l2: usize,
    kkbeta: i32,
    atom: &'a AtomicProjectors,
    aa: &'a ClebschGordan,
    rad: &'a paw_radial_integrator,
    g: RadialMesh,
}

/// The partial waves and the core density of the all-electron or of the
/// pseudized terms. Only the latter have augmentation functions.
struct Waves<'a> {
    pfunc: &'a FArray<f64, 3>,
    aug: Option<&'a FArray<f64, 3>>,
    rho_core: &'a [f64],
    /// Sign of the terms, +1 for the all-electron and -1 for the pseudized.
    sgn: f64,
}

/// What the change of the xc potential takes from the ground state.
struct XcKernel {
    /// dmuxc(mesh*nx,nspin,nspin)
    dmuxc: Vec<f64>,
    gradient: Option<GradientKernel>,
}

/// The part of the gradient correction, with matrices like dmuxc.
struct GradientKernel {
    grad: Vec<[f64; 3]>,
    /// Zero where the density or its gradient vanishes, one elsewhere.
    sign_v: Vec<f64>,
    dsvxc_rr: Vec<f64>,
    dsvxc_sr: Vec<f64>,
    dsvxc_ss: Vec<f64>,
    dsvxc_s: Vec<f64>,
}

/// The first m values along the radial mesh from the given element on.
fn column<const R: usize>(values: &FArray<f64, R>, first: [i32; R], m: usize) -> Result<&[f64]> {
    let start = values.offset(first)?;
    let defined = values.defined().get(start..start + m);
    if !defined.is_some_and(|flags| flags.iter().all(|&flag| flag)) {
        return Err("PAW: a radial function is shorter than the mesh".into());
    }
    Ok(&values.data()[start..start + m])
}

/// The momentum l of a harmonic, with the index lm counted from zero.
fn angular_momentum(lm: usize) -> i32 {
    (lm as f64).sqrt() as i32
}

impl Paw {
    /// The data of one atom, or nothing if it is not PAW.
    fn one_center<'a>(&'a self, atoms: PawAtoms<'a>, ia: usize) -> Result<Option<OneCenter<'a>>> {
        let nt = atoms.ityp[ia];
        if !atoms.tpawp(nt)? {
            return Ok(None);
        }
        let Some(Some(rad)) = self.rad.get(nt) else {
            return Err("PAW: the one-center integration is not initialized".into());
        };
        let atom = atoms.species[nt];
        let g = RadialMesh::new(&atom.rgrid)?;
        let i = paw_info {
            a: ia,
            t: nt,
            m: extent(g.mesh),
            l: extent(need(atom.upf.lmax_rho, "lmax_rho")? + 1),
        };
        Ok(Some(OneCenter {
            i,
            l2: i.l * i.l,
            kkbeta: need(atom.upf.kkbeta, "kkbeta")?,
            atom,
            aa: atoms.aa,
            rad,
            g,
        }))
    }

    /// The one-center potential and energy for the occupations becsum, which
    /// are rho%bec in the self-consistency.
    pub fn PAW_potential(
        &self,
        atoms: PawAtoms<'_>,
        dft: &DftSettingParams,
        becsum: &Becsum,
    ) -> Result<PawPotential> {
        atoms.check(dft)?;
        let nat = atoms.ityp.len();
        let mut d = Becsum::new(atoms.nhm(), nat, atoms.nspin);
        let mut energy_tot = 0.0;
        let mut e_cmp = vec![[[0.0; 2]; 2]; nat];
        for (ia, e_cmp) in e_cmp.iter_mut().enumerate() {
            let Some(center) = self.one_center(atoms, ia)? else {
                continue;
            };
            let [hartree_terms, xc_terms] = e_cmp;
            for (i_what, waves) in center.terms()?.iter().enumerate() {
                let sgn = waves.sgn;
                let rho_lm = center.PAW_rho_lm(&atoms.columns(becsum, ia)?, waves)?;
                let mut energy = 0.0;
                let v_lm = center.PAW_h_potential(&rho_lm, Some(&mut energy))?;
                energy_tot += sgn * energy;
                hartree_terms[i_what] = sgn * energy;
                let (mut savedv_lm, energy) =
                    center.PAW_xc_potential(dft, &rho_lm, waves.rho_core)?;
                energy_tot += sgn * energy;
                xc_terms[i_what] = sgn * energy;
                // The Hartree potential is the same for all spins.
                for (savedv_lm, v_lm) in savedv_lm.iter_mut().zip(v_lm.iter().cycle()) {
                    *savedv_lm += v_lm;
                }
                center.pair_integrals(waves, &savedv_lm, |nmb, _, is, integral| {
                    d.values[atoms.start(ia, is) + nmb] += sgn * integral;
                })?;
            }
        }
        Ok(PawPotential {
            d,
            energy: energy_tot,
            e_cmp,
        })
    }

    /// Scalar product of two sets of occupations, like rho_ddot of mix_rho.
    /// The original stops at the start of this function, asking to check
    /// that all processes of the image call it, and no routine calls it.
    /// With one process the condition is fulfilled.
    pub fn PAW_ddot(&self, atoms: PawAtoms<'_>, bec1: &Becsum, bec2: &Becsum) -> Result<f64> {
        atoms.check_spin()?;
        let mut ddot = 0.0;
        for ia in 0..atoms.ityp.len() {
            let Some(center) = self.one_center(atoms, ia)? else {
                continue;
            };
            // One integral for each harmonic of two functions.
            let integrals = |first: &[f64], second: &[f64]| -> Result<Vec<f64>> {
                let (m, kkbeta) = (center.i.m, center.kkbeta);
                let components = first.chunks_exact(m).zip(second.chunks_exact(m));
                components
                    .map(|(first, second)| center.product_integral(kkbeta, first, second))
                    .collect()
            };
            for waves in &center.terms()? {
                let i_sign = waves.sgn;
                let rho_lm_save = center.PAW_rho_lm(&atoms.columns(bec1, ia)?, waves)?;
                let v_lm = center.PAW_h_potential(&rho_lm_save, None)?;
                let rho_lm = center.PAW_rho_lm(&atoms.columns(bec2, ia)?, waves)?;
                for integral in integrals(&v_lm, &center.sum_spins(&rho_lm))? {
                    ddot += i_sign * integral * 0.5;
                }
                if atoms.nspin == 2 {
                    let first = magnetization(&rho_lm_save);
                    for integral in integrals(&first, &magnetization(&rho_lm))? {
                        ddot += i_sign * integral * 0.5 * e2 / pi;
                    }
                }
            }
        }
        Ok(ddot)
    }

    /// Change int3(nhm,nhm,nat,nspin,npe) of the coefficients D for npe
    /// changes dbecsum(nhm*(nhm+1)/2,nat,nspin,npe) of the occupations.
    pub fn PAW_dpotential(
        &self,
        atoms: PawAtoms<'_>,
        dft: &DftSettingParams,
        dbecsum: &[Complex64],
        becsum: &Becsum,
        npe: usize,
    ) -> Result<Vec<Complex64>> {
        const PARTS: [fn(Complex64) -> f64; 2] = [|z| z.re, |z| z.im];
        atoms.check(dft)?;
        let (nhm, nat, nspin) = (atoms.nhm(), atoms.ityp.len(), atoms.nspin);
        storage(dbecsum.len(), atoms.start(0, nspin * npe))?;
        let mut int3 = vec![Complex64::default(); nhm * nhm * nat * nspin * npe];
        for ia in 0..nat {
            let Some(center) = self.one_center(atoms, ia)? else {
                continue;
            };
            for waves in &center.terms()? {
                let rho_lm = center.PAW_rho_lm(&atoms.columns(becsum, ia)?, waves)?;
                let kernel = center.xc_kernel(dft, &rho_lm, waves.rho_core)?;
                // Changes of the potential for the real and the imaginary
                // part of each perturbation, with the spin running fastest.
                let mut savedv_lm = Vec::new();
                for ipert in 0..npe {
                    for part in PARTS {
                        let becfake: Vec<Vec<f64>> = (0..nspin)
                            .map(|is| {
                                let start = atoms.start(ia, is + nspin * ipert);
                                let column = &dbecsum[start..][..atoms.leading()];
                                column.iter().map(|&z| part(z)).collect()
                            })
                            .collect();
                        let becfake: Vec<&[f64]> = becfake.iter().map(|v| &v[..]).collect();
                        let drho_lm = center.PAW_rho_lm(&becfake, waves)?;
                        let v_lm = center.PAW_h_potential(&drho_lm, None)?;
                        let dv_lm = center.PAW_dxc_potential(&kernel, &drho_lm)?;
                        savedv_lm.extend(dv_lm.iter().zip(v_lm.iter().cycle()).map(|(a, b)| b + a));
                    }
                }
                center.pair_integrals(waves, &savedv_lm, |_, (nb, mb), column, integral| {
                    let (is, part, ipert) =
                        (column % nspin, column / nspin % 2, column / nspin / 2);
                    let block = nhm * nhm * (ia + nat * (is + nspin * ipert));
                    let sum = &mut int3[block + nb + nhm * mb];
                    let value = waves.sgn * integral;
                    if part == 0 {
                        sum.re += value;
                    } else {
                        sum.im += value;
                    }
                    int3[block + mb + nhm * nb] = int3[block + nb + nhm * mb];
                })?;
            }
        }
        Ok(int3)
    }
}

/// The values of both spin channels at each point.
fn spins<T: Copy>(values: &[T]) -> Vec<[T; 2]> {
    let (up, down) = values.split_at(values.len() / 2);
    up.iter().zip(down).map(|(&up, &down)| [up, down]).collect()
}

/// Difference of the two spin channels of a density.
fn magnetization(rho_lm: &[f64]) -> Vec<f64> {
    spins(rho_lm).iter().map(|[up, down]| up - down).collect()
}

impl<'a> OneCenter<'a> {
    /// The all-electron and the pseudized terms, in this order.
    fn terms(&self) -> Result<[Waves<'a>; 2]> {
        let (atom, m) = (self.atom, self.i.m);
        let paw = &atom.upf.paw;
        let ae_rho_atc = array(&paw.ae_rho_atc, "paw%ae_rho_atc")?;
        let rho_atc = array(&atom.upf.rho_atc, "rho_atc")?;
        Ok([
            Waves {
                pfunc: array(&paw.pfunc, "paw%pfunc")?,
                aug: None,
                rho_core: column(ae_rho_atc, [1], m)?,
                sgn: 1.0,
            },
            Waves {
                pfunc: array(&paw.ptfunc, "paw%ptfunc")?,
                aug: Some(array(&atom.upf.qfuncl, "qfuncl")?),
                rho_core: column(rho_atc, [1], m)?,
                sgn: -1.0,
            },
        ])
    }

    fn simpson(&self, mesh: i32, func: &[f64]) -> Result<f64> {
        Ok(simpson(mesh, func, &self.g.rab).map_err(ProjectorError::from)?)
    }

    /// Radial integral of a product up to the given point of the mesh.
    fn product_integral(&self, mesh: i32, f: &[f64], g: &[f64]) -> Result<f64> {
        let aux: Vec<f64> = f.iter().zip(g).map(|(f, g)| f * g).collect();
        self.simpson(mesh, &aux)
    }

    /// Integral of e_rad(mesh,nx) over the mesh and the directions.
    fn direction_integral(&self, e_rad: &[f64]) -> Result<f64> {
        let mut energy = 0.0;
        for (e_rad, ww) in e_rad.chunks_exact(self.i.m).zip(&self.rad.ww) {
            energy += self.simpson(self.g.mesh, e_rad)? * ww;
        }
        Ok(energy)
    }

    fn sum_spins(&self, rho_lm: &[f64]) -> Vec<f64> {
        let mut total = vec![0.0; self.i.m * self.l2];
        for channel in rho_lm.chunks_exact(total.len()) {
            for (total, rho) in total.iter_mut().zip(channel) {
                *total += rho;
            }
        }
        total
    }

    /// Integrate the potentials v_lm(mesh,l**2,:) with the density of each
    /// pair of projectors up to kkbeta. The closure receives the index of
    /// the pair, its projectors, the index of the potential and the
    /// integral for one harmonic after the other.
    fn pair_integrals(
        &self,
        waves: &Waves<'_>,
        v_lm: &[f64],
        mut add: impl FnMut(usize, (usize, usize), usize, f64),
    ) -> Result<()> {
        let (m, nh) = (self.i.m, self.atom.indv.len());
        // Occupations that select one pair at a time.
        let mut becfake = vec![0.0; nh * (nh + 1) / 2];
        for (nmb, pair) in pairs(nh).enumerate() {
            becfake[nmb] = 1.0;
            let rho_lm = self.PAW_rho_lm(&[&becfake[..]], waves)?;
            becfake[nmb] = 0.0;
            for (column, v_lm) in v_lm.chunks_exact(m * self.l2).enumerate() {
                for (rho_lm, v_lm) in rho_lm.chunks_exact(m).zip(v_lm.chunks_exact(m)) {
                    // Harmonics that are absent from the pair add nothing.
                    if rho_lm.iter().any(|&rho| rho != 0.0) {
                        let integral = self.product_integral(self.kkbeta, rho_lm, v_lm)?;
                        add(nmb, pair, column, integral);
                    }
                }
            }
        }
        Ok(())
    }

    /// The density along the directions. Every spin channel has the same
    /// share of the core charge.
    fn density(&self, rho_rad: &[f64], rho_core: &[f64]) -> Vec<f64> {
        let nspin = rho_rad.len() / (self.i.m * self.rad.nx);
        let fact = 1.0 / nspin as f64;
        let mesh = self.g.rm2.iter().zip(rho_core).cycle();
        rho_rad
            .iter()
            .zip(mesh)
            .map(|(rho, (rm2, rho_core))| rho * rm2 + rho_core * fact)
            .collect()
    }

    /// Exchange and correlation potential v_lm and energy.
    fn PAW_xc_potential(
        &self,
        dft: &DftSettingParams,
        rho_lm: &[f64],
        rho_core: &[f64],
    ) -> Result<(Vec<f64>, f64)> {
        let g = &self.g;
        let size = self.i.m * self.rad.nx;
        let mut rho_rad = self.PAW_lm2rad(rho_lm)?;
        let nspin = rho_rad.len() / size;
        if nspin == 2 {
            // From up and down to the sum and the difference.
            let (up, down) = rho_rad.split_at_mut(size);
            for (up, down) in up.iter_mut().zip(down) {
                *up += *down;
                *down = *up - *down * 2.0;
            }
        }
        let mut arho: Vec<f64> = rho_rad
            .iter()
            .zip(g.rm2.iter().cycle())
            .map(|(rho, rm2)| rho * rm2)
            .collect();
        for (arho, rho_core) in arho[..size].iter_mut().zip(rho_core.iter().cycle()) {
            *arho += rho_core;
        }
        let spin = dimension(nspin)?;
        let [mut ex, mut ec] = std::array::from_fn(|_| vec![0.0; size]);
        let [mut vx, mut vc] = std::array::from_fn(|_| vec![0.0; size * nspin]);
        let defined = xc(
            &mut dft.clone(),
            dimension(size)?,
            spin,
            spin,
            &arho,
            &mut ex,
            &mut ec,
            &mut vx,
            &mut vc,
            Some(true),
        )?;
        if !defined.native_evaluated || defined.assigned_potential_columns != nspin {
            return Err("PAW_xc_potential: the functional is not ported".into());
        }
        let core = rho_core.iter().zip(&g.r2).cycle();
        let e_rad: Vec<f64> = ex
            .iter()
            .zip(&ec)
            .zip(rho_rad.iter().zip(core))
            .map(|((ex, ec), (rho, (rho_core, r2)))| e2 * (ex + ec) * (rho + rho_core * r2))
            .collect();
        let mut energy = self.direction_integral(&e_rad)?;
        let v_rad: Vec<f64> = vx.iter().zip(&vc).map(|(vx, vc)| e2 * (vx + vc)).collect();
        let mut v_lm = self.PAW_rad2lm(&v_rad, self.i.l)?;
        if dft.isgradient {
            self.PAW_gcxc_potential(dft, rho_lm, rho_core, &mut v_lm, &mut energy)?;
        }
        Ok((v_lm, energy))
    }

    /// Add the gradient correction to v_lm and to the energy. The first
    /// derivative of the spherical case becomes a gradient, the second one a
    /// divergence. It needs more harmonics than the density has.
    fn PAW_gcxc_potential(
        &self,
        dft: &DftSettingParams,
        rho_lm: &[f64],
        rho_core: &[f64],
        v_lm: &mut [f64],
        energy: &mut f64,
    ) -> Result<()> {
        let m = self.i.m;
        let size = m * self.rad.nx;
        let rho_rad = self.PAW_lm2rad(rho_lm)?;
        let (grad, _) = self.PAW_gradient(rho_lm, &rho_rad, rho_core)?;
        let mut rho_full = self.density(&rho_rad, rho_core);
        let mut e_rad = vec![0.0; size];
        // h contains D(rho*Exc)/D(|grad rho|) * (grad rho) / |grad rho|
        let mut terms = vec![(0.0, [0.0; 3]); grad.len()];
        if grad.len() == size {
            for rho in &mut rho_full {
                *rho = rho.abs();
            }
            for (ixk, x) in xc_gcx(dft, &rho_full, &grad)?.iter().enumerate() {
                let r2 = self.g.r2[ixk % m];
                let h = grad[ixk].map(|grad| (x.v2x + x.v2c) * grad * r2);
                e_rad[ixk] = e2 * (x.sx + x.sc) * r2;
                terms[ixk] = (x.v1x + x.v1c, h);
            }
        } else {
            let grad = spins(&grad);
            let points = xc_gcx(dft, &spins(&rho_full), &grad)?;
            for (ixk, (x, grad)) in points.iter().zip(&grad).enumerate() {
                let r2 = self.g.r2[ixk % m];
                e_rad[ixk] = e2 * (x.ex + x.ec) * r2;
                for is in 0..2 {
                    let v2 = x.v2x[is] + x.v2c[is];
                    let h = std::array::from_fn(|ipol| {
                        (v2 * grad[is][ipol] + x.v2c_ud * grad[1 - is][ipol]) * r2
                    });
                    terms[ixk + size * is] = (x.v1x[is] + x.v1c[is], h);
                }
            }
        }
        *energy += self.direction_integral(&e_rad)?;
        self.add_gradient_terms(&terms, v_lm)
    }

    /// Add e2*(gc-div(h)) to the components of the potential, where the
    /// terms gc and h, multiplied by r**2, follow the directions and spins.
    ///
    /// The expansion of the derivative of a harmonic with respect to theta
    /// converges very slowly and would require a huge ladd. Divided by
    /// sin(theta) it converges much faster. h_lm contains this factor, and
    /// PAW_divergence takes it into account (ADC 30/04/2009).
    fn add_gradient_terms(&self, terms: &[(f64, [f64; 3])], v_lm: &mut [f64]) -> Result<()> {
        let gc_rad: Vec<f64> = terms.iter().map(|(gc, _)| *gc).collect();
        let mut h_rad = Vec::with_capacity(3 * terms.len());
        let directions = terms.chunks_exact(self.i.m);
        for (terms, sin_th) in directions.zip(self.rad.sin_th.iter().cycle()) {
            h_rad.extend(terms.iter().map(|(_, h)| h[0]));
            h_rad.extend(terms.iter().map(|(_, h)| h[1]));
            h_rad.extend(terms.iter().map(|(_, h)| h[2] / sin_th));
        }
        let lmaxq_in = self.i.l + extent(self.rad.ladd);
        let gc_lm = self.PAW_rad2lm(&gc_rad, self.i.l)?;
        let h_lm = self.PAW_rad2lm3(&h_rad, lmaxq_in)?;
        let div_h = self.PAW_divergence(&h_lm, lmaxq_in, self.i.l)?;
        for (v_lm, (gc_lm, div_h)) in v_lm.iter_mut().zip(gc_lm.iter().zip(&div_h)) {
            *v_lm += e2 * (gc_lm - div_h);
        }
        Ok(())
    }

    /// Divergence of a vector field F_lm(mesh,3,lmaxq_in**2,nspin) with the
    /// components r, phi and theta. Both F and the result contain r**2. In
    /// spherical coordinates the divergence is
    ///
    /// (d(r**2 F_r)/dr)/r**2 + (d(sin(theta) F_theta)/dtheta + dF_phi/dphi)/(r sin(theta)).
    ///
    /// F_theta comes without a factor sin(theta), whose derivatives are
    /// expanded together with those of the harmonics. The component along r
    /// follows last. The result is reliable up to lmaxq_in-2.
    fn PAW_divergence(&self, F_lm: &[f64], lmaxq_in: usize, lmaxq_out: usize) -> Result<Vec<f64>> {
        let (m, g, rad) = (self.i.m, &self.g, self.rad);
        // Factors of the three components of each harmonic. The spherical
        // one has no contribution along phi.
        let mut factors = Vec::with_capacity(3 * rad.nx * lmaxq_in * lmaxq_in);
        for lm in 0..lmaxq_in * lmaxq_in {
            let phi = if lm == 0 { 0.0 } else { 1.0 };
            factors.resize(factors.len() + rad.nx, 0.0);
            factors.extend(rad.harmonic(&rad.dylmp, lm).iter().map(|dylmp| phi * dylmp));
            let ylm = rad.harmonic(&rad.ylm, lm).iter().zip(&rad.cos_th);
            let dylmt = rad.harmonic(&rad.dylmt, lm).iter().zip(&rad.sin_th);
            factors.extend(
                dylmt
                    .zip(ylm)
                    .map(|((dylmt, sin_th), (ylm, cos_th))| dylmt * sin_th + 2.0 * ylm * cos_th),
            );
        }
        let channel = 3 * m * lmaxq_in * lmaxq_in;
        let mut div_F_rad = Vec::new();
        for F_lm in F_lm.chunks_exact(channel) {
            div_F_rad.extend(self.sum_harmonics(F_lm, &factors)?);
        }
        let mut div_F_lm = self.PAW_rad2lm(&div_F_rad, lmaxq_out)?;
        // 1/r belongs to the components along phi and theta, 1/r**2 to all.
        for (div, rm3) in div_F_lm.iter_mut().zip(g.rm3.iter().cycle()) {
            *div *= rm3;
        }
        // F contains r**2 already and has the right expansion.
        let mut aux = vec![0.0; m];
        let radial = F_lm.chunks_exact(channel).flat_map(|F_lm| {
            let components = F_lm.chunks_exact(3 * m).take(lmaxq_out * lmaxq_out);
            components.map(move |F_lm| &F_lm[..m])
        });
        for (div_F_lm, F_r) in div_F_lm.chunks_exact_mut(m).zip(radial) {
            radial_gradient(F_r, &mut aux, &g.r, m, radial_grad_style)?;
            for (div, (aux, rm2)) in div_F_lm.iter_mut().zip(aux.iter().zip(&g.rm2)) {
                *div += aux * rm2;
            }
        }
        Ok(div_F_lm)
    }

    /// The gradient of the density with its components along r, phi and
    /// theta, and its square, for all directions and spins.
    fn PAW_gradient(
        &self,
        rho_lm: &[f64],
        rho_rad: &[f64],
        rho_core: &[f64],
    ) -> Result<(Vec<[f64; 3]>, Vec<f64>)> {
        let (m, g, rad) = (self.i.m, &self.g, self.rad);
        if rad.dylmt.is_empty() {
            return Err("PAW_gradient: the directions were initialized without gradients".into());
        }
        let aux = self.density(rho_rad, rho_core);
        let mut aux2 = vec![0.0; aux.len()];
        for (aux, aux2) in aux.chunks_exact(m).zip(aux2.chunks_exact_mut(m)) {
            radial_gradient(aux, aux2, &g.r, m, radial_grad_style)?;
        }
        let mut grho_rad = Vec::with_capacity(aux.len());
        let mut grho_rad2 = Vec::with_capacity(aux.len());
        let channels = rho_lm.chunks_exact(m * self.l2);
        for (rho_lm, aux2) in channels.zip(aux2.chunks_exact(m * rad.nx)) {
            // The spherical component, with the core charge, has no
            // derivative along phi and theta.
            let phi = self.sum_harmonics(&rho_lm[m..], &rad.dylmp[rad.nx..])?;
            let theta = self.sum_harmonics(&rho_lm[m..], &rad.dylmt[rad.nx..])?;
            let mesh = g.rm2.iter().zip(&g.rm3).cycle();
            for ((aux2, (phi, theta)), (rm2, rm3)) in
                aux2.iter().zip(phi.iter().zip(&theta)).zip(mesh)
            {
                // The factor 1/r**6 contains 1/r**2 of the derivative and
                // 1/r**4 since rho_lm is multiplied by r**2.
                grho_rad2.push(aux2 * aux2 + (phi * phi + theta * theta) * rm2.powi(3));
                grho_rad.push([*aux2, phi * rm3, theta * rm3]);
            }
        }
        Ok((grho_rad, grho_rad2))
    }

    /// Hartree potential v_lm(mesh,l**2) of a density summed over the spins,
    /// with its energy if required:
    ///
    /// V(r) = sum_lm Y_lm/(2l+1) int 4 pi rho_lm(r') min(r,r')**l/max(r,r')**(l+1) dr'
    fn PAW_h_potential(&self, rho_lm: &[f64], energy: Option<&mut f64>) -> Result<Vec<f64>> {
        let (m, mesh) = (self.i.m, self.g.mesh);
        let total = self.sum_spins(rho_lm);
        let mut v_lm = vec![0.0; total.len()];
        let components = total.chunks_exact(m).zip(v_lm.chunks_exact_mut(m));
        for (lm, (rho, v_lm)) in components.enumerate() {
            let l = angular_momentum(lm);
            let pref = e2 * fpi / f64::from(2 * l + 1);
            let aux: Vec<f64> = rho.iter().map(|rho| pref * rho).collect();
            hartree(l, 2 * l + 2, mesh, &self.atom.rgrid, &aux, v_lm)?;
        }
        if let Some(energy) = energy {
            *energy = 0.0;
            for (rho, v_lm) in total.chunks_exact(m).zip(v_lm.chunks_exact(m)) {
                *energy += self.product_integral(mesh, v_lm, rho)?;
            }
            // Fix the double counting.
            *energy /= 2.0;
        }
        Ok(v_lm)
    }

    /// Components of the density of occupied partial waves, which contain
    /// r**2. There is one column of occupations for each spin:
    ///
    /// rho_LM(r) = sum_ij a_LM(lm_i,lm_j) becsum_ij pfunc_ij(r)
    ///
    /// The augmentation functions depend on the momentum L, too.
    fn PAW_rho_lm(&self, becsum: &[&[f64]], waves: &Waves<'_>) -> Result<Vec<f64>> {
        let (m, mesh, atom) = (self.i.m, self.g.mesh, self.atom);
        let mut rho_lm = vec![0.0; m * self.l2 * becsum.len()];
        for (becsum, rho_lm) in becsum.iter().zip(rho_lm.chunks_exact_mut(m * self.l2)) {
            for ((ih, jh), &becsum) in pairs(atom.indv.len()).zip(becsum.iter()) {
                let (nb, mb) = (atom.indv[ih], atom.indv[jh]);
                // The projectors are ordered by beta functions, so mb >= nb.
                let nmb = (mb * (mb - 1)) / 2 + nb;
                if becsum.abs() < eps12 {
                    continue;
                }
                let pfunc = column(waves.pfunc, [1, nb, mb], m)?;
                for term in self.aa.product(atom.nhtolm[ih], atom.nhtolm[jh])? {
                    let (lm, ap) = term?;
                    let lm = extent(lm - 1);
                    let Some(rho_lm) = rho_lm.get_mut(m * lm..m * (lm + 1)) else {
                        return Err("PAW_rho_lm: lmax_rho is too small for the projectors".into());
                    };
                    // becsum already contains a factor 2 for off-diagonal
                    // pairs.
                    let pref = becsum * ap;
                    DAXPY(mesh, pref, pfunc, 1, rho_lm, 1)?;
                    if let Some(aug) = waves.aug {
                        let aug = column(aug, [1, nmb, angular_momentum(lm)], m)?;
                        DAXPY(mesh, pref, aug, 1, rho_lm, 1)?;
                    }
                }
            }
        }
        Ok(rho_lm)
    }

    /// Values along the directions of a function given by its components.
    fn PAW_lm2rad(&self, F_lm: &[f64]) -> Result<Vec<f64>> {
        let mut F_rad = Vec::new();
        for F_lm in F_lm.chunks_exact(self.i.m * self.l2) {
            F_rad.extend(self.sum_harmonics(F_lm, &self.rad.ylm)?);
        }
        Ok(F_rad)
    }

    /// Sum over the columns of F_lm(mesh,:), each multiplied by the value of
    /// the same column of harmonics(nx,:) for every direction.
    fn sum_harmonics(&self, F_lm: &[f64], harmonics: &[f64]) -> Result<Vec<f64>> {
        let (m, n) = (self.g.mesh, dimension(self.rad.nx)?);
        let k = dimension(F_lm.len() / self.i.m)?;
        let mut F_rad = vec![0.0; self.i.m * self.rad.nx];
        DGEMM(
            b'N', b'T', m, n, k, 1.0, F_lm, m, harmonics, n, 0.0, &mut F_rad, m,
        )?;
        Ok(F_rad)
    }

    /// Components up to lmax_loc of a function F_rad(mesh,nx,nspin) given
    /// along the directions.
    fn PAW_rad2lm(&self, F_rad: &[f64], lmax_loc: usize) -> Result<Vec<f64>> {
        self.integrate_directions(F_rad, self.i.m, lmax_loc)
    }

    /// Components of a vector field F_rad(mesh,3,nx,nspin).
    fn PAW_rad2lm3(&self, F_rad: &[f64], lmax_loc: usize) -> Result<Vec<f64>> {
        self.integrate_directions(F_rad, 3 * self.i.m, lmax_loc)
    }

    /// Integrals of F_rad(rows,nx,nspin) times each harmonic.
    fn integrate_directions(
        &self,
        F_rad: &[f64],
        rows: usize,
        lmax_loc: usize,
    ) -> Result<Vec<f64>> {
        let (count, nx) = (lmax_loc * lmax_loc, self.rad.nx);
        let (m, n, k) = (dimension(rows)?, dimension(count)?, dimension(nx)?);
        let wwylm = &self.rad.wwylm;
        let mut F_lm = vec![0.0; F_rad.len() / nx * count];
        let channels = F_rad.chunks_exact(rows * nx);
        for (F_rad, F_lm) in channels.zip(F_lm.chunks_exact_mut(rows * count)) {
            DGEMM(b'N', b'N', m, n, k, 1.0, F_rad, m, wwylm, k, 0.0, F_lm, m)?;
        }
        Ok(F_lm)
    }

    /// The derivatives of the functional at the ground state.
    fn xc_kernel(
        &self,
        dft: &DftSettingParams,
        rho_lm: &[f64],
        rho_core: &[f64],
    ) -> Result<XcKernel> {
        let mut params = dft.clone();
        let size = self.i.m * self.rad.nx;
        let rho_rad = self.PAW_lm2rad(rho_lm)?;
        let density = self.density(&rho_rad, rho_core);
        let nspin = density.len() / size;
        let (length, spin) = (dimension(size)?, dimension(nspin)?);
        let mut dmuxc = vec![0.0; size * nspin * nspin];
        dmxc(&mut params, length, spin, &density, &mut dmuxc, None)?;
        if !dft.isgradient {
            return Ok(XcKernel {
                dmuxc,
                gradient: None,
            });
        }
        let (grad, grad2) = self.PAW_gradient(rho_lm, &rho_rad, rho_core)?;
        let mut r = density;
        let mut sign_v = vec![1.0; size];
        if nspin == 1 {
            for ((r, grad2), sign_v) in r.iter_mut().zip(&grad2).zip(&mut sign_v) {
                *r = r.abs();
                if *r < eps12 || *grad2 < eps24 {
                    *r = 0.5;
                    *sign_v = 0.0;
                }
            }
        }
        // The columns (mesh*nx,3,nspin) of the gradient.
        let columns: Vec<f64> = grad
            .chunks_exact(size)
            .flat_map(|grad| (0..3).flat_map(move |ipol| grad.iter().map(move |g| g[ipol])))
            .collect();
        let [mut dsvxc_rr, mut dsvxc_sr, mut dsvxc_ss] =
            std::array::from_fn(|_| vec![0.0; size * nspin * nspin]);
        // The thresholds that dgcxc sets also apply to xc_gcx.
        dgcxc(
            &mut params,
            length,
            spin,
            &r,
            &columns,
            &mut dsvxc_rr,
            &mut dsvxc_sr,
            &mut dsvxc_ss,
            Some(true),
        )?;
        for matrix in [&mut dsvxc_rr, &mut dsvxc_sr, &mut dsvxc_ss] {
            for value in matrix {
                *value /= e2;
            }
        }
        let mut dsvxc_s = vec![0.0; size * nspin * nspin];
        if nspin == 1 {
            for (s, x) in dsvxc_s.iter_mut().zip(xc_gcx(&params, &r, &grad)?) {
                *s = x.v2x + x.v2c;
            }
        } else {
            let points = xc_gcx(&params, &spins(&r), &spins(&grad))?;
            for (ixk, x) in points.iter().enumerate() {
                if r[ixk] + r[ixk + size] > eps12 {
                    dsvxc_s[ixk] = x.v2x[0] + x.v2c[0];
                    dsvxc_s[ixk + size] = x.v2c_ud;
                    dsvxc_s[ixk + 2 * size] = x.v2c_ud;
                    dsvxc_s[ixk + 3 * size] = x.v2x[1] + x.v2c[1];
                }
            }
        }
        Ok(XcKernel {
            dmuxc,
            gradient: Some(GradientKernel {
                grad,
                sign_v,
                dsvxc_rr,
                dsvxc_sr,
                dsvxc_ss,
                dsvxc_s,
            }),
        })
    }

    /// Change of the xc potential for the change drho_lm of the density.
    fn PAW_dxc_potential(&self, kernel: &XcKernel, drho_lm: &[f64]) -> Result<Vec<f64>> {
        let size = self.i.m * self.rad.nx;
        let drho_rad = self.PAW_lm2rad(drho_lm)?;
        let nspin = drho_rad.len() / size;
        let mut v_rad = vec![0.0; drho_rad.len()];
        for (is, v_rad) in v_rad.chunks_exact_mut(size).enumerate() {
            for (js, drho_rad) in drho_rad.chunks_exact(size).enumerate() {
                let dmuxc = &kernel.dmuxc[size * (is + nspin * js)..][..size];
                let drho_rad = drho_rad.iter().zip(self.g.rm2.iter().cycle());
                for (v_rad, (dmuxc, (drho_rad, rm2))) in
                    v_rad.iter_mut().zip(dmuxc.iter().zip(drho_rad))
                {
                    *v_rad += dmuxc * drho_rad * rm2;
                }
            }
        }
        let mut v_lm = self.PAW_rad2lm(&v_rad, self.i.l)?;
        if let Some(gradient) = &kernel.gradient {
            self.PAW_dgcxc_potential(gradient, drho_lm, &drho_rad, &mut v_lm)?;
        }
        Ok(v_lm)
    }

    /// Add the gradient correction to the change of the potential.
    fn PAW_dgcxc_potential(
        &self,
        kernel: &GradientKernel,
        drho_lm: &[f64],
        drho_rad: &[f64],
        v_lm: &mut [f64],
    ) -> Result<()> {
        let m = self.i.m;
        let size = m * self.rad.nx;
        let nspin = drho_rad.len() / size;
        // The core charge does not change.
        let (dgrad, _) = self.PAW_gradient(drho_lm, drho_rad, &vec![0.0; m])?;
        let mut terms = vec![(0.0, [0.0; 3]); drho_rad.len()];
        for ixk in 0..size {
            let (rm2, r2) = (self.g.rm2[ixk % m], self.g.r2[ixk % m]);
            let [rr, sr, ss, s] = [
                &kernel.dsvxc_rr,
                &kernel.dsvxc_sr,
                &kernel.dsvxc_ss,
                &kernel.dsvxc_s,
            ]
            .map(|matrix| {
                move |is: usize, js: usize| -> f64 { matrix[ixk + size * (is + nspin * js)] }
            });
            if nspin == 1 {
                let sign_v = kernel.sign_v[ixk];
                let (grad, dgrad, drho) = (kernel.grad[ixk], dgrad[ixk], drho_rad[ixk]);
                let s1 = dot(grad, dgrad);
                let gc = (rr(0, 0) * drho * rm2 + sr(0, 0) * s1) * sign_v;
                let factor = sr(0, 0) * drho * rm2 + ss(0, 0) * s1;
                let h = std::array::from_fn(|ipol| {
                    (factor * grad[ipol] + s(0, 0) * dgrad[ipol]) * r2 * sign_v
                });
                terms[ixk] = (gc, h);
                continue;
            }
            let drho = [drho_rad[ixk], drho_rad[ixk + size]];
            let grad = [kernel.grad[ixk], kernel.grad[ixk + size]];
            let dgrad = [dgrad[ixk], dgrad[ixk + size]];
            let ps = grad.map(|grad| dgrad.map(|dgrad| dot(grad, dgrad)));
            for is in 0..2 {
                let mixed = 1 - is;
                let (mut gc, mut h) = (0.0, [0.0; 3]);
                for js in 0..2 {
                    gc += rr(is, js) * drho[js] * rm2;
                    for (h, dgrad) in h.iter_mut().zip(dgrad[js]) {
                        *h += s(is, js) * dgrad;
                    }
                    for (ks, grad_ks) in grad.iter().enumerate() {
                        // The cross terms, unless all spins are equal.
                        let same = is == js && js == ks;
                        let a = if same { sr(is, is) } else { sr(is, mixed) };
                        let c = if same { sr(is, is) } else { sr(js, 1 - js) };
                        gc += a * ps[js][ks];
                        for (h, grad) in h.iter_mut().zip(grad_ks) {
                            *h += c * (drho[js] * rm2 * grad);
                        }
                        for (ls, grad_ls) in grad.iter().enumerate() {
                            let b = if same && ks == ls {
                                ss(is, is)
                            } else {
                                ss(is, mixed)
                            };
                            for (h, grad) in h.iter_mut().zip(grad_ls) {
                                *h += b * (ps[js][ks] * grad);
                            }
                        }
                    }
                }
                terms[ixk + size * is] = (gc, h.map(|h| h * r2));
            }
        }
        self.add_gradient_terms(&terms, v_lm)
    }
}

#[cfg(test)]
mod tests {
    use super::super::paw_variables::example;
    use super::*;

    /// Run a test with two atoms. Only the second one is PAW, with s and p
    /// projectors.
    fn with_atoms(nspin: usize, dft: &DftSettingParams, run: impl FnOnce(&Paw, PawAtoms<'_>)) {
        example::with_atoms(&[0, 1], &[2, 0], nspin, |atoms| {
            let mut paw = Paw::default();
            paw.PAW_init_onecenter(atoms, dft).unwrap();
            run(&paw, atoms);
        });
    }

    fn close(actual: &[f64], expected: &[f64], tolerance: f64) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() < tolerance, "{i}: {a} {b}");
        }
    }

    fn largest(values: &[f64]) -> f64 {
        values
            .iter()
            .fold(0.0_f64, |size, value| size.max(value.abs()))
    }

    /// Changes of the occupations of the diagonal and of the other pairs.
    fn changes(atoms: PawAtoms<'_>) -> [Becsum; 2] {
        [true, false].map(|diagonal| {
            let mut change = Becsum::new(atoms.nhm(), atoms.ityp.len(), atoms.nspin);
            for is in 0..atoms.nspin {
                let column = &mut change.values[atoms.start(1, is)..];
                for (ijh, (ih, jh)) in pairs(atoms.nhm()).enumerate() {
                    if (ih == jh) == diagonal {
                        column[ijh] = ((ijh + 5 * is) as f64).cos();
                    }
                }
            }
            change
        })
    }

    fn shifted(becsum: &Becsum, step: f64, change: &Becsum) -> Becsum {
        let mut shifted = becsum.clone();
        for (value, change) in shifted.values.iter_mut().zip(&change.values) {
            *value += step * change;
        }
        shifted
    }

    #[test]
    fn components_and_directions_are_inverse() {
        with_atoms(2, &example::pbe(), |paw, atoms| {
            let center = paw.one_center(atoms, 1).unwrap().unwrap();
            let (m, l) = (center.i.m, center.i.l);
            let count = 2 * m * l * l;
            let F_lm: Vec<f64> = (0..count).map(|i| (0.37 * i as f64).sin()).collect();
            let F_rad = center.PAW_lm2rad(&F_lm).unwrap();
            close(&center.PAW_rad2lm(&F_rad, l).unwrap(), &F_lm, 1.0e-10);
            // A vector field whose components are multiples of the function.
            let vector = |F: &[f64]| -> Vec<f64> {
                let mut field = Vec::new();
                for F in F.chunks_exact(m) {
                    for factor in [1.0, 2.0, -3.0] {
                        field.extend(F.iter().map(|F| factor * F));
                    }
                }
                field
            };
            let F_lm3 = center.PAW_rad2lm3(&vector(&F_rad), l).unwrap();
            close(&F_lm3, &vector(&F_lm), 1.0e-10);
        });
    }

    #[test]
    fn hartree_potential_is_that_of_the_multipoles() {
        with_atoms(1, &example::lda(), |paw, atoms| {
            let center = paw.one_center(atoms, 1).unwrap().unwrap();
            let (m, r) = (center.i.m, &center.g.r);
            let becsum = example::becsum(atoms);
            let columns = atoms.columns(&becsum, 1).unwrap();
            for waves in &center.terms().unwrap() {
                let rho_lm = center.PAW_rho_lm(&columns, waves).unwrap();
                let v_lm = center.PAW_h_potential(&rho_lm, None).unwrap();
                let components = rho_lm.chunks_exact(m).zip(v_lm.chunks_exact(m));
                for (lm, (rho, v)) in components.enumerate() {
                    let l = angular_momentum(lm);
                    let power: Vec<f64> = r.iter().map(|r| r.powi(l)).collect();
                    let moment = center.product_integral(center.g.mesh, &power, rho);
                    // A point outside the density, which ends at kkbeta.
                    let outside = 300;
                    let distance = r[outside].powi(l + 1);
                    let exact = e2 * fpi / f64::from(2 * l + 1) * moment.unwrap() / distance;
                    let error = (v[outside] - exact).abs();
                    assert!(error < 1.0e-4 * exact.abs(), "{lm}: {error} {exact}");
                }
            }
        });
    }

    #[test]
    fn energies_belong_to_atoms_and_terms() {
        let dft = example::pbe();
        for nspin in [1, 2] {
            with_atoms(nspin, &dft, |paw, atoms| {
                let becsum = example::becsum(atoms);
                let potential = paw.PAW_potential(atoms, &dft, &becsum).unwrap();
                let sum: f64 = potential.e_cmp.iter().flatten().flatten().sum();
                close(&[potential.energy], &[sum], 1.0e-12);
                let [first, second] = &potential.e_cmp[..] else {
                    panic!("two atoms have two sets of energies");
                };
                // The other atom is not PAW.
                assert_eq!(first, &[[0.0; 2]; 2]);
                assert_eq!(largest(potential.d.atom(0, nspin - 1)), 0.0);
                assert!(largest(potential.d.atom(1, nspin - 1)) > 0.0);

                // The product with the channels interchanged has the
                // opposite contribution of the magnetization.
                let mut exchanged = becsum.clone();
                exchanged.values.rotate_left(atoms.start(0, nspin - 1));
                let same = paw.PAW_ddot(atoms, &becsum, &becsum).unwrap();
                let other = paw.PAW_ddot(atoms, &becsum, &exchanged).unwrap();
                let hartree: f64 = second[0].iter().sum();
                close(&[0.5 * (same + other)], &[hartree], 1.0e-12);
                assert_eq!(same == other, nspin == 1);
            });
        }
    }

    #[test]
    fn coefficients_are_the_derivatives_of_the_energy() {
        // The gradient of the density and the divergence are numerical ones,
        // so that the result agrees up to the discretization only.
        let cases = [
            (example::lda(), [1.0e-5, 1.0e-5]),
            (example::pbe(), [2.0e-3, 2.0e-2]),
        ];
        for (dft, tolerances) in &cases {
            with_atoms(2, dft, |paw, atoms| {
                let becsum = example::becsum(atoms);
                let d = paw.PAW_potential(atoms, dft, &becsum).unwrap().d;
                for (change, tolerance) in changes(atoms).iter().zip(tolerances) {
                    let energy = |step| {
                        let becsum = shifted(&becsum, step, change);
                        paw.PAW_potential(atoms, dft, &becsum).unwrap().energy
                    };
                    let slope = (energy(1.0e-3) - energy(-1.0e-3)) / 2.0e-3;
                    let terms = d.values.iter().zip(&change.values);
                    let terms: Vec<f64> = terms.map(|(d, change)| d * change).collect();
                    let size: f64 = terms.iter().map(|term| term.abs()).sum();
                    let product: f64 = terms.iter().sum();
                    close(&[slope], &[product], tolerance * size);
                }
            });
        }
    }

    #[test]
    fn response_is_the_derivative_of_the_coefficients() {
        const PARTS: [fn(&Complex64) -> f64; 2] = [|z| z.re, |z| z.im];
        for (dft, tolerance) in [(example::lda(), 1.0e-5), (example::pbe(), 2.0e-3)] {
            with_atoms(2, &dft, |paw, atoms| {
                let becsum = example::becsum(atoms);
                let changes = changes(atoms);
                let dbecsum: Vec<Complex64> = changes[0]
                    .values
                    .iter()
                    .zip(&changes[1].values)
                    .map(|(&re, &im)| Complex64 { re, im })
                    .collect();
                let int3 = paw
                    .PAW_dpotential(atoms, &dft, &dbecsum, &becsum, 1)
                    .unwrap();
                let nhm = atoms.nhm();
                assert_eq!(int3.len(), nhm * nhm * 2 * 2);
                for (part, change) in PARTS.iter().zip(&changes) {
                    let d = |step| {
                        let becsum = shifted(&becsum, step, change);
                        paw.PAW_potential(atoms, &dft, &becsum).unwrap().d
                    };
                    let (up, down) = (d(1.0e-3), d(-1.0e-3));
                    let slopes = up.values.iter().zip(&down.values);
                    let slopes: Vec<f64> = slopes.map(|(up, down)| (up - down) / 2.0e-3).collect();
                    let size = largest(&slopes);
                    for (block, int3) in int3.chunks_exact(nhm * nhm).enumerate() {
                        let slopes = &slopes[atoms.leading() * block..];
                        for (ijh, (ih, jh)) in pairs(nhm).enumerate() {
                            let values = [int3[ih + nhm * jh], int3[jh + nhm * ih]];
                            let values = values.each_ref().map(part);
                            close(&values, &[slopes[ijh]; 2], tolerance * size);
                        }
                    }
                }
            });
        }
    }

    #[test]
    fn equal_channels_reproduce_the_unpolarized_result() {
        for dft in [example::lda(), example::pbe()] {
            // Parts of the energy, coefficients of one channel, and their
            // change.
            let mut results: Vec<([[f64; 2]; 2], Vec<f64>, Vec<f64>)> = Vec::new();
            for nspin in [1, 2] {
                with_atoms(nspin, &dft, |paw, atoms| {
                    let channel = atoms.start(0, 1);
                    let share = |becsum: &Becsum| {
                        let mut shared = becsum.clone();
                        for values in shared.values.chunks_exact_mut(channel) {
                            for (value, first) in values.iter_mut().zip(&becsum.values) {
                                *value = first / nspin as f64;
                            }
                        }
                        shared
                    };
                    let becsum = share(&example::becsum(atoms));
                    let [diagonal, other] = changes(atoms);
                    let dbecsum: Vec<Complex64> = share(&shifted(&diagonal, 1.0, &other))
                        .values
                        .iter()
                        .map(|&re| Complex64 { re, im: 0.0 })
                        .collect();
                    let potential = paw.PAW_potential(atoms, &dft, &becsum).unwrap();
                    let int3 = paw
                        .PAW_dpotential(atoms, &dft, &dbecsum, &becsum, 1)
                        .unwrap();
                    results.push((
                        potential.e_cmp[1],
                        potential.d.atom(1, nspin - 1).to_vec(),
                        int3[int3.len() - atoms.nhm().pow(2)..]
                            .iter()
                            .map(|z| z.re)
                            .collect(),
                    ));
                });
            }
            let [(energy, d, int3), polarized] = &results[..] else {
                panic!("two numbers of channels give two results");
            };
            // The parts are compared one by one, because their sum nearly
            // cancels: the gradient correction of the exchange neglects
            // densities below 1e-6 for one spin density and below 1e-10 for
            // two, so that the tails of the core charges contribute to the
            // second case only.
            for (value, part) in polarized.0.iter().flatten().zip(energy.iter().flatten()) {
                close(&[*value], &[*part], 1.0e-4 * part.abs());
            }
            close(&polarized.1, d, 1.0e-4 * largest(d));
            close(&polarized.2, int3, 1.0e-3 * largest(int3));
        }
    }

    #[test]
    fn missing_initialization_is_an_error() {
        let dft = example::lda();
        with_atoms(1, &dft, |_, atoms| {
            let becsum = example::becsum(atoms);
            let error = Paw::default()
                .PAW_potential(atoms, &dft, &becsum)
                .unwrap_err();
            assert!(error.to_string().contains("not initialized"));
        });
    }
}
