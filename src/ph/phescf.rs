//! Response to a homogeneous electric field for scalar norm-conserving
//! insulators, QE 7.6: the dielectric tensor and the effective charges.
//! PHonon/PH/{phescf,solve_e,zstar_eu}.f90, Copyright (C) 2001-2018 Quantum
//! ESPRESSO group. PHonon/PH/dvpsi_e.f90, Copyright (C) 2001-2016 Quantum
//! ESPRESSO group. PHonon/PH/dielec.f90, Copyright (C) 2001-2008 Quantum
//! ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! One spin channel. The frequency-dependent polarizability, the Raman and
//! electro-optic tensors, ultrasoft and PAW terms, restart records and
//! files of the response are not included.

#![allow(
    clippy::needless_range_loop,
    reason = "Keep the original indices and loop order"
)]

use super::dfpt_kernels::Iteration;
use super::dfpt_type::allocate_dfpt_data;
use super::irreps::ph_set_upert_e;
use super::phonon::Phonon;
use super::sternheimer::{KOperator, ResponseBuffers};
use crate::blas::ZDOTC;
use crate::constants::fpi;
use crate::diagnostics::QeError;
use crate::fortran::Complex64 as Z;
use crate::precision::{
    complex_difference, complex_product, complex_real_product, complex_sum, real_complex_product,
};
use crate::pw::electrons::Result;
use crate::pw::nonlocal::{dimension, product};

const ZERO: Z = Z { re: 0.0, im: 0.0 };

/// A Cartesian tensor whose element (i,j) is \[i\]\[j\].
type Tensor = [[f64; 3]; 3];

/// The self-consistent response to a field along each crystal axis.
pub struct ElectricField {
    /// What the original prints at every iteration.
    pub iterations: Vec<Iteration>,
    /// Dielectric tensor epsilon(3,3).
    pub epsilon: Tensor,
    /// Effective charges zstareu(3,3,nat) dP/du in units of e, with the
    /// field as the first index. None without zeu.
    pub zstareu: Option<Vec<Tensor>>,
}

impl Phonon<'_> {
    /// Solve the response to the electric field and compute the tensors
    /// that follow from it. eth_rps is the threshold of the linear systems
    /// of the bare field.
    pub fn phescf(&mut self, zeu: bool, eth_rps: f64) -> Result<ElectricField> {
        // Without symmetry no operation needs its matrix.
        let s = match &self.control.symmetry {
            Some(symmetry) => symmetry.s.as_slice(),
            None => &[],
        };
        let upert = ph_set_upert_e(s, self.control.minus_q);
        self.control.set_upert(3, upert);
        let size = product(self.ground.npwx(), self.ground.nbnd)?;
        let mut buffers = ResponseBuffers::new(product(3, self.ground.nksq())?, size);
        let iterations = self.solve_e(eth_rps, &mut buffers)?;
        if !self.control.convt {
            return Err("phescf: No convergence has been achieved".into());
        }
        let epsilon = self.dielec(&buffers)?;
        let mut zstareu = None;
        if zeu {
            zstareu = Some(self.zstar_eu(&buffers)?);
        }
        Ok(ElectricField {
            iterations,
            epsilon,
            zstareu,
        })
    }

    /// Driver of the self-consistent response to a field along the three
    /// crystal axes. buffers receives P_c^+ x |psi> and the change of the
    /// orbitals at record ipol*nksq + ik.
    pub fn solve_e(
        &mut self,
        eth_rps: f64,
        buffers: &mut ResponseBuffers,
    ) -> Result<Vec<Iteration>> {
        let ions = self.ground.ions;
        let mut dfpt_data = allocate_dfpt_data(ions, 3, self.control.lgamma)?;
        if ions.smearing.is_some() || !self.control.lgamma {
            return Err(QeError {
                routine: "solve_e",
                message: "called in the wrong case",
                code: 1,
            }
            .into());
        }
        let nksq = self.ground.nksq();
        for ik in 0..nksq {
            let operator = KOperator::new(&self.ground, ik)?;
            for ipol in 0..3 {
                let nrec = ipol * nksq + ik;
                self.dvpsi_e(&operator, ipol, eth_rps, &mut buffers.dvpsi[nrec])?;
            }
        }
        self.iterate_response(&mut dfpt_data, buffers)
    }

    /// dvpsi(npwx,nbnd) = P_c^+ x |psi> at the k point of the operator, for
    /// the position along the zero-based crystal axis ipol.
    fn dvpsi_e(
        &self,
        operator: &KOperator<'_>,
        ipol: usize,
        eth_rps: f64,
        dvpsi: &mut [Z],
    ) -> Result<()> {
        let ground = &self.ground;
        let ions = ground.ions;
        let ik = operator.ik;
        let ikk = ground.ikks(ik);
        let evc = ground.evc_k(ikk);
        let npw = ground.ngk(ikk);
        // Calculate the commutator [H,x_ipol] psi> and store it in dpsi.
        let mut dpsi = vec![ZERO; dvpsi.len()];
        ions.commutator_Hx_psi(
            ikk,
            ground.nbnd_occ[ikk],
            ions.cell.at[ipol],
            evc,
            &self.becp1[ik],
            &mut dpsi,
        )?;
        // Orthogonalize dpsi to the valence subspace and apply -P^+_c. It
        // uses dvpsi as workspace.
        operator.orthogonalize(&mut dpsi, evc, ikk, ikk, dvpsi, npw, false)?;
        for value in &mut dpsi {
            *value = Z {
                re: -value.re,
                im: -value.im,
            };
        }
        // Now solve the linear systems
        // (H-e_vS)*P_c(x*psi_v) = P_c^+ [H-e_vS,x]*psi_v.
        let h_diag = operator.h_diag()?;
        dvpsi.fill(ZERO);
        let thresh = eth_rps;
        let (_, residual) = operator.solve_bands(&dpsi, dvpsi, &h_diag, thresh)?;
        if let Some(anorm) = residual {
            eprintln!(
                "     ik{:4} linter: root not converged {:10.3e}",
                ik + 1,
                anorm
            );
        }
        Ok(())
    }

    /// The dielectric tensor of the converged response.
    pub fn dielec(&self, buffers: &ResponseBuffers) -> Result<Tensor> {
        let ground = &self.ground;
        let ions = ground.ions;
        let npwx = ground.npwx();
        let nksq = ground.nksq();
        let mut epsilon = [[0.0; 3]; 3];
        for ik in 0..nksq {
            let ikk = ground.ikks(ik);
            let weight = ground.wk(ikk)?;
            let w = fpi * weight / ions.omega;
            for ipol in 0..3 {
                let dvpsi = &buffers.dvpsi[ipol * nksq + ik];
                for jpol in 0..3 {
                    let dpsi = &buffers.dpsi[jpol * nksq + ik];
                    for ibnd in 0..ground.nbnd_occ[ikk] {
                        // This is the real part of <DeltaV*psi(E)|DeltaPsi(E)>.
                        let column = ibnd * npwx..(ibnd + 1) * npwx;
                        let overlap = ZDOTC(
                            dimension(npwx)?,
                            &dvpsi[column.clone()],
                            1,
                            &dpsi[column],
                            1,
                        )?;
                        epsilon[ipol][jpol] -= 4.0 * w * overlap.re;
                    }
                }
            }
        }
        ions.symmetry.crys_to_cart(&mut epsilon)?;
        ions.symmetry.symmatrix(&mut epsilon)?;
        // Add the diagonal part.
        for ipol in 0..3 {
            epsilon[ipol][ipol] += 1.0;
        }
        Ok(epsilon)
    }

    /// The effective charges Z(E,Us) (E=scf,Us=bare).
    pub fn zstar_eu(&self, buffers: &ResponseBuffers) -> Result<Vec<Tensor>> {
        let ground = &self.ground;
        let ions = ground.ions;
        let npwx = ground.npwx();
        let nksq = ground.nksq();
        let nmodes = 3 * self.nat;
        // zstareu0(3,nmodes)
        let mut zstareu0 = vec![[ZERO; 3]; nmodes];
        let mut dvpsi = vec![ZERO; product(npwx, ground.nbnd)?];
        for ik in 0..nksq {
            let ikk = ground.ikks(ik);
            let npw = ground.ngk(ikk);
            let weight = ground.wk(ikk)?;
            for mode in 0..nmodes {
                // Recalculate DeltaV*psi(ion) for this mode.
                self.dvqpsi_us(ik, self.pattern(mode), &mut dvpsi)?;
                for jpol in 0..3 {
                    let dpsi = &buffers.dpsi[jpol * nksq + ik];
                    for ibnd in 0..ground.nbnd_occ[ikk] {
                        let column = ibnd * npwx..ibnd * npwx + npw;
                        let overlap =
                            ZDOTC(dimension(npw)?, &dpsi[column.clone()], 1, &dvpsi[column], 1)?;
                        let sum = &mut zstareu0[mode][jpol];
                        *sum =
                            complex_difference(*sum, real_complex_product(2.0 * weight, overlap));
                    }
                }
            }
        }
        // Bring the mode index to Cartesian coordinates. The electric field
        // is in crystal axes.
        let mut zstareu = vec![[[0.0; 3]; 3]; self.nat];
        for jpol in 0..3 {
            for mu in 0..nmodes {
                let (na, icart) = (mu / 3, mu % 3);
                for nu in 0..nmodes {
                    let mut field = ZERO;
                    for ipol in 0..3 {
                        let term = complex_real_product(zstareu0[nu][ipol], ions.bg[ipol][jpol]);
                        field = complex_sum(field, term);
                    }
                    zstareu[na][jpol][icart] +=
                        complex_product(self.pattern(nu)[mu].conj(), field).re;
                }
            }
        }
        ions.symmetry.symtensor(&mut zstareu)?;
        // Add the diagonal part.
        for (na, zstareu) in zstareu.iter_mut().enumerate() {
            for ipol in 0..3 {
                zstareu[ipol][ipol] += ions.site(na).zv;
            }
        }
        Ok(zstareu)
    }
}
