//! QE 7.6 `PW/src/pwcom.f90`, module `klist`.
//! Copyright (C) 2001-2025 Quantum ESPRESSO group. GPL-2.0-or-later.
//! PW/src/set_kup_and_kdw.f90, Copyright (C) 2001-2007 PWSCF group.
//! Rust translation, 2026-12-30.
//!
//! Serial CPU state only. The CUDA PINNED attribute and OpenACC data
//! directives require the future device backend.

use super::gk_sort::cartesian_column;
use super::{PwKernelError, gk_sort};
use crate::diagnostics::InfoMessage;
use crate::fortran::{ArrayError, FArray, FChar, extent};

/// Additional Rust owner for one instance of the SAVE variables. The caller
/// provides nks and xk, which may include unused columns beyond nks. An
/// undefined wk or xqq is represented by None until its data is supplied.
/// igk_k and ngk are the two actual allocatables in the source module.
#[derive(Debug)]
pub struct KlistState {
    pub smearing: Option<FChar<32>>,
    pub xk: FArray<f64, 2>,
    pub wk: Option<FArray<f64, 1>>,
    pub xqq: Option<[f64; 3]>,
    pub degauss: Option<f64>,
    pub degauss_cond: Option<f64>,
    pub nelec: Option<f64>,
    pub nelec_cond: Option<f64>,
    pub nelup: f64,
    pub neldw: f64,
    pub tot_magnetization: Option<f64>,
    pub tot_charge: Option<f64>,
    pub qnorm: f64,
    pub igk_k: Option<FArray<i32, 2>>,
    pub ngk: Option<FArray<i32, 1>>,
    pub nks: i32,
    pub nkstot: Option<i32>,
    pub ngauss: Option<i32>,
    pub lgauss: Option<bool>,
    pub ltetra: Option<bool>,
    pub lxkcry: bool,
    pub two_fermi_energies: Option<bool>,
    /// Rust diagnostic sink for the infomsg events returned by gk_sort.
    pub messages: Vec<InfoMessage>,
}

impl KlistState {
    #[must_use]
    pub fn new(nks: i32, xk: FArray<f64, 2>) -> Self {
        Self {
            smearing: None,
            xk,
            wk: None,
            xqq: None,
            degauss: None,
            degauss_cond: None,
            nelec: None,
            nelec_cond: None,
            nelup: 0.0,
            neldw: 0.0,
            tot_magnetization: None,
            tot_charge: None,
            qnorm: 0.0,
            igk_k: None,
            ngk: None,
            nks,
            nkstot: None,
            ngauss: None,
            lgauss: None,
            ltetra: None,
            lxkcry: false,
            two_fermi_energies: None,
            messages: Vec::new(),
        }
    }

    /// The points of a list with their weights, before init_igk.
    pub(crate) fn with_weights(xk: &[[f64; 3]], wk: &[f64]) -> Result<Self, PwKernelError> {
        let n = xk.len();
        let nkstot = i32::try_from(n).map_err(|_| PwKernelError::IntegerOverflow)?;
        let mut list = Self::new(nkstot, FArray::from_vec([3, n], [1, 1], xk.concat())?);
        list.wk = Some(FArray::from_vec([n], [1], wk.to_vec())?);
        list.nkstot = Some(nkstot);
        Ok(list)
    }

    /// Store spin up first, then the same coordinates and weights for down.
    pub(super) fn set_kup_and_kdw(&mut self) -> Result<FArray<i32, 1>, PwKernelError> {
        let nkstot = self
            .nks
            .checked_mul(2)
            .ok_or(PwKernelError::IntegerOverflow)?;
        if nkstot > super::parameters::npk {
            return Err(PwKernelError::Qe(crate::diagnostics::QeError {
                routine: "set_kup_and_kdw",
                message: "too many k points",
                code: self.nks,
            }));
        }
        let n = extent(nkstot);
        let wk = self.wk.as_mut().ok_or(PwKernelError::Unallocated("wk"))?;
        let weights = wk.defined_prefix_mut(extent(self.nks))?.repeat(2);
        let coords = self.xk.defined_prefix_mut(3 * extent(self.nks))?.repeat(2);
        let mut isk = vec![1; n];
        isk[extent(self.nks)..].fill(2);
        *wk = FArray::from_vec([n], [1], weights)?;
        self.xk = FArray::from_vec([3, n], [1, 1], coords)?;
        self.nks = nkstot;
        self.nkstot = Some(nkstot);
        Ok(FArray::from_vec([n], [1], isk)?)
    }

    /// xk(:,ik) and the active one-based indices igk_k(1:ngk(ik),ik).
    pub(crate) fn plane_waves(&self, ik: i32) -> Result<([f64; 3], &[i32]), PwKernelError> {
        let ngk = self.ngk.as_ref().ok_or(PwKernelError::Unallocated("ngk"))?;
        let igk_k = self
            .igk_k
            .as_ref()
            .ok_or(PwKernelError::Unallocated("igk_k"))?;
        let npw = extent(*ngk.get([ik])?);
        let start = extent(ik - 1) * igk_k.shape()[0];
        let igk = &igk_k.as_defined_slice()?[start..start + npw];
        Ok((cartesian_column(&self.xk, ik)?, igk))
    }

    /// Called once for a run in QE. As in the source, preallocated arrays
    /// are reused as-is, including their leading dimension and unused tail.
    pub fn init_igk(
        &mut self,
        npwx: i32,
        ngm: i32,
        g: &FArray<f64, 2>,
        gcutw: f64,
    ) -> Result<(), PwKernelError> {
        let Self {
            nks,
            xk,
            igk_k,
            ngk,
            messages,
            ..
        } = self;
        let nks = *nks;
        if igk_k.is_none() {
            *igk_k = Some(FArray::uninitialized([extent(npwx), extent(nks)], [1, 1])?);
        }
        if ngk.is_none() {
            *ngk = Some(FArray::uninitialized([extent(nks)], [1])?);
        }
        let mut gk = vec![0.0; extent(npwx)];
        let igk_k = igk_k.as_mut().expect("igk_k is allocated above");
        let ngk = ngk.as_mut().expect("ngk is allocated above");
        igk_k.fill(0);
        let leading_dimension = igk_k.shape()[0];
        let storage = igk_k.defined_prefix_mut(igk_k.len())?;
        for ik in 1..=nks {
            let k = cartesian_column(xk, ik)?;
            // QE passes the first element of the column by sequence
            // association. Limit the dummy view to exactly npwx elements.
            let offset = extent(ik - 1)
                .checked_mul(leading_dimension)
                .ok_or(PwKernelError::IntegerOverflow)?;
            let end = offset
                .checked_add(gk.len())
                .ok_or(PwKernelError::IntegerOverflow)?;
            let size = storage.len();
            let column =
                storage
                    .get_mut(offset..end)
                    .ok_or(ArrayError::LinearIndexOutOfBounds {
                        index: end.saturating_sub(1),
                        size,
                    })?;
            let mut count = 0;
            let result = gk_sort(&k, ngm, g, gcutw, &mut count, column, &mut gk);
            // On the source's capacity error the increment to npwx+1 has
            // already happened, while the new vector has not been stored.
            ngk.set([ik], count)?;
            if let Some(message) = result? {
                messages.push(message);
            }
        }
        // gk is the caller-local scratch array, released on return.
        Ok(())
    }

    pub fn deallocate_igk(&mut self) {
        self.ngk = None;
        self.igk_k = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_storage_uses_the_actual_stride_and_zeroes_all_igk_k() {
        let xk = FArray::from_vec([3, 2], [1, 1], vec![0.0, 0.0, 0.0, 0.75, 0.0, 0.0]).unwrap();
        let g = FArray::from_vec([3, 2], [1, 1], vec![0.0, 0.0, 0.0, -1.0, 0.0, 0.0]).unwrap();
        let mut state = KlistState::new(2, xk);
        state.igk_k = Some(FArray::from_vec([3, 3], [1, 1], vec![9; 9]).unwrap());
        state.ngk = Some(FArray::from_vec([3], [1], vec![7; 3]).unwrap());
        state.init_igk(2, 2, &g, 1.0).unwrap();
        assert_eq!(state.messages.len(), 2);
        assert_eq!(
            state.igk_k.as_ref().unwrap().as_defined_slice().unwrap(),
            &[1, 2, 0, 2, 1, 0, 0, 0, 0]
        );
        assert_eq!(
            state.ngk.as_ref().unwrap().as_defined_slice().unwrap(),
            &[2, 2, 7]
        );
        state.deallocate_igk();
        state.deallocate_igk();
        assert!(state.igk_k.is_none() && state.ngk.is_none());
        assert_eq!(*state.xk.get([1, 2]).unwrap(), 0.75);
    }

    #[test]
    fn later_kpoint_overflow_keeps_count_and_unvisited_column_definedness() {
        let xk = FArray::from_vec(
            [3, 3],
            [1, 1],
            vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let g = FArray::from_vec([3, 2], [1, 1], vec![0.0, 0.0, 0.0, -1.0, 0.0, 0.0]).unwrap();
        let mut state = KlistState::new(3, xk);
        assert!(matches!(
            state.init_igk(1, 2, &g, 0.25),
            Err(PwKernelError::Qe(_))
        ));
        let ngk = state.ngk.unwrap();
        assert_eq!(ngk.get([1]), Ok(&1));
        assert_eq!(ngk.get([2]), Ok(&2));
        assert_eq!(
            ngk.get([3]),
            Err(ArrayError::UndefinedElement { offset: 2 })
        );
        assert_eq!(state.igk_k.unwrap().as_defined_slice().unwrap(), &[1, 1, 0]);
    }

    #[test]
    fn empty_pool_has_no_minimum_count_error_or_vector_reads() {
        let xk = FArray::uninitialized([3, 1], [1, 1]).unwrap();
        let g = FArray::uninitialized([3, 1], [1, 1]).unwrap();
        let mut state = KlistState::new(0, xk);
        let npwx = crate::pw::n_plane_waves(1.0, state.nks, &state.xk, &g, 1).unwrap();
        assert_eq!(npwx, 0);
        state.init_igk(npwx, 1, &g, 1.0).unwrap();
        assert_eq!(state.igk_k.unwrap().shape(), [0, 0]);
        assert!(state.ngk.unwrap().is_empty());
        assert!(state.messages.is_empty());
    }
}
