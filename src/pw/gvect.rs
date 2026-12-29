//! QE 7.6 `Modules/recvec.f90`, module `gvect`.
//! Copyright (C) 2010 Quantum ESPRESSO group. GPL-2.0-or-later.
//!
//! Serial CPU implementation. MPI collectives and OpenACC data lifetimes
//! remain separate. The original ALLOCATABLE TARGET gg uses an optional
//! FPointer owner so a variable-cell gl aliases its live, mutable storage.

use super::PwKernelError;
use super::gvecs::serial_counts;
use crate::constants::eps8;
use crate::diagnostics::QeError;
use crate::fortran::{Complex64, FArray, FPointer, allocate, allocate_with, extent};

/// Rust owner for the SAVE variables. The two PROTECTED declarations are
/// accessed through read-only descriptor borrows.
#[derive(Debug)]
pub struct Gvect {
    pub ngm: i32,
    pub ngm_g: i32,
    pub ngl: i32,
    pub ngmx: i32,
    pub ecutrho: f64,
    pub gcutm: f64,
    pub gstart: Option<i32>,
    pub gg: Option<FPointer<f64, 1>>,
    gl: FPointer<f64, 1>,
    igtongl: Option<FArray<i32, 1>>,
    pub g: Option<FArray<f64, 2>>,
    pub mill: Option<FArray<i32, 2>>,
    pub ig_l2g: Option<FArray<i32, 1>>,
    pub mill_g: Option<FArray<i32, 2>>,
    pub eigts1: Option<FArray<Complex64, 2>>,
    pub eigts2: Option<FArray<Complex64, 2>>,
    pub eigts3: Option<FArray<Complex64, 2>>,
}

impl Default for Gvect {
    fn default() -> Self {
        Self {
            ngm: 0,
            ngm_g: 0,
            ngl: 0,
            ngmx: 0,
            ecutrho: 0.0,
            gcutm: 0.0,
            gstart: Some(2),
            gg: None,
            gl: FPointer::default(),
            igtongl: None,
            g: None,
            mill: None,
            ig_l2g: None,
            mill_g: None,
            eigts1: None,
            eigts2: None,
            eigts3: None,
        }
    }
}

impl Gvect {
    #[must_use]
    pub fn gl(&self) -> &FPointer<f64, 1> {
        &self.gl
    }

    #[must_use]
    pub fn igtongl(&self) -> Option<&FArray<i32, 1>> {
        self.igtongl.as_ref()
    }

    pub fn gvect_init(&mut self, ngm_: i32, comm: i32) -> Result<(), PwKernelError> {
        serial_counts(ngm_, comm, &mut self.ngm, &mut self.ngmx, &mut self.ngm_g);
        let count = extent(self.ngm);
        let occupied = PwKernelError::AlreadyAllocated;
        allocate_with(&mut self.gg, "gg", occupied, || {
            let mut target = FPointer::default();
            target.allocate([count], [1])?;
            Ok(target)
        })?;
        allocate(&mut self.g, [3, count], [1, 1], "g", occupied)?;
        allocate(&mut self.mill, [3, count], [1, 1], "mill", occupied)?;
        allocate(&mut self.ig_l2g, [count], [1], "ig_l2g", occupied)?;
        allocate(&mut self.igtongl, [count], [1], "igtongl", occupied)
    }

    /// Both source release routines use the same sequence except that the
    /// EXX path keeps mill_g, eigts1/2/3 and a separately allocated gl.
    fn release_grid(&mut self, release_global: bool) -> Result<(), PwKernelError> {
        if let Some(gg) = &mut self.gg {
            gg.deallocate()?;
            self.gg = None;
        }
        self.g = None;
        if release_global {
            self.mill_g = None;
        }
        self.mill = None;
        self.igtongl = None;
        self.ig_l2g = None;
        if release_global {
            self.eigts1 = None;
            self.eigts2 = None;
            self.eigts3 = None;
        }
        Ok(())
    }

    pub fn deallocate_gvect(&mut self, vc: Option<bool>) -> Result<(), PwKernelError> {
        let vc_ = vc.unwrap_or(false);
        if !vc_ && self.gl.associated()? {
            // A pointer associated with an ALLOCATABLE TARGET must not
            // deallocate the target; this indicates a mismatched vc flag.
            if self.gg.as_ref().is_some_and(|gg| self.gl.same_target(gg)) {
                return Err(PwKernelError::InvalidDeallocation("gl"));
            }
            self.gl.deallocate()?;
        }
        self.release_grid(true)
    }

    pub fn deallocate_gvect_exx(&mut self) -> Result<(), PwKernelError> {
        self.release_grid(false)
    }

    pub fn gshells(&mut self, vc: bool) -> Result<(), PwKernelError> {
        let Self {
            ngl,
            ngm,
            gg,
            gl,
            igtongl,
            ..
        } = self;
        let ngm = *ngm;
        // Keep reads lazy: an empty variable-cell run performs no map stores.
        let mut set_index = |ng, value| -> Result<(), PwKernelError> {
            igtongl
                .as_mut()
                .ok_or(PwKernelError::Unallocated("igtongl"))?
                .set([ng], value)?;
            Ok(())
        };
        if vc {
            *ngl = ngm;
            gl.associate(gg.as_ref().ok_or(PwKernelError::Unallocated("gg"))?)?;
            for ng in 1..=ngm {
                set_index(ng, ng)?;
            }
        } else {
            *ngl = 1;
            set_index(1, 1)?;
            let gg = gg
                .as_ref()
                .ok_or(PwKernelError::Unallocated("gg"))?
                .borrow()?;
            // Both passes compare adjacent entries. Comparing each entry
            // with the first member of its shell changes epsilon chains.
            let next_shell = |ng: i32| -> Result<bool, PwKernelError> {
                Ok(*gg.get([ng])? > *gg.get([ng - 1])? + eps8)
            };
            for ng in 2..=ngm {
                if next_shell(ng)? {
                    *ngl = ngl.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
                }
                set_index(ng, *ngl)?;
            }
            gl.allocate([extent(*ngl)], [1])?;
            gl.set([1], *gg.get([1])?)?;
            let mut igl = 1_i32;
            for ng in 2..=ngm {
                if next_shell(ng)? {
                    igl = igl.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
                    gl.set([igl], *gg.get([ng])?)?;
                }
            }
            if igl != *ngl {
                return Err(PwKernelError::Qe(QeError {
                    routine: "gshells",
                    message: "igl <> ngl",
                    code: *ngl,
                }));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fortran::{ArrayError, PointerError};
    use crate::pw::gvecs::Gvecs;

    fn with_norms(norms: &[f64]) -> Gvect {
        let mut state = Gvect::default();
        state
            .gvect_init(i32::try_from(norms.len()).unwrap(), 0)
            .unwrap();
        let gg = state.gg.as_ref().unwrap();
        for (index, &value) in norms.iter().enumerate() {
            gg.set_linear(index, value).unwrap();
        }
        state
    }

    #[test]
    fn local_maximum_and_global_count_keep_other_state_on_reallocation_failure() {
        let mut smooth = Gvecs {
            doublegrid: true,
            dual: 9.0,
            ..Gvecs::default()
        };
        smooth.gvecs_init(2, 0);
        assert_eq!((smooth.ngms, smooth.ngsx, smooth.ngms_g), (2, 2, 2));
        assert!(smooth.doublegrid);
        assert_eq!(smooth.dual, 9.0);
        let mut dense = with_norms(&[0.0, 1.0, 1.0]);
        assert_eq!(dense.gstart, Some(2));
        assert_eq!(
            dense.gvect_init(7, 0),
            Err(PwKernelError::AlreadyAllocated("gg"))
        );
        assert_eq!((dense.ngm, dense.ngmx, dense.ngm_g), (7, 7, 7));
        assert_eq!(dense.gg.unwrap().get([3]), Ok(1.0));
        assert_eq!(dense.g.unwrap().shape(), [3, 3]);
    }

    #[test]
    fn fixed_shells_compare_neighbours_and_copy_first_norm_before_exx_release() {
        let mut state = with_norms(&[0.0, eps8, 1.5 * eps8, 1.0, 1.0, 2.0]);
        state.gshells(false).unwrap();
        assert_eq!(state.ngl, 3);
        assert_eq!(
            state.igtongl().unwrap().as_defined_slice().unwrap(),
            &[1, 1, 1, 2, 2, 3]
        );
        let alias = state.gl().clone();
        state.gg.as_ref().unwrap().set([4], 99.0).unwrap();
        assert_eq!(
            alias.borrow().unwrap().as_defined_slice().unwrap(),
            &[0.0, 1.0, 2.0]
        );
        state.mill_g = Some(FArray::uninitialized([3, 6], [1, 1]).unwrap());
        state.eigts2 = Some(FArray::uninitialized([3, 1], [-1, 1]).unwrap());
        state.deallocate_gvect_exx().unwrap();
        assert_eq!(alias.get([2]), Ok(1.0));
        assert!(state.gg.is_none() && state.g.is_none() && state.mill.is_none());
        assert!(state.igtongl().is_none() && state.ig_l2g.is_none());
        assert!(state.mill_g.is_some() && state.eigts2.is_some());
        state.deallocate_gvect(None).unwrap();
        assert!(state.mill_g.is_none() && state.eigts2.is_none());
        assert_eq!(state.gl().associated(), Ok(false));
        assert_eq!(alias.associated(), Err(PointerError::DanglingTarget));
        assert_eq!((state.ngl, state.ngm), (3, 6));
    }

    #[test]
    fn variable_cell_shell_alias_follows_gg_and_expires_with_its_target() {
        let mut state = with_norms(&[0.0, 1.0, 1.0]);
        state.gshells(true).unwrap();
        assert_eq!(state.ngl, state.ngm);
        assert_eq!(
            state.igtongl().unwrap().as_defined_slice().unwrap(),
            &[1, 2, 3]
        );
        state.gg.as_ref().unwrap().set([3], 2.5).unwrap();
        assert_eq!(state.gl().get([3]), Ok(2.5));
        assert_eq!(
            state.deallocate_gvect(Some(false)),
            Err(PwKernelError::InvalidDeallocation("gl"))
        );
        assert_eq!(state.gl().get([3]), Ok(2.5));
        state.deallocate_gvect(Some(true)).unwrap();
        assert!(state.gg.is_none());
        assert_eq!(state.gl().associated(), Err(PointerError::DanglingTarget));
        state.gvect_init(1, 0).unwrap();
        assert_eq!(state.gl().associated(), Err(PointerError::DanglingTarget));
        state.gshells(true).unwrap();
        assert_eq!(state.gl().associated(), Ok(true));
    }

    #[test]
    fn incomplete_shell_count_leaves_prefix_and_existing_pointer_unchanged() {
        let mut state = with_norms(&[0.0, 1.0, 1.0]);
        state.gg.as_ref().unwrap().set_undefined([3]).unwrap();
        assert_eq!(
            state.gshells(false),
            Err(PwKernelError::Array(ArrayError::UndefinedElement {
                offset: 2
            }))
        );
        assert_eq!(state.ngl, 2);
        assert_eq!(state.igtongl().unwrap().defined(), &[true, true, false]);
        assert_eq!(
            state.gl().associated(),
            Err(PointerError::UndefinedAssociation)
        );
        assert_eq!(
            state.deallocate_gvect(None),
            Err(PwKernelError::Pointer(PointerError::UndefinedAssociation))
        );
        assert!(state.gg.is_some());
    }
}
