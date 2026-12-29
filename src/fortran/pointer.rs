//! Safe whole-array Fortran POINTER association and target lifetime.
//!
//! Association can be undefined, disassociated, live, or dangling after another
//! alias deallocates its target. NULLIFY only disassociates the selected pointer.
//! Array sections, remapping, scalar targets and external-memory targets are not
//! represented by this initial whole-array implementation.
use super::{ArrayError, FArray};
use std::cell::{Ref, RefCell, RefMut};
use std::fmt;
use std::rc::Rc;

type Target<T, const R: usize> = Rc<RefCell<Option<FArray<T, R>>>>;
#[derive(Debug)]
enum Association<T, const R: usize> {
    Undefined,
    Disassociated,
    Target(Target<T, R>),
}
#[derive(Debug)]
pub struct FPointer<T, const R: usize> {
    association: Association<T, R>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PointerError {
    UndefinedAssociation,
    Disassociated,
    DanglingTarget,
    BorrowConflict,
    Array(ArrayError),
}
impl fmt::Display for PointerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fortran pointer calling precondition: {self:?}")
    }
}
impl std::error::Error for PointerError {}
crate::diagnostics::wrap_errors!(PointerError, Array(ArrayError));
impl<T, const R: usize> Default for FPointer<T, R> {
    fn default() -> Self {
        Self {
            association: Association::Undefined,
        }
    }
}
impl<T, const R: usize> Clone for FPointer<T, R> {
    fn clone(&self) -> Self {
        Self {
            association: match &self.association {
                Association::Undefined => Association::Undefined,
                Association::Disassociated => Association::Disassociated,
                Association::Target(target) => Association::Target(Rc::clone(target)),
            },
        }
    }
}
impl<T, const R: usize> FPointer<T, R> {
    /// Compare target identity without touching its data. The caller checks
    /// liveness separately when it needs the status of an association.
    pub(crate) fn same_target(&self, other: &Self) -> bool {
        matches!(
            (&self.association, &other.association),
            (Association::Target(a), Association::Target(b)) if Rc::ptr_eq(a, b)
        )
    }

    pub fn undefine(&mut self) {
        self.association = Association::Undefined;
    }
    pub fn nullify(&mut self) {
        self.association = Association::Disassociated;
    }
    pub fn associated(&self) -> Result<bool, PointerError> {
        match &self.association {
            Association::Undefined => Err(PointerError::UndefinedAssociation),
            Association::Disassociated => Ok(false),
            Association::Target(target) => {
                if target
                    .try_borrow()
                    .map_err(|_| PointerError::BorrowConflict)?
                    .is_some()
                {
                    Ok(true)
                } else {
                    Err(PointerError::DanglingTarget)
                }
            }
        }
    }
    /// Pointer assignment copies association status, including undefined status,
    /// without accessing the target (Fortran 2018 10.2.2.3(2)).
    pub fn associate(&mut self, source: &Self) -> Result<(), PointerError> {
        self.association = match &source.association {
            Association::Disassociated => Association::Disassociated,
            Association::Target(target) => Association::Target(Rc::clone(target)),
            Association::Undefined => Association::Undefined,
        };
        Ok(())
    }
    fn target(&self) -> Result<&Target<T, R>, PointerError> {
        match &self.association {
            Association::Undefined => Err(PointerError::UndefinedAssociation),
            Association::Disassociated => Err(PointerError::Disassociated),
            Association::Target(target) => Ok(target),
        }
    }
    pub fn borrow(&self) -> Result<Ref<'_, FArray<T, R>>, PointerError> {
        let value = self
            .target()?
            .try_borrow()
            .map_err(|_| PointerError::BorrowConflict)?;
        Ref::filter_map(value, Option::as_ref).map_err(|_| PointerError::DanglingTarget)
    }
    pub fn borrow_mut(&self) -> Result<RefMut<'_, FArray<T, R>>, PointerError> {
        let value = self
            .target()?
            .try_borrow_mut()
            .map_err(|_| PointerError::BorrowConflict)?;
        RefMut::filter_map(value, Option::as_mut).map_err(|_| PointerError::DanglingTarget)
    }
    pub fn deallocate(&mut self) -> Result<(), PointerError> {
        {
            let target = self.target()?;
            let mut target = target
                .try_borrow_mut()
                .map_err(|_| PointerError::BorrowConflict)?;
            if target.take().is_none() {
                return Err(PointerError::DanglingTarget);
            }
        }
        self.nullify();
        Ok(())
    }
    pub fn set(&self, indices: [i32; R], value: T) -> Result<(), PointerError> {
        self.borrow_mut()?.set(indices, value)?;
        Ok(())
    }
    pub fn set_linear(&self, index: usize, value: T) -> Result<(), PointerError> {
        self.borrow_mut()?.set_linear(index, value)?;
        Ok(())
    }
    pub fn set_undefined(&self, indices: [i32; R]) -> Result<(), PointerError> {
        self.borrow_mut()?.set_undefined(indices)?;
        Ok(())
    }
    pub fn set_linear_undefined(&self, index: usize) -> Result<(), PointerError> {
        self.borrow_mut()?.set_linear_undefined(index)?;
        Ok(())
    }
}
impl<T: Clone, const R: usize> FPointer<T, R> {
    pub fn get(&self, indices: [i32; R]) -> Result<T, PointerError> {
        Ok(self.borrow()?.get(indices)?.clone())
    }
    pub fn fill(&self, value: T) -> Result<(), PointerError> {
        self.borrow_mut()?.fill(value);
        Ok(())
    }
}
impl<T: Default + Clone, const R: usize> FPointer<T, R> {
    /// ALLOCATE creates a new target even if this pointer is already associated.
    /// Existing aliases retain the previous target and its contents.
    pub fn allocate(&mut self, shape: [usize; R], lower: [i32; R]) -> Result<(), PointerError> {
        let array = FArray::uninitialized(shape, lower)?;
        self.association = Association::Target(Rc::new(RefCell::new(Some(array))));
        Ok(())
    }
}
