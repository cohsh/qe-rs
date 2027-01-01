use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArrayError {
    RankZero,
    SizeOverflow,
    BoundOverflow {
        axis: usize,
    },
    LengthMismatch {
        expected: usize,
        actual: usize,
    },
    IndexOutOfBounds {
        axis: usize,
        index: i32,
        lower: i32,
        extent: usize,
    },
    LinearIndexOutOfBounds {
        index: usize,
        size: usize,
    },
    UndefinedElement {
        offset: usize,
    },
    AllocationFailure,
}

impl fmt::Display for ArrayError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fortran array calling precondition: {self:?}")
    }
}

impl std::error::Error for ArrayError {}

/// Column-major allocatable array, with explicit lower bounds and definedness.
///
/// Unwritten storage has a safe Rust backing value but is not a defined result.
/// Consumers must check the mask or use `get`/`as_defined_slice`. This prevents
/// a zero-filled allocation from being mistaken for a computed Fortran value.
#[derive(Clone, Debug, PartialEq)]
pub struct FArray<T, const R: usize> {
    shape: [usize; R],
    lower_bounds: [i32; R],
    data: Vec<T>,
    defined: Vec<bool>,
}

fn layout<const R: usize>(
    shape: [usize; R],
    mut lower: [i32; R],
) -> Result<(usize, [i32; R]), ArrayError> {
    if R == 0 {
        return Err(ArrayError::RankZero);
    }
    let mut size = if shape.contains(&0) { 0_usize } else { 1_usize };
    for axis in 0..R {
        if shape[axis] == 0 {
            // LBOUND/UBOUND of an allocated zero-extent dimension are 1/0.
            lower[axis] = 1;
        } else {
            let extent =
                i64::try_from(shape[axis]).map_err(|_| ArrayError::BoundOverflow { axis })?;
            let upper = i64::from(lower[axis])
                .checked_add(extent - 1)
                .ok_or(ArrayError::BoundOverflow { axis })?;
            if upper > i64::from(i32::MAX) {
                return Err(ArrayError::BoundOverflow { axis });
            }
        }
        size = size
            .checked_mul(shape[axis])
            .ok_or(ArrayError::SizeOverflow)?;
    }
    Ok((size, lower))
}

fn mask(size: usize, value: bool) -> Result<Vec<bool>, ArrayError> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(size)
        .map_err(|_| ArrayError::AllocationFailure)?;
    result.resize(size, value);
    Ok(result)
}

impl<T, const R: usize> FArray<T, R> {
    pub fn from_vec(
        shape: [usize; R],
        lower_bounds: [i32; R],
        data: Vec<T>,
    ) -> Result<Self, ArrayError> {
        let (size, lower_bounds) = layout(shape, lower_bounds)?;
        if size != data.len() {
            return Err(ArrayError::LengthMismatch {
                expected: size,
                actual: data.len(),
            });
        }
        Ok(Self {
            shape,
            lower_bounds,
            data,
            defined: mask(size, true)?,
        })
    }

    #[must_use]
    pub const fn shape(&self) -> [usize; R] {
        self.shape
    }
    #[must_use]
    pub const fn lower_bounds(&self) -> [i32; R] {
        self.lower_bounds
    }
    #[must_use]
    pub fn data(&self) -> &[T] {
        &self.data
    }
    #[must_use]
    pub fn defined(&self) -> &[bool] {
        &self.defined
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.data.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    fn check_index(&self, axis: usize, index: i32, lower: i32) -> Result<(), ArrayError> {
        let delta = i64::from(index) - i64::from(lower);
        if delta < 0 || delta as u64 >= self.shape[axis] as u64 {
            return Err(ArrayError::IndexOutOfBounds {
                axis,
                index,
                lower,
                extent: self.shape[axis],
            });
        }
        Ok(())
    }

    /// Map one-based dummy subscripts to a conforming actual array without
    /// reading it. This does not change strides or reinterpret sequence storage.
    pub(crate) fn rebase(&self, mut indices: [i32; R]) -> Result<[i32; R], ArrayError> {
        for (axis, index) in indices.iter_mut().enumerate() {
            self.check_index(axis, *index, 1)?;
            // layout() has already checked the upper bound of the actual.
            *index = self.lower_bounds[axis] + (*index - 1);
        }
        Ok(indices)
    }

    pub fn offset(&self, indices: [i32; R]) -> Result<usize, ArrayError> {
        for (axis, &index) in indices.iter().enumerate() {
            self.check_index(axis, index, self.lower_bounds[axis])?;
        }
        let mut offset = 0;
        let mut stride = 1;
        for (axis, &index) in indices.iter().enumerate() {
            let delta = i64::from(index) - i64::from(self.lower_bounds[axis]);
            offset += delta as usize * stride;
            stride *= self.shape[axis];
        }
        Ok(offset)
    }

    pub fn set(&mut self, indices: [i32; R], value: T) -> Result<(), ArrayError> {
        let offset = self.offset(indices)?;
        self.set_linear(offset, value)
    }

    pub fn set_linear(&mut self, offset: usize, value: T) -> Result<(), ArrayError> {
        let size = self.len();
        let slot = self
            .data
            .get_mut(offset)
            .ok_or(ArrayError::LinearIndexOutOfBounds {
                index: offset,
                size,
            })?;
        *slot = value;
        self.defined[offset] = true;
        Ok(())
    }

    pub fn set_undefined(&mut self, indices: [i32; R]) -> Result<(), ArrayError> {
        let offset = self.offset(indices)?;
        self.set_linear_undefined(offset)
    }

    /// Whole-actual INTENT(OUT) invalidation, including an unwritten suffix.
    /// Neither the descriptor nor the backing bytes are reset.
    pub(crate) fn undefine(&mut self) {
        self.defined.fill(false);
    }

    pub fn set_linear_undefined(&mut self, offset: usize) -> Result<(), ArrayError> {
        let size = self.len();
        let slot = self
            .defined
            .get_mut(offset)
            .ok_or(ArrayError::LinearIndexOutOfBounds {
                index: offset,
                size,
            })?;
        *slot = false;
        Ok(())
    }

    pub fn get(&self, indices: [i32; R]) -> Result<&T, ArrayError> {
        let offset = self.offset(indices)?;
        if !self.defined[offset] {
            return Err(ArrayError::UndefinedElement { offset });
        }
        Ok(&self.data[offset])
    }

    /// Borrow the defined elements first(1):first(1)+count-1 of a column.
    /// The other subscripts of `first` select the column.
    pub(crate) fn section(&self, first: [i32; R], count: usize) -> Result<&[T], ArrayError> {
        if count == 0 {
            return Ok(&[]);
        }
        let start = self.offset(first)?;
        let last = i32::try_from(count - 1)
            .ok()
            .and_then(|n| first[0].checked_add(n))
            .ok_or(ArrayError::BoundOverflow { axis: 0 })?;
        self.check_index(0, last, self.lower_bounds[0])?;
        let range = start..start + count;
        if let Some(i) = self.defined[range.clone()].iter().position(|&flag| !flag) {
            return Err(ArrayError::UndefinedElement { offset: start + i });
        }
        Ok(&self.data[range])
    }

    pub fn as_defined_slice(&self) -> Result<&[T], ArrayError> {
        if let Some(offset) = self.defined.iter().position(|&flag| !flag) {
            return Err(ArrayError::UndefinedElement { offset });
        }
        Ok(&self.data)
    }

    /// Borrow an already-defined contiguous prefix without observing or
    /// defining a suffix. Explicit-shape Fortran dummies may be sequence
    /// associated with this prefix of a larger actual array.
    pub fn defined_prefix_mut(&mut self, count: usize) -> Result<&mut [T], ArrayError> {
        if count > self.len() {
            return Err(ArrayError::LinearIndexOutOfBounds {
                index: count - 1,
                size: self.len(),
            });
        }
        if let Some(offset) = self.defined[..count].iter().position(|&flag| !flag) {
            return Err(ArrayError::UndefinedElement { offset });
        }
        Ok(&mut self.data[..count])
    }
}

impl<T: Default + Clone, const R: usize> FArray<T, R> {
    pub fn uninitialized(shape: [usize; R], lower_bounds: [i32; R]) -> Result<Self, ArrayError> {
        let (size, lower_bounds) = layout(shape, lower_bounds)?;
        let data = super::workspace(size, ArrayError::AllocationFailure)?;
        Ok(Self {
            shape,
            lower_bounds,
            data,
            defined: mask(size, false)?,
        })
    }
}

impl<T: Clone, const R: usize> FArray<T, R> {
    pub fn fill(&mut self, value: T) {
        self.data.fill(value);
        self.defined.fill(true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_section_stays_in_its_column_and_must_be_defined() {
        let mut a = FArray::from_vec([3, 2], [0, 1], vec![1, 2, 3, 4, 5, 6]).unwrap();
        assert_eq!(a.section([1, 2], 2).unwrap(), [5, 6]);
        assert_eq!(a.section([9, 9], 0).unwrap(), [0; 0]);
        // Two elements remain from the lower bound plus one on.
        assert!(matches!(
            a.section([1, 1], 3),
            Err(ArrayError::IndexOutOfBounds { index: 3, .. })
        ));
        a.set_undefined([2, 2]).unwrap();
        assert_eq!(
            a.section([0, 2], 3),
            Err(ArrayError::UndefinedElement { offset: 5 })
        );
    }
}
