//! Independently authored safe storage for in-place dense-matrix ports.
//!
//! A buffer is borrowed once. Descriptors carry offsets rather than Rust
//! references, so logically disjoint submatrices with overlapping bounding
//! ranges can be accessed without unsafe code, cloning, or aliasing references.
//! Kernels retain their source argument checks and access order. Descriptors
//! themselves do not read storage, including unused triangular/unit diagonals.

use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DenseError {
    IntegerOverflow,
    InvalidBuffer {
        buffer: usize,
    },
    InsufficientStorage {
        array: &'static str,
        required: usize,
        actual: usize,
    },
    ReadOnly {
        array: &'static str,
    },
}
impl fmt::Display for DenseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Dense storage: {self:?}")
    }
}
impl std::error::Error for DenseError {}

pub(crate) enum Buffer<'a, T = f64> {
    Read(&'a [T]),
    Write(&'a mut [T]),
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct Mat {
    pub buffer: usize,
    pub base: usize,
    pub label: &'static str,
}
impl Mat {
    pub const fn new(buffer: usize, base: usize, label: &'static str) -> Self {
        Self {
            buffer,
            base,
            label,
        }
    }
    pub fn sub(self, i: usize, j: usize, ld: usize) -> Result<Self, DenseError> {
        let base = j
            .checked_mul(ld)
            .and_then(|v| v.checked_add(i))
            .and_then(|v| v.checked_add(self.base))
            .ok_or(DenseError::IntegerOverflow)?;
        Ok(Self { base, ..self })
    }
    pub const fn vector(self) -> VecView {
        VecView::new(self.buffer, self.base, self.label)
    }
}
#[derive(Clone, Copy, Debug)]
pub(crate) struct VecView {
    pub buffer: usize,
    pub base: usize,
    pub label: &'static str,
}
impl VecView {
    pub const fn new(buffer: usize, base: usize, label: &'static str) -> Self {
        Self {
            buffer,
            base,
            label,
        }
    }
    pub fn shift(self, offset: usize) -> Result<Self, DenseError> {
        Ok(Self {
            base: self
                .base
                .checked_add(offset)
                .ok_or(DenseError::IntegerOverflow)?,
            ..self
        })
    }
    pub fn sub(self, offset: usize) -> Result<Self, DenseError> {
        self.shift(offset)
    }
    pub const fn matrix(self) -> Mat {
        Mat::new(self.buffer, self.base, self.label)
    }
}
pub(crate) struct Storage<'a, T = f64> {
    buffers: Vec<Buffer<'a, T>>,
}
impl<'a, T: Copy> Storage<'a, T> {
    pub fn new(buffers: Vec<Buffer<'a, T>>) -> Self {
        Self { buffers }
    }
    fn read_buffer(&self, buffer: usize) -> Result<&[T], DenseError> {
        match self
            .buffers
            .get(buffer)
            .ok_or(DenseError::InvalidBuffer { buffer })?
        {
            Buffer::Read(values) => Ok(values),
            Buffer::Write(values) => Ok(values),
        }
    }
    fn write_buffer(&mut self, view: VecView) -> Result<&mut [T], DenseError> {
        match self
            .buffers
            .get_mut(view.buffer)
            .ok_or(DenseError::InvalidBuffer {
                buffer: view.buffer,
            })? {
            Buffer::Read(_) => Err(DenseError::ReadOnly { array: view.label }),
            Buffer::Write(values) => Ok(values),
        }
    }
    pub fn slice(&self, view: VecView) -> Result<&[T], DenseError> {
        let values = self.read_buffer(view.buffer)?;
        values
            .get(view.base..)
            .ok_or(DenseError::InsufficientStorage {
                array: view.label,
                required: view.base,
                actual: values.len(),
            })
    }
    pub fn slice_mut(&mut self, view: VecView) -> Result<&mut [T], DenseError> {
        let values = self.write_buffer(view)?;
        let actual = values.len();
        values
            .get_mut(view.base..)
            .ok_or(DenseError::InsufficientStorage {
                array: view.label,
                required: view.base,
                actual,
            })
    }
    pub fn vget(&self, view: VecView, index: usize) -> Result<T, DenseError> {
        let index = view
            .base
            .checked_add(index)
            .ok_or(DenseError::IntegerOverflow)?;
        let values = self.read_buffer(view.buffer)?;
        values
            .get(index)
            .copied()
            .ok_or(DenseError::InsufficientStorage {
                array: view.label,
                required: index.checked_add(1).ok_or(DenseError::IntegerOverflow)?,
                actual: values.len(),
            })
    }
    pub fn vset(&mut self, view: VecView, index: usize, value: T) -> Result<(), DenseError> {
        let index = view
            .base
            .checked_add(index)
            .ok_or(DenseError::IntegerOverflow)?;
        let values = self.write_buffer(view)?;
        let actual = values.len();
        let slot = values
            .get_mut(index)
            .ok_or(DenseError::InsufficientStorage {
                array: view.label,
                required: index.checked_add(1).ok_or(DenseError::IntegerOverflow)?,
                actual,
            })?;
        *slot = value;
        Ok(())
    }
    pub fn get(&self, mat: Mat, i: usize, j: usize, ld: usize) -> Result<T, DenseError> {
        self.vget(mat.sub(i, j, ld)?.vector(), 0)
    }
    pub fn set(
        &mut self,
        mat: Mat,
        i: usize,
        j: usize,
        ld: usize,
        value: T,
    ) -> Result<(), DenseError> {
        self.vset(mat.sub(i, j, ld)?.vector(), 0, value)
    }
}

pub(crate) fn vector_layout(n: i32, inc: i32) -> Result<(i64, i64), DenseError> {
    let step = i64::from(inc);
    let span = i64::from(n - 1) * step;
    let start = if inc < 0 { -span } else { 0 };
    let last = start + span;
    if [start + 1, last + 1, last + step + 1]
        .iter()
        .any(|&i| i < i64::from(i32::MIN) || i > i64::from(i32::MAX))
    {
        return Err(DenseError::IntegerOverflow);
    }
    Ok((start, step))
}

/// Existing DSCAL on a single scoped mutable borrow, including quick returns.
pub(crate) fn dscal_in(
    s: &mut Storage<'_>,
    n: i32,
    da: f64,
    x: VecView,
    incx: i32,
) -> Result<(), DenseError> {
    if n <= 0 || incx <= 0 {
        return Ok(());
    }
    crate::blas::vector::DSCAL(n, da, s.slice_mut(x)?, incx).map_err(|e| match e {
        crate::blas::vector::VectorError::IndexOverflow => DenseError::IntegerOverflow,
        crate::blas::vector::VectorError::InsufficientStorage {
            array,
            required,
            actual,
        } => DenseError::InsufficientStorage {
            array,
            required,
            actual,
        },
    })
}
pub(crate) fn dswap_in(
    s: &mut Storage<'_>,
    n: i32,
    x: VecView,
    incx: i32,
    y: VecView,
    incy: i32,
) -> Result<(), DenseError> {
    if n <= 0 {
        return Ok(());
    }
    let (sx, dx) = vector_layout(n, incx)?;
    let (sy, dy) = vector_layout(n, incy)?;
    for i in 0..i64::from(n) {
        let (ix, iy) = ((sx + i * dx) as usize, (sy + i * dy) as usize);
        let temp = s.vget(x, ix)?;
        let other = s.vget(y, iy)?;
        s.vset(x, ix, other)?;
        s.vset(y, iy, temp)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_owner_keeps_disjoint_logical_blocks_and_padding() {
        let mut values: Vec<_> = (0..24).map(f64::from).collect();
        let mut s = Storage::new(vec![Buffer::Write(&mut values)]);
        let a = Mat::new(0, 0, "a");
        let b = a.sub(2, 0, 6).unwrap();
        let v = s.get(a, 0, 1, 6).unwrap();
        s.set(b, 0, 2, 6, v).unwrap();
        assert_eq!(s.get(a, 0, 1, 6).unwrap(), 6.);
        assert_eq!(s.get(b, 0, 2, 6).unwrap(), 6.);
        assert_eq!(s.get(a, 5, 1, 6).unwrap(), 11.);
    }
    #[test]
    fn descriptors_do_not_touch_missing_or_read_only_storage() {
        let mut s = Storage::new(vec![Buffer::Read(&[])]);
        let missing = Mat::new(99, usize::MAX, "unit diagonal");
        assert!(missing.sub(1, 0, 1).is_err());
        assert_eq!(
            s.get(Mat::new(0, 0, "a"), 0, 0, 1),
            Err(DenseError::InsufficientStorage {
                array: "a",
                required: 1,
                actual: 0
            })
        );
        assert_eq!(
            s.vset(VecView::new(0, 0, "a"), 0, 0.),
            Err(DenseError::ReadOnly { array: "a" })
        );
        dscal_in(&mut s, 0, 1., missing.vector(), 1).unwrap();
        assert!(s.slice(VecView::new(0, 0, "a")).unwrap().is_empty());
    }
    #[test]
    fn shared_vectors_preserve_bits_and_negative_stride() {
        let mut values = [f64::from_bits(0x7ff8000000000042), -0., 1., 9., 8., 7.];
        let mut s = Storage::new(vec![Buffer::Write(&mut values)]);
        dswap_in(
            &mut s,
            3,
            VecView::new(0, 0, "x"),
            -1,
            VecView::new(0, 3, "y"),
            1,
        )
        .unwrap();
        assert_eq!(
            s.vget(VecView::new(0, 3, "y"), 2).unwrap().to_bits(),
            0x7ff8000000000042
        );
        assert_eq!(
            s.vget(VecView::new(0, 3, "y"), 1).unwrap().to_bits(),
            (-0_f64).to_bits()
        );
        assert_eq!(vector_layout(2, i32::MAX), Err(DenseError::IntegerOverflow));
    }
}
