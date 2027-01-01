//! Checked storage and READ adapters shared by the UPF readers, the writer
//! and the converters. These are Rust helpers. Each public reader retains its
//! own error variants; the converters end with the first message.

use crate::fortran::list_read::{ListValue, RecordFile};
use crate::fortran::stream;
pub(super) use crate::fortran::workspace;
use crate::fortran::{ArrayError, FArray, FChar, extent};

#[derive(Debug)]
pub(super) struct UndefinedField(pub(super) &'static str);
#[derive(Debug)]
pub(super) struct IntegerOverflow;

#[derive(Debug)]
pub(super) enum AllocationError {
    AlreadyAllocated(&'static str),
    Array(ArrayError),
}

crate::diagnostics::wrap_errors!(AllocationError, Array(ArrayError));

macro_rules! displayed {
    ($($error:ty),+ $(,)?) => {$(
        impl std::fmt::Display for $error {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "UPF data: {self:?}")
            }
        }
        impl std::error::Error for $error {}
    )+};
}
displayed!(UndefinedField, IntegerOverflow, AllocationError);

// Keep diagnostics at the original reader boundary. The tests and callers
// distinguish undefined inputs, duplicate allocation and INTEGER overflow.
macro_rules! reader_errors {
    ($($reader:ty),+ $(,)?) => {$(
        crate::diagnostics::wrap_errors!($reader, Array(ArrayError));
        impl From<UndefinedField> for $reader {
            fn from(error: UndefinedField) -> Self {
                Self::UndefinedField(error.0)
            }
        }
        impl From<IntegerOverflow> for $reader {
            fn from(_: IntegerOverflow) -> Self {
                Self::IntegerOverflow
            }
        }
        impl From<AllocationError> for $reader {
            fn from(error: AllocationError) -> Self {
                match error {
                    AllocationError::AlreadyAllocated(name) => Self::AlreadyAllocated(name),
                    AllocationError::Array(error) => Self::Array(error),
                }
            }
        }
    )+};
}
reader_errors!(
    super::m_gth::GthError,
    super::read_ncpp::NcppError,
    super::read_psml_module::PsmlError,
    super::read_upf_new_module::UpfReadError,
    super::read_upf_v1_module::V1Error,
    super::read_uspp_module::UsppError,
);

// The XML and PSML readers propagate XML diagnostics identically.
macro_rules! xml_reader_error {
    ($reader:ty) => {
        impl From<super::xmltools::XmlError> for $reader {
            fn from(error: super::xmltools::XmlError) -> Self {
                Self::Xml(error)
            }
        }
    };
}
xml_reader_error!(super::read_psml_module::PsmlError);
xml_reader_error!(super::read_upf_new_module::UpfReadError);

pub(super) fn need<T>(value: Option<T>, name: &'static str) -> Result<T, UndefinedField> {
    value.ok_or(UndefinedField(name))
}

pub(super) fn allocated<T, const R: usize>(
    slot: &Option<FArray<T, R>>,
) -> Result<&FArray<T, R>, UndefinedField> {
    need(slot.as_ref(), "unallocated array")
}

pub(super) fn allocated_mut<T, const R: usize>(
    slot: &mut Option<FArray<T, R>>,
) -> Result<&mut FArray<T, R>, UndefinedField> {
    need(slot.as_mut(), "unallocated array")
}

/// One defined element of an allocated array.
pub(super) fn element<T: Copy, const R: usize>(
    slot: &Option<FArray<T, R>>,
    index: [i32; R],
) -> stream::Result<T> {
    Ok(*allocated(slot)?.get(index)?)
}

/// The elements 1:mesh of a column of an allocated array. The first of them
/// is `first`.
pub(super) fn column<T, const R: usize>(
    slot: &Option<FArray<T, R>>,
    mesh: i32,
    first: [i32; R],
) -> stream::Result<&[T]> {
    Ok(allocated(slot)?.section(first, extent(mesh))?)
}

/// An allocated array with the lower bounds one and the given elements.
pub(super) fn array<T, const R: usize>(
    shape: [i32; R],
    values: Vec<T>,
) -> Result<Option<FArray<T, R>>, ArrayError> {
    FArray::from_vec(shape.map(extent), [1; R], values).map(Some)
}

pub(super) fn allocate<T: Default + Clone, const R: usize>(
    slot: &mut Option<FArray<T, R>>,
    shape: [usize; R],
    lower: [i32; R],
    name: &'static str,
) -> Result<(), AllocationError> {
    crate::fortran::allocate(slot, shape, lower, name, AllocationError::AlreadyAllocated)
}

pub(super) fn allocate_one_based<T: Default + Clone, const R: usize>(
    slot: &mut Option<FArray<T, R>>,
    shape: [usize; R],
    name: &'static str,
) -> Result<(), AllocationError> {
    allocate(slot, shape, [1; R], name)
}

macro_rules! checked_integer {
    ($name:ident, $operation:ident) => {
        pub(super) fn $name(a: i32, b: i32) -> Result<i32, IntegerOverflow> {
            a.$operation(b).ok_or(IntegerOverflow)
        }
    };
}
checked_integer!(add, checked_add);
checked_integer!(sub, checked_sub);
checked_integer!(mul, checked_mul);

// The intermediate product is a source INTEGER before division by two.
pub(super) fn pair_count(n: i32) -> Result<i32, IntegerOverflow> {
    Ok(mul(n, add(n, 1)?)? / 2)
}

pub(super) fn pair_index(row: i32, column: i32) -> Result<i32, IntegerOverflow> {
    add(mul(column, sub(column, 1)?)? / 2, row)
}

pub(super) fn optional_linear<T: Copy, const R: usize>(
    a: &FArray<T, R>,
    offset: usize,
) -> Result<Option<T>, ArrayError> {
    let defined = a
        .defined()
        .get(offset)
        .ok_or(ArrayError::LinearIndexOutOfBounds {
            index: offset,
            size: a.len(),
        })?;
    Ok(defined.then(|| a.data()[offset]))
}

pub(super) fn linear<T: Copy, const R: usize>(
    a: &FArray<T, R>,
    offset: usize,
) -> Result<T, ArrayError> {
    optional_linear(a, offset)?.ok_or(ArrayError::UndefinedElement { offset })
}

pub(super) fn opt<T: Copy, const R: usize>(
    a: &FArray<T, R>,
    index: [i32; R],
) -> Result<Option<T>, ArrayError> {
    optional_linear(a, a.offset(index)?)
}

pub(super) fn put<T, const R: usize>(
    a: &mut FArray<T, R>,
    index: [i32; R],
    value: Option<T>,
) -> Result<(), ArrayError> {
    match value {
        Some(value) => a.set(index, value),
        None => a.set_undefined(index),
    }
}

pub(super) fn character<const N: usize>(v: Option<FChar<N>>) -> ListValue {
    ListValue::Character {
        width: N,
        value: v.map(|s| s.as_bytes().to_vec()),
    }
}
pub(super) trait Destination {
    fn value(&self) -> ListValue;
    fn assign(&mut self, value: ListValue);
}
macro_rules! destination {
    ($ty:ty,$variant:ident) => {
        impl Destination for Option<$ty> {
            fn value(&self) -> ListValue {
                ListValue::$variant(*self)
            }
            fn assign(&mut self, v: ListValue) {
                if let ListValue::$variant(v) = v {
                    *self = v
                } else {
                    unreachable!()
                }
            }
        }
    };
}
destination!(i32, Integer);
destination!(f64, Real);
destination!(bool, Logical);
impl<const N: usize> Destination for Option<FChar<N>> {
    fn value(&self) -> ListValue {
        character(*self)
    }
    fn assign(&mut self, v: ListValue) {
        if let ListValue::Character { value, .. } = v {
            *self = value.map(|v| FChar::from_bytes(&v))
        } else {
            unreachable!()
        }
    }
}

/// One element of an array as an item of a READ.
pub(super) struct Element<'a, T, const R: usize> {
    array: &'a mut FArray<T, R>,
    offset: usize,
}
pub(super) fn item<T, const R: usize>(
    array: &mut FArray<T, R>,
    index: [i32; R],
) -> Result<Element<'_, T, R>, ArrayError> {
    let offset = array.offset(index)?;
    Ok(Element { array, offset })
}
impl<T: Copy, const R: usize> Destination for Element<'_, T, R>
where
    Option<T>: Destination,
{
    fn value(&self) -> ListValue {
        let defined = self.array.defined()[self.offset];
        defined.then(|| self.array.data()[self.offset]).value()
    }
    fn assign(&mut self, value: ListValue) {
        let mut element = None;
        element.assign(value);
        match element {
            Some(value) => self.array.set_linear(self.offset, value),
            None => self.array.set_linear_undefined(self.offset),
        }
        .expect("an element of the array");
    }
}

// Assign the complete READ list in order even on an IOSTAT error. A Rust
// format error, in contrast, aborts before any assignments are made.
pub(super) fn read_with<E>(
    dst: &mut [&mut dyn Destination],
    read: impl FnOnce(&mut [ListValue]) -> Result<i32, E>,
) -> Result<i32, E> {
    let mut values = dst.iter().map(|d| d.value()).collect::<Vec<_>>();
    let status = read(&mut values)?;
    for (d, value) in dst.iter_mut().zip(values) {
        d.assign(value);
    }
    Ok(status)
}

pub(super) fn read_destinations(file: &mut RecordFile, dst: &mut [&mut dyn Destination]) -> i32 {
    let Ok(status) = read_with(dst, |values| {
        Ok::<_, std::convert::Infallible>(file.read_values(values).iostat)
    });
    status
}

macro_rules! read {
    ($reader:expr; $($dest:expr),+ $(,)?) => {
        $crate::upf::storage::read_destinations(
            &mut $reader.file,
            &mut [$(&mut $dest as &mut dyn $crate::upf::storage::Destination),+],
        )
    };
}
pub(super) use read;

pub(super) fn read_reals<E: From<ArrayError>, const R: usize>(
    a: &mut FArray<f64, R>,
    indices: &[[i32; R]],
    read: impl FnOnce(&mut [ListValue]) -> Result<i32, E>,
) -> Result<i32, E> {
    let mut values = indices
        .iter()
        .map(|idx| opt(a, *idx).map(ListValue::Real))
        .collect::<Result<Vec<_>, _>>()?;
    let status = read(&mut values)?;
    for (index, value) in indices.iter().zip(values) {
        let ListValue::Real(value) = value else {
            unreachable!()
        };
        put(a, *index, value)?;
    }
    Ok(status)
}

pub(super) fn read_real_list<const R: usize>(
    file: &mut RecordFile,
    a: &mut FArray<f64, R>,
    indices: &[[i32; R]],
) -> Result<i32, ArrayError> {
    read_reals(a, indices, |values| Ok(file.read_values(values).iostat))
}
