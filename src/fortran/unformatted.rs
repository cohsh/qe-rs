//! Little-endian sequential unformatted READ with four-byte record markers.
//! Shared by the serial QE density reader and PHonon/PH/epa.f90.
//! Adapted from the qe-rs translation of QE 7.6 Modules/io_base.f90,
//! Copyright (C) 2016-2017 Quantum ESPRESSO Foundation.
//! Original by Paolo Giannozzi, based on work by Carlo Cavazzoni.
//! GPL-2.0-or-later. Shared record handling, 2027-01-01.

use super::{Complex64, FChar, stream::Result};
use std::io::Read;

pub(crate) fn record_size(count: usize, bytes: usize) -> Result<[u8; 4]> {
    Ok(i32::try_from(count.checked_mul(bytes).ok_or("record too large")?)?.to_le_bytes())
}

/// Elements in file order. Nest fixed arrays with the fastest index inside.
pub(crate) trait Item: Sized {
    const WIDTH: usize;
    fn decode(bytes: &[u8]) -> Self;
}

impl Item for i32 {
    const WIDTH: usize = 4;
    fn decode(bytes: &[u8]) -> Self {
        Self::from_le_bytes(bytes.try_into().expect("one INTEGER"))
    }
}

impl Item for f64 {
    const WIDTH: usize = 8;
    fn decode(bytes: &[u8]) -> Self {
        Self::from_le_bytes(bytes.try_into().expect("one REAL(DP)"))
    }
}

impl Item for Complex64 {
    const WIDTH: usize = 2 * f64::WIDTH;
    fn decode(bytes: &[u8]) -> Self {
        let (re, im) = bytes.split_at(f64::WIDTH);
        Self {
            re: f64::decode(re),
            im: f64::decode(im),
        }
    }
}

impl<const N: usize> Item for FChar<N> {
    const WIDTH: usize = N;
    fn decode(bytes: &[u8]) -> Self {
        Self::from_bytes(bytes)
    }
}

impl<T: Item, const N: usize> Item for [T; N] {
    const WIDTH: usize = N * T::WIDTH;
    fn decode(bytes: &[u8]) -> Self {
        std::array::from_fn(|i| T::decode(&bytes[i * T::WIDTH..(i + 1) * T::WIDTH]))
    }
}

pub(crate) struct Records<R> {
    input: R,
    exact: Option<&'static str>,
}

impl<R: Read> Records<R> {
    /// A Fortran READ discards the record after the final list item.
    pub(crate) fn new(input: R) -> Self {
        Self { input, exact: None }
    }

    /// Require one physical record with both markers equal to the size
    /// determined by the caller. Reject a different size before reading data.
    pub(crate) fn exact(input: R, message: &'static str) -> Self {
        Self {
            input,
            exact: Some(message),
        }
    }

    fn marker(&mut self) -> Result<i32> {
        let mut marker = [0; 4];
        self.input.read_exact(&mut marker)?;
        Ok(i32::from_le_bytes(marker))
    }

    pub(crate) fn read<T: Item>(&mut self) -> Result<T> {
        Ok(self.read_record(1)?.pop().expect("one item"))
    }

    pub(crate) fn skip(&mut self, count: usize) -> Result<()> {
        for _ in 0..count {
            self.read_record::<i32>(0)?;
        }
        Ok(())
    }

    pub(crate) fn read_record<T: Item>(&mut self, count: usize) -> Result<Vec<T>> {
        if T::WIDTH == 0 {
            return Err("zero-width unformatted item".into());
        }
        let expected = self
            .exact
            .map(|_| record_size(count, T::WIDTH))
            .transpose()?;
        let error = self.exact.unwrap_or("wrong unformatted record length");
        let mut data = Vec::new();
        // A large coupling matrix can span GNU subrecords, even in the
        // middle of a complex number. Retain only one block of raw bytes.
        let mut block = vec![0; T::WIDTH.max(8192)];
        let mut partial = 0;
        let mut previous = false;
        loop {
            let head = self.marker()?;
            if expected.is_some_and(|size| head.to_le_bytes() != size) {
                return Err(error.into());
            }
            let length = head.checked_abs().ok_or(error)?;
            let mut remaining = length as usize;
            while remaining > 0 {
                let n = remaining.min(block.len() - partial);
                self.input.read_exact(&mut block[partial..partial + n])?;
                remaining -= n;
                if data.len() == count {
                    continue;
                }
                let end = partial + n;
                let items = (end / T::WIDTH).min(count - data.len());
                data.try_reserve(items)?;
                let consumed = items * T::WIDTH;
                data.extend(block[..consumed].chunks_exact(T::WIDTH).map(T::decode));
                partial = if data.len() == count {
                    0
                } else {
                    end - consumed
                };
                block.copy_within(end - partial..end, 0);
            }
            let tail = if previous { -length } else { length };
            if self.marker()? != tail {
                return Err(error.into());
            }
            if head >= 0 {
                break;
            }
            previous = true;
        }
        if data.len() != count {
            return Err(error.into());
        }
        Ok(data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_read_list_discards_the_suffix_only_in_fortran_mode() -> Result<()> {
        let bytes = [8, 1, 0, 8, 0, 0, 4, 7, 4].map(i32::to_le_bytes);
        let mut input = Records::new(bytes.as_flattened());
        assert_eq!(input.read::<i32>()?, 1);
        input.skip(1)?;
        assert_eq!(input.read::<i32>()?, 7);

        let mut source = bytes.as_flattened();
        let error = Records::exact(&mut source, "wrong density record length")
            .read::<i32>()
            .unwrap_err();
        assert_eq!(error.to_string(), "wrong density record length");
        assert_eq!(source, &bytes.as_flattened()[4..]);
        Ok(())
    }

    #[test]
    fn continuation_inside_an_integer_checks_the_trailing_sign() -> Result<()> {
        let mut bytes = [
            (-2i32).to_le_bytes().as_slice(),
            &[1, 2],
            &2i32.to_le_bytes(),
            &2i32.to_le_bytes(),
            &[3, 4],
            &(-2i32).to_le_bytes(),
        ]
        .concat();
        assert_eq!(Records::new(bytes.as_slice()).read::<i32>()?, 0x04030201);
        bytes[16..].copy_from_slice(&2i32.to_le_bytes());
        assert!(Records::new(bytes.as_slice()).read::<i32>().is_err());
        Ok(())
    }
}
