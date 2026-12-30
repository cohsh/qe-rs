//! Serial complex Wave transforms from QE 7.6, GPL-2.0-or-later.
//! FFTXlib/src/{fft_scalar.FFTW,fft_fwinv}.f90 and Modules/fft_wave.f90,
//! Copyright (C) Quantum ESPRESSO group. FFTXlib/src/fft_helper_subroutines.f90,
//! Copyright (C) Quantum ESPRESSO Foundation. Rust translation, 2026-12-30.
//!
//! The QE driver defines the axis order, sparse sticks, normalization and
//! coefficient maps. The one-dimensional provider below is an independent
//! radix-two implementation. No FFTW code or external library is linked.

use super::PwKernelError;
use super::fft_types::fft_type_descriptor;
use crate::constants::tpi;
use crate::fortran::{ArrayError, Complex64, workspace};
use crate::precision::{complex_difference, complex_product, complex_sum, scale_parts};

/// The shape and active sticks are fixed when the plane-wave basis is built.
/// A single table serves all three axes and both signs of the transform.
#[derive(Debug)]
pub struct WaveFft {
    nx: usize,
    ny: usize,
    nz: usize,
    nnr: usize,
    do_fft_z: Vec<bool>,
    do_fft_y: Vec<bool>,
    roots: Vec<Complex64>,
}

pub(super) fn storage(actual: usize, expected: usize) -> Result<(), PwKernelError> {
    if actual != expected {
        return Err(ArrayError::LengthMismatch { expected, actual }.into());
    }
    Ok(())
}

impl WaveFft {
    pub(super) fn new(dfft: &fft_type_descriptor) -> Result<Self, PwKernelError> {
        if dfft.lpara {
            return Err(PwKernelError::UnsupportedMpi);
        }
        let dims = [dfft.nr1, dfft.nr2, dfft.nr3];
        if dfft.lgamma
            || dims != [dfft.nr1x, dfft.nr2x, dfft.nr3x]
            || dims
                .iter()
                .any(|&n| n <= 0 || !(n as usize).is_power_of_two())
        {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        let nnr = dfft
            .nr1
            .checked_mul(dfft.nr2)
            .and_then(|n| n.checked_mul(dfft.nr3))
            .ok_or(PwKernelError::IntegerOverflow)? as usize;
        let [nx, ny, nz] = dims.map(|n| n as usize);
        let mut do_fft_z = workspace(nx * ny, ArrayError::AllocationFailure)?;
        let mut do_fft_y = workspace(nx, ArrayError::AllocationFailure)?;
        // All G inside the supplied sphere can support a selected k+G.
        let nl = dfft.nl.as_ref().ok_or(PwKernelError::Unallocated("nl"))?;
        for &i in nl.as_defined_slice()? {
            if i < 1 || i as usize > nnr {
                return Err(PwKernelError::UnsupportedWaveGrid);
            }
            let stick = (i as usize - 1) % (nx * ny);
            do_fft_z[stick] = true;
            do_fft_y[stick % nx] = true;
        }
        let longest = nx.max(ny).max(nz);
        let mut roots = workspace(longest / 2, ArrayError::AllocationFailure)?;
        for (j, w) in roots.iter_mut().enumerate() {
            // The quarter turn is exactly representable in binary64.
            let (im, re) = if j * 4 == longest {
                (1., 0.)
            } else {
                (tpi * j as f64 / longest as f64).sin_cos()
            };
            *w = Complex64 { re, im };
        }
        Ok(Self {
            nx,
            ny,
            nz,
            nnr,
            do_fft_z,
            do_fft_y,
            roots,
        })
    }

    pub fn nnr(&self) -> usize {
        self.nnr
    }

    /// One strided line, with the first array subscript varying fastest.
    fn line(&self, f: &mut [Complex64], base: usize, stride: usize, len: usize, inverse: bool) {
        if len == 1 {
            return;
        }
        let shift = usize::BITS - len.trailing_zeros();
        for i in 0..len {
            let j = i.reverse_bits() >> shift;
            if i < j {
                f.swap(base + i * stride, base + j * stride);
            }
        }
        let mut half = 1;
        while half < len {
            let step = self.roots.len() / half;
            for start in (0..len).step_by(2 * half) {
                for j in 0..half {
                    let k = base + (start + j) * stride;
                    let l = k + half * stride;
                    let w = self.roots[j * step];
                    let a = f[k];
                    let b = if j == 0 {
                        f[l]
                    } else {
                        complex_product(if inverse { w } else { w.conj() }, f[l])
                    };
                    f[k] = complex_sum(a, b);
                    f[l] = complex_difference(a, b);
                }
            }
            half *= 2;
        }
    }

    /// QE cfft3ds with howmany=1. Transform Z, Y, X on the way to real
    /// space and X, Y, Z on return. Skipped sticks are never gathered.
    pub(super) fn cfft3ds(&self, f: &mut [Complex64], isign: i32) -> Result<(), PwKernelError> {
        self.transform(f, isign, true)
    }

    pub(super) fn cfft3d(&self, f: &mut [Complex64], isign: i32) -> Result<(), PwKernelError> {
        self.transform(f, isign, false)
    }

    fn transform(
        &self,
        f: &mut [Complex64],
        isign: i32,
        sparse: bool,
    ) -> Result<(), PwKernelError> {
        storage(f.len(), self.nnr)?;
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let inverse = isign > 0;
        for axis in if inverse { [2, 1, 0] } else { [0, 1, 2] } {
            match axis {
                2 => {
                    for i in 0..nx {
                        for j in 0..ny {
                            let ii = i + nx * j;
                            if !sparse || self.do_fft_z[ii] {
                                self.line(f, ii, nx * ny, nz, inverse);
                            }
                        }
                    }
                }
                1 => {
                    for i in 0..nx {
                        if !sparse || self.do_fft_y[i] {
                            for k in 0..nz {
                                self.line(f, i + k * nx * ny, nx, ny, inverse);
                            }
                        }
                    }
                }
                _ => {
                    for m in 0..ny * nz {
                        self.line(f, m * nx, 1, nx, inverse);
                    }
                }
            }
        }
        if !inverse {
            let scale = 1.0 / self.nnr as f64;
            for z in f {
                *z = scale_parts(*z, scale);
            }
        }
        Ok(())
    }
}
