//! Serial complex Wave transforms from QE 7.6, GPL-2.0-or-later.
//! FFTXlib/src/{fft_scalar.FFTW,fft_fwinv}.f90 and Modules/fft_wave.f90,
//! Copyright (C) Quantum ESPRESSO group. FFTXlib/src/fft_helper_subroutines.f90,
//! Copyright (C) Quantum ESPRESSO Foundation. Rust translation, 2026-12-30.
//!
//! The QE driver defines the axis order, sparse sticks, normalization and
//! coefficient maps. The one-dimensional provider below is an independent
//! mixed-radix implementation. No FFTW code or external library is linked.

use super::PwKernelError;
use super::fft_types::fft_type_descriptor;
use crate::constants::tpi;
use crate::fortran::{ArrayError, Complex64, workspace};
use crate::precision::{complex_difference, complex_product, complex_sum, scale_parts};

/// The shape and active sticks are fixed when the plane-wave basis is built.
/// The forward and backward transforms share each axis plan.
#[derive(Debug)]
pub struct WaveFft {
    nx: usize,
    ny: usize,
    nz: usize,
    nnr: usize,
    do_fft_z: Vec<bool>,
    do_fft_y: Vec<bool>,
    axes: [LinePlan; 3],
}

pub(crate) fn storage(actual: usize, expected: usize) -> Result<(), PwKernelError> {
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
        if dfft.lgamma || dims != [dfft.nr1x, dfft.nr2x, dfft.nr3x] {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        let mut fft = Self::dense(dfft.nr1, dfft.nr2, dfft.nr3)?;
        fft.do_fft_z.fill(false);
        fft.do_fft_y.fill(false);
        // All G inside the supplied sphere can support a selected k+G.
        let nl = dfft.nl.as_ref().ok_or(PwKernelError::Unallocated("nl"))?;
        for &i in nl.as_defined_slice()? {
            if i < 1 || i as usize > fft.nnr {
                return Err(PwKernelError::UnsupportedWaveGrid);
            }
            let stick = (i as usize - 1) % (fft.nx * fft.ny);
            fft.do_fft_z[stick] = true;
            fft.do_fft_y[stick % fft.nx] = true;
        }
        Ok(fft)
    }

    /// The transforms of an unpadded grid with every stick active.
    pub(crate) fn dense(nr1: i32, nr2: i32, nr3: i32) -> Result<Self, PwKernelError> {
        let dims = [nr1, nr2, nr3];
        if dims.iter().any(|&n| n <= 0) {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        let nnr = nr1
            .checked_mul(nr2)
            .and_then(|n| n.checked_mul(nr3))
            .ok_or(PwKernelError::IntegerOverflow)? as usize;
        let [nx, ny, nz] = dims.map(|n| n as usize);
        let mut do_fft_z = workspace(nx * ny, ArrayError::AllocationFailure)?;
        let mut do_fft_y = workspace(nx, ArrayError::AllocationFailure)?;
        do_fft_z.fill(true);
        do_fft_y.fill(true);
        let axes = [LinePlan::new(nx)?, LinePlan::new(ny)?, LinePlan::new(nz)?];
        Ok(Self {
            nx,
            ny,
            nz,
            nnr,
            do_fft_z,
            do_fft_y,
            axes,
        })
    }

    pub fn nnr(&self) -> usize {
        self.nnr
    }

    /// QE cfft3ds with howmany=1. Transform Z, Y, X on the way to real
    /// space and X, Y, Z on return. Skipped sticks are never gathered.
    pub(super) fn cfft3ds(&self, f: &mut [Complex64], isign: i32) -> Result<(), PwKernelError> {
        self.transform(f, isign, true)
    }

    pub(crate) fn cfft3d(&self, f: &mut [Complex64], isign: i32) -> Result<(), PwKernelError> {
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
        let mut scratch = workspace(nx.max(ny).max(nz), ArrayError::AllocationFailure)?;
        for axis in if inverse { [2, 1, 0] } else { [0, 1, 2] } {
            let mut line =
                |base, stride| self.axes[axis].execute(f, base, stride, inverse, &mut scratch);
            match axis {
                2 => {
                    for i in 0..nx {
                        for j in 0..ny {
                            let ii = i + nx * j;
                            if !sparse || self.do_fft_z[ii] {
                                line(ii, nx * ny);
                            }
                        }
                    }
                }
                1 => {
                    for i in 0..nx {
                        if !sparse || self.do_fft_y[i] {
                            for k in 0..nz {
                                line(i + k * nx * ny, nx);
                            }
                        }
                    }
                }
                _ => {
                    for m in 0..ny * nz {
                        line(m * nx, 1);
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

/// Mixed-radix digit reversal, followed by increasing butterfly sizes.
/// Factors are those accepted by the ordinary FFTW branch of good_fft_order.
#[derive(Debug)]
struct LinePlan {
    radices: Vec<usize>,
    permutation: Vec<usize>,
    roots: Vec<Complex64>,
}
impl LinePlan {
    fn new(len: usize) -> Result<Self, PwKernelError> {
        if len == 0 {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        let mut n = len;
        let mut radices = Vec::new();
        for r in [2, 3, 5] {
            while n % r == 0 {
                radices.push(r);
                n /= r;
            }
        }
        if n != 1 {
            return Err(PwKernelError::UnsupportedWaveGrid);
        }
        let mut permutation = workspace(len, ArrayError::AllocationFailure)?;
        let mut roots = workspace(len, ArrayError::AllocationFailure)?;
        for j in 0..len {
            let mut t = j;
            let mut source = 0;
            for &r in &radices {
                source = source * r + t % r;
                t /= r;
            }
            permutation[j] = source;
            let (im, re) = match j * 4 {
                0 => (0., 1.),
                q if q == len => (1., 0.),
                q if q == 2 * len => (0., -1.),
                q if q == 3 * len => (-1., 0.),
                _ => (tpi * j as f64 / len as f64).sin_cos(),
            };
            roots[j] = Complex64 { re, im };
        }
        Ok(Self {
            radices,
            permutation,
            roots,
        })
    }

    fn execute(
        &self,
        f: &mut [Complex64],
        base: usize,
        stride: usize,
        inverse: bool,
        work: &mut [Complex64],
    ) {
        let n = self.roots.len();
        let data = &mut work[..n];
        for (x, &i) in data.iter_mut().zip(&self.permutation) {
            *x = f[base + i * stride];
        }
        let mut span = 1;
        for &radix in &self.radices {
            let block = span * radix;
            let step = n / block;
            for chunk in data.chunks_exact_mut(block) {
                for j in 0..span {
                    let root = |z: Complex64, q: usize| {
                        if q == 0 {
                            z
                        } else {
                            let w = self.roots[q];
                            complex_product(if inverse { w } else { w.conj() }, z)
                        }
                    };
                    let a = chunk[j];
                    if radix == 2 {
                        let b = root(chunk[j + span], j * step);
                        chunk[j] = complex_sum(a, b);
                        chunk[j + span] = complex_difference(a, b);
                    } else {
                        let mut result = [a; 5];
                        for (q, y) in result.iter_mut().take(radix).enumerate() {
                            for h in 1..radix {
                                *y = complex_sum(
                                    *y,
                                    root(chunk[j + h * span], h * (j + q * span) % block * step),
                                );
                            }
                        }
                        for q in 0..radix {
                            chunk[j + q * span] = result[q];
                        }
                    }
                }
            }
            span = block;
        }
        for (i, &z) in data.iter().enumerate() {
            f[base + i * stride] = z;
        }
    }
}

#[cfg(test)]
mod line_tests {
    use super::*;

    #[test]
    fn a_dense_grid_transforms_every_stick() {
        let fft = WaveFft::dense(2, 3, 4).unwrap();
        let mut full: Vec<_> = (0..24)
            .map(|i| Complex64 {
                re: f64::from(i * i % 7),
                im: f64::from(i % 5),
            })
            .collect();
        let mut sparse = full.clone();
        fft.cfft3d(&mut full, 1).unwrap();
        fft.cfft3ds(&mut sparse, 1).unwrap();
        assert_eq!(full, sparse);
        for (dimensions, error) in [
            ([0, 1, 1], PwKernelError::UnsupportedWaveGrid),
            ([7, 1, 1], PwKernelError::UnsupportedWaveGrid),
            ([i32::MAX, 2, 1], PwKernelError::IntegerOverflow),
        ] {
            let [nr1, nr2, nr3] = dimensions;
            assert_eq!(WaveFft::dense(nr1, nr2, nr3).unwrap_err(), error);
        }
    }

    #[test]
    fn mixed_radices_match_single_modes_and_preserve_stride_guards() {
        for n in [3, 5, 6, 9, 10, 12, 15, 25, 30] {
            let plan = LinePlan::new(n).unwrap();
            let guard = Complex64 { re: 13., im: -7. };
            let mut data = vec![guard; 2 * n + 1];
            let mut work = vec![Complex64::default(); n];
            for j in 0..n {
                let (im, re) = (tpi * 2. * j as f64 / n as f64).sin_cos();
                data[1 + j * 2] = Complex64 { re, im };
            }
            let original = data.clone();
            plan.execute(&mut data, 1, 2, false, &mut work);
            for (k, x) in data.iter().skip(1).step_by(2).enumerate() {
                let peak = if k == 2 { n as f64 } else { 0. };
                assert!((x.re - peak).hypot(x.im) < 1.0e-12);
            }
            plan.execute(&mut data, 1, 2, true, &mut work);
            for (j, x) in data.iter().enumerate() {
                if j % 2 == 0 {
                    assert_eq!(*x, guard);
                } else {
                    let delta = complex_difference(*x, scale_parts(original[j], n as f64));
                    assert!(delta.re.hypot(delta.im) < 1.0e-12);
                }
            }
        }
    }
}
