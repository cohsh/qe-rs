//! Serial charge-density records from QE 7.6 Modules/io_base.f90.
//! Copyright (C) 2016-2017 Quantum ESPRESSO Foundation.
//! Original by Paolo Giannozzi, based on work by Carlo Cavazzoni.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Full complex G sphere with one or two collinear channels. The little-endian
//! sequential records use four-byte lengths. The input must describe the
//! same crystal and potentials. The file has no atomic metadata.

use super::electrons::{Density, Result, StationaryIons};
use crate::constants::tpi;
use crate::fortran::Complex64;
use std::io::{Read, Write};

fn record_size(count: usize, bytes: usize) -> Result<[u8; 4]> {
    Ok(i32::try_from(count.checked_mul(bytes).ok_or("record too large")?)?.to_le_bytes())
}

fn record(out: &mut impl Write, size: [u8; 4], data: impl Iterator<Item = u8>) -> Result<()> {
    let data: Vec<_> = data.collect();
    if data.len() != i32::from_le_bytes(size) as usize {
        return Err("incorrect density record length".into());
    }
    out.write_all(&size)?;
    out.write_all(&data)?;
    out.write_all(&size)?;
    Ok(())
}

fn read_record(input: &mut impl Read, size: [u8; 4]) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    let mut marker = [0; 4];
    for end in [false, true] {
        input.read_exact(&mut marker)?;
        if marker != size {
            return Err("wrong density record length".into());
        }
        if !end {
            data.resize(i32::from_le_bytes(size) as usize, 0);
            input.read_exact(&mut data)?;
        }
    }
    Ok(data)
}

impl StationaryIons {
    fn reciprocal_vectors(&self) -> impl Iterator<Item = f64> + '_ {
        let tpiba = tpi / self.cell.alat;
        self.bg.iter().flatten().map(move |b| b * tpiba)
    }

    fn density_header(&self) -> Result<[i32; 3]> {
        if !matches!(self.nspin, 1 | 2) {
            return Err("unsupported density spin count".into());
        }
        let ngm_g = i32::try_from(self.basis.gg().len())?;
        Ok([0, ngm_g, i32::try_from(self.nspin)?])
    }

    /// A saved density must be admissible to the same calculation. Apply
    /// the file reader's electron-count tolerance before writing any bytes.
    fn check_density_columns(&self, of_g: &[Complex64]) -> Result<()> {
        let ngm = self.basis.gg().len();
        if of_g.len() != super::nonlocal::product(ngm, self.nspin)?
            || of_g.iter().any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err("invalid density coefficients".into());
        }
        let tolerance = 1.0e-8;
        if (of_g[0].re * self.omega - self.nelec).abs() > tolerance
            || of_g
                .chunks_exact(ngm)
                .any(|channel| (channel[0].im * self.omega).abs() > tolerance)
        {
            return Err("inconsistent zero-frequency density".into());
        }
        Ok(())
    }

    /// Write a separate global G-vector record for each density column.
    pub fn write_rhog(&self, out: &mut impl Write, rho: &Density) -> Result<()> {
        let ngm = self.basis.gg().len();
        let mill = self.basis.mill().as_defined_slice()?;
        let header = self.density_header()?;
        self.check_density_columns(&rho.of_g)?;
        record(
            out,
            record_size(3, 4)?,
            header.into_iter().flat_map(i32::to_le_bytes),
        )?;
        record(
            out,
            record_size(9, 8)?,
            self.reciprocal_vectors().flat_map(f64::to_le_bytes),
        )?;
        record(
            out,
            record_size(ngm, 12)?,
            mill.iter().copied().flat_map(i32::to_le_bytes),
        )?;
        for channel in rho.of_g.chunks_exact(ngm) {
            record(
                out,
                record_size(ngm, 16)?,
                channel
                    .iter()
                    .flat_map(|z| [z.re, z.im])
                    .flat_map(f64::to_le_bytes),
            )?;
        }
        Ok(())
    }

    /// Accept a complete density for the existing basis. Use the caller's
    /// dimensions to bound all reads, including for a truncated input.
    pub fn read_rhog(&self, input: &mut impl Read) -> Result<Density> {
        if self.okpaw() {
            return Err("the density file holds no occupations of the PAW projectors".into());
        }
        let ngm = self.basis.gg().len();
        let header = read_record(input, record_size(3, 4)?)?;
        if !header.into_iter().eq(self
            .density_header()?
            .into_iter()
            .flat_map(i32::to_le_bytes))
        {
            return Err("incompatible basis, spin count or Gamma representation".into());
        }
        let vectors = read_record(input, record_size(9, 8)?)?;
        for (raw, b) in vectors.chunks_exact(8).zip(self.reciprocal_vectors()) {
            let got = f64::from_le_bytes(raw.try_into()?);
            if !got.is_finite() || (got - b).abs() > 64.0 * f64::EPSILON * (1.0 + b.abs()) {
                return Err("incompatible reciprocal lattice".into());
            }
        }
        let mill = self.basis.mill().as_defined_slice()?;
        let indices = read_record(input, record_size(ngm, 12)?)?;
        if !indices
            .into_iter()
            .eq(mill.iter().copied().flat_map(i32::to_le_bytes))
        {
            return Err("incompatible Miller indices".into());
        }
        let mut of_g = Vec::with_capacity(super::nonlocal::product(ngm, self.nspin)?);
        for _ in 0..self.nspin {
            let data = read_record(input, record_size(ngm, 16)?)?;
            for pair in data.chunks_exact(16) {
                let re = f64::from_le_bytes(pair[..8].try_into()?);
                let im = f64::from_le_bytes(pair[8..].try_into()?);
                of_g.push(Complex64 { re, im });
            }
        }
        if input.read(&mut [0])? != 0 {
            return Err("trailing density records".into());
        }
        self.check_density_columns(&of_g)?;
        let of_r = self
            .basis
            .density_grid()?
            .rho_g2r_Nspin(&of_g, self.nspin)?;
        // The file holds no occupations of PAW projectors.
        let bec = super::compute_becsum::Becsum::default();
        Ok(Density { of_r, of_g, bec })
    }
}
