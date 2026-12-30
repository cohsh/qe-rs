//! Serial charge-density records from QE 7.6 Modules/io_base.f90.
//! Copyright (C) 2016-2017 Quantum ESPRESSO Foundation.
//! Original by Paolo Giannozzi, based on work by Carlo Cavazzoni.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Full complex G sphere and one spin channel. This implements the little-endian
//! sequential unformatted file with four-byte record markers. The input must
//! describe the same crystal and potentials. The file has no atomic metadata.

use super::electrons::{Density, Result, StationaryIons};
use crate::constants::tpi;
use crate::fortran::Complex64;
use std::io::{Read, Write};

fn record_size(count: usize, bytes: usize) -> Result<[u8; 4]> {
    Ok(i32::try_from(count.checked_mul(bytes).ok_or("record too large")?)?.to_le_bytes())
}

fn record(out: &mut impl Write, size: [u8; 4], data: impl Iterator<Item = u8>) -> Result<()> {
    out.write_all(&size)?;
    let data: Vec<_> = data.collect();
    if data.len() != i32::from_le_bytes(size) as usize {
        return Err("incorrect density record length".into());
    }
    out.write_all(&data)?;
    out.write_all(&size)?;
    Ok(())
}

fn read_record(input: &mut impl Read, size: [u8; 4]) -> Result<Vec<u8>> {
    let mut data = vec![0; i32::from_le_bytes(size) as usize];
    let mut marker = [0; 4];
    for end in [false, true] {
        input.read_exact(&mut marker)?;
        if marker != size {
            return Err("wrong density record length".into());
        }
        if !end {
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
        let ngm_g = i32::try_from(self.basis.gg().len())?;
        Ok([0, ngm_g, 1])
    }

    /// Write the four records in global G-vector order.
    pub fn write_rhog(&self, out: &mut impl Write, rho: &Density) -> Result<()> {
        let ngm = self.basis.gg().len();
        let mill = self.basis.mill().as_defined_slice()?;
        let header = self.density_header()?;
        if rho.of_g.len() != ngm
            || rho
                .of_g
                .iter()
                .any(|z| !z.re.is_finite() || !z.im.is_finite())
        {
            return Err("invalid density".into());
        }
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
        record(
            out,
            record_size(ngm, 16)?,
            rho.of_g
                .iter()
                .flat_map(|z| [z.re, z.im])
                .flat_map(f64::to_le_bytes),
        )
    }

    /// Accept a complete density for the existing basis. Use the caller's
    /// dimensions to bound all reads, including for a truncated input.
    pub fn read_rhog(&self, input: &mut impl Read) -> Result<Density> {
        let ngm = self.basis.gg().len();
        let header = read_record(input, record_size(3, 4)?)?;
        if !header.into_iter().eq(self
            .density_header()?
            .into_iter()
            .flat_map(i32::to_le_bytes))
        {
            return Err("expected non-Gamma, single-spin density on this basis".into());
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
        let data = read_record(input, record_size(ngm, 16)?)?;
        let mut of_g = Vec::with_capacity(ngm);
        for pair in data.chunks_exact(16) {
            let re = f64::from_le_bytes(pair[..8].try_into()?);
            let im = f64::from_le_bytes(pair[8..].try_into()?);
            if !re.is_finite() || !im.is_finite() {
                return Err("nonfinite density coefficient".into());
            }
            of_g.push(Complex64 { re, im });
        }
        if input.read(&mut [0])? != 0 || (of_g[0].re * self.omega - self.nelec).abs() > 1.0e-8 {
            return Err("trailing density records or wrong electron count".into());
        }
        let of_r = self.basis.density_grid()?.rho_g2r_1spin(&of_g)?;
        Ok(Density { of_r, of_g })
    }
}
