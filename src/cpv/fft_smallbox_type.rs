//! QE 7.6 FFTXlib/src/fft_smallbox_type.f90, Copyright (C) Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use crate::{basic_algebra_routines::Result, pw::FftDimensions};

#[derive(Clone, Copy, Default, Debug)]
pub struct Section {
    pub imin: i32,
    pub imax: i32,
    pub np: i32,
}

#[allow(non_camel_case_types, reason = "QE small-box descriptor")]
pub struct fft_box_descriptor {
    pub dimensions: FftDimensions,
    pub leading: FftDimensions,
    pub nnr: i32,
    pub irb: Vec<[i32; 3]>,
    pub sections: Vec<[Section; 2]>,
}

impl fft_box_descriptor {
    /// Allocate the per-atom arrays on one serial rank.
    pub fn fft_box_allocate(nat: usize, dimensions: FftDimensions) -> Self {
        Self {
            dimensions,
            leading: Default::default(),
            nnr: 0,
            irb: vec![[0; 3]; nat],
            sections: vec![[Section::default(); 2]; nat],
        }
    }

    pub fn fft_box_deallocate(&mut self) {
        self.irb = Vec::new();
        self.sections = Vec::new();
    }

    pub(super) fn set_nnr(&mut self) -> Result<()> {
        let l = self.leading;
        self.nnr = l
            .nr1
            .checked_mul(l.nr2)
            .and_then(|n| n.checked_mul(l.nr3))
            .ok_or("box grid overflow")?;
        Ok(())
    }

    /// Compute the local y and z intersections of the wrapped grid.
    /// Origins are zero-based, while input and returned indices are one-based.
    pub fn fft_box_set(
        &mut self,
        irb: &[[i32; 3]],
        dense: FftDimensions,
        origins: [i32; 2],
        sizes: [i32; 2],
    ) -> Result<()> {
        let n = self.dimensions;
        if irb.len() > self.irb.len()
            || irb.len() > self.sections.len()
            || [n.nr1, n.nr2, n.nr3, dense.nr2, dense.nr3]
                .iter()
                .any(|&x| x <= 0)
        {
            return Err("invalid box extents".into());
        }
        self.set_nnr()?;
        if self.nnr <= 0 {
            return Err("uninitialized box dimensions".into());
        }
        self.irb[..irb.len()].copy_from_slice(irb);
        for (offset, section) in irb.iter().zip(&mut self.sections) {
            for (axis, (nr, nrb)) in [(dense.nr3, n.nr3), (dense.nr2, n.nr2)]
                .into_iter()
                .enumerate()
            {
                let a = 1 - axis;
                let (mut imin, mut imax) = (nrb, 1);
                for ir in 1..=nrb {
                    let global = 1 + (i64::from(offset[a + 1]) + i64::from(ir) - 2) % i64::from(nr);
                    if global < 1 {
                        return Err("invalid global box index".into());
                    }
                    let local = global - i64::from(origins[a]);
                    if local > 0 && local <= i64::from(sizes[a]) {
                        imin = imin.min(ir);
                        imax = imax.max(ir);
                    }
                }
                section[a] = Section {
                    imin,
                    imax,
                    np: imax - imin + 1,
                };
            }
        }
        Ok(())
    }
}
