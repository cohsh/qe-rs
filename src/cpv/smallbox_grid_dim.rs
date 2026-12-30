//! QE 7.6 CPV/src/smallbox_grid.f90, Copyright (C) 2010 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::fft_smallbox_type::fft_box_descriptor;
use crate::{
    basic_algebra_routines::Result,
    diagnostics::QeError,
    pw::{FftDimensions, fft_support::FftBackend},
};

pub fn smallbox_grid_init(
    dfftp: FftDimensions,
    dfftb: &mut fft_box_descriptor,
    backend: FftBackend,
) -> Result<()> {
    let d = &mut dfftb.dimensions;
    let active = d.nr1 > 0 && d.nr2 > 0 && d.nr3 > 0;
    if active {
        for n in [&mut d.nr1, &mut d.nr2, &mut d.nr3] {
            *n = backend.good_fft_order(*n, None)?;
        }
    }
    dfftb.leading = *d;
    if active {
        dfftb.leading.nr1 = backend.good_fft_dimension(d.nr1)?;
    }
    let exceeds = d.nr1 > dfftp.nr1 || d.nr2 > dfftp.nr2 || d.nr3 > dfftp.nr3;
    dfftb.set_nnr()?;
    if exceeds {
        return Err(QeError {
            routine: " smallbox_grid_init ",
            message: " box grid larger than dense grid?",
            code: 1,
        }
        .into());
    }
    Ok(())
}
