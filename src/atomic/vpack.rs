//! QE 7.6 atomic/src/vpack.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The potentials of both spins as one vector for the mixing. The original
//! moves the second spin inside of two arrays with one call. Here every
//! potential has its own call and a separate vector.

use crate::diagnostics::QeError;
use crate::fortran::stream::Result;

/// Collect the first ndim points of each spin of v in vout (iflag = 1), or
/// give them back and clear the other points of the first spin (iflag = -1).
pub fn vpack(
    ndim: usize,
    nspin: usize,
    v: &mut [Vec<f64>; 2],
    vout: &mut Vec<f64>,
    iflag: i32,
) -> Result<()> {
    if iflag == 1 {
        vout.clear();
        for v in &v[..nspin] {
            vout.extend_from_slice(&v[..ndim]);
        }
    } else if iflag == -1 {
        for (v, vout) in v.iter_mut().zip(vout.chunks_exact(ndim)) {
            v[..ndim].copy_from_slice(vout);
        }
        if nspin != 1 {
            v[0][ndim..].fill(0.0);
        }
    } else {
        return Err(QeError {
            routine: "vpack",
            message: " wrong flag ",
            code: 1,
        }
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_points_return_to_their_spin() {
        let original = [vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]];
        for (nspin, packed, restored) in [
            (
                1,
                vec![1.0, 2.0],
                [vec![-1.0, -2.0, 3.0], original[1].clone()],
            ),
            (
                2,
                vec![1.0, 2.0, 4.0, 5.0],
                [vec![-1.0, -2.0, 0.0], vec![-4.0, -5.0, 6.0]],
            ),
        ] {
            let (mut v, mut vout) = (original.clone(), vec![9.0; 7]);
            vpack(2, nspin, &mut v, &mut vout, 1).unwrap();
            assert_eq!((&v, &vout), (&original, &packed));
            vout.iter_mut().for_each(|v| *v = -*v);
            vpack(2, nspin, &mut v, &mut vout, -1).unwrap();
            assert_eq!(v, restored);
        }
        let error = vpack(2, 2, &mut original.clone(), &mut vec![], 0).unwrap_err();
        assert_eq!(error.to_string(), "vpack:  wrong flag  (1)");
    }
}
