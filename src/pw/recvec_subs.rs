//! QE 7.6 `Modules/recvec_subs.f90`, original module `recvec_subs`.
//! Copyright (C) 2011 Quantum ESPRESSO group. GPL-2.0-or-later.
//!
//! The global sort can use a supplied stick ownership map. The local sort
//! needs a communicator reduction for multiple ranks, which remains pending.

use super::PwKernelError;
use super::fft_ggen::fft_set_nl;
use super::fft_types::{fft_stick_index, fft_type_descriptor};
use super::gk_sort::cartesian_column;
use crate::cell::dot;
use crate::constants::eps8;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, FArray, FPointer, extent, workspace};
use crate::sort::hpsort_eps;

// Keep i*bg(:,1) distinct from 0+i*bg(:,1), including the sign of zero.
fn scaled_column(bg: &FArray<f64, 2>, axis: i32, coefficient: i32) -> Result<[f64; 3], ArrayError> {
    Ok(cartesian_column(bg, axis)?.map(|value| f64::from(coefficient) * value))
}

fn shift(
    base: [f64; 3],
    bg: &FArray<f64, 2>,
    axis: i32,
    coefficient: i32,
) -> Result<[f64; 3], ArrayError> {
    let term = scaled_column(bg, axis, coefficient)?;
    Ok(std::array::from_fn(|component| {
        base[component] + term[component]
    }))
}

pub(super) fn reciprocal_vector(
    bg: &FArray<f64, 2>,
    i: i32,
    j: i32,
    k: i32,
) -> Result<[f64; 3], ArrayError> {
    shift(shift(scaled_column(bg, 1, i)?, bg, 2, j)?, bg, 3, k)
}

fn count_mismatch(actual: i32, expected: i32, message: &'static str) -> PwKernelError {
    match actual.checked_sub(expected).and_then(i32::checked_abs) {
        Some(code) => PwKernelError::Qe(QeError {
            routine: "ggen",
            message,
            code,
        }),
        None => PwKernelError::IntegerOverflow,
    }
}

/// Count and fill use the same traversal and inclusive cutoff.
pub(super) fn visit_vectors(
    dfftp: &fft_type_descriptor,
    gamma_only: bool,
    global_sort: bool,
    bg: &FArray<f64, 2>,
    gcutm: f64,
    mut visit: impl FnMut(i32, i32, i32, f64, bool) -> Result<(), PwKernelError>,
) -> Result<(), PwKernelError> {
    let mut tt = workspace(extent(dfftp.nr3), ArrayError::AllocationFailure)?;

    let max_index = |length: i32| {
        length
            .checked_sub(1)
            .map(|last| last / 2)
            .ok_or(PwKernelError::IntegerOverflow)
    };
    let ni = max_index(dfftp.nr1)?;
    let nj = max_index(dfftp.nr2)?;
    let nk = max_index(dfftp.nr3)?;
    // Halved i32 bounds guarantee safe negations and k-kstart+1 <= i32::MAX.
    let istart = if gamma_only { 0 } else { -ni };
    for i in istart..=ni {
        let jstart = if gamma_only && i == 0 { 0 } else { -nj };
        let tx = scaled_column(bg, 1, i)?;
        for j in jstart..=nj {
            let is_local = if !global_sort {
                if fft_stick_index(dfftp, i, j)? == 0 {
                    continue;
                }
                true
            } else {
                !(dfftp.lpara && fft_stick_index(dfftp, i, j)? == 0)
            };
            let kstart = if gamma_only && i == 0 && j == 0 {
                0
            } else {
                -nk
            };
            let ty = shift(tx, bg, 2, j)?;
            for k in kstart..=nk {
                let t = shift(ty, bg, 3, k)?;
                let index = extent(k - kstart);
                let size = tt.len();
                *tt.get_mut(index)
                    .ok_or(ArrayError::LinearIndexOutOfBounds { index, size })? = dot(t, t);
            }
            for k in kstart..=nk {
                let norm = tt[extent(k - kstart)];
                if norm <= gcutm {
                    visit(i, j, k, norm, is_local)?;
                }
            }
        }
    }
    Ok(())
}

/// Generate, sort and map reciprocal vectors, retaining QE's two-pass
/// per-stick enumeration and the original inclusive squared-norm cutoff.
/// `gstart` and the array masks represent the original INTENT(OUT) state.
#[allow(clippy::too_many_arguments, reason = "Preserve the QE argument list")]
pub fn ggen(
    dfftp: &mut fft_type_descriptor,
    gamma_only: bool,
    at: &FArray<f64, 2>,
    bg: &FArray<f64, 2>,
    gcutm: f64,
    ngm_g: i32,
    ngm: &mut i32,
    g: &mut FArray<f64, 2>,
    gg: &mut FArray<f64, 1>,
    mill: &mut FArray<i32, 2>,
    ig_l2g: &mut FArray<i32, 1>,
    gstart: &mut Option<i32>,
    no_global_sort: Option<bool>,
) -> Result<(), PwKernelError> {
    // These six INTEGER locals are declared but never assigned or read in QE.
    #[allow(unused_variables, reason = "Retain the unused original declarations")]
    let (n1, n2, n3, ipol, igl, indsw): (i32, i32, i32, i32, i32, i32);
    g.undefine();
    mill.undefine();
    ig_l2g.undefine();
    *gstart = None;

    let mut global_sort = true;
    if let Some(no_global_sort) = no_global_sort {
        global_sort = !no_global_sort;
    }
    let ngm_max = if !global_sort { *ngm } else { ngm_g };
    let ngm_save = *ngm;
    *ngm = 0;
    let mut ngm_local = 0_i32;
    gg.fill(gcutm + 1.0);

    let mut mill_unsorted = FArray::uninitialized([3, extent(ngm_save)], [1, 1])?;
    let mut igsrt = workspace(extent(ngm_max), ArrayError::AllocationFailure)?;
    let mut g2l = workspace(extent(ngm_max), ArrayError::AllocationFailure)?;
    let mut g2sort_g = workspace(extent(ngm_max), ArrayError::AllocationFailure)?;
    g2sort_g.fill(1.0e20);
    visit_vectors(
        dfftp,
        gamma_only,
        global_sort,
        bg,
        gcutm,
        |i, j, k, norm, is_local| {
            *ngm = ngm.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
            if *ngm > ngm_max {
                return Err(PwKernelError::Qe(QeError {
                    routine: "ggen 1",
                    message: "too many g-vectors",
                    code: *ngm,
                }));
            }
            let index = extent(*ngm - 1);
            g2sort_g[index] = if norm > eps8 { norm } else { 0.0 };
            g2l[index] = if is_local {
                ngm_local = ngm_local
                    .checked_add(1)
                    .ok_or(PwKernelError::IntegerOverflow)?;
                mill_unsorted.set([1, ngm_local], i)?;
                mill_unsorted.set([2, ngm_local], j)?;
                mill_unsorted.set([3, ngm_local], k)?;
                ngm_local
            } else {
                0
            };
            Ok(())
        },
    )?;
    if *ngm != ngm_max {
        return Err(count_mismatch(*ngm, ngm_max, "g-vectors missing !"));
    }
    *igsrt
        .first_mut()
        .ok_or(ArrayError::LinearIndexOutOfBounds { index: 0, size: 0 })? = 0;
    hpsort_eps(
        if !global_sort { *ngm } else { ngm_g },
        &mut g2sort_g,
        &mut igsrt,
        eps8,
    )
    .map_err(PwKernelError::Sort)?;
    drop(g2sort_g);

    let mut ngm_offset = 0_i32;
    if !global_sort {
        let mype = dfftp.mype;
        let npe = dfftp.nproc;
        // The non-MPI mp_rank and mp_size give 0 and 1. A real multi-rank
        // mp_sum cannot be reconstructed from one descriptor's count.
        if mype != 0 || npe != 1 {
            return Err(PwKernelError::UnsupportedMpi);
        }
        let mut ngmpe = workspace(extent(npe), ArrayError::AllocationFailure)?;
        ngmpe[extent(mype)] = *ngm;
        // mp_sum is the identity in the serial CPU build.
        for ng in 1..=mype {
            ngm_offset = ngm_offset
                .checked_add(ngmpe[extent(ng - 1)])
                .ok_or(PwKernelError::IntegerOverflow)?;
        }
    }
    *ngm = 0;
    for ng in 1..=ngm_max {
        let local = g2l[extent(igsrt[extent(ng - 1)] - 1)];
        if local > 0 {
            let i = *mill_unsorted.get([1, local])?;
            let j = *mill_unsorted.get([2, local])?;
            let k = *mill_unsorted.get([3, local])?;
            *ngm = ngm.checked_add(1).ok_or(PwKernelError::IntegerOverflow)?;
            let global = if !global_sort {
                ng.checked_add(ngm_offset)
                    .ok_or(PwKernelError::IntegerOverflow)?
            } else {
                ng
            };
            ig_l2g.set(ig_l2g.rebase([*ngm])?, global)?;
            // Recompute the vector from its integer indices in the source
            // grouping. Do not return the epsilon-clamped sorting key.
            let vector = reciprocal_vector(bg, i, j, k)?;
            for (axis, value) in (1..=3).zip(vector) {
                g.set(g.rebase([axis, *ngm])?, value)?;
            }
            let vector = cartesian_column(g, *ngm)?;
            gg.set(gg.rebase([*ngm])?, dot(vector, vector))?;
        }
    }
    drop((igsrt, g2l));
    if *ngm != ngm_save {
        return Err(count_mismatch(*ngm, ngm_save, "g-vectors (ngm) missing !"));
    }
    *gstart = Some(if *gg.get(gg.rebase([1])?)? <= eps8 {
        2
    } else {
        1
    });
    fft_set_nl(dfftp, at, g, Some(mill))
}

/// Select a prefix for the smooth FFT descriptor, preserving optional
/// pointer association and the caller's arrays on the two error paths.
#[allow(clippy::too_many_arguments, reason = "Preserve the QE argument list")]
pub fn ggens(
    dffts: &mut fft_type_descriptor,
    gamma_only: bool,
    at: &FArray<f64, 2>,
    g: &FArray<f64, 2>,
    gg: &FArray<f64, 1>,
    mill: &FArray<i32, 2>,
    gcutms: f64,
    ngms: &mut i32,
    mut gs: Option<&mut FPointer<f64, 2>>,
    mut ggs: Option<&mut FPointer<f64, 1>>,
) -> Result<(), PwKernelError> {
    // Neither dummy is referenced in ggens. The descriptor's lgamma
    // determines the reverse-index mapping in fft_set_nl.
    let _ = (gamma_only, mill);
    let ngm = i32::try_from(gg.len()).map_err(|_| PwKernelError::IntegerOverflow)?;
    *ngms = dffts.ngm;
    if *ngms > ngm {
        return Err(PwKernelError::Qe(QeError {
            routine: "ggens",
            message: "wrong  number of G-vectors",
            code: 1,
        }));
    }
    if let Some(gs) = &mut gs {
        gs.allocate([3, extent(*ngms)], [1, 1])?;
    }
    if let Some(ggs) = &mut ggs {
        ggs.allocate([extent(*ngms)], [1])?;
    }
    let mut ng = 0;
    for i in 1..=ngm {
        if *gg.get(gg.rebase([i])?)? > gcutms {
            break;
        }
        if let Some(gs) = &gs {
            let column = cartesian_column(g, i)?;
            for (axis, value) in (1..=3).zip(column) {
                gs.set([axis, i], value)?;
            }
        }
        if let Some(ggs) = &ggs {
            ggs.set([i], *gg.get(gg.rebase([i])?)?)?;
        }
        ng = i;
    }
    if ng != *ngms {
        return Err(PwKernelError::Qe(QeError {
            routine: "ggens",
            message: "mismatch in number of G-vectors",
            code: 2,
        }));
    }
    fft_set_nl(dffts, at, g, None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::fft_types::identity;
    use crate::pw::klist::KlistState;
    use crate::pw::{FftDimensions, G2KinContext, g2_kin, n_plane_waves};

    struct Grid {
        dfftp: fft_type_descriptor,
        ngm: i32,
        g: FArray<f64, 2>,
        gg: FArray<f64, 1>,
        mill: FArray<i32, 2>,
        ig_l2g: FArray<i32, 1>,
        gstart: Option<i32>,
    }

    impl Grid {
        fn new(ngm: i32, gamma_only: bool) -> Self {
            let shape = FftDimensions {
                nr1: 4,
                nr2: 4,
                nr3: 4,
            };
            let dfftp = fft_type_descriptor {
                nr1x: 4,
                nr2x: 4,
                nr3x: 4,
                lgamma: gamma_only,
                ..fft_type_descriptor::new(shape, ngm)
            };
            Self {
                dfftp,
                ngm,
                g: FArray::uninitialized([3, extent(ngm)], [1, 1]).unwrap(),
                gg: FArray::uninitialized([extent(ngm)], [1]).unwrap(),
                mill: FArray::uninitialized([3, extent(ngm)], [1, 1]).unwrap(),
                ig_l2g: FArray::uninitialized([extent(ngm)], [1]).unwrap(),
                gstart: Some(99),
            }
        }

        fn run(&mut self, ngm_g: i32, no_global_sort: Option<bool>) -> Result<(), PwKernelError> {
            let gamma_only = self.dfftp.lgamma;
            let at = identity();
            ggen(
                &mut self.dfftp,
                gamma_only,
                &at,
                &at,
                1.0,
                ngm_g,
                &mut self.ngm,
                &mut self.g,
                &mut self.gg,
                &mut self.mill,
                &mut self.ig_l2g,
                &mut self.gstart,
                no_global_sort,
            )
        }
    }

    #[test]
    fn full_unit_shell_reaches_nonzero_k_sort_and_kinetic_gather() {
        let mut grid = Grid::new(7, false);
        grid.run(7, None).unwrap();
        assert_eq!(grid.gstart, Some(2));
        assert_eq!(
            grid.gg.as_defined_slice().unwrap(),
            &[0., 1., 1., 1., 1., 1., 1.]
        );
        assert_eq!(
            grid.ig_l2g.as_defined_slice().unwrap(),
            &[1, 2, 3, 4, 5, 6, 7]
        );
        assert_eq!(
            grid.dfftp.nl.as_ref().unwrap().as_defined_slice().unwrap(),
            &[1, 4, 13, 49, 17, 5, 2]
        );
        assert!(grid.dfftp.nlm.is_none());
        let xk = FArray::from_vec([3, 1], [1, 1], vec![0.75, 0.0, 0.0]).unwrap();
        let mut klist = KlistState::new(1, xk);
        let npwx = n_plane_waves(0.5625, klist.nks, &klist.xk, &grid.g, grid.ngm).unwrap();
        assert_eq!(npwx, 2);
        klist.init_igk(npwx, grid.ngm, &grid.g, 0.5625).unwrap();
        let igk_k = klist.igk_k.as_ref().unwrap();
        assert_eq!(igk_k.as_defined_slice().unwrap(), &[2, 1]);
        let mut g2kin = FArray::uninitialized([2], [1]).unwrap();
        g2_kin(
            1,
            G2KinContext {
                tpiba2: 16.0,
                ecfixed: 0.0,
                qcutz: 0.0,
                q2sigma: 0.0,
                xk: &klist.xk,
                ngk: klist.ngk.as_ref().unwrap(),
                igk_k,
                g: &grid.g,
                g2kin: &mut g2kin,
            },
        )
        .unwrap();
        assert_eq!(g2kin.as_defined_slice().unwrap(), &[1.0, 9.0]);
    }

    #[test]
    fn gamma_half_space_keeps_origin_and_one_vector_from_each_pair() {
        let mut grid = Grid::new(4, true);
        grid.run(4, Some(false)).unwrap();
        assert_eq!(grid.ngm, 4);
        assert_eq!(grid.gstart, Some(2));
        assert_eq!(
            grid.mill.as_defined_slice().unwrap(),
            &[0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 0]
        );
        assert_eq!(
            grid.dfftp.nl.unwrap().as_defined_slice().unwrap(),
            &[1, 17, 5, 2]
        );
        assert_eq!(
            grid.dfftp.nlm.unwrap().as_defined_slice().unwrap(),
            &[1, 49, 13, 4]
        );
    }

    #[test]
    fn stick_ownership_retains_global_or_local_indices_and_rejects_unknown_offsets() {
        let make = || {
            let mut grid = Grid::new(1, false);
            let mut isind = FArray::from_vec([16], [1], vec![0; 16]).unwrap();
            isind.set([4], 1).unwrap();
            grid.dfftp.isind = Some(isind);
            grid.dfftp.lpara = true;
            grid
        };
        let mut global = make();
        global.run(7, None).unwrap();
        assert_eq!(global.gstart, Some(1));
        assert_eq!(global.ig_l2g.get([1]), Ok(&2));
        let mut local = make();
        local.run(7, Some(true)).unwrap();
        assert_eq!(local.ig_l2g.get([1]), Ok(&1));
        assert_eq!(local.g, global.g);
        assert_eq!(local.dfftp.nl, global.dfftp.nl);
        let mut distributed = make();
        distributed.dfftp.nproc = 2;
        assert_eq!(
            distributed.run(7, Some(true)),
            Err(PwKernelError::UnsupportedMpi)
        );
        assert_eq!(distributed.gstart, None);
    }

    #[test]
    fn count_errors_keep_the_corresponding_enumeration_or_mapping_state() {
        let mut grid = Grid::new(7, false);
        grid.mill.fill(77);
        grid.ig_l2g.fill(81);
        grid.g.fill(75.0);
        assert_eq!(
            grid.run(6, None),
            Err(PwKernelError::Qe(QeError {
                routine: "ggen 1",
                message: "too many g-vectors",
                code: 7,
            }))
        );
        assert_eq!(grid.ngm, 7);
        assert_eq!(grid.gstart, None);
        assert!(!grid.g.defined().contains(&true));
        assert!(!grid.mill.defined().contains(&true));
        assert!(!grid.ig_l2g.defined().contains(&true));
        assert_eq!(grid.gg.as_defined_slice().unwrap(), &[2.0; 7]);
        assert_eq!(
            grid.run(9, None),
            Err(PwKernelError::Qe(QeError {
                routine: "ggen",
                message: "g-vectors missing !",
                code: 2,
            }))
        );
        let mut oversized = Grid::new(8, false);
        assert_eq!(
            oversized.run(7, None),
            Err(PwKernelError::Qe(QeError {
                routine: "ggen",
                message: "g-vectors (ngm) missing !",
                code: 1,
            }))
        );
        assert_eq!(oversized.ngm, 7);
        assert_eq!(oversized.gg.get([8]), Ok(&2.0));
        assert_eq!(oversized.gstart, None);
        assert!(oversized.dfftp.nl.is_none());
    }

    #[test]
    fn smooth_prefix_allocates_only_requested_targets_and_retains_old_aliases() {
        let mut grid = Grid::new(7, false);
        grid.run(7, None).unwrap();
        let at = identity();
        let mut smooth = Grid::new(1, true).dfftp;
        let mut ngms = -1;
        let mut gs = FPointer::default();
        let mut ggs = FPointer::default();
        ggs.allocate([1], [1]).unwrap();
        ggs.set([1], 99.0).unwrap();
        let alias = ggs.clone();
        let unused_mill = FArray::uninitialized([0, 0], [1, 1]).unwrap();
        for mask in 0..4 {
            ggens(
                &mut smooth,
                false,
                &at,
                &grid.g,
                &grid.gg,
                &unused_mill,
                0.0,
                &mut ngms,
                (mask & 1 != 0).then_some(&mut gs),
                (mask & 2 != 0).then_some(&mut ggs),
            )
            .unwrap();
            assert_eq!(ngms, 1);
            assert_eq!(smooth.nl.as_ref().unwrap().get([1]), Ok(&1));
            assert_eq!(smooth.nlm.as_ref().unwrap().get([1]), Ok(&1));
            if mask & 1 != 0 {
                assert_eq!(gs.borrow().unwrap().as_defined_slice().unwrap(), &[0.0; 3]);
            }
            assert_eq!(ggs.get([1]), Ok(if mask & 2 != 0 { 0.0 } else { 99.0 }));
        }
        assert_eq!(alias.get([1]), Ok(99.0));
    }

    #[test]
    fn smooth_errors_distinguish_oversized_count_from_short_prefix() {
        let mut grid = Grid::new(4, true);
        grid.run(4, None).unwrap();
        let mut smooth = Grid::new(5, true).dfftp;
        let mut ngms = -1;
        let mut ggs = FPointer::default();
        let run = |smooth: &mut fft_type_descriptor, ngms: &mut i32, ggs: &mut FPointer<f64, 1>| {
            ggens(
                smooth,
                true,
                &identity(),
                &grid.g,
                &grid.gg,
                &grid.mill,
                0.5,
                ngms,
                None,
                Some(ggs),
            )
        };
        assert_eq!(
            run(&mut smooth, &mut ngms, &mut ggs),
            Err(PwKernelError::Qe(QeError {
                routine: "ggens",
                message: "wrong  number of G-vectors",
                code: 1,
            }))
        );
        assert_eq!(ngms, 5);
        assert!(ggs.associated().is_err());
        smooth.ngm = 2;
        assert_eq!(
            run(&mut smooth, &mut ngms, &mut ggs),
            Err(PwKernelError::Qe(QeError {
                routine: "ggens",
                message: "mismatch in number of G-vectors",
                code: 2,
            }))
        );
        assert_eq!(ngms, 2);
        assert_eq!(ggs.borrow().unwrap().defined(), &[true, false]);
        assert!(smooth.nl.is_none());
    }
}
