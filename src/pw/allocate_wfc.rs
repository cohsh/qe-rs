//! Serial CPU implementation of QE 7.6 `PW/src/allocate_wfc.f90`.
//! Copyright (C) 2001-2024 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! OpenACC device allocation of vkb and g2kin remains pending.

use super::klist::KlistState;
use super::wavefunctions::Wavefunctions;
use super::{PwKernelError, n_plane_waves};
use crate::fortran::{Complex64, FArray, allocate, extent};

/// Rust-only context borrowing the module variables used by allocate_wfc_k.
pub struct AllocateWfcKContext<'a> {
    pub npwx: &'a mut i32,
    pub g2kin: &'a mut Option<FArray<f64, 1>>,
    pub nbnd: i32,
    pub vkb: &'a mut Option<FArray<Complex64, 2>>,
    pub nkb: i32,
    pub gcutw: f64,
    pub ngm: i32,
    pub g: &'a FArray<f64, 2>,
    pub klist: &'a mut KlistState,
    pub npol: i32,
    pub wavefunctions: &'a mut Wavefunctions,
}

/// Allocate in source order. A failed allocation leaves the earlier updates
/// visible and never replaces a previously allocated destination.
pub fn allocate_wfc_k(context: AllocateWfcKContext<'_>) -> Result<(), PwKernelError> {
    let AllocateWfcKContext {
        npwx,
        g2kin,
        nbnd,
        vkb,
        nkb,
        gcutw,
        ngm,
        g,
        klist,
        npol,
        wavefunctions,
    } = context;
    *npwx = n_plane_waves(gcutw, klist.nks, &klist.xk, g, ngm)?;
    klist.init_igk(*npwx, ngm, g, gcutw)?;
    wavefunctions.allocate_wfc(*npwx, npol, nbnd)?;
    allocate(
        vkb,
        [extent(*npwx), extent(nkb)],
        [1, 1],
        "vkb",
        PwKernelError::AlreadyAllocated,
    )?;
    allocate(
        g2kin,
        [extent(*npwx)],
        [1],
        "g2kin",
        PwKernelError::AlreadyAllocated,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pw::{G2KinContext, PreInitContext, g2_kin, pre_init};
    use crate::upf::pseudo_types::pseudo_upf;
    use crate::upf::read_ps::ReadPs;
    use crate::upf::uspp_param::UsppParam;

    struct Fixture {
        g: FArray<f64, 2>,
        klist: KlistState,
        npwx: i32,
        wavefunctions: Wavefunctions,
        vkb: Option<FArray<Complex64, 2>>,
        g2kin: Option<FArray<f64, 1>>,
    }

    impl Fixture {
        fn new() -> Self {
            // Two active k points and an unused third slot, as for xk(3,npk).
            let xk = FArray::from_vec(
                [3, 3],
                [1, 1],
                vec![0.0, 0.0, 0.0, 0.25, 0.0, 0.0, f64::NAN, f64::NAN, f64::NAN],
            )
            .unwrap();
            Self {
                g: FArray::from_vec(
                    [3, 4],
                    [1, 1],
                    vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 2.0, 0.0, 0.0],
                )
                .unwrap(),
                klist: KlistState::new(2, xk),
                npwx: -1,
                wavefunctions: Wavefunctions::default(),
                vkb: None,
                g2kin: None,
            }
        }

        fn allocate(&mut self, nkb: i32) -> Result<(), PwKernelError> {
            allocate_wfc_k(AllocateWfcKContext {
                npwx: &mut self.npwx,
                g2kin: &mut self.g2kin,
                nbnd: 4,
                vkb: &mut self.vkb,
                nkb,
                gcutw: 1.0,
                ngm: 4,
                g: &self.g,
                klist: &mut self.klist,
                npol: 2,
                wavefunctions: &mut self.wavefunctions,
            })
        }
    }

    #[test]
    fn prior_allocations_survive_a_late_duplicate_destination() {
        let mut state = Fixture::new();
        state.g2kin = Some(FArray::from_vec([1], [1], vec![77.0]).unwrap());
        assert_eq!(
            state.allocate(0),
            Err(PwKernelError::AlreadyAllocated("g2kin"))
        );
        assert_eq!(state.npwx, 3);
        assert_eq!(state.wavefunctions.evc.unwrap().shape(), [6, 4]);
        assert_eq!(state.vkb.unwrap().shape(), [3, 0]);
        assert_eq!(*state.g2kin.unwrap().get([1]).unwrap(), 77.0);
    }

    #[test]
    fn duplicate_beta_storage_precedes_kinetic_allocation() {
        let mut state = Fixture::new();
        state.vkb = Some(FArray::uninitialized([1, 7], [1, 1]).unwrap());
        assert_eq!(
            state.allocate(2),
            Err(PwKernelError::AlreadyAllocated("vkb"))
        );
        assert_eq!(state.vkb.unwrap().shape(), [1, 7]);
        assert!(state.wavefunctions.evc.is_some());
        assert!(state.g2kin.is_none());
    }

    #[test]
    fn real_upf_readers_feed_projectors_kpoint_storage_and_kinetic_energies() {
        let mut reader = ReadPs::default();
        let mut upf = Vec::new();
        for path in [
            "tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf",
            "tests/fixtures/upf/Au.pz-rrkjus_aewfc.UPF",
        ] {
            let mut species = pseudo_upf::default();
            assert_eq!(
                reader
                    .read_ps_new(path.as_bytes(), &mut species, false)
                    .unwrap(),
                -2
            );
            upf.push(species);
        }
        let mut uspp_param = UsppParam {
            nsp: 2,
            upf: Some(FArray::from_vec([2], [1], upf).unwrap()),
            ..UsppParam::default()
        };
        // Ignore the unused fourth ityp slot. The two Au sites each
        // contribute one p and two d projectors, Ar has two s and two p.
        let ityp = FArray::from_vec([4], [1], vec![2, 1, 2, 99]).unwrap();
        let (mut nkb, mut nkbus) = (-1, -1);
        pre_init(PreInitContext {
            nat: 3,
            ityp: &ityp,
            uspp_param: &mut uspp_param,
            nkb: &mut nkb,
            nkbus: &mut nkbus,
        })
        .unwrap();
        assert_eq!(uspp_param.nh.unwrap().as_defined_slice().unwrap(), &[8, 13]);
        assert_eq!(
            (uspp_param.nhm, uspp_param.nbetam, uspp_param.nwfcm),
            (Some(13), Some(4), Some(3))
        );
        assert_eq!((uspp_param.lmaxkb, uspp_param.lmaxq), (Some(2), Some(5)));
        assert_eq!((nkb, nkbus), (34, 26));

        let mut state = Fixture::new();
        state.allocate(nkb).unwrap();
        assert_eq!(state.npwx, 3);
        let evc = state.wavefunctions.evc.as_ref().unwrap();
        assert_eq!(evc.shape(), [6, 4]);
        assert!(!evc.defined().contains(&true));
        let vkb = state.vkb.as_ref().unwrap();
        assert_eq!(vkb.shape(), [3, 34]);
        assert!(!vkb.defined().contains(&true));
        let ngk = state.klist.ngk.as_ref().unwrap();
        let igk_k = state.klist.igk_k.as_ref().unwrap();
        assert_eq!(ngk.as_defined_slice().unwrap(), &[3, 2]);
        assert_eq!(igk_k.as_defined_slice().unwrap(), &[1, 2, 3, 1, 3, 0]);

        let g2kin = state.g2kin.as_mut().unwrap();
        assert_eq!(g2kin.defined(), &[false; 3]);
        g2_kin(
            2,
            G2KinContext {
                tpiba2: 16.0,
                ecfixed: 0.0,
                qcutz: 0.0,
                q2sigma: 0.0,
                xk: &state.klist.xk,
                ngk,
                igk_k,
                g: &state.g,
                g2kin,
            },
        )
        .unwrap();
        assert_eq!(*g2kin.get([1]).unwrap(), 1.0);
        assert_eq!(*g2kin.get([2]).unwrap(), 9.0);
        assert_eq!(g2kin.defined(), &[true, true, false]);
    }
}
