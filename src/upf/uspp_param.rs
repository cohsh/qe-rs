//! QE 7.6 `upflib/uspp_param.f90`.
//! Copyright (C) 2004-2021 Quantum ESPRESSO group. GPL-2.0-or-later.

use super::pseudo_types::pseudo_upf;
use super::upf_to_internal::{InternalError, array, need, plus, times};
use crate::fortran::{FArray, extent, maxval_i32};

/// One instance of the original SAVE module. The Rust owner preserves the
/// allocation and definedness of each variable across calls. Only nsp has
/// an upstream declaration initializer.
#[derive(Debug, Default)]
pub struct UsppParam {
    pub nsp: i32,
    pub upf: Option<FArray<pseudo_upf, 1>>,
    pub nh: Option<FArray<i32, 1>>,
    pub nhm: Option<i32>,
    pub nbetam: Option<i32>,
    pub nwfcm: Option<i32>,
    pub lmaxkb: Option<i32>,
    pub lmaxq: Option<i32>,
}

/// Count angular projector components per species and update the maxima.
/// `state` supplies the module variables of the argumentless subroutine.
pub fn init_uspp_dims(state: &mut UsppParam) -> Result<(), InternalError> {
    let UsppParam {
        nsp,
        upf,
        nh,
        nhm,
        nbetam,
        nwfcm,
        lmaxkb,
        lmaxq,
    } = state;
    let nsp = *nsp;
    if nh.is_none() {
        *nh = Some(FArray::uninitialized([extent(nsp)], [1])?);
    }
    let nh = nh.as_mut().expect("nh was allocated above");
    *lmaxkb = Some(-1);
    for nt in 1..=nsp {
        nh.set([nt], 0)?;
        let species = array(upf, "upf")?.get([nt])?;
        if need(species.tcoulombp, "tcoulombp")? {
            continue;
        }
        for nb in 1..=need(species.nbeta, "nbeta")? {
            let lll = array(&species.lll, "lll")?;
            nh.set(
                [nt],
                plus(plus(*nh.get([nt])?, times(2, *lll.get([nb])?)?)?, 1)?,
            )?;
            *lmaxkb = Some(need(*lmaxkb, "lmaxkb")?.max(*lll.get([nb])?));
        }
    }
    *lmaxq = Some(plus(times(2, need(*lmaxkb, "lmaxkb")?)?, 1)?);

    // Keep the three distinct reductions in order. Coulomb species also
    // participate in both radial maxima, even though their nh is zero.
    *nhm = Some(maxval_i32(nsp, |nt| nh.get([nt]).copied())?);
    let upf = array(upf, "upf")?;
    *nbetam = Some(maxval_i32(nsp, |nt| need(upf.get([nt])?.nbeta, "nbeta"))?);
    *nwfcm = Some(maxval_i32(nsp, |nt| need(upf.get([nt])?.nwfc, "nwfc"))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fortran::ArrayError;

    #[test]
    fn allocated_empty_species_keep_integer_maxval_identity() {
        let mut state = UsppParam {
            upf: Some(FArray::from_vec([0], [1], vec![]).unwrap()),
            ..UsppParam::default()
        };
        init_uspp_dims(&mut state).unwrap();
        assert!(state.nh.unwrap().is_empty());
        assert_eq!((state.lmaxkb, state.lmaxq), (Some(-1), Some(-1)));
        assert_eq!([state.nhm, state.nbetam, state.nwfcm], [Some(i32::MIN); 3]);
    }

    #[test]
    fn repeated_initialization_reuses_nh_and_reduces_only_active_species() {
        let upf = vec![
            pseudo_upf {
                tcoulombp: Some(true),
                nbeta: Some(7),
                nwfc: Some(8),
                ..pseudo_upf::default()
            },
            pseudo_upf {
                tcoulombp: Some(false),
                nbeta: Some(1),
                nwfc: Some(0),
                lll: Some(FArray::from_vec([1], [1], vec![2]).unwrap()),
                ..pseudo_upf::default()
            },
        ];
        let mut state = UsppParam {
            nsp: 2,
            upf: Some(FArray::from_vec([2], [1], upf).unwrap()),
            ..UsppParam::default()
        };
        init_uspp_dims(&mut state).unwrap();
        let nh = state.nh.as_ref().unwrap();
        assert_eq!(nh.as_defined_slice().unwrap(), &[0, 5]);
        assert_eq!(
            [state.nhm, state.nbetam, state.nwfcm],
            [Some(5), Some(7), Some(8)]
        );
        let allocation = nh.data().as_ptr();
        state.nsp = 1;
        init_uspp_dims(&mut state).unwrap();
        let nh = state.nh.as_ref().unwrap();
        assert_eq!(nh.data().as_ptr(), allocation);
        assert_eq!(nh.as_defined_slice().unwrap(), &[0, 5]);
        assert_eq!(state.nhm, Some(0));
        assert_eq!((state.lmaxkb, state.lmaxq), (Some(-1), Some(-1)));
        state.nsp = 3;
        assert!(matches!(
            init_uspp_dims(&mut state),
            Err(InternalError::Array(ArrayError::IndexOutOfBounds {
                index: 3,
                ..
            }))
        ));
        assert_eq!(state.lmaxkb, Some(2));
        assert_eq!(state.lmaxq, Some(-1));
    }

    #[test]
    fn missing_coulomb_nbeta_fails_after_nhm_before_nwfcm() {
        let species = pseudo_upf {
            tcoulombp: Some(true),
            nwfc: Some(1),
            ..pseudo_upf::default()
        };
        let mut state = UsppParam {
            nsp: 1,
            upf: Some(FArray::from_vec([1], [1], vec![species]).unwrap()),
            nbetam: Some(11),
            nwfcm: Some(12),
            ..UsppParam::default()
        };
        assert!(matches!(
            init_uspp_dims(&mut state),
            Err(InternalError::UndefinedField("nbeta"))
        ));
        assert_eq!(
            [state.nhm, state.nbetam, state.nwfcm],
            [Some(0), Some(11), Some(12)]
        );
    }
}
