//! `pre_init` from QE 7.6 `PW/src/init_run.f90`.
//! Copyright (C) 2001-2023 Quantum ESPRESSO Foundation. GPL-2.0-or-later.
//! The enclosing PW startup sequence in `init_run` is still pending.

use crate::fortran::FArray;
use crate::upf::upf_to_internal::{InternalError, array, need, plus};
use crate::upf::uspp_param::{UsppParam, init_uspp_dims};

/// Additional Rust borrows for the original ions_base, uspp_param and uspp
/// module variables. Both counters are updated in place in source order.
pub struct PreInitContext<'a> {
    pub nat: i32,
    pub ityp: &'a FArray<i32, 1>,
    pub uspp_param: &'a mut UsppParam,
    pub nkb: &'a mut i32,
    pub nkbus: &'a mut i32,
}

/// Count beta functions of the solid, retaining each atom's multiplicity.
pub fn pre_init(context: PreInitContext<'_>) -> Result<(), InternalError> {
    let PreInitContext {
        nat,
        ityp,
        uspp_param,
        nkb,
        nkbus,
    } = context;
    init_uspp_dims(uspp_param)?;
    let UsppParam { nh, upf, .. } = uspp_param;
    *nkb = 0;
    *nkbus = 0;
    for na in 1..=nat {
        let nt = *ityp.get([na])?;
        let nh = array(nh, "nh")?;
        *nkb = plus(*nkb, *nh.get([nt])?)?;
        if need(array(upf, "upf")?.get([nt])?.tvanp, "tvanp")? {
            *nkbus = plus(*nkbus, *nh.get([nt])?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::upf::pseudo_types::pseudo_upf;

    #[test]
    fn counter_stores_surround_dimension_and_ultrasoft_flag_failures() {
        let mut uspp_param = UsppParam {
            nsp: 1,
            ..UsppParam::default()
        };
        let ityp = FArray::from_vec([1], [1], vec![1]).unwrap();
        let (mut nkb, mut nkbus) = (91, 92);
        let run = |uspp_param: &mut UsppParam, nkb: &mut i32, nkbus: &mut i32| {
            pre_init(PreInitContext {
                nat: 1,
                ityp: &ityp,
                uspp_param,
                nkb,
                nkbus,
            })
        };
        assert!(matches!(
            run(&mut uspp_param, &mut nkb, &mut nkbus),
            Err(InternalError::UndefinedField("upf"))
        ));
        assert_eq!((nkb, nkbus), (91, 92));

        let species = pseudo_upf {
            tcoulombp: Some(false),
            nbeta: Some(2),
            nwfc: Some(0),
            lll: Some(FArray::from_vec([2], [1], vec![1, i32::MAX]).unwrap()),
            ..pseudo_upf::default()
        };
        uspp_param.upf = Some(FArray::from_vec([1], [1], vec![species]).unwrap());
        assert!(matches!(
            run(&mut uspp_param, &mut nkb, &mut nkbus),
            Err(InternalError::IntegerOverflow)
        ));
        assert_eq!((nkb, nkbus), (91, 92));
        assert_eq!(uspp_param.nh.as_ref().unwrap().get([1]).unwrap(), &3);
        assert_eq!(uspp_param.lmaxkb, Some(1));

        let upf = uspp_param
            .upf
            .as_mut()
            .unwrap()
            .defined_prefix_mut(1)
            .unwrap();
        upf[0].nbeta = Some(1);
        assert!(matches!(
            run(&mut uspp_param, &mut nkb, &mut nkbus),
            Err(InternalError::UndefinedField("tvanp"))
        ));
        assert_eq!((nkb, nkbus), (3, 0));
    }
}
