//! QE 7.6 atomic/src/ld1_setup.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! General variables of the calculation. The correspondence between the
//! all-electron and the pseudo states, the division into core and valence
//! states (iswitch = 3 and 4) and the names of the files of the
//! pseudopotential part are not translated yet.

use super::ld1inc::{Ld1inc, lmx};
use super::set_sl3::set_sl3;
use crate::diagnostics::QeError;
use crate::fortran::FChar;
use crate::fortran::stream::Result;
use crate::xc::funct::Funct;

/// This routine computes the general variables needed in the atomic
/// calculation.
pub fn ld1_setup(ld1: &mut Ld1inc, funct: &mut Funct) -> Result<()> {
    let errore = |condition, message, code| {
        if condition {
            return Err(QeError {
                routine: "ld1_setup",
                message,
                code,
            });
        }
        Ok(())
    };
    //
    let meta = funct.xc_lib.xclib_dft_is(b"meta")?;
    errore(
        meta && ld1.rel > 1,
        "meta-GGA not implemented for fully-relativistic case",
        1,
    )?;
    errore(meta && ld1.lsd == 1, "meta-GGA not implemented for LSDA", 2)?;
    errore(
        meta && ld1.iswitch > 1,
        "meta-GGA implemented only for all-electron case",
        3,
    )?;
    let iexch = funct.native_exchange()?;
    let hf = iexch == Some(5);
    errore(hf, "HF not implemented yet", 1)?;
    let oep = iexch == Some(4);
    errore(
        oep && ld1.iswitch > 1,
        "OEP is implemented only for all-electron calc.",
        1,
    )?;
    errore(
        oep && ld1.rel > 0,
        "OEP is implemented only for non-relativistic calc.",
        1,
    )?;
    if oep {
        funct.xc_lib.start_exx()?;
    }
    //
    let non_locc = funct.dft_is_nonlocc();
    errore(non_locc, "non-local functionals not implemented yet", 1)?;
    //
    set_sl3(&mut ld1.sl3, lmx);
    //
    //     zero the external potential, metaGGA potential, total energies
    //
    ld1.vxt.fill(0.0);
    ld1.vtau.fill(0.0);
    ld1.tau.iter_mut().for_each(|tau| tau.fill(0.0));
    ld1.etot0 = 0.0;
    ld1.etots0 = 0.0;
    ld1.enl.fill(0.0);
    //
    //    initialize file names (used in all_electron)
    //
    ld1.file_wavefunctions = FChar::from(format!("{}.wfc", ld1.prefix).as_str());
    ld1.file_logder = FChar::from(format!("{}.dlog", ld1.prefix).as_str());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::ld1_readin::tests::read;
    use super::*;

    #[test]
    fn functionals_without_support_stop_with_the_original_messages() {
        for (settings, message) in [
            (
                "dft='TPSS' rel=2",
                "meta-GGA not implemented for fully-relativistic case (1)",
            ),
            ("dft='TPSS' lsd=1", "meta-GGA not implemented for LSDA (2)"),
            ("dft='HF'", "HF not implemented yet (1)"),
            (
                "dft='OEP' rel=1",
                "OEP is implemented only for non-relativistic calc. (1)",
            ),
            (
                "dft='VDW-DF'",
                "non-local functionals not implemented yet (1)",
            ),
        ] {
            let input = format!(" &input zed=2 config='1s2' {settings} /\n");
            let (mut ld1, mut funct, _) = read(&input).unwrap();
            let error = ld1_setup(&mut ld1, &mut funct).unwrap_err();
            assert_eq!(error.to_string(), format!("ld1_setup: {message}"));
        }
    }

    #[test]
    fn exact_exchange_is_active_only_for_the_optimized_potential() {
        for (dft, active) in [("OEP", true), ("KLI", false), ("PBE", false)] {
            let input = format!(" &input zed=2 config='1s2' dft='{dft}' prefix='he' /\n");
            let (mut ld1, mut funct, _) = read(&input).unwrap();
            ld1.enl.fill(1.0);
            ld1_setup(&mut ld1, &mut funct).unwrap();
            assert_eq!(funct.xc_lib.exx_is_active(), active);
            assert_eq!(ld1.enl[0], 0.0);
            assert_eq!(ld1.file_wavefunctions, FChar::from("he.wfc"));
            assert_eq!(ld1.file_logder, FChar::from("he.dlog"));
        }
    }
}
