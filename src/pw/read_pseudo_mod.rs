//! QE 7.6 Modules/read_pseudo.f90, module read_pseudo_mod, Copyright (C)
//! 2001-2020 Quantum ESPRESSO group. GPL-2.0-or-later. Rust translation,
//! 2026-12-31.
//!
//! Pseudopotential files in any format of upflib except the analytic GTH
//! form. The functional comes from the input, therefore the consistency of
//! the functionals named in the files is not checked.

use super::electrons::Result;
use crate::diagnostics::named_error;
use crate::upf::pseudo_types::pseudo_upf;
use crate::upf::read_ps::ReadPs;
use crate::upf::upf_auxtools::upf_check_atwfc_norm;
use crate::upf::upf_to_internal::{array, need, set_upf_q_gnu_reference};
use std::path::Path;

/// One species of the loop over the files. Atomic orbitals without unit
/// norm are renormalized, with a message on the standard error.
pub fn readpp(file_pseudo: &Path) -> Result<pseudo_upf> {
    let name = file_pseudo.display();
    if !file_pseudo.exists() {
        return Err(named_error("readpp", format!("file {name} not found"), 1).into());
    }
    let psfile = file_pseudo.as_os_str().as_encoded_bytes();
    let mut upf = pseudo_upf::default();
    let ierr = ReadPs::new().read_ps_new(psfile, &mut upf, false)?;
    if ierr == -7 {
        return Err("GTH pseudopotentials are not supported".into());
    }
    if ierr > 0 {
        return Err(named_error("readpp", format!("file {name} not readable"), 1).into());
    }
    upf_bcast(&mut upf)?;
    set_upf_q_gnu_reference(&mut upf)?;
    let report = upf_check_atwfc_norm(&mut upf, Some(psfile))?;
    eprint!("{}", String::from_utf8_lossy(&report.stdout_bytes()));
    Ok(upf)
}

/// The largest extent of the projectors, and of the augmentation in PAW,
/// which the original sets with the broadcast.
fn upf_bcast(upf: &mut pseudo_upf) -> Result<()> {
    let mut kkbeta = i32::MIN;
    for nb in 1..=need(upf.nbeta, "nbeta")? {
        kkbeta = kkbeta.max(*array(&upf.kbeta, "kbeta")?.get([nb])?);
    }
    if need(upf.tpawp, "tpawp")? {
        kkbeta = kkbeta.max(need(upf.paw.iraug, "iraug")?);
    }
    upf.kkbeta = Some(kkbeta);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_file_is_named_and_not_created() {
        let path = Path::new("tests/fixtures/upf/missing.upf");
        let error = readpp(path).unwrap_err().to_string();
        assert!(error.contains("tests/fixtures/upf/missing.upf not found"));
        assert!(!path.exists());
    }

    #[test]
    fn the_projector_extent_is_the_largest_one() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf");
        assert_eq!(readpp(&path).unwrap().kkbeta, Some(324));
    }
}
