//! QE 7.6 atomic/src/ld1_writeout.f90, Copyright (C) 2004-2010 Quantum
//! ESPRESSO group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The file of the pseudopotential. Not translated yet are the formats older
//! than UPF (write_cpmd, write_pseudo and write_rrkj) and the check of the
//! number of test configurations, which an all-electron calculation lacks.

use super::{Funct, Result, Write, export_upf::export_upf, ld1inc::Ld1inc};
use crate::{fortran::FChar, upf::upf_utils::imatches};

/// This routine writes on output the quantities which defines
/// a multiprojector pseudopotential. It can be in the
/// Vanderbilt form or in the norm-conserving form
pub fn ld1_writeout(ld1: &mut Ld1inc, funct: &mut Funct, output: &mut impl Write) -> Result<()> {
    // close_input_file ends every way through this routine.
    let qestdin = ld1.qestdin.take();
    if ld1.file_pseudopw == FChar::blank() {
        return Ok(());
    }

    let oldformat = |name: &FChar<256>| !imatches(b".upf", name.as_bytes());
    if (ld1.rel == 2 || ld1.lpaw) && oldformat(&ld1.file_pseudopw) {
        ld1.file_pseudopw = FChar::from(format!("{}.UPF", ld1.file_pseudopw).as_str());
    }
    if oldformat(&ld1.file_pseudopw) {
        return Err("ld1_writeout: only UPF files are supported".into());
    }
    let filename = ld1.file_pseudopw;
    export_upf(filename.trimmed_bytes(), qestdin, ld1, funct, output)
}

#[cfg(test)]
mod tests {
    use super::super::ld1_readin::tests::read;
    use super::*;

    #[test]
    fn without_a_pseudopotential_only_the_input_is_closed() {
        let (mut ld1, mut funct, _) = read(" &input zed=1 config='1s1' /\n").unwrap();
        assert!(ld1.qestdin.is_some());
        let mut output = Vec::new();
        ld1_writeout(&mut ld1, &mut funct, &mut output).unwrap();
        assert!(ld1.qestdin.is_none() && output.is_empty());
        // The older formats stop explicitly.
        ld1.file_pseudopw = "H.RRKJ3".into();
        assert!(ld1_writeout(&mut ld1, &mut funct, &mut output).is_err());
    }
}
