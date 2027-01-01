//! QE 7.6 atomic/src/ld1.f90, Copyright (C) 2004-2009 Quantum ESPRESSO
//! group. GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The atomic program with the all-electron calculation. The test and the
//! generation of pseudopotentials (run_test, gener_pseudo and run_lda_half)
//! are not translated yet; ld1_readin stops with an error for them. The
//! messages at the start of the program are not included.

use super::{
    Funct, Result, Write, all_electron::all_electron, ld1_readin::ld1_readin,
    ld1_setup::ld1_setup, ld1_writeout::ld1_writeout, ld1inc::Ld1inc,
    write_ae_pseudo::write_ae_pseudo,
};
use std::ffi::OsString;
use std::io::BufRead;

/// atomic self-consistent local-density program
///
/// atomic rydberg units are used : e^2=2, m=1/2, hbar=1
/// psi(r) = rR(r), where R(r) is the radial part of the wfct
/// rho(r) = psi(r)^2 => rho(r) = (true charge density)*(4\pi r^2)
/// The same applies to the core charge
pub fn ld1(args: &[OsString], input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    let ld1 = &mut Ld1inc::default();
    let funct = &mut Funct::default();
    //
    //    read input, possible pseudopotential and set the main variables
    //
    ld1_readin(args, input, output, ld1, funct)?;
    ld1_setup(ld1, funct)?;
    //
    // ld1_readin accepts only the all-electron calculation.
    //
    all_electron(true, 1, ld1, funct, output)?;
    if ld1.write_coulomb {
        write_ae_pseudo(ld1, funct, output)?;
    }
    // QE calls ld1_writeout again after write_ae_pseudo closes the input.
    // The second UPF write therefore omits PP_INPUTFILE.
    ld1_writeout(ld1, funct, output)
}
