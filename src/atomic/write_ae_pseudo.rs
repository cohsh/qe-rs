//! QE 7.6 atomic/src/write_ae_pseudo.f90. The file names no authors; Quantum
//! ESPRESSO is Copyright (C) 2001-2025 Quantum ESPRESSO Foundation.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The variables of a pseudopotential that is the bare nucleus. With lsd the
//! file gets the density of the first spin only, as in the original. More
//! than nwfsx states are an error; the original writes beyond its arrays.

use super::{
    ld1_parameters::nwfsx,
    ld1_writeout::ld1_writeout,
    ld1inc::{Ld1inc, points},
};
use crate::{
    diagnostics::QeError,
    fortran::{FChar, stream::Result},
    xc::funct::Funct,
};
use std::io::Write;

/// This routine generates a UPF file with a local Coulomb potential
/// and the all-electron starting wave-functions. It allows to make
/// an all-electron calculation with plane-waves.
pub fn write_ae_pseudo(ld1: &mut Ld1inc, funct: &mut Funct, output: &mut impl Write) -> Result<()> {
    let failure = |message, code| QeError {
        routine: "write_ae_pseudo",
        message,
        code,
    };
    if ld1.iswitch != 1 {
        return Err(failure("wrong iswitch", 1).into());
    }

    let atom = ld1.atomic_symbol(output)?.to_string();
    ld1.file_pseudopw = FChar::from(format!("{}.UPF", atom.trim_start()).as_str());

    if ld1.rel == 2 {
        return Err(failure("you cannot be serious!!!", ld1.rel).into());
    }
    if ld1.nwf > nwfsx {
        return Err(format!("write_ae_pseudo: more than {nwfsx} states").into());
    }
    let mesh = points(&ld1.grid)?.mesh;
    //
    ld1.lloc = 0;
    ld1.rcloc = 0.0;
    ld1.nwfs = 0;
    ld1.zval = ld1.zed;
    ld1.etots = ld1.etot;
    ld1.nwfts = ld1.nwf;
    ld1.nbeta = 0;
    ld1.nlcc = false;
    ld1.ecutwfc = 0.0;
    ld1.ecutrho = 0.0;
    ld1.lpaw = false;
    ld1.lmax = 0;
    for n in 0..ld1.nwf {
        ld1.elts[n] = ld1.el[n];
        ld1.llts[n] = ld1.ll[n];
        ld1.octs[n] = ld1.oc[n];
        ld1.phits[n][..mesh].copy_from_slice(&ld1.psi[n][0][..mesh]);
    }
    ld1.rhos[0][..mesh].copy_from_slice(&ld1.rho[0][..mesh]);
    ld1_writeout(ld1, funct, output)
}

#[cfg(test)]
mod tests {
    use super::super::ld1inc::tests::bare_atom;
    use super::*;

    #[test]
    fn spinors_and_too_many_states_are_errors() {
        let mut ld1 = bare_atom(1.0, &[(1, 1.0, 1)]);
        let mut funct = Funct::default();
        for (iswitch, rel, nwf, message) in [
            (3, 0, 1, "write_ae_pseudo: wrong iswitch (1)"),
            (1, 2, 1, "write_ae_pseudo: you cannot be serious!!! (2)"),
            (1, 0, 18, "write_ae_pseudo: more than 17 states"),
        ] {
            (ld1.iswitch, ld1.rel, ld1.nwf) = (iswitch, rel, nwf);
            let error = write_ae_pseudo(&mut ld1, &mut funct, &mut Vec::new()).unwrap_err();
            assert_eq!(error.to_string(), message);
        }
        assert_eq!(ld1.file_pseudopw, FChar::from("H.UPF"));
    }
}
