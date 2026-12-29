//! Byte-faithful port of QE 7.6 `upflib/atomic_number.f90`.
//! Copyright (C) 2004-2012 Quantum ESPRESSO group; GPL-2.0-or-later.
//!
//! Historical entries 119/120 are Un/Ub, exactly as in the pinned source.
//! Messages reproduce measured GNU default INTEGER list output, not every
//! processor's list-directed formatting policy.

//! The shared `elements` table retains both original local DATA-table spellings.
//! `AtomicNumberError` is an added safe-domain error, not an original derived type.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    non_camel_case_types,
    reason = "Preserve exact QE declaration spelling"
)]

use crate::fortran::FChar;
use crate::upf::upf_utils::{capital, isnumeric, lowercase};
use std::fmt;

const elements: [[u8; 2]; 120] = [
    *b" H", *b"He", *b"Li", *b"Be", *b" B", *b" C", *b" N", *b" O", *b" F", *b"Ne", *b"Na", *b"Mg",
    *b"Al", *b"Si", *b" P", *b" S", *b"Cl", *b"Ar", *b" K", *b"Ca", *b"Sc", *b"Ti", *b" V", *b"Cr",
    *b"Mn", *b"Fe", *b"Co", *b"Ni", *b"Cu", *b"Zn", *b"Ga", *b"Ge", *b"As", *b"Se", *b"Br", *b"Kr",
    *b"Rb", *b"Sr", *b" Y", *b"Zr", *b"Nb", *b"Mo", *b"Tc", *b"Ru", *b"Rh", *b"Pd", *b"Ag", *b"Cd",
    *b"In", *b"Sn", *b"Sb", *b"Te", *b" I", *b"Xe", *b"Cs", *b"Ba", *b"La", *b"Ce", *b"Pr", *b"Nd",
    *b"Pm", *b"Sm", *b"Eu", *b"Gd", *b"Tb", *b"Dy", *b"Ho", *b"Er", *b"Tm", *b"Yb", *b"Lu", *b"Hf",
    *b"Ta", *b" W", *b"Re", *b"Os", *b"Ir", *b"Pt", *b"Au", *b"Hg", *b"Tl", *b"Pb", *b"Bi", *b"Po",
    *b"At", *b"Rn", *b"Fr", *b"Ra", *b"Ac", *b"Th", *b"Pa", *b" U", *b"Np", *b"Pu", *b"Am", *b"Cm",
    *b"Bk", *b"Cf", *b"Es", *b"Fm", *b"Md", *b"No", *b"Lr", *b"Rf", *b"Db", *b"Sg", *b"Bh", *b"Hs",
    *b"Mt", *b"Ds", *b"Rg", *b"Cn", *b"Nh", *b"Fl", *b"Mc", *b"Lv", *b"Ts", *b"Og", *b"Un", *b"Ub",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AtomicNumberError {
    /// The original else-if evaluates atm(2:2), outside this argument's bounds.
    EmptyLabel,
}

impl fmt::Display for AtomicNumberError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "atomic_number: zero-length label is outside original substring bounds"
        )
    }
}
impl std::error::Error for AtomicNumberError {}

/// Return the original integer result and this call's exact PRINT stdout bytes.
/// Labels retain their full declared byte length; only ASCII case is changed.
pub fn atomic_number(atm: &[u8]) -> Result<(i32, Vec<u8>), AtomicNumberError> {
    if atm.is_empty() {
        return Err(AtomicNumberError::EmptyLabel);
    }
    let mut atom = [b' '; 2];
    if atm.len() == 1 {
        atom[1] = capital(&atm[..1])[0];
    } else {
        let trimmed = crate::fortran::trim(atm).len();
        if trimmed == 1 || isnumeric(atm[1]) || matches!(atm[1], b'-' | b'_') {
            atom[1] = capital(&atm[..1])[0];
        } else if atm[0] == b' ' {
            atom[1] = capital(&atm[1..2])[0];
        } else {
            atom[0] = capital(&atm[..1])[0];
            atom[1] = lowercase(atm[1]);
        }
    }
    for (n, element) in elements.iter().enumerate() {
        if atom == *element {
            return Ok(((n + 1) as i32, Vec::new()));
        }
    }
    let mut stdout = b"WARNING: Atom ".to_vec();
    stdout.extend_from_slice(&atom);
    stdout.extend_from_slice(b" not found\n");
    Ok((0, stdout))
}

/// Return the two-byte symbol, including its leading blank for one-letter names,
/// and the original warning for integers outside 1..=120.
pub fn atom_name(atomic_number: i32) -> (FChar<2>, Vec<u8>) {
    if !(1..=120).contains(&atomic_number) {
        let stdout = format!(" Invalid atomic number: {atomic_number:>12}\n").into_bytes();
        (FChar::from_bytes(b"XX"), stdout)
    } else {
        (
            FChar::from_bytes(&elements[(atomic_number - 1) as usize]),
            Vec::new(),
        )
    }
}
