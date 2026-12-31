//! QE 7.6 PHonon/PH/write_epsilon_and_zeu.f90, with the text that
//! PHonon/PH/sym_and_write_zue.f90 writes. Copyright (C) 2001 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The quantities involving the electric field in a text file of dynamical
//! matrices. The element (i,j) of a tensor is \[i\]\[j\].

use super::geometry::Tensor;
use crate::fortran::formatted_write::formatted;

/// Append the dielectric tensor and the effective charges dP/du of each
/// atom, whose first index is the field.
pub fn write_epsilon_and_zeu(zstareu: &[Tensor], epsilon: &Tensor, iudyn: &mut String) {
    const real: &str = "(3f24.12)";
    iudyn.push_str(&formatted("(/,5x,'Dielectric Tensor:',/)", &[], &[]));
    iudyn.push_str(&formatted(real, &[], epsilon.as_flattened()));
    let title = "(/5x,'Effective Charges E-U: Z_{alpha}{s,beta}',/)";
    write_charges(title, real, zstareu, iudyn);
}

/// Append the effective charges dF/dE of each atom, whose first index is
/// the displacement.
pub(super) fn write_zue(zstarue: &[Tensor], iudyn: &mut String) {
    let title = "(/5x,'Effective Charges U-E: Z_{s,alpha}{beta}',/)";
    write_charges(title, "(3e24.12)", zstarue, iudyn);
}

fn write_charges(title: &str, real: &str, charges: &[Tensor], iudyn: &mut String) {
    iudyn.push_str(&formatted(title, &[], &[]));
    for (na, charges) in (1..).zip(charges) {
        iudyn.push_str(&formatted("(5x,'atom # ',i4)", &[na], &[]));
        iudyn.push_str(&formatted(real, &[], charges.as_flattened()));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tensors_follow_their_titles_by_rows() {
        let epsilon = [[2.0, 0.5, 0.0], [0.25, 3.0, 0.0], [0.0, 0.0, 4.0]];
        let mut iudyn = String::new();
        write_epsilon_and_zeu(&[epsilon; 2], &epsilon, &mut iudyn);
        write_zue(&[epsilon], &mut iudyn);
        let rows = "          2.000000000000          0.500000000000          0.000000000000\n\
            \x20         0.250000000000          3.000000000000          0.000000000000\n\
            \x20         0.000000000000          0.000000000000          4.000000000000\n";
        let exponents = "      0.200000000000E+01      0.500000000000E+00      0.000000000000E+00\n\
            \x20     0.250000000000E+00      0.300000000000E+01      0.000000000000E+00\n\
            \x20     0.000000000000E+00      0.000000000000E+00      0.400000000000E+01\n";
        let expected = format!(
            "\n     Dielectric Tensor:\n\n{rows}\
             \n     Effective Charges E-U: Z_{{alpha}}{{s,beta}}\n\n\
             \x20    atom #    1\n{rows}     atom #    2\n{rows}\
             \n     Effective Charges U-E: Z_{{s,alpha}}{{beta}}\n\n     atom #    1\n{exponents}"
        );
        assert_eq!(iudyn, expected);
    }
}
