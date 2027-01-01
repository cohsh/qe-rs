//! QE 7.6 atomic/src/nodenum.f90, Copyright (C) 2004 PWSCF group.
//! GPL-2.0-or-later. Rust translation, 2026-12-31.
//!
//! The nodes of a wavefunction. The point i of the original has the index
//! i-1.

/// routine counts the number of nodes of the wavefunction snlo
/// between the points jj1 and jj2
pub fn nodeno(snlo: &[f64], jj1: usize, jj2: usize) -> i32 {
    let mut nodes = 0;
    //
    for i in jj1 + 1..=jj2 {
        if snlo[i - 1] * snlo[i] < 0.0 {
            nodes += 1;
        }
    }
    nodes
}

#[cfg(test)]
mod tests {
    use super::nodeno;

    #[test]
    fn a_node_is_a_change_of_sign_between_two_points() {
        let snlo = [1.0, 0.5, -0.5, -1.0, 0.0, 2.0, -3.0];
        assert_eq!(nodeno(&snlo, 0, 6), 2);
        assert_eq!(nodeno(&snlo, 2, 5), 0);
        assert_eq!(nodeno(&snlo, 3, 3), 0);
    }
}
