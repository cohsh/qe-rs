//! A two-site lattice and the common permutation of four self-inverse operations.
pub const AT: [[f64; 3]; 3] = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
pub const BG: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.5]];

pub fn permutations() -> ([[i32; 48]; 2], [i32; 48]) {
    let mut irt = [[0; 48]; 2];
    irt[0][..4].copy_from_slice(&[1, 2, 1, 2]);
    irt[1][..4].copy_from_slice(&[2, 1, 2, 1]);
    let mut invs = [0; 48];
    invs[..4].copy_from_slice(&[1, 2, 3, 4]);
    (irt, invs)
}

/// Space for the full rotation table, starting with the identity.
pub fn rotations() -> [[[i32; 3]; 3]; 48] {
    let mut s = [[[0; 3]; 3]; 48];
    s[0] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    s
}
