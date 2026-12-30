//! QE 7.6 PW/src/newd_acc.f90, Copyright (C) 2001-2025 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::nonlocal::AtomicProjectors;

/// With one species, one atom, nspin=1 and no spin-orbit coupling,
/// deeq(:,:,1,1) receives all of dvan(:,:,1) in the same order.
pub fn newd_nous(atom: &AtomicProjectors) -> Vec<f64> {
    atom.dvan.clone()
}
