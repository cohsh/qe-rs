//! QE 7.6 PW/src/newd_acc.f90, Copyright (C) 2001-2025 Quantum ESPRESSO
//! Foundation. GPL-2.0-or-later. Rust translation, 2026-12-30.

use super::nonlocal::AtomicProjectors;

/// Each NC site of a species receives its dvan matrix for nspin=1.
pub fn newd_nous(atom: &AtomicProjectors) -> Vec<f64> {
    atom.dvan.clone()
}
