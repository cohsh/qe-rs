//! QE 7.6 NEB/src/path_input_parameters_module.f90.
//! Copyright (C) 2002-2013 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
use super::engine::Images;
use crate::{basic_algebra_routines::Result, pw::nonlocal::product};

impl Images {
    /// Allocate input columns. typ stays undefined (empty) until the first image.
    pub fn allocate_path_input_ions(&mut self, num_of_images: usize) -> Result<()> {
        if self.nat == 0 || num_of_images == 0 {
            return Err("empty image allocation".into());
        }
        let n = product(product(3, self.nat)?, num_of_images)?;
        self.deallocate_path_input_ions();
        self.pos = vec![0.; n];
        self.typ = Vec::with_capacity(self.nat);
        self.tot_charge = vec![0.; num_of_images];
        Ok(())
    }
    pub fn deallocate_path_input_ions(&mut self) {
        self.pos = Vec::new();
        self.typ = Vec::new();
        self.tot_charge = Vec::new();
        self.input_images = 0;
        self.jumps.clear();
    }
}
