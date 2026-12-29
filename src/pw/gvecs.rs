//! QE 7.6 `Modules/recvec.f90`, module `gvecs`.
//! Copyright (C) 2010 Quantum ESPRESSO group. GPL-2.0-or-later.

/// Rust owner of the smooth-grid SAVE variables, all initialized in QE.
#[derive(Debug, Default)]
pub struct Gvecs {
    pub ngms: i32,
    pub ngms_g: i32,
    pub ngsx: i32,
    pub ecuts: f64,
    pub gcutms: f64,
    pub dual: f64,
    pub doublegrid: bool,
}

/// Both source initializers call mp_max on the maximum and then mp_sum on
/// the global count. In UtilXlib/mp.f90 the corresponding scalar INTEGER
/// procedures have empty bodies when compiled without MPI.
pub(super) fn serial_counts(
    count: i32,
    comm: i32,
    local: &mut i32,
    maximum: &mut i32,
    global: &mut i32,
) {
    let _ = comm;
    *local = count;
    *maximum = *local;
    *global = *local;
}

impl Gvecs {
    /// Serial gvecs_init. The nls and nlsm allocations are comments upstream.
    pub fn gvecs_init(&mut self, ngs_: i32, comm: i32) {
        serial_counts(ngs_, comm, &mut self.ngms, &mut self.ngsx, &mut self.ngms_g);
    }
}
