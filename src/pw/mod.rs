//! PW routines from the pinned QE 7.6 source.
//!
//! This Rust organization namespace is not an upstream Fortran module.
//! These routines are not yet connected to a complete `pw.x` executable.

mod allocate_wfc;
pub mod becmod;
pub mod beta_mod;
pub mod davidson;
pub mod dfunct;
mod efermig;
pub mod electrons;
pub mod fft_ggen;
pub mod fft_helper_subroutines;
pub mod fft_param;
pub mod fft_rho;
#[allow(non_snake_case, reason = "Preserve the FFTXlib module name")]
pub mod fft_scalar_FFTW;
pub mod fft_support;
pub mod fft_types;
pub mod fft_wave;
pub mod geometry;
mod gk_sort;
pub mod gvecs;
pub mod gvect;
mod gweights;
pub mod hamiltonian;
mod init_run;
mod input;
mod iweights;
mod kinetic;
pub mod klist;
pub mod mix;
pub mod nonlocal;
pub mod recvec_subs;
pub mod self_consistency;
mod sumkg;
pub mod uspp_init;
pub mod vloc_mod;
pub mod wavefunctions;

pub use self::{
    allocate_wfc::{AllocateWfcKContext, allocate_wfc_k},
    efermig::{FermiOutput, FermiWarning, efermig},
    gk_sort::{gk_sort, n_plane_waves},
    gweights::{gweights, gweights_mix, gweights_only},
    init_run::{PreInitContext, pre_init},
    input::{FftDimensions, SetCutoffContext, set_cutoff},
    iweights::{IntegerWeights, iweights, iweights_only},
    kinetic::{G2KinContext, PwKernelError, g2_kin},
    sumkg::{BandGrid, sumkg, sumkg1, sumkg2},
};

fn nint(value: f64) -> Result<i32, PwKernelError> {
    crate::fortran::integer_conversion(value, true).ok_or(PwKernelError::IntegerOverflow)
}
