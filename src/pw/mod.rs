//! PW routines from the pinned QE 7.6 source.
//!
//! This Rust organization namespace is not an upstream Fortran module.
//! These routines are not yet connected to a complete `pw.x` executable.

mod allocate_wfc;
pub mod fft_ggen;
pub mod fft_param;
pub mod fft_support;
pub mod fft_types;
mod gk_sort;
pub mod gvecs;
pub mod gvect;
mod gweights;
mod init_run;
mod input;
mod kinetic;
pub mod klist;
pub mod recvec_subs;
pub mod wavefunctions;

pub use allocate_wfc::{AllocateWfcKContext, allocate_wfc_k};
pub use gk_sort::{gk_sort, n_plane_waves};
pub use gweights::gweights_only;
pub use init_run::{PreInitContext, pre_init};
pub use input::{FftDimensions, SetCutoffContext, set_cutoff};
pub use kinetic::{G2KinContext, PwKernelError, g2_kin};
