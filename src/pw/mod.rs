//! PW routines from the pinned QE 7.6 source.
//!
//! This Rust organization namespace is not an upstream Fortran module.
//! These routines are not yet connected to a complete `pw.x` executable.

pub mod add_paw_to_deeq;
mod addusdens;
mod allocate_wfc;
pub mod atomic_wfc;
pub mod atomic_wfc_mod;
pub mod atwfc_mod;
pub mod becmod;
pub mod beta_mod;
pub mod bfgs_module;
mod cdiagh;
#[allow(non_snake_case, reason = "Preserve the original routine name")]
mod commutator_Hx_psi;
pub mod compute_becsum;
mod compute_deff;
pub mod d_matrix;
pub mod davidson;
pub mod dfunct;
pub mod divide_class;
mod efermig;
pub mod electrons;
pub mod extrapolation;
pub mod fft_ggen;
pub mod fft_helper_subroutines;
mod fft_interpolate;
pub mod fft_param;
pub mod fft_rho;
#[allow(non_snake_case, reason = "Preserve the FFTXlib module name")]
pub mod fft_scalar_FFTW;
pub mod fft_support;
pub mod fft_types;
pub mod fft_wave;
pub mod find_group;
pub mod forces;
pub mod geometry;
mod gk_sort;
pub mod gradients;
pub mod gvecs;
pub mod gvect;
mod gweights;
pub mod hamiltonian;
mod init_run;
mod input;
pub mod io_base;
mod iweights;
mod kinetic;
pub mod klist;
pub mod ktetra;
pub mod mix;
pub mod move_ions;
pub mod nonlocal;
pub mod parameters;
pub mod paw_init;
pub mod paw_onecenter;
pub mod paw_symmetry;
pub mod paw_variables;
pub mod qrad_mod;
mod qvan2;
pub mod random_numbers;
pub mod read_cards_module;
pub mod read_namelists_module;
pub mod read_pseudo_mod;
pub mod recvec_subs;
pub mod rhoat_mod;
pub(crate) mod rhoc_mod;
pub mod ruotaijk;
pub mod scf;
pub mod self_consistency;
pub mod start_k;
pub mod stress;
mod sumkg;
pub mod symm_base;
pub mod symme;
pub mod upf_ions;
pub mod uspp;
pub mod uspp_init;
pub mod vloc_mod;
pub mod wavefunctions;

pub(crate) use self::gk_sort::cartesian_column;
pub use self::{
    allocate_wfc::{AllocateWfcKContext, allocate_wfc_k},
    cdiagh::cdiagh,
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
