//! Partial pure-Rust XClib port: settings, LDA/LSDA drivers and wrappers, and GGA kernels.

#![allow(
    non_snake_case,
    non_camel_case_types,
    non_upper_case_globals,
    reason = "Retain original QE declaration spellings for translated symbols"
)]
pub mod beef_interface;
pub(crate) mod beefleg;
pub mod beefun;
#[cfg(feature = "oracle-probe")]
pub use beefleg::validation_access as beefleg_validation_access;
pub mod constants_l;
pub mod corr_gga;
pub mod corr_lda;
#[path = "params.rs"]
pub mod dft_setting_params;
#[path = "settings.rs"]
pub mod dft_setting_routines;
pub mod error;
pub mod exch_gga;
pub mod exch_lda;
pub mod funct;
pub mod glibc_random;
pub mod pbecor;
#[path = "dft_list.rs"]
pub mod qe_dft_list;
pub mod qe_drivers_d_gga;
#[path = "derivatives_lda.rs"]
pub mod qe_drivers_d_lda_lsda;
pub mod qe_drivers_gga;
#[path = "drivers_lda.rs"]
pub mod qe_drivers_lda_lsda;
pub mod wrapper_d_gga;
pub mod wrapper_d_lda;
pub mod wrapper_gga;
pub mod wrapper_lda;
#[path = "utils.rs"]
pub mod xclib_utils_and_para;
