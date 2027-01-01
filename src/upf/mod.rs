//! Rust implementations of QE's UPF numerical kernels.

#![allow(
    non_snake_case,
    non_camel_case_types,
    non_upper_case_globals,
    reason = "Retain original QE declaration spellings for translated symbols"
)]

pub mod atomic_number;
pub mod casino2upf;
pub mod casino_pp;
mod converters;
#[path = "read_cpmd.rs"]
pub mod cpmd_module;
pub mod error;
#[path = "read_fhi.rs"]
pub mod fhi;
pub mod hgh2qe;
#[path = "gth.rs"]
pub mod m_gth;
#[path = "types.rs"]
pub mod pseudo_types;
pub mod quadrature;
pub mod radial_gradients;
#[path = "radial.rs"]
pub mod radial_grids;
pub mod read_ncpp;
pub mod read_ps;
#[path = "read_psml.rs"]
pub mod read_psml_module;
#[path = "read_new.rs"]
pub mod read_upf_new_module;
#[path = "read_v1.rs"]
pub mod read_upf_v1_module;
#[path = "read_uspp.rs"]
pub mod read_uspp_module;
pub mod spherical;
pub mod spherical_bessel;
#[path = "spline.rs"]
pub mod splinelib;
mod storage;
#[path = "auxiliary.rs"]
pub mod upf_auxtools;
pub mod upf_const;
#[path = "invmat.rs"]
pub mod upf_invmat;
pub mod upf_params;
#[path = "internal.rs"]
pub mod upf_to_internal;
#[path = "utils.rs"]
pub mod upf_utils;
pub mod upfconv;
pub mod uspp_param;
pub mod virtual_v2;
pub mod write_upf_new;
#[path = "xml.rs"]
pub mod xmltools;
