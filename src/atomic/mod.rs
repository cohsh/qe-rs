//! The atomic program ld1.x of Quantum ESPRESSO 7.6: the all-electron
//! calculation of an atom. Every file translates the file of atomic/src with
//! the same name.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    reason = "Keep the original names, argument lists and loops"
)]

use crate::{fortran::stream::Result, xc::funct::Funct};
use std::io::Write;

pub mod add_exchange;
mod all_electron;
pub mod ascheq;
mod c6_dft;
pub mod c6_tfvw;
pub mod cfdsol;
pub mod compute_relpert;
mod default_conf;
pub mod dfx_new;
pub mod dir_outward;
pub mod dirsol;
pub mod dmixp;
pub mod drho0ofvx;
pub mod drhoofv;
pub mod dvex;
mod el_config;
pub mod elsd;
pub mod elsd_highv;
pub mod esic;
mod export_upf;
pub mod find_qi;
pub mod grad_log;
pub mod green;
pub mod int_0_inf_dr;
pub mod intref;
pub mod inward;
pub mod kin_e_density;
pub mod kli;
pub mod ld1;
#[path = "parameters.rs"]
pub mod ld1_parameters;
mod ld1_readin;
mod ld1_setup;
mod ld1_writeout;
pub mod ld1inc;
pub mod lderiv;
pub mod lschps;
pub mod new_potential;
pub mod nodenum;
mod occ_spin;
pub mod outward;
mod scf;
pub mod set_sl3;
pub mod sic_correction;
pub mod start_scheq;
pub mod starting_potential;
pub mod trou;
pub mod vext;
pub mod vpack;
pub mod vxcgc;
mod write_ae_pseudo;
mod write_files;
mod write_results;
