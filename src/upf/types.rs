//! Direct representation of QE 7.6 `upflib/pseudo_types.f90`.
//! Uninitialized Fortran scalar components remain `None`; allocation and
//! element definition are represented separately by `Option<FArray<_, _>>`.
//! Copyright (C) 2002-2023 Quantum ESPRESSO Foundation; GPL-2.0-or-later.

//! `pseudo_upf`, `paw_in_upf`, `pseudo_config` and their components retain the
//! original declaration spelling, including `MD5_cksum`.

#![allow(
    non_snake_case,
    non_upper_case_globals,
    non_camel_case_types,
    reason = "Preserve exact QE declaration spelling"
)]

use crate::fortran::{FArray, FChar};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct paw_in_upf {
    pub ae_rho_atc: Option<FArray<f64, 1>>,
    pub pfunc: Option<FArray<f64, 3>>,
    pub pfunc_rel: Option<FArray<f64, 3>>,
    pub ptfunc: Option<FArray<f64, 3>>,
    pub aewfc_rel: Option<FArray<f64, 2>>,
    pub ae_vloc: Option<FArray<f64, 1>>,
    pub oc: Option<FArray<f64, 1>>,
    pub augmom: Option<FArray<f64, 3>>,
    pub raug: Option<f64>,
    pub iraug: Option<i32>,
    pub lmax_aug: Option<i32>,
    pub core_energy: Option<f64>,
    pub augshape: Option<FChar<12>>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct pseudo_upf {
    pub generated: Option<FChar<80>>,
    pub author: Option<FChar<80>>,
    pub date: Option<FChar<80>>,
    pub comment: Option<FChar<80>>,
    pub psd: Option<FChar<2>>,
    pub typ: Option<FChar<4>>,
    pub rel: Option<FChar<6>>,
    pub tvanp: Option<bool>,
    pub tcoulombp: Option<bool>,
    pub nlcc: Option<bool>,
    pub is_gth: Option<bool>,
    pub is_multiproj: Option<bool>,
    pub with_metagga_info: Option<bool>,
    pub dft: Option<FChar<25>>,
    pub zp: Option<f64>,
    pub etotps: Option<f64>,
    pub ecutwfc: Option<f64>,
    pub ecutrho: Option<f64>,
    pub nv: Option<FChar<11>>,
    pub lmax: Option<i32>,
    pub lmax_rho: Option<i32>,
    pub vnl: Option<FArray<f64, 3>>,
    pub nwfc: Option<i32>,
    pub nbeta: Option<i32>,
    pub kbeta: Option<FArray<i32, 1>>,
    pub kkbeta: Option<i32>,
    pub lll: Option<FArray<i32, 1>>,
    pub beta: Option<FArray<f64, 2>>,
    pub els: Option<FArray<FChar<2>, 1>>,
    pub els_beta: Option<FArray<FChar<2>, 1>>,
    pub nchi: Option<FArray<i32, 1>>,
    pub lchi: Option<FArray<i32, 1>>,
    pub oc: Option<FArray<f64, 1>>,
    pub epseu: Option<FArray<f64, 1>>,
    pub rcut_chi: Option<FArray<f64, 1>>,
    pub rcutus_chi: Option<FArray<f64, 1>>,
    pub chi: Option<FArray<f64, 2>>,
    pub rho_at: Option<FArray<f64, 1>>,
    pub mesh: Option<i32>,
    pub xmin: Option<f64>,
    pub rmax: Option<f64>,
    pub zmesh: Option<f64>,
    pub dx: Option<f64>,
    pub r: Option<FArray<f64, 1>>,
    pub rab: Option<FArray<f64, 1>>,
    pub rho_atc: Option<FArray<f64, 1>>,
    pub lloc: Option<i32>,
    pub rcloc: Option<f64>,
    pub vloc: Option<FArray<f64, 1>>,
    pub dion: Option<FArray<f64, 2>>,
    pub q_with_l: Option<bool>,
    pub nqf: Option<i32>,
    pub nqlc: Option<i32>,
    pub qqq_eps: Option<f64>,
    pub rinner: Option<FArray<f64, 1>>,
    pub qqq: Option<FArray<f64, 2>>,
    pub qfunc: Option<FArray<f64, 2>>,
    pub qfuncl: Option<FArray<f64, 3>>,
    pub qfcoef: Option<FArray<f64, 4>>,
    pub tau_core: Option<FArray<f64, 1>>,
    pub tau_atom: Option<FArray<f64, 1>>,
    pub has_wfc: Option<bool>,
    pub aewfc: Option<FArray<f64, 2>>,
    pub pswfc: Option<FArray<f64, 2>>,
    pub has_so: Option<bool>,
    pub rcut: Option<FArray<f64, 1>>,
    pub rcutus: Option<FArray<f64, 1>>,
    pub jchi: Option<FArray<f64, 1>>,
    pub jjj: Option<FArray<f64, 1>>,
    pub paw_data_format: Option<i32>,
    pub tpawp: Option<bool>,
    pub paw: paw_in_upf,
    pub has_gipaw: Option<bool>,
    pub paw_as_gipaw: Option<bool>,
    pub gipaw_data_format: Option<i32>,
    pub gipaw_ncore_orbitals: Option<i32>,
    pub gipaw_core_orbital_n: Option<FArray<f64, 1>>,
    pub gipaw_core_orbital_l: Option<FArray<f64, 1>>,
    pub gipaw_core_orbital_el: Option<FArray<FChar<2>, 1>>,
    pub gipaw_core_orbital: Option<FArray<f64, 2>>,
    pub gipaw_vlocal_ae: Option<FArray<f64, 1>>,
    pub gipaw_vlocal_ps: Option<FArray<f64, 1>>,
    pub gipaw_wfs_nchannels: Option<i32>,
    pub gipaw_wfs_el: Option<FArray<FChar<2>, 1>>,
    pub gipaw_wfs_ll: Option<FArray<i32, 1>>,
    pub gipaw_wfs_ae: Option<FArray<f64, 2>>,
    pub gipaw_wfs_rcut: Option<FArray<f64, 1>>,
    pub gipaw_wfs_rcutus: Option<FArray<f64, 1>>,
    pub gipaw_wfs_ps: Option<FArray<f64, 2>>,
    pub MD5_cksum: Option<FChar<32>>,
}

impl Default for pseudo_upf {
    fn default() -> Self {
        Self {
            generated: Some(FChar::from_bytes(b" ")),
            author: Some(FChar::from_bytes(b" ")),
            date: Some(FChar::from_bytes(b" ")),
            comment: Some(FChar::from_bytes(b" ")),
            psd: Some(FChar::from_bytes(b" ")),
            typ: Some(FChar::from_bytes(b" ")),
            rel: Some(FChar::from_bytes(b" ")),
            tvanp: None,
            tcoulombp: None,
            nlcc: None,
            is_gth: None,
            is_multiproj: None,
            with_metagga_info: None,
            dft: None,
            zp: None,
            etotps: None,
            ecutwfc: None,
            ecutrho: None,
            nv: None,
            lmax: None,
            lmax_rho: None,
            vnl: None,
            nwfc: None,
            nbeta: None,
            kbeta: None,
            kkbeta: None,
            lll: None,
            beta: None,
            els: None,
            els_beta: None,
            nchi: None,
            lchi: None,
            oc: None,
            epseu: None,
            rcut_chi: None,
            rcutus_chi: None,
            chi: None,
            rho_at: None,
            mesh: None,
            xmin: None,
            rmax: None,
            zmesh: None,
            dx: None,
            r: None,
            rab: None,
            rho_atc: None,
            lloc: None,
            rcloc: None,
            vloc: None,
            dion: None,
            q_with_l: None,
            nqf: None,
            nqlc: None,
            qqq_eps: None,
            rinner: None,
            qqq: None,
            qfunc: None,
            qfuncl: None,
            qfcoef: None,
            tau_core: None,
            tau_atom: None,
            has_wfc: None,
            aewfc: None,
            pswfc: None,
            has_so: None,
            rcut: None,
            rcutus: None,
            jchi: None,
            jjj: None,
            paw_data_format: None,
            tpawp: None,
            paw: paw_in_upf::default(),
            has_gipaw: None,
            paw_as_gipaw: None,
            gipaw_data_format: None,
            gipaw_ncore_orbitals: None,
            gipaw_core_orbital_n: None,
            gipaw_core_orbital_l: None,
            gipaw_core_orbital_el: None,
            gipaw_core_orbital: None,
            gipaw_vlocal_ae: None,
            gipaw_vlocal_ps: None,
            gipaw_wfs_nchannels: None,
            gipaw_wfs_el: None,
            gipaw_wfs_ll: None,
            gipaw_wfs_ae: None,
            gipaw_wfs_rcut: None,
            gipaw_wfs_rcutus: None,
            gipaw_wfs_ps: None,
            MD5_cksum: Some(FChar::from_bytes(b"NOT SET")),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct pseudo_config {
    pub nwfs: Option<i32>,
    pub pseud: Option<FChar<32>>,
    pub els: Option<FArray<FChar<2>, 1>>,
    pub nns: Option<FArray<i32, 1>>,
    pub lls: Option<FArray<i32, 1>>,
    pub ocs: Option<FArray<f64, 1>>,
    pub rcut: Option<FArray<f64, 1>>,
    pub rcutus: Option<FArray<f64, 1>>,
    pub enls: Option<FArray<f64, 1>>,
}

pub fn deallocate_paw_in_upf(paw: &mut paw_in_upf) {
    paw.ae_rho_atc = None;
    paw.aewfc_rel = None;
    paw.pfunc = None;
    paw.pfunc_rel = None;
    paw.ptfunc = None;
    paw.ae_vloc = None;
    paw.augmom = None;
    paw.oc = None;
    paw.raug = Some(0.0);
    paw.core_energy = Some(0.0);
    paw.iraug = Some(0);
    paw.lmax_aug = Some(0);
    paw.augshape = Some(FChar::blank());
}

pub fn deallocate_gipaw_in_upf(upf: &mut pseudo_upf) {
    upf.gipaw_core_orbital_n = None;
    upf.gipaw_core_orbital_l = None;
    upf.gipaw_core_orbital_el = None;
    upf.gipaw_core_orbital = None;
    upf.gipaw_vlocal_ae = None;
    upf.gipaw_vlocal_ps = None;
    upf.gipaw_wfs_el = None;
    upf.gipaw_wfs_ll = None;
    upf.gipaw_wfs_ae = None;
    upf.gipaw_wfs_rcut = None;
    upf.gipaw_wfs_rcutus = None;
    upf.gipaw_wfs_ps = None;
}

pub fn deallocate_pseudo_config(conf: &mut pseudo_config) {
    conf.els = None;
    conf.nns = None;
    conf.lls = None;
    conf.ocs = None;
    conf.rcut = None;
    conf.rcutus = None;
    conf.enls = None;
}

pub fn deallocate_pseudo_upf(upf: &mut pseudo_upf) {
    deallocate_paw_in_upf(&mut upf.paw);
    upf.els = None;
    upf.lchi = None;
    upf.nchi = None;
    upf.jchi = None;
    upf.oc = None;
    upf.r = None;
    upf.rab = None;
    upf.els_beta = None;
    upf.rcut_chi = None;
    upf.rcutus_chi = None;
    upf.rcut = None;
    upf.rcutus = None;
    upf.epseu = None;
    upf.rho_atc = None;
    upf.vloc = None;
    upf.lll = None;
    upf.jjj = None;
    upf.kbeta = None;
    upf.beta = None;
    upf.vnl = None;
    upf.aewfc = None;
    upf.pswfc = None;
    upf.dion = None;
    upf.rinner = None;
    upf.qqq = None;
    upf.qfunc = None;
    upf.qfuncl = None;
    upf.qfcoef = None;
    upf.chi = None;
    upf.rho_at = None;
    upf.tau_core = None;
    upf.tau_atom = None;
    deallocate_gipaw_in_upf(upf);
    reset_upf(upf);
}

pub fn reset_upf(upf: &mut pseudo_upf) {
    upf.tvanp = Some(false);
    upf.tcoulombp = Some(false);
    upf.nlcc = Some(false);
    upf.has_so = Some(false);
    upf.is_gth = Some(false);
    upf.is_multiproj = Some(false);
    upf.dft = Some(FChar::blank());
    upf.with_metagga_info = Some(false);
    upf.zp = Some(0.0);
    upf.etotps = Some(0.0);
    upf.ecutwfc = Some(0.0);
    upf.ecutrho = Some(0.0);
    upf.nv = Some(FChar::blank());
    upf.lmax = Some(0);
    upf.lmax_rho = Some(0);
    upf.nwfc = Some(0);
    upf.nbeta = Some(0);
    upf.kkbeta = Some(0);
    upf.mesh = Some(0);
    upf.xmin = Some(0.0);
    upf.rmax = Some(0.0);
    upf.zmesh = Some(0.0);
    upf.dx = Some(0.0);
    upf.lloc = Some(0);
    upf.rcloc = Some(0.0);
    upf.q_with_l = Some(false);
    upf.nqf = Some(0);
    upf.nqlc = Some(0);
    upf.qqq_eps = Some(0.0);
    upf.has_wfc = Some(false);
    upf.paw_data_format = Some(0);
    upf.tpawp = Some(false);
    upf.has_gipaw = Some(false);
    upf.paw_as_gipaw = Some(false);
    upf.gipaw_data_format = Some(0);
    upf.gipaw_ncore_orbitals = Some(0);
    upf.gipaw_wfs_nchannels = Some(0);
}
