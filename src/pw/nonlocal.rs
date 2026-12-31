//! Nonlocal action on serial, scalar complex bands.
//! QE 7.6 PW/src/add_vuspsi.f90 and s_psi.f90. Copyright (C) 2001-2015
//! and 2001-2016 Quantum ESPRESSO group. GPL-2.0-or-later.
//! upflib/init_us_1.f90, Copyright (C) 2001-2023 Quantum ESPRESSO group.
//! PW/src/struct_fact.f90, Copyright (C) 2001 PWSCF group.
//! upflib/init_us_2_acc.f90, Copyright (C) 2021-2024 Quantum ESPRESSO Foundation.
//! upflib/{gen_us_dj,gen_us_dy,dylmr2}.f90, Copyright (C) 2001-2021,
//! 2021 and 2024 Quantum ESPRESSO Foundation, respectively.
//! Rust translation, 2026-12-30.
#![allow(
    clippy::too_many_arguments,
    reason = "Retain the PW array and grid arguments"
)]

use super::atwfc_mod::AtwfcTable;
use super::becmod::{allocate_bec_type, bec_type, calbec_bec_type};
use super::beta_mod::BetaTable;
pub use super::dfunct::newd_nous;
use super::gk_sort::cartesian_column;
pub use super::uspp_init::{ProjectorContext, init_us_2};
use crate::blas::{ZGEMM, matrix::MatrixError};
use crate::cell::dot;
use crate::diagnostics::QeError;
use crate::fortran::{ArrayError, Complex64, FArray, PointerError, extent, workspace};
use crate::precision::{complex_product, complex_sum, real_complex_product};
use crate::upf::pseudo_types::{pseudo_upf, reset_upf};
use crate::upf::quadrature::QuadratureError;
use crate::upf::radial_grids::radial_grid_type;
use crate::upf::read_upf_new_module::{UpfReadError, read_upf_new};
use crate::upf::spherical::{YlmError, ylmr2};
use crate::upf::spherical_bessel::BesselError;
use crate::upf::upf_const::tpi;
use crate::upf::upf_to_internal::{InternalError, add_upf_grid, array, need};
use crate::upf::uspp_param::{UsppParam, init_uspp_dims};
use std::path::Path;

crate::diagnostics::wrap_errors! {
    #[derive(Debug,Clone,PartialEq,Eq)]
    pub enum ProjectorError {
        Input(&'static str),
        Array(ArrayError),
        Pointer(PointerError),
        Matrix(MatrixError),
        Qe(QeError),
        Bessel(BesselError),
        Integral(QuadratureError),
        Harmonic(YlmError),
    }
}

impl std::fmt::Display for ProjectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Qe(error) => write!(f, "{}: {} ({})", error.routine, error.message, error.code),
            Self::Input(message) => write!(f, "PW projector: {message}"),
            _ => write!(f, "PW projector: {self:?}"),
        }
    }
}
impl std::error::Error for ProjectorError {}

crate::diagnostics::wrap_errors! {
    #[derive(Debug)]
    pub enum ProjectorSetupError {
        Reader(UpfReadError),
        Status(i32),
        Internal(InternalError),
        Projector(ProjectorError),
        Array(ArrayError),
        Pointer(PointerError),
    }
}

impl std::error::Error for ProjectorSetupError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        macro_rules! source {
            ($($kind:ident),+) => { match self {
                Self::Status(_) => None,
                $(Self::$kind(error) => Some(error)),+
            }};
        }
        source!(Reader, Internal, Projector, Array, Pointer)
    }
}

impl std::fmt::Display for ProjectorSetupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PW projector setup: {self:?}")
    }
}

pub(crate) fn dimension(value: usize) -> Result<i32, ProjectorError> {
    i32::try_from(value).map_err(|_| ArrayError::SizeOverflow.into())
}

pub(crate) fn product(a: usize, b: usize) -> Result<usize, ProjectorError> {
    a.checked_mul(b).ok_or(ArrayError::SizeOverflow.into())
}

fn prefix(expected: usize, actual: usize) -> Result<(), ProjectorError> {
    if actual < expected {
        return Err(ArrayError::LengthMismatch { expected, actual }.into());
    }
    Ok(())
}

/// Each atom has a contiguous group of beta columns in species-major
/// order. The species share a real coupling block for equivalent sites.
#[derive(Clone, Copy)]
pub(crate) struct SiteBlock {
    pub na: usize,
    pub ofsbeta: usize,
    pub nh: usize,
    pub start: usize,
}

impl SiteBlock {
    /// Contraction shared by the nonlocal force and stress, accumulating
    /// into the caller's scalar so the stress sum retains its atom order.
    pub fn contract(
        &self,
        p: &Projectors,
        wg: &[f64],
        becp: &[Complex64],
        becd: &[Complex64],
        sum: &mut f64,
    ) -> Result<(), ProjectorError> {
        let nkb = p.nkb;
        let count = product(nkb, wg.len())?;
        prefix(count, becp.len())?;
        prefix(count, becd.len())?;
        for (ibnd, &w) in wg.iter().enumerate() {
            for (ikb, jkb, deff) in self.pairs(p)? {
                let (ikb, jkb) = (ikb + ibnd * nkb, jkb + ibnd * nkb);
                *sum += w * deff * complex_product(becp[ikb].conj(), becd[jkb]).re;
            }
        }
        Ok(())
    }

    /// The projector pairs (ikb, jkb) of this atom with their coupling
    /// deeq(ih,jh). ih is the outer index, as in the original loops.
    pub(crate) fn pairs<'a>(
        &self,
        p: &'a Projectors,
    ) -> Result<impl Iterator<Item = (usize, usize, f64)> + use<'a>, ProjectorError> {
        let deeq = self.coupling(p)?;
        let (nh, ofsbeta) = (self.nh, self.ofsbeta);
        Ok((0..nh).flat_map(move |ih| {
            (0..nh).map(move |jh| (ofsbeta + ih, ofsbeta + jh, deeq[ih + jh * nh]))
        }))
    }

    pub fn coupling<'a>(&self, p: &'a Projectors) -> Result<&'a [f64], ProjectorError> {
        let length = product(self.nh, self.nh)?;
        p.deeq
            .get(self.start..)
            .and_then(|m| m.get(..length))
            .ok_or(ProjectorError::Input("projector coupling block"))
    }
}

/// Column-major vkb(lda,nkb) and real deeq blocks at the selected k point.
#[derive(Clone, Debug)]
pub struct Projectors {
    pub nkb: usize,
    pub vkb: Vec<Complex64>,
    pub deeq: Vec<f64>,
}

impl Projectors {
    fn single_block(&self) -> SiteBlock {
        SiteBlock {
            na: 0,
            ofsbeta: 0,
            nh: self.nkb,
            start: 0,
        }
    }
    /// Form the complex overlaps once for a group of bands.
    pub fn overlaps(
        &self,
        lda: usize,
        n: usize,
        m: usize,
        psi: &[Complex64],
    ) -> Result<bec_type, ProjectorError> {
        let size = product(lda, m)?;
        let count = product(lda, self.nkb)?;
        prefix(size, psi.len())?;
        prefix(count, self.vkb.len())?;
        let mut becp = bec_type::default();
        allocate_bec_type(self.nkb, m, &mut becp)?;
        calbec_bec_type(n, &self.vkb[..count], &psi[..size], &mut becp, Some(m), lda)?;
        Ok(becp)
    }

    /// The same overlaps as an owned column-major (nkb,m) matrix, empty
    /// when there are no projectors.
    pub(crate) fn overlap_matrix(
        &self,
        lda: usize,
        n: usize,
        m: usize,
        psi: &[Complex64],
    ) -> Result<Vec<Complex64>, ProjectorError> {
        if self.nkb == 0 {
            return Ok(Vec::new());
        }
        let becp = self.overlaps(lda, n, m, psi)?;
        let k = becp
            .k
            .as_ref()
            .ok_or(ProjectorError::Input("unallocated bec%k"))?;
        Ok(k.as_defined_slice()?.to_vec())
    }

    /// Add V_NL psi to an already initialized kinetic and local action.
    pub fn add_hpsi(
        &self,
        lda: usize,
        n: usize,
        m: usize,
        psi: &[Complex64],
        hpsi: &mut [Complex64],
    ) -> Result<(), ProjectorError> {
        self.add_sites(lda, n, m, psi, hpsi, &[self.single_block()])
    }

    /// Apply each atom's unmodified coupling matrix to its own rows of becp.
    pub(super) fn add_sites(
        &self,
        lda: usize,
        n: usize,
        m: usize,
        psi: &[Complex64],
        hpsi: &mut [Complex64],
        blocks: &[SiteBlock],
    ) -> Result<(), ProjectorError> {
        if self.nkb == 0 {
            return Ok(());
        }
        let becp = self.overlaps(lda, n, m, psi)?;
        self.add_vuspsi_k(lda, n, m, hpsi, &becp, blocks)
    }

    pub fn add_vuspsi(
        &self,
        lda: usize,
        n: usize,
        m: usize,
        hpsi: &mut [Complex64],
        becp: &bec_type,
    ) -> Result<(), ProjectorError> {
        self.add_vuspsi_k(lda, n, m, hpsi, becp, &[self.single_block()])
    }

    fn add_vuspsi_k(
        &self,
        lda: usize,
        n: usize,
        m: usize,
        hpsi: &mut [Complex64],
        becp: &bec_type,
        blocks: &[SiteBlock],
    ) -> Result<(), ProjectorError> {
        let nkb = self.nkb;
        if nkb == 0 {
            return Ok(());
        }
        let count = product(nkb, m)?;
        let mut ps = workspace(count, ArrayError::AllocationFailure)?;
        let mut deeaux = workspace(self.deeq.len(), ArrayError::AllocationFailure)?;
        for (entry, &d) in deeaux.iter_mut().zip(&self.deeq) {
            *entry = Complex64::from_real(d);
        }
        let k = becp
            .k
            .as_ref()
            .ok_or(ProjectorError::Input("unallocated bec%k"))?;
        if k.shape()[0] != nkb || k.shape()[1] < m {
            return Err(ProjectorError::Input("bec%k shape"));
        }
        if let Some(offset) = k.defined()[..count].iter().position(|&flag| !flag) {
            return Err(ArrayError::UndefinedElement { offset }.into());
        }
        let (lda, n, m, nkb) = (
            dimension(lda)?,
            dimension(n)?,
            dimension(m)?,
            dimension(nkb)?,
        );
        let one = Complex64::from_real(1.0);
        let mut used = 0;
        for site in blocks {
            if site.ofsbeta != used || site.nh > self.nkb - used {
                return Err(ProjectorError::Input("projector block size"));
            }
            if site.nh == 0 {
                continue;
            }
            let offset = site.ofsbeta;
            let block = dimension(site.nh)?;
            let length = site.coupling(self)?.len();
            used += site.nh;
            ZGEMM(
                b'N',
                b'N',
                block,
                m,
                block,
                one,
                &deeaux[site.start..site.start + length],
                block,
                &k.data()[offset..],
                nkb,
                Complex64::default(),
                &mut ps[offset..],
                nkb,
            )?;
        }
        if used != self.nkb {
            return Err(ProjectorError::Input("incomplete projector blocks"));
        }
        ZGEMM(
            b'N', b'N', n, m, nkb, one, &self.vkb, lda, &ps, nkb, one, hpsi, lda,
        )?;
        Ok(())
    }
}

/// The norm-conserving branch copies all lda rows, including padding.
pub fn s_psi(
    lda: usize,
    n: usize,
    m: usize,
    psi: &[Complex64],
    spsi: &mut [Complex64],
) -> Result<(), ProjectorError> {
    s_psi_(lda, n, m, psi, spsi)
}

fn s_psi_(
    lda: usize,
    n: usize,
    m: usize,
    psi: &[Complex64],
    spsi: &mut [Complex64],
) -> Result<(), ProjectorError> {
    let _ = n;
    let len = product(lda, m)?;
    dimension(product(2, len)?)?;
    prefix(len, psi.len())?;
    prefix(len, spsi.len())?;
    spsi[..len].copy_from_slice(&psi[..len]);
    Ok(())
}

/// One scalar-relativistic, norm-conserving species. Radial data and
/// the angular-channel expansion can be reused across k points.
pub struct AtomicProjectors {
    pub upf: pseudo_upf,
    pub rgrid: radial_grid_type,
    pub beta: BetaTable,
    pub atwfc: AtwfcTable,
    pub lmaxkb: i32,
    pub nhtol: Vec<i32>,
    pub nhtolm: Vec<i32>,
    pub indv: Vec<i32>,
    pub ijtoh: Vec<i32>,
    pub dvan: Vec<f64>,
}

impl AtomicProjectors {
    pub fn from_upf(path: &Path, qmax: f64, omega: f64) -> Result<Self, ProjectorSetupError> {
        let mut upf = pseudo_upf::default();
        reset_upf(&mut upf);
        let ierr = read_upf_new(path, &mut upf)?;
        if !matches!(ierr, 0 | -2) {
            return Err(ProjectorSetupError::Status(ierr));
        }
        Self::from_pseudo(upf, qmax, omega)
    }

    pub fn from_pseudo(
        upf: pseudo_upf,
        qmax: f64,
        omega: f64,
    ) -> Result<Self, ProjectorSetupError> {
        let mut state = init_us_1(upf)?;
        state
            .beta
            .init_tab_beta(qmax, omega, &state.upf, &state.rgrid)?;
        state
            .atwfc
            .init_tab_atwfc(qmax, omega, &state.upf, &state.rgrid)?;
        Ok(state)
    }

    /// igk_ contains the active one-based G indices in kinetic-energy order.
    /// Supply the same phases as setlocal, with tau in units of alat.
    pub fn at_k(
        &self,
        lda: usize,
        igk_: &[i32],
        q_: [f64; 3],
        g: &FArray<f64, 2>,
        phases: &StructureFactors,
        tau: [f64; 3],
        tpiba: f64,
    ) -> Result<Projectors, ProjectorError> {
        let context = ProjectorContext {
            atom: self,
            npwx: lda,
            g,
            phases,
            tau,
            tpiba,
        };
        let vkb = init_us_2(igk_, q_, context)?;
        Ok(Projectors {
            nkb: self.indv.len(),
            vkb,
            deeq: newd_nous(self),
        })
    }
}

/// Scalar NC branch of init_us_1. The one atom starts at ofsbeta=0.
/// No spinor coefficients or augmentation integrals are required.
pub fn init_us_1(upf: pseudo_upf) -> Result<AtomicProjectors, ProjectorSetupError> {
    if need(upf.tvanp, "tvanp")?
        || need(upf.tpawp, "tpawp")?
        || need(upf.has_so, "has_so")?
        || need(upf.tcoulombp, "tcoulombp")?
        || need(upf.is_gth, "is_gth")?
    {
        return Err(ProjectorError::Input("expected scalar numerical norm-conserving UPF").into());
    }
    let mut rgrid = radial_grid_type::default();
    add_upf_grid(&upf, &mut rgrid)?;
    let mut state = UsppParam {
        nsp: 1,
        upf: Some(FArray::from_vec([1], [1], vec![upf])?),
        ..Default::default()
    };
    init_uspp_dims(&mut state)?;
    let mut upf = std::mem::take(
        &mut state
            .upf
            .as_mut()
            .expect("single species")
            .defined_prefix_mut(1)?[0],
    );
    let nh = extent(need(state.nhm, "nhm")?);
    let lmaxkb = need(state.lmaxkb, "lmaxkb")?;
    upf.nqlc = Some(
        need(upf.nqlc, "nqlc")?
            .min(need(state.lmaxq, "lmaxq")?)
            .max(0),
    );
    let mut nhtol = workspace(nh, ArrayError::AllocationFailure)?;
    let mut nhtolm = workspace(nh, ArrayError::AllocationFailure)?;
    let mut indv = workspace(nh, ArrayError::AllocationFailure)?;
    let mut ih = 0;
    for nb in 1..=need(upf.nbeta, "nbeta")? {
        let l = *array(&upf.lll, "lll")?.get([nb])?;
        if !(0..=20).contains(&l) {
            return Err(ProjectorError::Input("unsupported beta angular momentum").into());
        }
        prefix(ih + extent(2 * l + 1), nh)?;
        for m in 1..=2 * l + 1 {
            nhtol[ih] = l;
            nhtolm[ih] = l * l + m;
            indv[ih] = nb;
            ih += 1;
        }
    }
    let length = product(nh, nh)?;
    let mut ijtoh = workspace(length, ArrayError::AllocationFailure)?;
    let mut ijv = 0_i32;
    for ih in 0..nh {
        for jh in ih..nh {
            ijv = ijv.checked_add(1).ok_or(ArrayError::SizeOverflow)?;
            ijtoh[ih + nh * jh] = ijv;
            ijtoh[jh + nh * ih] = ijv;
        }
    }
    let mut dvan = workspace(length, ArrayError::AllocationFailure)?;
    for ih in 0..nh {
        for jh in 0..nh {
            if nhtol[ih] == nhtol[jh] && nhtolm[ih] == nhtolm[jh] {
                dvan[ih + nh * jh] = *array(&upf.dion, "dion")?.get([indv[ih], indv[jh]])?;
            }
        }
    }
    Ok(AtomicProjectors {
        upf,
        rgrid,
        beta: BetaTable::default(),
        atwfc: AtwfcTable::default(),
        lmaxkb,
        nhtol,
        nhtolm,
        indv,
        ijtoh,
        dvan,
    })
}

pub(crate) fn phase(arg: f64) -> Complex64 {
    Complex64 {
        re: arg.cos(),
        im: -arg.sin(),
    }
}

/// (0,im)**l in the prefactors of projectors and orbitals, im being 1 or -1.
pub(crate) fn imaginary_power(im: f64, l: i32) -> Complex64 {
    (0..l).fold(Complex64::from_real(1.0), |power, _| {
        complex_product(power, Complex64 { re: 0.0, im })
    })
}

/// k+G in units of tpiba and its squared modulus for the listed G vectors.
pub(crate) fn k_plus_g(
    xk: [f64; 3],
    igk: &[i32],
    g: &FArray<f64, 2>,
) -> Result<(Vec<[f64; 3]>, Vec<f64>), ProjectorError> {
    let mut gk = workspace::<[f64; 3], _>(igk.len(), ArrayError::AllocationFailure)?;
    let mut qg = workspace(igk.len(), ArrayError::AllocationFailure)?;
    for (ig, &iv_d) in igk.iter().enumerate() {
        let column = cartesian_column(g, iv_d)?;
        gk[ig] = std::array::from_fn(|i| xk[i] + column[i]);
        qg[ig] = dot(gk[ig], gk[ig]);
    }
    Ok((gk, qg))
}

/// eigts1, eigts2 and eigts3 of one atom at the Miller indices of G
/// vector ng. bgtau holds the atomic position in crystal axes.
pub(crate) fn eigts(
    bgtau: [f64; 3],
    mill: &FArray<i32, 2>,
    ng: i32,
) -> Result<[Complex64; 3], ArrayError> {
    let component = |ipol: i32| -> Result<Complex64, ArrayError> {
        let n = *mill.get(mill.rebase([ipol, ng])?)?;
        Ok(phase(tpi * f64::from(n) * bgtau[extent(ipol - 1)]))
    };
    Ok([component(1)?, component(2)?, component(3)?])
}

/// One atom's phases on the supplied Miller list, before the k shift.
/// Keep the product separate from its structure-factor sum so the sign of
/// zero in the intermediate eigts product survives into init_us_2_acc.
pub struct StructureFactors {
    pub strf: Vec<Complex64>,
    pub(crate) products: Vec<Complex64>,
}

pub fn struc_fact(
    tau: [f64; 3],
    bg: &[[f64; 3]; 3],
    mill: &FArray<i32, 2>,
) -> Result<StructureFactors, ProjectorError> {
    let bgtau = bg.map(|column| dot(column, tau));
    let ngm = mill.shape()[1];
    let mut products = workspace(ngm, ArrayError::AllocationFailure)?;
    let mut strf = workspace(ngm, ArrayError::AllocationFailure)?;
    for ng in 1..=dimension(ngm)? {
        let [eigts1, eigts2, eigts3] = eigts(bgtau, mill, ng)?;
        let z = complex_product(complex_product(eigts1, eigts2), eigts3);
        products[extent(ng - 1)] = z;
        strf[extent(ng - 1)] = complex_sum(Complex64::default(), z);
    }
    Ok(StructureFactors { strf, products })
}

/// CPU execution of the array loops in init_us_2_acc. Unused rows of
/// every projector column are explicitly zeroed by the original routine.
pub fn init_us_2_acc(
    atom: &AtomicProjectors,
    npwx: usize,
    igk_: &[i32],
    q_: [f64; 3],
    g: &FArray<f64, 2>,
    phases: &StructureFactors,
    tau: [f64; 3],
    tpiba: f64,
) -> Result<Vec<Complex64>, ProjectorError> {
    let context = ProjectorContext {
        atom,
        npwx,
        g,
        phases,
        tau,
        tpiba,
    };
    assemble_beta(context, igk_, q_, ProjectorKind::Value)
}

#[derive(Clone, Copy, PartialEq)]
enum ProjectorKind {
    Value,
    Radial,
    /// The direction of the derivative in Cartesian axes.
    Angular([f64; 3]),
}

pub(super) fn gen_us_dj_base(
    context: ProjectorContext<'_>,
    igk: &[i32],
    xk: [f64; 3],
) -> Result<Vec<Complex64>, ProjectorError> {
    assemble_beta(context, igk, xk, ProjectorKind::Radial)
}

/// The derivative of the spherical harmonics is projected on the vector u.
pub(super) fn gen_us_dy_base(
    context: ProjectorContext<'_>,
    igk: &[i32],
    xk: [f64; 3],
    u: [f64; 3],
) -> Result<Vec<Complex64>, ProjectorError> {
    assemble_beta(context, igk, xk, ProjectorKind::Angular(u))
}

/// Center the finite difference on each G+k, with a relative step.
fn dylmr2(
    nylm: i32,
    g: &[[f64; 3]],
    gg: &[f64],
    dylm: &mut [f64],
    ipol: usize,
) -> Result<(), ProjectorError> {
    let ngy = g.len();
    let mut gx = g.to_vec();
    let mut ggx = vec![0.; ngy];
    let mut ylmaux = vec![0.; dylm.len()];
    let dg: Vec<f64> = gg.iter().map(|&q| 1.0e-6 * q.sqrt()).collect();
    for (sign, storage) in [(1., &mut *dylm), (-1., &mut ylmaux[..])] {
        for ig in 0..ngy {
            gx[ig][ipol] = g[ig][ipol] + sign * dg[ig];
            ggx[ig] = dot(gx[ig], gx[ig]);
        }
        ylmr2(nylm, dimension(ngy)?, &gx, &ggx, storage)?;
    }
    for (i, (v, w)) in dylm.iter_mut().zip(ylmaux).enumerate() {
        let ig = i % ngy;
        let inverse = if gg[ig] > 1.0e-9 { 1. / dg[ig] } else { 0. };
        *v = (*v - w) * 0.5 * inverse;
    }
    Ok(())
}

/// init_us_2_acc, gen_us_dj_base and gen_us_dy_base share the grid,
/// angular-channel indexing and site phase. Keep each product order.
fn assemble_beta(
    context: ProjectorContext<'_>,
    igk_: &[i32],
    q_: [f64; 3],
    kind: ProjectorKind,
) -> Result<Vec<Complex64>, ProjectorError> {
    let ProjectorContext {
        atom,
        npwx,
        g,
        phases,
        tau,
        tpiba,
    } = context;
    let lmaxkb = atom.lmaxkb;
    if lmaxkb < 0 {
        return Ok(Vec::new());
    }
    if lmaxkb > 20 {
        return Err(ProjectorError::Input("unsupported beta angular momentum"));
    }
    let npw_ = igk_.len();
    prefix(npw_, npwx)?;
    let nhnt = atom.indv.len();
    prefix(nhnt, atom.nhtol.len())?;
    prefix(nhnt, atom.nhtolm.len())?;
    let mut vkb_ = workspace(product(npwx, nhnt)?, ArrayError::AllocationFailure)?;
    let (gk, mut qg) = k_plus_g(q_, igk_, g)?;
    let lmax2 = (lmaxkb + 1).pow(2);
    let mut ylm = workspace(product(npw_, extent(lmax2))?, ArrayError::AllocationFailure)?;
    if let ProjectorKind::Angular(u) = kind {
        // The Cartesian derivatives projected on u. An axis without a
        // component of u adds nothing.
        let mut dylm = workspace(ylm.len(), ArrayError::AllocationFailure)?;
        for (ipol, &component) in u.iter().enumerate() {
            if component != 0. {
                dylmr2(lmax2, &gk, &qg, &mut dylm, ipol)?;
                for (sum, &derivative) in ylm.iter_mut().zip(&dylm) {
                    *sum += component * derivative;
                }
            }
        }
    } else {
        ylmr2(lmax2, dimension(npw_)?, &gk, &qg, &mut ylm)?;
    }
    for value in &mut qg {
        *value = value.sqrt() * tpiba;
    }
    let vq = match kind {
        ProjectorKind::Radial => atom.beta.interp_dbeta(1, &qg)?,
        _ => atom.beta.interp_beta(1, &qg)?,
    };
    let arg = dot(q_, tau) * tpi;
    let mut sk = workspace(npw_, ArrayError::AllocationFailure)?;
    for (ig, &iv_d) in igk_.iter().enumerate() {
        let index = extent(iv_d - 1);
        prefix(index + 1, phases.products.len())?;
        sk[ig] = complex_product(phases.products[index], phase(arg));
    }
    for ih in 0..nhnt {
        if atom.indv[ih] < 1
            || !(1..=lmax2).contains(&atom.nhtolm[ih])
            || !(0..=lmaxkb).contains(&atom.nhtol[ih])
        {
            return Err(ProjectorError::Input("invalid angular channel"));
        }
        let nb = extent(atom.indv[ih] - 1);
        let lm = extent(atom.nhtolm[ih] - 1);
        prefix(product(npw_, nb + 1)?, vq.len())?;
        let pref = imaginary_power(-1.0, atom.nhtol[ih]);
        for ig in 0..npw_ {
            let harmonic = ylm[ig + npw_ * lm];
            let radial = vq[ig + npw_ * nb];
            vkb_[ig + npwx * ih] = if kind == ProjectorKind::Value {
                complex_product(real_complex_product(harmonic * radial, sk[ig]), pref)
            } else {
                let phase_factor = real_complex_product(radial, sk[ig]);
                let value = complex_product(
                    crate::precision::complex_real_product(phase_factor, harmonic),
                    pref,
                );
                if matches!(kind, ProjectorKind::Angular(_)) {
                    crate::precision::complex_quotient(value, Complex64::from_real(tpiba))
                } else {
                    value
                }
            };
        }
    }
    Ok(vkb_)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_coupling_uses_conjugate_overlaps_and_preserves_inactive_rows() {
        let one = Complex64::from_real(1.0);
        let i = Complex64 { re: 0.0, im: 1.0 };
        let pad = Complex64 {
            re: f64::NAN,
            im: -0.0,
        };
        let atom = Projectors {
            nkb: 2,
            vkb: vec![one, i, pad, i, one, pad],
            deeq: vec![2.0, 1.0, 1.0, 3.0],
        };
        let psi = [
            Complex64 { re: 1.0, im: 1.0 },
            Complex64::from_real(2.0),
            pad,
        ];
        let mut hpsi = [one, one, pad];
        atom.add_hpsi(3, 2, 1, &psi, &mut hpsi).unwrap();
        assert_eq!(hpsi[0], Complex64 { re: 10.0, im: 7.0 });
        assert_eq!(hpsi[1], Complex64 { re: 14.0, im: 1.0 });
        assert!(hpsi[2].re.is_nan());
        s_psi(3, 2, 1, &psi, &mut hpsi).unwrap();
        assert_eq!(&hpsi[..2], &psi[..2]);
        assert_eq!(hpsi[2].im.to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn argon_expands_s_and_p_channels_and_respects_the_even_beta_cutoff() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf");
        let atom = AtomicProjectors::from_upf(&path, 0.1, 512.0).unwrap();
        assert_eq!(atom.upf.kkbeta, Some(324));
        assert_eq!(atom.indv, [1, 2, 3, 3, 3, 4, 4, 4]);
        assert_eq!(atom.nhtolm, [1, 1, 2, 3, 4, 2, 3, 4]);
        let g = FArray::from_vec([3, 1], [1; 2], vec![0.0; 3]).unwrap();
        let mill = FArray::from_vec([3, 1], [1; 2], vec![0; 3]).unwrap();
        let bg = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let phases = struc_fact([0.; 3], &bg, &mill).unwrap();
        let projectors = atom
            .at_k(2, &[1], [0.0; 3], &g, &phases, [0.0; 3], tpi / 8.0)
            .unwrap();
        assert!(projectors.vkb[0].re.is_finite() && projectors.vkb[0].re != 0.0);
        assert!(
            projectors.vkb[4..]
                .iter()
                .all(|&value| value == Complex64::default())
        );
        assert_eq!(atom.beta.interp_beta(1, &[0.25]).unwrap(), [0.0; 4]);
    }
}
