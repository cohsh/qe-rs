//! Direct port of QE 7.6 `upflib/upf_auxtools.f90` (the complete module).
//! Copyright (C) 2020 Quantum ESPRESSO group. GPL-2.0-or-later; see License.
//! Reference: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
//!
//! Numerical acceptance is exact non-NaN binary64 bits and NaN classification;
//! warnings and the 80-character renormalization label are compared as bytes.
//! Norm reports/errors and checked extraction helpers are Rust additions.
//! The source local `match` is spelled `r#match` only because it is a Rust keyword.

use super::pseudo_types::pseudo_upf;
use super::quadrature::{QuadratureError, simpson};
use super::storage::{self, need};
use crate::fortran::extent;
use crate::fortran::{ArrayError, FChar};
use crate::upf::upf_const::{eps6, eps8};
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NormMessage {
    ZeroNorm {
        wavefunction: i32,
        atom: FChar<2>,
    },
    Renormalized {
        file: Option<Vec<u8>>,
        atom: FChar<2>,
        labels: FChar<80>,
    },
}
impl NormMessage {
    #[must_use]
    pub fn stdout_bytes(&self) -> Vec<u8> {
        match self {
            Self::ZeroNorm { wavefunction, atom } => {
                let number = if (-9..=99).contains(wavefunction) {
                    format!("{wavefunction:2}")
                } else {
                    "**".into()
                };
                [
                    format!("     WARNING: atomic wfc # {number} for atom type").as_bytes(),
                    atom.trimmed_bytes(),
                    b" has zero norm\n",
                ]
                .concat()
            }
            Self::Renormalized { file, atom, labels } => {
                let (prefix, name) = if let Some(file) = file {
                    (b"     file ".as_slice(), file.as_slice())
                } else {
                    (b"     specie ".as_slice(), atom.trimmed_bytes())
                };
                [
                    prefix,
                    crate::fortran::trim(name),
                    b": wavefunction(s) ",
                    labels.trimmed_bytes(),
                    b" renormalized\n",
                ]
                .concat()
            }
        }
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NormReport {
    pub messages: Vec<NormMessage>,
}
impl NormReport {
    #[must_use]
    pub fn stdout_bytes(&self) -> Vec<u8> {
        self.messages
            .iter()
            .flat_map(NormMessage::stdout_bytes)
            .collect()
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NormErrorKind {
    UndefinedField(&'static str),
    Array(ArrayError),
    Quadrature(QuadratureError),
    InvalidWorkIndex { index: i32, extent: usize },
    AllocationFailure,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NormError {
    pub kind: NormErrorKind,
    pub messages: Vec<NormMessage>,
}
impl fmt::Display for NormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "UPF normalization calling precondition: {:?}", self.kind)
    }
}
impl std::error::Error for NormError {}
crate::diagnostics::wrap_errors!(
    NormErrorKind,
    Array(ArrayError),
    Quadrature(QuadratureError)
);
impl From<storage::UndefinedField> for NormErrorKind {
    fn from(error: storage::UndefinedField) -> Self {
        Self::UndefinedField(error.0)
    }
}
fn allocate_work(size: i32) -> Result<Vec<f64>, NormErrorKind> {
    storage::workspace(extent(size), NormErrorKind::AllocationFailure)
}
fn weights(upf: &pseudo_upf, mesh: i32) -> Result<Vec<f64>, NormErrorKind> {
    let a = need(upf.rab.as_ref(), "rab")?;
    let count = extent(mesh);
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| NormErrorKind::AllocationFailure)?;
    for i in 0..count {
        values.push(storage::linear(a, i)?);
    }
    Ok(values)
}
/// Preserve original integration limits, accumulation order and diagnostic order.
/// Prior `oc`/`chi` updates and emitted messages remain available on a safe error.
pub fn upf_check_atwfc_norm(
    upf: &mut pseudo_upf,
    psfile: Option<&[u8]>,
) -> Result<NormReport, NormError> {
    let mut report = NormReport::default();
    let result = (|| -> Result<(), NormErrorKind> {
        let nbeta = need(upf.nbeta, "nbeta")?;
        let mesh = need(upf.mesh, "mesh")?;
        let mut work = allocate_work(nbeta)?;
        let mut gi = allocate_work(mesh)?;
        let kkbeta = need(upf.kkbeta, "kkbeta")?;
        let mut renorm = FChar::<80>::blank();
        let nwfc = need(upf.nwfc, "nwfc")?;
        for iwfc in 1..=nwfc {
            let l = *need(upf.lchi.as_ref(), "lchi")?.get([iwfc])?;
            let has_so = need(upf.has_so, "has_so")?;
            let j = if has_so {
                Some(*need(upf.jchi.as_ref(), "jchi")?.get([iwfc])?)
            } else {
                None
            };
            for ir in 1..=mesh {
                let chi = *need(upf.chi.as_ref(), "chi")?.get([ir, iwfc])?;
                gi[(ir - 1) as usize] = chi * chi;
            }
            let rab = weights(upf, mesh)?;
            let mut norm = simpson(mesh, &gi, &rab)?;
            if norm < eps8 {
                report.messages.push(NormMessage::ZeroNorm {
                    wavefunction: iwfc,
                    atom: need(upf.psd, "psd")?,
                });
                need(upf.oc.as_mut(), "oc")?.set([iwfc], -eps8)?;
            }
            if *need(upf.oc.as_ref(), "oc")?.get([iwfc])? < 0. {
                continue;
            }
            if need(upf.tvanp, "tvanp")? {
                for ibeta in 1..=nbeta {
                    let mut r#match = l == *need(upf.lll.as_ref(), "lll")?.get([ibeta])?;
                    if has_so {
                        let difference = (j.expect("SO value read above")
                            - *need(upf.jjj.as_ref(), "jjj")?.get([ibeta])?)
                        .abs();
                        r#match = r#match && difference < eps6;
                    }
                    if r#match {
                        for ir in 1..=kkbeta {
                            let value = *need(upf.beta.as_ref(), "beta")?.get([ir, ibeta])?
                                * *need(upf.chi.as_ref(), "chi")?.get([ir, iwfc])?;
                            let extent = gi.len();
                            *gi.get_mut((ir - 1) as usize)
                                .ok_or(NormErrorKind::InvalidWorkIndex { index: ir, extent })? =
                                value;
                        }
                        work[(ibeta - 1) as usize] = simpson(kkbeta, &gi, &rab)?;
                    } else {
                        work[(ibeta - 1) as usize] = 0.;
                    }
                }
                for ibeta1 in 1..=nbeta {
                    for ibeta2 in 1..=nbeta {
                        norm += *need(upf.qqq.as_ref(), "qqq")?.get([ibeta1, ibeta2])?
                            * work[(ibeta1 - 1) as usize]
                            * work[(ibeta2 - 1) as usize];
                    }
                }
            }
            norm = norm.sqrt();
            if (norm - 1.).abs() > eps6 {
                let label = *need(upf.els.as_ref(), "els")?.get([iwfc])?;
                renorm =
                    FChar::from_bytes(&[renorm.trimmed_bytes(), b" ", label.as_bytes()].concat());
                for ir in 1..=mesh {
                    let value = *need(upf.chi.as_ref(), "chi")?.get([ir, iwfc])? / norm;
                    need(upf.chi.as_mut(), "chi")?.set([ir, iwfc], value)?;
                }
            }
        }
        if !renorm.trimmed_bytes().is_empty() {
            report.messages.push(NormMessage::Renormalized {
                file: psfile.map(<[u8]>::to_vec),
                atom: if psfile.is_some() {
                    FChar::blank()
                } else {
                    need(upf.psd, "psd")?
                },
                labels: renorm,
            });
        }
        Ok(())
    })();
    match result {
        Ok(()) => Ok(report),
        Err(kind) => Err(NormError {
            kind,
            messages: report.messages,
        }),
    }
}
