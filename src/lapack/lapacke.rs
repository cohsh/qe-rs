// LAPACKE, external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 2010, 2014 Intel Corp.
// All rights reserved. See licenses/lapacke-LICENSE.txt.
// Rust translation, 2026-12-30.

//! Native Rust counterparts of the LAPACKE C interfaces. Matrix arguments
//! are disjoint slices, including any leading dimension padding. The layout
//! describes the caller's memory. No data are conjugated by a layout change.
//! Rust rejects short slices separately from the numerical return code.

#![allow(
    clippy::too_many_arguments,
    reason = "Retain public LAPACKE argument order"
)]

use super::linear::{Outcome, Triangle};
use super::storage;
use super::storage_norms::packed_size;
use crate::blas::matrix::LSAME;
use crate::fortran::{Complex32, Complex64};

pub const LAPACK_ROW_MAJOR: i32 = 101;
pub const LAPACK_COL_MAJOR: i32 = 102;

fn order(matrix_layout: i32) -> Option<bool> {
    match matrix_layout {
        LAPACK_COL_MAJOR => Some(true),
        LAPACK_ROW_MAJOR => Some(false),
        _ => None,
    }
}

fn options(uplo: u8, diag: u8) -> Option<(bool, bool)> {
    let upper = LSAME(uplo, b'U');
    let unit = LSAME(diag, b'U');
    if (upper || LSAME(uplo, b'L')) && (unit || LSAME(diag, b'N')) {
        Some((upper, unit))
    } else {
        None
    }
}

fn normal(transr: u8) -> Option<bool> {
    let ntr = LSAME(transr, b'N');
    (ntr || LSAME(transr, b'T') || LSAME(transr, b'C')).then_some(ntr)
}

fn dim(n: i32) -> usize {
    n.max(0) as usize
}

fn at<T>(x: &[T], i: usize) -> Outcome<&T> {
    storage("in", x.len(), i + 1)?;
    Ok(&x[i])
}

// LAPACK_*ISNAN compares each component with itself. A complex magnitude
// would lose a NaN paired with infinity.
#[allow(clippy::eq_op, reason = "Match the C component comparisons")]
fn has_nan<T: PartialEq>(x: &T) -> bool {
    x != x
}

fn nancheck<T: PartialEq>(n: i32, x: &[T], incx: i32) -> Outcome<bool> {
    if incx == 0 {
        return Ok(has_nan(at(x, 0)?));
    }
    let inc = incx.unsigned_abs() as usize;
    for i in 0..dim(n) {
        if has_nan(at(x, i * inc)?) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn gt_nancheck<T: PartialEq>(n: i32, dl: &[T], d: &[T], du: &[T]) -> Outcome<bool> {
    let k = n.saturating_sub(1);
    Ok(nancheck(k, dl, 1)? || nancheck(n, d, 1)? || nancheck(k, du, 1)?)
}

fn pt_nancheck<R: PartialEq, T: PartialEq>(n: i32, d: &[R], e: &[T]) -> Outcome<bool> {
    Ok(nancheck(n, d, 1)? || nancheck(n.saturating_sub(1), e, 1)?)
}

fn pp_nancheck<T: PartialEq>(n: i32, ap: &[T]) -> Outcome<bool> {
    nancheck(packed_size(n)? as i32, ap, 1)
}

// The inner extent is the contiguous direction in the source. The outer
// extent is contiguous in the destination. Limits used by the two utilities
// differ for short leading dimensions.
#[derive(Clone, Copy)]
enum Format {
    General(i32, i32),
    Band(i32, i32, i32, i32),
    Hessenberg(i32),
    Triangular(u8, u8, i32),
    TriBand(u8, u8, i32, i32),
    Packed(u8, u8, i32),
    PositivePacked(u8, i32),
    Rectangle(u8, u8, u8, i32),
}

use Format::*;

impl Format {
    fn visit(
        self,
        colmaj: bool,
        ldin: usize,
        destination: Option<usize>,
        emit: &mut dyn FnMut(usize, usize) -> Outcome<bool>,
    ) -> Outcome<bool> {
        let ldout = destination.unwrap_or(i32::MAX as usize);
        match self {
            General(m, n) => {
                let (x, y) = if colmaj {
                    (dim(n), dim(m))
                } else {
                    (dim(m), dim(n))
                };
                for i in 0..y.min(ldin) {
                    for j in 0..x.min(ldout) {
                        if emit(j * ldin + i, i * ldout + j)? {
                            return Ok(true);
                        }
                    }
                }
            }
            Band(m, n, kl, ku) => {
                // GB_NANCHECK reads the specified band without clipping
                // against LDAB. GB_TRANS clips against both arrays.
                let (rows, cols) = match destination {
                    None => (usize::MAX, usize::MAX),
                    Some(_) if colmaj => (ldin, ldout),
                    Some(_) => (ldout, ldin),
                };
                let (kl, ku) = (dim(kl), dim(ku));
                for j in 0..dim(n).min(cols) {
                    let end = rows.min((dim(m) + ku).saturating_sub(j)).min(kl + ku + 1);
                    for i in ku.saturating_sub(j)..end {
                        let (i, j) = if colmaj { (i, j) } else { (j, i) };
                        if emit(i + j * ldin, j + i * ldout)? {
                            return Ok(true);
                        }
                    }
                }
            }
            Hessenberg(n) => {
                // HS_TRANS uses a one-row transfer before the upper
                // triangle. Its destination is contiguous, even though the
                // source follows the subdiagonal with increment ldin+1.
                let k = n.saturating_sub(1);
                let (s, d, strip) = if colmaj {
                    (1, ldout, General(1, k))
                } else {
                    (ldin, 1, General(k, 1))
                };
                if strip.visit(
                    colmaj,
                    ldin + 1,
                    destination.map(|ld| ld + 1),
                    &mut |i, j| emit(s + i, d + j),
                )? {
                    return Ok(true);
                }
                return Triangular(b'U', b'N', n).visit(colmaj, ldin, destination, emit);
            }
            TriBand(uplo, diag, n, kd) => {
                let Some((upper, unit)) = options(uplo, diag) else {
                    return Ok(false);
                };
                if unit && (n <= 1 || kd <= 0) {
                    return Ok(false);
                }
                let st = i32::from(unit);
                let (kl, ku) = if upper { (0, kd - st) } else { (kd - st, 0) };
                let (s, d) = if !unit {
                    (0, 0)
                } else if colmaj == upper {
                    (ldin, 1)
                } else {
                    (1, ldout)
                };
                return Band(n - st, n - st, kl, ku).visit(
                    colmaj,
                    ldin,
                    destination,
                    &mut |i, j| emit(i + s, j + d),
                );
            }
            PositivePacked(uplo, n) => {
                return Packed(uplo, b'N', n).visit(colmaj, ldin, destination, emit);
            }
            Triangular(uplo, diag, n) | Packed(uplo, diag, n) => {
                let Some((upper, unit)) = options(uplo, diag) else {
                    return Ok(false);
                };
                let up = colmaj == upper;
                let n = dim(n);
                let st = usize::from(unit);
                let packed = matches!(self, Packed(..));
                for j in 0..n.min(ldout) {
                    let (start, end) = if up { (0, j + 1 - st) } else { (j + st, n) };
                    for i in start..end.min(ldin) {
                        let (s, d) = if packed {
                            (
                                Triangle::Packed.position(up, n, i, j),
                                Triangle::Packed.position(!up, n, j, i),
                            )
                        } else {
                            (i + j * ldin, j + i * ldout)
                        };
                        if emit(s, d)? {
                            return Ok(true);
                        }
                    }
                }
            }
            Rectangle(transr, uplo, diag, n) => {
                let Some(ntr) = normal(transr) else {
                    return Ok(false);
                };
                if options(uplo, diag).is_none() {
                    return Ok(false);
                }
                let (row, col) = super::linear::rectangle_shape(dim(n));
                let (row, col) = if ntr { (row, col) } else { (col, row) };
                let (s, d) = if colmaj { (row, col) } else { (col, row) };
                return General(row as i32, col as i32).visit(colmaj, s, Some(d), emit);
            }
        }
        Ok(false)
    }

    fn trans<T: Copy>(
        self,
        matrix_layout: i32,
        r#in: &[T],
        ldin: i32,
        out: &mut [T],
        ldout: i32,
    ) -> Outcome<()> {
        let Some(colmaj) = order(matrix_layout) else {
            return Ok(());
        };
        self.visit(colmaj, dim(ldin), Some(dim(ldout)), &mut |s, d| {
            storage("out", out.len(), d + 1)?;
            out[d] = *at(r#in, s)?;
            Ok(false)
        })?;
        Ok(())
    }

    fn check<T: PartialEq>(self, matrix_layout: i32, a: &[T], lda: i32) -> Outcome<bool> {
        let Some(colmaj) = order(matrix_layout) else {
            return Ok(false);
        };
        match self {
            General(m, n) => {
                let (x, y) = if colmaj { (n, m) } else { (m, n) };
                for j in 0..dim(x) {
                    for i in 0..dim(y.min(lda)) {
                        if has_nan(at(a, i + j * dim(lda))?) {
                            return Ok(true);
                        }
                    }
                }
                Ok(false)
            }
            // PP_NANCHECK receives only the order and packed slice.
            PositivePacked(_, n) => pp_nancheck(n, a),
            Packed(uplo, diag, n) => {
                let Some((upper, unit)) = options(uplo, diag) else {
                    return Ok(false);
                };
                if !unit {
                    return pp_nancheck(n, a);
                }
                // TP_NANCHECK in this revision has its own packed offsets.
                // The second branch adds i+1 to the packed diagonal index
                // and can read padding. Reject an absent slot at first use.
                let n = dim(n);
                for i in 0..n.saturating_sub(1) {
                    let (start, len) = if colmaj != upper {
                        (Triangle::Packed.position(true, n, 0, i + 1), i + 1)
                    } else {
                        (Triangle::Packed.position(false, n, i, i) + i + 1, n - i - 1)
                    };
                    storage("ap", a.len(), start)?;
                    if nancheck(len as i32, &a[start..], 1)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Rectangle(transr, uplo, diag, n) => {
                let Some(ntr) = normal(transr) else {
                    return Ok(false);
                };
                let Some((upper, unit)) = options(uplo, diag) else {
                    return Ok(false);
                };
                if !unit {
                    return pp_nancheck(n, a);
                }
                tf_unit(colmaj == ntr, !upper, n, a)
            }
            _ => self.visit(colmaj, dim(lda), None, &mut |s, _| Ok(has_nan(at(a, s)?))),
        }
    }
}

// The RFP unit-diagonal test comprises two unit triangles with a general
// rectangle between them. Preserve the offsets of LAPACKE ?tf_nancheck.
fn tf_unit<T: PartialEq>(normal_order: bool, lower: bool, n: i32, a: &[T]) -> Outcome<bool> {
    if n <= 1 {
        return Ok(false);
    }
    packed_size(n)?;
    let k = n / 2;
    let (n1, n2) = if lower { (n - k, k) } else { (k, n - k) };
    let (ld, start, mid, last) = match (n % 2, normal_order, lower) {
        (1, true, true) => (n, 0, n1, n),
        (1, true, false) => (n, n2, 0, n1),
        (1, false, true) => (n1, 0, 1, 1),
        (1, false, false) => (n2, n2 * n2, 0, n1 * n2),
        (_, true, true) => (n + 1, 1, k + 1, 0),
        (_, true, false) => (n + 1, k + 1, 0, k),
        (_, false, true) => (k, k, k * (k + 1), 0),
        (_, false, false) => (k, k * (k + 1), 0, k * k),
    };
    let (uplo, other) = if normal_order {
        (b'L', b'U')
    } else {
        (b'U', b'L')
    };
    // The rectangular panel spans the smaller by the larger half
    // regardless of which triangle occupies the leading block.
    let rect = if normal_order {
        General(k, n - k)
    } else {
        General(n - k, k)
    };
    for (fmt, offset) in [
        (Triangular(uplo, b'U', n1), start),
        (rect, mid),
        (Triangular(other, b'U', n2), last),
    ] {
        storage("a", a.len(), dim(offset))?;
        if fmt.check(LAPACK_ROW_MAJOR, &a[dim(offset)..], ld)? {
            return Ok(true);
        }
    }
    Ok(false)
}

// Bind each source name and argument order once, with one traversal per
// storage family and no pointer reinterpretation.
macro_rules! interface {
    (@t $t:ident,read) => { &[$t] };
    (@t $t:ident,out) => { &mut [$t] };
    (@t $t:ident,real) => { &[super::linear::lapack!(@kind $t)] };
    (@t $t:ident,pivots) => { &mut [i32] };
    (@t $t:ident,indices) => { &[i32] };
    (@t $t:ident,scales) => { &mut [$crate::lapack::linear::lapack!(@kind $t)] };
    (@t $t:ident,value) => { &mut $crate::lapack::linear::lapack!(@kind $t) };
    (@t $t:ident,ch) => { u8 };
    (@t $t:ident,) => { i32 };

    (@one $kind:literal,$t:ident,$name:ident,($($arg:ident $(:$role:ident)?),+),$result:ty,$body:expr) => {
        #[doc=$kind]
        pub fn $name($($arg:interface!(@t $t,$($role)?)),+) -> Outcome<$result> { $body }
    };
    (@ld $ld:ident) => { $ld };
    (@ld) => { i32::MAX };
    ($kind:literal $checks:tt $moves:tt ($layout:ident,$($arg:ident $(:$role:ident)?),+) {
        $fmt:expr, $a:ident $(, $ld:ident, $ldin:ident, $ldout:ident)?
    }) => {
        interface!($kind $checks ($layout,$($arg $(:$role)?,)+ $a:read $(,$ld)?) -> bool {
            $fmt.check($layout,$a,interface!(@ld $($ld)?))
        });
        interface!($kind $moves ($layout,$($arg $(:$role)?,)+ r#in:read $(,$ldin)?,out:out $(,$ldout)?) -> () {
            $fmt.trans($layout,r#in,interface!(@ld $($ldin)?),out,interface!(@ld $($ldout)?))
        });
    };
    ($kind:literal [fn $s:ident, fn $c:ident, fn $d:ident, fn $z:ident] $args:tt -> $result:ty { $body:expr }) => {
        interface!(@one $kind,f32,$s,$args,$result,$body);
        interface!(@one $kind,Complex32,$c,$args,$result,$body);
        interface!(@one $kind,f64,$d,$args,$result,$body);
        interface!(@one $kind,Complex64,$z,$args,$result,$body);
    };
}

interface! {
    "Strided vector storage."
    [fn LAPACKE_s_nancheck, fn LAPACKE_c_nancheck, fn LAPACKE_d_nancheck, fn LAPACKE_z_nancheck]
    (n,x:read,incx) -> bool { nancheck(n,x,incx) }
}

interface! {
    "General tridiagonal storage."
    [fn LAPACKE_sgt_nancheck, fn LAPACKE_cgt_nancheck, fn LAPACKE_dgt_nancheck, fn LAPACKE_zgt_nancheck]
    (n,dl:read,d:read,du:read) -> bool { gt_nancheck(n,dl,d,du) }
}

interface! {
    "Positive definite tridiagonal storage."
    [fn LAPACKE_spt_nancheck, fn LAPACKE_cpt_nancheck, fn LAPACKE_dpt_nancheck, fn LAPACKE_zpt_nancheck]
    (n,d:real,e:read) -> bool { pt_nancheck(n,d,e) }
}

interface! {
    "Packed positive definite storage."
    [fn LAPACKE_spp_nancheck, fn LAPACKE_cpp_nancheck, fn LAPACKE_dpp_nancheck, fn LAPACKE_zpp_nancheck]
    (n,ap:read) -> bool { pp_nancheck(n,ap) }
}

interface! {
    "General rectangular storage."
    [fn LAPACKE_sge_nancheck, fn LAPACKE_cge_nancheck, fn LAPACKE_dge_nancheck, fn LAPACKE_zge_nancheck]
    [fn LAPACKE_sge_trans, fn LAPACKE_cge_trans, fn LAPACKE_dge_trans, fn LAPACKE_zge_trans]
    (matrix_layout,m,n) { General(m,n), a, lda, ldin, ldout }
}

interface! {
    "General band storage."
    [fn LAPACKE_sgb_nancheck, fn LAPACKE_cgb_nancheck, fn LAPACKE_dgb_nancheck, fn LAPACKE_zgb_nancheck]
    [fn LAPACKE_sgb_trans, fn LAPACKE_cgb_trans, fn LAPACKE_dgb_trans, fn LAPACKE_zgb_trans]
    (matrix_layout,m,n,kl,ku) { Band(m,n,kl,ku), ab, ldab, ldin, ldout }
}

interface! {
    "Upper Hessenberg storage."
    [fn LAPACKE_shs_nancheck, fn LAPACKE_chs_nancheck, fn LAPACKE_dhs_nancheck, fn LAPACKE_zhs_nancheck]
    [fn LAPACKE_shs_trans, fn LAPACKE_chs_trans, fn LAPACKE_dhs_trans, fn LAPACKE_zhs_trans]
    (matrix_layout,n) { Hessenberg(n), a, lda, ldin, ldout }
}

interface! {
    "Positive definite band storage."
    [fn LAPACKE_spb_nancheck, fn LAPACKE_cpb_nancheck, fn LAPACKE_dpb_nancheck, fn LAPACKE_zpb_nancheck]
    [fn LAPACKE_spb_trans, fn LAPACKE_cpb_trans, fn LAPACKE_dpb_trans, fn LAPACKE_zpb_trans]
    (matrix_layout,uplo:ch,n,kd) { TriBand(uplo,b'N',n,kd), ab, ldab, ldin, ldout }
}

interface! {
    "Triangular band storage."
    [fn LAPACKE_stb_nancheck, fn LAPACKE_ctb_nancheck, fn LAPACKE_dtb_nancheck, fn LAPACKE_ztb_nancheck]
    [fn LAPACKE_stb_trans, fn LAPACKE_ctb_trans, fn LAPACKE_dtb_trans, fn LAPACKE_ztb_trans]
    (matrix_layout,uplo:ch,diag:ch,n,kd) { TriBand(uplo,diag,n,kd), ab, ldab, ldin, ldout }
}

interface! {
    "Rectangular full packed triangle storage."
    [fn LAPACKE_stf_nancheck, fn LAPACKE_ctf_nancheck, fn LAPACKE_dtf_nancheck, fn LAPACKE_ztf_nancheck]
    [fn LAPACKE_stf_trans, fn LAPACKE_ctf_trans, fn LAPACKE_dtf_trans, fn LAPACKE_ztf_trans]
    (matrix_layout,transr:ch,uplo:ch,diag:ch,n) { Rectangle(transr,uplo,diag,n), a }
}

interface! {
    "Packed triangle storage."
    [fn LAPACKE_stp_nancheck, fn LAPACKE_ctp_nancheck, fn LAPACKE_dtp_nancheck, fn LAPACKE_ztp_nancheck]
    [fn LAPACKE_stp_trans, fn LAPACKE_ctp_trans, fn LAPACKE_dtp_trans, fn LAPACKE_ztp_trans]
    (matrix_layout,uplo:ch,diag:ch,n) { Packed(uplo,diag,n), ap }
}

interface! {
    "Full triangle storage."
    [fn LAPACKE_str_nancheck, fn LAPACKE_ctr_nancheck, fn LAPACKE_dtr_nancheck, fn LAPACKE_ztr_nancheck]
    [fn LAPACKE_str_trans, fn LAPACKE_ctr_trans, fn LAPACKE_dtr_trans, fn LAPACKE_ztr_trans]
    (matrix_layout,uplo:ch,diag:ch,n) { Triangular(uplo,diag,n), a, lda, ldin, ldout }
}

mod drivers;
pub use drivers::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn band_scan_precedes_layout_validation() {
        let x = [0.0, 1.0, f64::NAN];
        assert_eq!(
            LAPACKE_dgb_nancheck(LAPACK_ROW_MAJOR, 1, 3, 0, 2, &x, 0),
            Ok(true)
        );
        assert!(LAPACKE_dgb_nancheck(LAPACK_ROW_MAJOR, 1, 3, 0, 2, &x[..2], 0).is_err());
    }

    #[test]
    fn unit_triangle_uses_checked_reference_offsets() {
        let mut ap = [0.; 17];
        let scan = |values: &[f64]| LAPACKE_dtp_nancheck(LAPACK_COL_MAJOR, b'U', b'U', 5, values);
        assert!(scan(&ap[..15]).is_err());
        ap[6] = f64::NAN;
        assert_eq!(scan(&ap), Ok(false));
        ap[16] = f64::NAN;
        assert_eq!(scan(&ap), Ok(true));
    }

    #[test]
    fn positive_packed_scan_is_independent_of_triangle() {
        assert_eq!(
            PositivePacked(b'?', 2).check(LAPACK_COL_MAJOR, &[0., f64::NAN, 4.], 2),
            Ok(true)
        );
        assert_eq!(
            LAPACKE_dtp_nancheck(LAPACK_COL_MAJOR, b'?', b'N', 2, &[f64::NAN]),
            Ok(false)
        );
    }
}
