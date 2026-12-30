// LAPACK SRC at 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 1992-2017 University of Tennessee and Tennessee Research
// Foundation, 2000-2017 University of California Berkeley, 2006-2017
// University of Colorado Denver. See licenses/lapack-LICENSE.
// Rust translation, 2026-12-30.

//! Real symmetric tridiagonal eigenpairs for ZHEEVX and ZHPEVX.
//! The Davidson path selects IL=1, IU=M. The packed fallback selects all
//! roots. Both use ORDER='B', nonpositive ABSTOL and upper QL reflectors.
#![allow(
    non_snake_case,
    clippy::needless_range_loop,
    reason = "Retain LAPACK names and loop order"
)]

use super::LapackError;
use super::hermitian::ZLARF;
use super::linear::{Outcome, Triangle};
use super::lu::DLAMCH;
use super::tridiagonal::{forward, pivot, substitute_with};
use crate::blas::{DNRM2, DSCAL, IDAMAX};
use crate::fortran::{Complex64 as Z, workspace};
use crate::precision::square;

#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
    below: i32,
    through: i32,
}

impl Interval {
    fn midpoint(self) -> f64 {
        0.5 * (self.lo + self.hi)
    }
}

struct Sturm<'a> {
    d: &'a [f64],
    e2: &'a [f64],
    pivmin: f64,
    atol: f64,
}

impl Sturm<'_> {
    // IJOB=1 uses a strict absolute-value cutoff. The subsequent bisections
    // count every pivot <= PIVMIN, including equality on the positive side.
    fn count(&self, x: f64, endpoint: bool) -> i32 {
        let mut count = 0;
        let mut pivot = 0.;
        for (i, &d) in self.d.iter().enumerate() {
            pivot = if i == 0 {
                d - x
            } else {
                d - self.e2[i - 1] / pivot - x
            };
            if endpoint {
                if pivot.abs() < self.pivmin {
                    pivot = -self.pivmin;
                }
                if pivot <= 0. {
                    count += 1;
                }
            } else if pivot <= self.pivmin {
                count += 1;
                pivot = pivot.min(-self.pivmin);
            }
        }
        count
    }

    fn done(&self, ab: Interval) -> bool {
        let width = (ab.hi - ab.lo).abs();
        let scale = ab.lo.abs().max(ab.hi.abs());
        width < self.atol.max(self.pivmin).max(2. * DLAMCH(b'P') * scale) || ab.below >= ab.through
    }

    // One rank boundary (IJOB=3) or all roots between two endpoints
    // (IJOB=1 then 2). Subintervals are kept in increasing rank order.
    fn DLAEBZ(
        &self,
        lo: f64,
        hi: f64,
        span: f64,
        rank: Option<(i32, f64)>,
    ) -> Outcome<Vec<Interval>> {
        let itmax = (((span + self.pivmin).ln() - self.pivmin.ln()) / 2.0f64.ln()) as usize + 2;
        let (below, through, first) = if let Some((_, initial)) = rank {
            (-1, self.d.len() as i32 + 1, initial)
        } else {
            (self.count(lo, true), self.count(hi, true), 0.5 * (lo + hi))
        };
        let mut pending = vec![(
            Interval {
                lo,
                hi,
                below,
                through,
            },
            first,
            itmax,
        )];
        let mut finished = Vec::new();
        while let Some((mut ab, c, remaining)) = pending.pop() {
            if remaining == 0 {
                // DSTEBZ checks the endpoint counts of the final IJOB=3
                // brackets even if the last one has not collapsed. This
                // happens for a zero matrix with several identical roots.
                if rank.is_some() {
                    finished.push(ab);
                    continue;
                }
                return Err(LapackError::InvalidArgument("DLAEBZ nonconvergence"));
            }
            let mut refine = |interval: Interval| {
                if self.done(interval) {
                    finished.push(interval);
                } else {
                    pending.push((interval, interval.midpoint(), remaining - 1));
                }
            };
            let n = self.count(c, false);
            if let Some((target, _)) = rank {
                if n <= target {
                    ab.lo = c;
                    ab.below = n;
                }
                if n >= target {
                    ab.hi = c;
                    ab.through = n;
                }
            } else {
                if ab.below > ab.through {
                    return Err(LapackError::InvalidArgument("nonmonotone Sturm counts"));
                }
                let n = n.clamp(ab.below, ab.through);
                if n == ab.through {
                    ab.hi = c;
                } else if n == ab.below {
                    ab.lo = c;
                } else {
                    refine(Interval {
                        lo: c,
                        below: n,
                        ..ab
                    });
                    ab.hi = c;
                    ab.through = n;
                }
            }
            refine(ab);
        }
        finished.sort_by_key(|interval| interval.below);
        Ok(finished)
    }
}

fn bounds(d: &[f64], edges: impl Iterator<Item = f64>) -> (f64, f64, f64) {
    let (mut gl, mut gu, mut prev) = (d[0], d[0], 0.);
    for (&value, next) in d.iter().zip(edges.chain(std::iter::once(0.))) {
        gu = gu.max(value + prev + next);
        gl = gl.min(value - prev - next);
        prev = next;
    }
    (gl, gu, gl.abs().max(gu.abs()))
}

#[derive(Clone, Copy)]
struct Root {
    value: f64,
    begin: usize,
    end: usize,
}

fn DSTEBZ(d: &[f64], e: &[f64], m: usize) -> Outcome<Vec<Root>> {
    const FUDGE: f64 = 2.1;
    let n = d.len();
    let ulp = DLAMCH(b'P');
    let safemn = DLAMCH(b'S');
    let mut isplit = Vec::new();
    let mut pivmin = 1.0f64;
    let mut e2 = workspace(n - 1, LapackError::AllocationFailure)?;
    for j in 0..n - 1 {
        let tmp1 = square(e[j]);
        if (d[j + 1] * d[j]).abs() * square(ulp) + safemn > tmp1 {
            isplit.push(j + 1);
        } else {
            e2[j] = tmp1;
            pivmin = pivmin.max(tmp1);
        }
    }
    isplit.push(n);
    pivmin *= safemn;
    let (wl, wu, wul) = if m == n {
        // RANGE='A' enters each block with its full Gershgorin interval.
        (f64::NEG_INFINITY, f64::INFINITY, f64::INFINITY)
    } else {
        let (gl, gu, tnorm) = bounds(d, e2.iter().map(|x| x.sqrt()));
        let gl = gl - FUDGE * tnorm * ulp * n as f64 - FUDGE * 2. * pivmin;
        let gu = gu + FUDGE * tnorm * ulp * n as f64 + FUDGE * pivmin;
        let all = Sturm {
            d,
            e2: &e2,
            pivmin,
            atol: ulp * tnorm,
        };
        let low = all.DLAEBZ(gl, gu, tnorm, Some((0, gl)))?[0];
        let high = all.DLAEBZ(gl, gu, tnorm, Some((m as i32, gu)))?[0];
        if low.below != 0 || high.through < 1 || high.through > n as i32 {
            return Err(LapackError::InvalidArgument("DSTEBZ index interval"));
        }
        (low.lo, high.hi, high.lo)
    };
    let mut roots = Vec::with_capacity(n);
    let mut begin = 0;
    for end in isplit {
        let block = &d[begin..end];
        if block.len() == 1 {
            let value = block[0];
            if wl < value - pivmin && wu >= value - pivmin {
                roots.push(Root { value, begin, end });
            }
        } else {
            let (gl, gu, bnorm) = bounds(block, e[begin..end - 1].iter().map(|x| x.abs()));
            let pad = FUDGE * bnorm * ulp * block.len() as f64;
            let gl = gl - pad - FUDGE * pivmin;
            let gu = gu + pad + FUDGE * pivmin;
            let atol = ulp * gl.abs().max(gu.abs());
            let (gl, gu) = (gl.max(wl), gu.min(wu));
            if gl < gu {
                let section = Sturm {
                    d: block,
                    e2: &e2[begin..end - 1],
                    pivmin,
                    atol,
                };
                for interval in section.DLAEBZ(gl, gu, gu - gl, None)? {
                    let value = interval.midpoint();
                    for _ in interval.below..interval.through {
                        roots.push(Root { value, begin, end });
                    }
                }
            }
        }
        begin = end;
    }
    // At a multiple root the upper rank bracket may contain extra
    // eigenvalues. Drop the earliest qualifying ones in block order.
    let mut extra = roots.len().saturating_sub(m);
    roots.retain(|root| {
        if extra > 0 && root.value >= wul {
            extra -= 1;
            false
        } else {
            true
        }
    });
    while roots.len() > m {
        let mut largest = 0;
        for i in 1..roots.len() {
            if roots[i].value > roots[largest].value {
                largest = i;
            }
        }
        roots.remove(largest);
    }
    if roots.len() != m {
        return Err(LapackError::InvalidArgument("DSTEBZ too few eigenvalues"));
    }
    Ok(roots)
}

// DLARUV encodes a 48-bit integer as four base-4096 digits. Its table
// holds successive powers of this multiplier. Iterating the first row
// produces the same sequence, exactly representable as binary64 fractions.
fn DLARUV(iseed: &mut u64, x: &mut [f64]) {
    const MODULUS: u64 = 1 << 48;
    const MULTIPLIER: u64 = (494 << 36) | (322 << 24) | (2508 << 12) | 2549;
    for value in x {
        *iseed = iseed.wrapping_mul(MULTIPLIER) & (MODULUS - 1);
        *value = *iseed as f64 / MODULUS as f64;
    }
}

fn DLARNV(iseed: &mut u64, x: &mut [f64]) {
    for chunk in x.chunks_mut(64) {
        DLARUV(iseed, chunk);
        for value in chunk {
            *value = 2. * *value - 1.;
        }
    }
}

// DLAGTF uses row-scaled comparisons on a shifted matrix. Its interchange
// and solve use the common tridiagonal updates of the unshifted kernels.
struct Shift {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: Vec<f64>,
    swapped: Vec<bool>,
    tol: f64,
}

fn DLAGTF(diagonal: &[f64], off: &[f64], lambda: f64) -> Outcome<Shift> {
    let n = diagonal.len();
    let mut a = diagonal.to_vec();
    let mut b = off.to_vec();
    let mut c = off.to_vec();
    let mut d = workspace(n - 2, LapackError::AllocationFailure)?;
    let mut swapped = workspace(n - 1, LapackError::AllocationFailure)?;
    a[0] -= lambda;
    let mut scale1 = a[0].abs() + b[0].abs();
    for k in 0..n - 1 {
        a[k + 1] -= lambda;
        let mut scale2 = c[k].abs() + a[k + 1].abs();
        if k + 2 < n {
            scale2 += b[k + 1].abs();
        }
        let piv1 = if a[k] == 0. { 0. } else { a[k].abs() / scale1 };
        if c[k] == 0. {
            scale1 = scale2;
        } else if c[k].abs() / scale2 <= piv1 {
            scale1 = scale2;
            c[k] /= a[k];
            a[k + 1] -= c[k] * b[k];
        } else {
            swapped[k] = true;
            pivot(k, &mut c, &mut a, &mut b, Some(&mut d));
        }
    }
    let eps = DLAMCH(b'E');
    let mut tol = a
        .iter()
        .chain(&b)
        .chain(&d)
        .map(|x| x.abs())
        .fold(0.0, f64::max)
        * eps;
    if tol == 0. {
        tol = eps;
    }
    Ok(Shift {
        a,
        b,
        c,
        d,
        swapped,
        tol,
    })
}

fn DLAGTS(shift: &Shift, y: &mut [f64]) {
    let sfmin = DLAMCH(b'S');
    let bignum = 1. / sfmin;
    for (i, &interchange) in shift.swapped.iter().enumerate() {
        forward(y, i, interchange, shift.c[i]);
    }
    substitute_with(
        0,
        y.len(),
        &shift.a,
        &shift.b,
        &shift.d,
        y,
        |mut temp, mut ak| {
            let mut pert = shift.tol.copysign(ak);
            while ak.abs() < 1. {
                let absak = ak.abs();
                if absak < sfmin {
                    if absak != 0. && temp.abs() * sfmin <= absak {
                        temp *= bignum;
                        ak *= bignum;
                        break;
                    }
                } else if temp.abs() <= absak * bignum {
                    break;
                }
                ak += pert;
                pert *= 2.;
            }
            temp / ak
        },
    );
}

fn ZSTEIN(d: &[f64], e: &[f64], roots: &[Root], z: &mut [Z]) -> Outcome<usize> {
    let n = d.len();
    let eps = DLAMCH(b'P');
    let mut iseed = (1u64 << 36) | (1 << 24) | (1 << 12) | 1;
    let mut info = 0;
    let mut j1 = 0;
    let mut work = workspace(n, LapackError::AllocationFailure)?;
    z.fill(Z::default());
    while j1 < roots.len() {
        let Root { begin, end, .. } = roots[j1];
        let blksiz = end - begin;
        let order = blksiz as i32;
        let mut j2 = j1 + 1;
        while j2 < roots.len() && roots[j2].begin == begin {
            j2 += 1;
        }
        if blksiz == 1 {
            z[begin + j1 * n] = Z::from_real(1.);
            j1 = j2;
            continue;
        }
        // The inner rows in ZSTEIN add the preceding edge first.
        let mut onenrm = (d[begin].abs() + e[begin].abs()).max(d[end - 1].abs() + e[end - 2].abs());
        for i in begin + 1..end - 1 {
            onenrm = onenrm.max(d[i].abs() + e[i - 1].abs() + e[i].abs());
        }
        let ortol = 1.0e-3 * onenrm;
        let dtpcrt = (1.0e-1 / blksiz as f64).sqrt();
        let mut gpind = j1;
        let mut xjm = 0.;
        let y = &mut work[..blksiz];
        let maximum = |values: &[f64]| -> Outcome<f64> {
            let jmax = IDAMAX(order, values, 1)? as usize;
            Ok(values[jmax - 1])
        };
        for j in j1..j2 {
            let mut xj = roots[j].value;
            if j > j1 {
                let pertol = 10. * (eps * xj).abs();
                if xj - xjm < pertol {
                    xj = xjm + pertol;
                }
                if (xj - xjm).abs() > ortol {
                    gpind = j;
                }
            }
            DLARNV(&mut iseed, y);
            let shift = DLAGTF(&d[begin..end], &e[begin..end - 1], xj)?;
            let mut nrmchk = 0;
            for _ in 0..5 {
                let scl =
                    blksiz as f64 * onenrm * eps.max(shift.a[blksiz - 1].abs()) / maximum(y)?.abs();
                DSCAL(order, scl, y, 1)?;
                DLAGTS(&shift, y);
                for i in gpind..j {
                    let prior = &z[i * n + begin..i * n + end];
                    let mut ztr = 0.;
                    for jr in 0..blksiz {
                        ztr += y[jr] * prior[jr].re;
                    }
                    for jr in 0..blksiz {
                        y[jr] -= ztr * prior[jr].re;
                    }
                }
                if maximum(y)?.abs() >= dtpcrt {
                    nrmchk += 1;
                    if nrmchk == 3 {
                        break;
                    }
                }
            }
            if nrmchk < 3 {
                info += 1;
            }
            let mut scl = 1. / DNRM2(order, y, 1).map_err(|_| LapackError::IntegerOverflow)?;
            if maximum(y)? < 0. {
                scl = -scl;
            }
            DSCAL(order, scl, y, 1)?;
            for (entry, &value) in z[j * n + begin..j * n + end].iter_mut().zip(y.iter()) {
                *entry = Z::from_real(value);
            }
            xjm = xj;
        }
        j1 = j2;
    }
    Ok(info)
}

// ZUNMTR uses ZUNMQL on rows 1:N-1. Its unblocked left, no-transpose
// path applies the stored reflectors in ascending order.
fn ZUNM2L(n: usize, m: usize, a: &mut [Z], tau: &[Z], z: &mut [Z]) -> Outcome<()> {
    apply_upper(Triangle::Dense(n as i32), n, m, a, tau, z)
}

/// The packed fallback applies N-1 reflectors to all N columns from the left.
pub(super) fn ZUPMTR(n: usize, ap: &mut [Z], tau: &[Z], z: &mut [Z]) -> Outcome<()> {
    apply_upper(Triangle::Packed, n, n, ap, tau, z)
}

fn apply_upper(
    layout: Triangle,
    n: usize,
    m: usize,
    a: &mut [Z],
    tau: &[Z],
    z: &mut [Z],
) -> Outcome<()> {
    let mut work = workspace(m, LapackError::AllocationFailure)?;
    for (i, &taui) in tau.iter().enumerate() {
        let start = layout.position(true, n, 0, i + 1);
        let v = &mut a[start..][..=i];
        let aii = std::mem::replace(&mut v[i], Z::from_real(1.));
        let result = ZLARF(v, taui, z, n, &mut work);
        v[i] = aii;
        result?;
    }
    Ok(())
}

pub(super) fn inverse_iteration(
    d: &[f64],
    e: &[f64],
    w: &mut [f64],
    z: &mut [Z],
) -> Outcome<usize> {
    let roots = DSTEBZ(d, e, w.len())?;
    let info = ZSTEIN(d, e, &roots, z)?;
    for (entry, root) in w.iter_mut().zip(roots) {
        *entry = root.value;
    }
    Ok(info)
}

/// ZHEEVX after the shared scaling and upper tridiagonal reduction. Keep
/// the block order through inverse iteration, before ordering eigenpairs.
pub(super) fn ZHEEVX(
    a: &mut [Z],
    d: &[f64],
    e: &[f64],
    tau: &[Z],
    w: &mut [f64],
) -> Outcome<usize> {
    let (n, m) = (d.len(), w.len());
    let mut z = workspace(n * m, LapackError::AllocationFailure)?;
    let info = inverse_iteration(d, e, w, &mut z)?;
    ZUNM2L(n, m, a, tau, &mut z)?;
    a[..z.len()].copy_from_slice(&z);
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_block_keeps_the_requested_multiplicity() {
        let roots = DSTEBZ(&[0.; 3], &[0.; 2], 2).unwrap();
        assert_eq!(roots.len(), 2);
        assert!(roots.iter().all(|root| root.value == 0.));
    }

    #[test]
    fn repeated_upper_boundary_removes_the_earliest_extra_root() {
        let roots = DSTEBZ(&[2., 1., 2., 4.], &[0.; 3], 2).unwrap();
        assert_eq!(roots.len(), 2);
        assert_eq!((roots[0].begin, roots[1].begin), (1, 2));
        assert_eq!((roots[0].value, roots[1].value), (1., 2.));
    }

    #[test]
    fn split_blocks_stay_in_block_order_until_the_back_transformation() {
        let roots = DSTEBZ(&[4., 4., 0., 0.], &[1., 0., 2.], 3).unwrap();
        assert_eq!(roots.len(), 3);
        for (root, expected) in roots.iter().zip([3., -2., 2.]) {
            assert!((root.value - expected).abs() < 1e-14);
        }
    }
}
