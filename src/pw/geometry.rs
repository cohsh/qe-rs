//! Serial crystal-coordinate and k-point operations from Quantum ESPRESSO 7.6.
//! Modules/cryst_to_car.f90, Copyright (C) 2001-2003 PWSCF group.
//! PW/src/trnvecc.f90, Copyright (C) 2001 PWSCF group.
//! PW/src/{eqvect,lchk_tauxk}.f90, Copyright (C) 2001-2008 Quantum ESPRESSO group.
//! PW/src/kpoint_grid.f90, Copyright (C) 2001-2007 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2026-12-30.
//!
//! Basis and rotation matrices store Fortran columns in the outer index.

use super::gk_sort::cartesian_column;
use super::klist::KlistState;
use super::{PwKernelError, nint};
use crate::cell::{cartesian_component, dot};
use crate::diagnostics::{InfoMessage, QeError};
use crate::fortran::format::{Format, FormatError};
use crate::fortran::formatted_write::write_internal;
use crate::fortran::list_read::ListValue;
use crate::fortran::{ArrayError, Complex64, FArray, extent, trim, workspace};
use crate::precision::{complex_real_product, complex_sum};

/// Invert a real three-by-three metric or lattice through the shared
/// serial LAPACK owner. The no-determinant inverse in Modules/invmat.f90
/// has the same DGETRF and DGETRI sequence as upflib/upf_invmat.f90.
pub(crate) fn inverse3(a: [[f64; 3]; 3]) -> Result<[[f64; 3]; 3], Box<dyn std::error::Error>> {
    let a = FArray::from_vec([3, 3], [1, 1], a.concat())?;
    let mut inverse = FArray::uninitialized([3, 3], [1, 1])?;
    crate::upf::upf_invmat::invmat(3, &a, &mut inverse)?;
    let flat = inverse.as_defined_slice()?;
    Ok(std::array::from_fn(|j| {
        std::array::from_fn(|i| flat[3 * j + i])
    }))
}

fn store_column(vec: &mut FArray<f64, 2>, nv: i32, vau: [f64; 3]) -> Result<(), ArrayError> {
    for (kpol, value) in (1..=3).zip(vau) {
        vec.set(vec.rebase([kpol, nv])?, value)?;
    }
    Ok(())
}

/// Transform the first nvec vectors in place. The caller supplies the
/// opposite basis for the inverse transformation.
pub fn cryst_to_cart(
    nvec: i32,
    vec: &mut FArray<f64, 2>,
    trmat: &[[f64; 3]; 3],
    iflag: i32,
) -> Result<(), ArrayError> {
    for nv in 1..=nvec {
        let vector = cartesian_column(vec, nv)?;
        let vau = if iflag == 1 {
            std::array::from_fn(|kpol| cartesian_component(trmat, &vector, kpol))
        } else {
            trmat.map(|basis| dot(basis, vector))
        };
        store_column(vec, nv, vau)?;
    }
    Ok(())
}

/// Complex displacements use the original sum initialized at complex zero.
pub fn trnvecc(u: &mut [Complex64; 3], at: &[[f64; 3]; 3], bg: &[[f64; 3]; 3], iflg: i32) {
    let wrk = *u;
    for (i, value) in u.iter_mut().enumerate() {
        *value = Complex64::default();
        for k in 0..3 {
            let factor = if iflg > 0 { at[k][i] } else { bg[i][k] };
            *value = complex_sum(*value, complex_real_product(wrk[k], factor));
        }
    }
}

pub(crate) fn residual(x: f64) -> Result<f64, PwKernelError> {
    Ok(x - f64::from(nint(x)?))
}

/// Test lattice equivalence after the fractional translation f.
pub fn eqvect(x: &[f64; 3], y: &[f64; 3], f: &[f64; 3], accep: f64) -> Result<bool, PwKernelError> {
    let mut eqvect = true;
    for i in 0..3 {
        eqvect &= residual(x[i] - y[i] - f[i])?.abs() < accep;
    }
    Ok(eqvect)
}

#[derive(Debug, PartialEq, Eq)]
pub enum AtomError {
    Array(ArrayError),
    Kernel(PwKernelError),
    Format(FormatError),
    /// TRIM(message) from the first failing pair, reported with code 1.
    Conflict(Vec<u8>),
}

crate::diagnostics::wrap_errors!(
    AtomError,
    Array(ArrayError),
    Kernel(PwKernelError),
    Format(FormatError)
);

impl std::fmt::Display for AtomError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Conflict(message) => {
                write!(f, "check_atoms: {}", String::from_utf8_lossy(message))
            }
            other => write!(f, "check_atoms: {other:?}"),
        }
    }
}
impl std::error::Error for AtomError {}

/// Check Cartesian positions before symmetry generation, keeping the original
/// pair order and fixed-width diagnostic fields.
pub fn check_atoms(
    nvec: i32,
    vec: &FArray<f64, 2>,
    trmat: &[[f64; 3]; 3],
) -> Result<(), AtomError> {
    let accep = 1.0e-5;
    let mut vaux = FArray::uninitialized([3, extent(nvec)], [1, 1])?;
    for nv in 1..=nvec {
        store_column(&mut vaux, nv, cartesian_column(vec, nv)?)?;
    }
    cryst_to_cart(nvec, &mut vaux, trmat, -1)?;
    let mut zero = [0.; 3];
    for nv1 in 1..nvec {
        let x = cartesian_column(&vaux, nv1)?;
        for nv2 in nv1 + 1..=nvec {
            let y = cartesian_column(&vaux, nv2)?;
            if eqvect(&x, &y, &zero, accep)? {
                zero = std::array::from_fn(|i| x[i] - y[i]);
                let integer = |v| ListValue::Integer(Some(v));
                let mut fields = vec![integer(nv1), integer(nv2)];
                let fmt = if zero.iter().all(|t| t.abs() < accep) {
                    Format::parse(br#"("atoms #",i4," and #",i4," overlap!")"#)?
                } else {
                    for value in zero {
                        fields.push(integer(nint(value)?));
                    }
                    Format::parse(br#"("atoms #",i4," and #",i4," differ by lattice vector (",i2,",",i2,",",i2,") in crystal axis")"#)?
                };
                let message = write_internal(&fmt, &fields, 80)?;
                return Err(AtomError::Conflict(trim(&message).to_vec()));
            }
        }
    }
    Ok(())
}

// k varies fastest. The enclosing grid product has already been checked.
pub(crate) fn position([i, j, k]: [i32; 3], [_, nk2, nk3]: [i32; 3]) -> usize {
    (k + j * nk3 + i * nk2 * nk3) as usize
}

fn equivalent_index(
    xkr: [f64; 3],
    mesh: [i32; 3],
    shift: [i32; 3],
) -> Result<Option<usize>, PwKernelError> {
    let eps = 1.0e-5;
    let [xx, yy, zz]: [f64; 3] =
        std::array::from_fn(|i| xkr[i] * f64::from(mesh[i]) - 0.5 * f64::from(shift[i]));
    let in_the_list =
        residual(xx)?.abs() <= eps && residual(yy)?.abs() <= eps && residual(zz)?.abs() <= eps;
    if !in_the_list {
        return Ok(None);
    }
    let mut indices = [0; 3];
    for (axis, value) in [xx, yy, zz].into_iter().enumerate() {
        let twice = mesh[axis]
            .checked_mul(2)
            .ok_or(PwKernelError::IntegerOverflow)?;
        indices[axis] = nint(value + f64::from(twice))? % mesh[axis];
        if indices[axis] < 0 {
            return Err(PwKernelError::IntegerOverflow);
        }
    }
    Ok(Some(position(indices, mesh)))
}

/// Uniform grid used by PW setup outside the electric-field and Berry-string
/// branches. Rotations and t_rev come from the caller's Bravais symmetries.
/// The returned k-list holds only the defined prefix of the npk output arrays.
/// Reciprocal vectors are in units of 2π/alat and the weights sum to one.
#[allow(
    clippy::too_many_arguments,
    reason = "Preserve the QE mesh and symmetry inputs"
)]
pub fn kpoint_grid(
    nrot: i32,
    time_reversal: bool,
    skip_equivalence: bool,
    s: &[[[i32; 3]; 3]],
    t_rev: &[i32],
    bg: &[[f64; 3]; 3],
    npk: i32,
    k1: i32,
    k2: i32,
    k3: i32,
    nk1: i32,
    nk2: i32,
    nk3: i32,
    colin_mag: i32,
) -> Result<KlistState, PwKernelError> {
    let mesh = [nk1, nk2, nk3];
    let shift = [k1, k2, k3];
    if mesh.iter().any(|&n| n < 0) {
        return Err(PwKernelError::IntegerOverflow);
    }
    let nkr = extent(
        nk1.checked_mul(nk2)
            .and_then(|v| v.checked_mul(nk3))
            .ok_or(PwKernelError::IntegerOverflow)?,
    );
    let mut xkg = workspace::<[f64; 3], _>(nkr, ArrayError::AllocationFailure)?;
    let mut wkk = workspace::<f64, _>(nkr, ArrayError::AllocationFailure)?;
    let mut equiv = workspace::<usize, _>(nkr, ArrayError::AllocationFailure)?;
    if nkr > 0 {
        for i in 0..nk1 {
            for j in 0..nk2 {
                for k in 0..nk3 {
                    let ijk = [i, j, k];
                    let n = position(ijk, mesh);
                    xkg[n] = std::array::from_fn(|axis| {
                        f64::from(ijk[axis]) / f64::from(mesh[axis])
                            + f64::from(shift[axis]) / 2. / f64::from(mesh[axis])
                    });
                }
            }
        }
    }
    for (nk, owner) in equiv.iter_mut().enumerate() {
        *owner = nk;
    }
    let error = |message, code| {
        PwKernelError::Qe(QeError {
            routine: "kpoint_grid",
            message,
            code,
        })
    };
    if skip_equivalence {
        wkk.fill(1.);
    } else {
        for nk in 0..nkr {
            if equiv[nk] != nk {
                continue;
            }
            wkk[nk] = 1.;
            for ns in 0..extent(nrot) {
                let size = s.len().min(t_rev.len()).min(48);
                if ns >= size {
                    return Err(ArrayError::LinearIndexOutOfBounds { index: ns, size }.into());
                }
                let rotation = s[ns].map(|column| column.map(f64::from));
                let mut xkr = [0.; 3];
                for (i, value) in xkr.iter_mut().enumerate() {
                    *value = residual(cartesian_component(&rotation, &xkg[nk], i))?;
                }
                if t_rev[ns] == 1 && colin_mag < 2 {
                    xkr = xkr.map(|v| -v);
                }
                for code in 1..=if time_reversal { 2 } else { 1 } {
                    if code == 2 {
                        xkr = xkr.map(|v| -v);
                    }
                    if let Some(n) = equivalent_index(xkr, mesh, shift)? {
                        if n > nk && equiv[n] == n {
                            equiv[n] = nk;
                            wkk[nk] += 1.;
                        } else if equiv[n] != nk || n < nk {
                            return Err(error("something wrong in the checking algorithm", code));
                        }
                    }
                }
            }
        }
    }
    let mut xk = FArray::uninitialized([3, extent(npk)], [1, 1])?;
    let mut wk = FArray::uninitialized([extent(npk)], [1])?;
    let mut nks = 0;
    let mut fact = 0.;
    for nk in 0..nkr {
        if equiv[nk] != nk {
            continue;
        }
        nks += 1;
        if nks > npk {
            return Err(error("too many k-points", 1));
        }
        wk.set([nks], wkk[nk])?;
        fact += wkk[nk];
        let mut vector = xkg[nk];
        for value in &mut vector {
            *value = residual(*value)?;
        }
        store_column(&mut xk, nks, vector)?;
    }
    cryst_to_cart(nks, &mut xk, bg, 1)?;
    for nk in 1..=nks {
        wk.set([nk], *wk.get([nk])? / fact)?;
    }
    let mut result = KlistState::new(nks, xk);
    result.nkstot = Some(nks);
    result.wk = Some(wk);
    if skip_equivalence {
        result.messages.push(InfoMessage {
            routine: "kpoint_grid",
            message: "ATTENTION: skip check of k-points equivalence",
        });
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    const ID: [[i32; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const BG: [[f64; 3]; 3] = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];

    #[test]
    fn reduced_mesh_reaches_plane_wave_selection_with_undefined_tail() {
        let mut grid =
            kpoint_grid(1, true, false, &[ID], &[0], &BG, 4, 0, 0, 0, 4, 1, 1, 0).unwrap();
        assert_eq!(grid.nks, 3);
        assert_eq!(grid.xk.get([1, 3]), Ok(&-0.5));
        assert!(matches!(
            grid.xk.get([1, 4]),
            Err(ArrayError::UndefinedElement { .. })
        ));
        let weights = grid.wk.as_ref().unwrap();
        assert_eq!(&weights.data()[..3], &[0.25, 0.5, 0.25]);
        assert!(!weights.defined()[3]);
        let g = FArray::from_vec([3, 1], [1, 1], vec![0.; 3]).unwrap();
        grid.init_igk(1, 1, &g, 0.25).unwrap();
        assert_eq!(grid.ngk.unwrap().as_defined_slice().unwrap(), &[1, 1, 1]);
    }

    #[test]
    fn magnetic_reversal_and_explicit_skip() {
        let make = |mag, skip| {
            kpoint_grid(1, false, skip, &[ID], &[1], &BG, 4, 1, 0, 0, 4, 1, 1, mag).unwrap()
        };
        assert_eq!(make(1, false).nks, 2);
        assert_eq!(make(2, false).nks, 4);
        let all = make(1, true);
        assert_eq!(all.nks, 4);
        assert_eq!(all.messages.len(), 1);
    }

    #[test]
    fn first_conflict_uses_the_original_integer_field_widths() {
        let vec =
            FArray::from_vec([3, 3], [-1, 0], vec![0., 0., 0., 1., 0., 0., 0., 0., 0.]).unwrap();
        assert_eq!(
            check_atoms(3, &vec, &BG),
            Err(AtomError::Conflict(
                b"atoms #   1 and #   2 differ by lattice vector (-1, 0, 0) in crystal axis"
                    .to_vec()
            ))
        );
        assert!(!eqvect(&[0.125; 3], &[0.; 3], &[0.; 3], 0.125).unwrap());
    }

    #[test]
    fn complex_displacement_round_trip_on_a_skew_cell() {
        let at = [[1., 0., 0.], [0.5, 1., 0.], [0., 0., 1.]];
        let bg = [[1., -0.5, 0.], [0., 1., 0.], [0., 0., 1.]];
        let initial = [Complex64 { re: 2., im: -3. }; 3];
        let mut u = initial;
        trnvecc(&mut u, &at, &bg, 2);
        assert_eq!(u[0], Complex64 { re: 3., im: -4.5 });
        trnvecc(&mut u, &at, &bg, 0);
        assert_eq!(u, initial);
    }
}
