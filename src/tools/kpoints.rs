//! QE 7.6 PW/tools/kpoints.f90: special_points, check and ruotaijk.
//! Copyright (C) 2010 Quantum ESPRESSO group.
//! GPL-2.0-or-later. Rust translation, 2027-01-01.
//!
//! Interactive Bravais meshes with positive dimensions. The integer grid
//! visits the first index fastest and retains one-based folding labels.
//! The program reports integer multiplicities and folds a point into
//! the first earlier match in rotation order.

use crate::cell::{latgen, write_info};
use crate::diagnostics::QeError;
use crate::epw::kfold::grid_size;
use crate::fortran::{
    format::Format,
    formatted_write::{list_number, write_formatted},
    list_read::ListValue::{Integer, Real},
    stream::{self, Result, prompt},
};
use crate::lattice::recips;
use crate::pw::symm_base::{rotate_index, set_sym_bl};
use std::io::{BufRead, Write};

/// Generate the mesh file and the lattice, symmetry and folding report.
#[allow(non_upper_case_globals, reason = "Preserve the QE parameter name")]
pub fn special_points(input: &mut impl BufRead, output: &mut impl Write) -> Result<()> {
    const nptx: i32 = 20000;
    output.write_all(
        concat!(
            "\n     ***************************************************\n",
            "     *                                                 *\n",
            "     *       Welcome to the special points world!      *\n",
            "     *________________________________________________ *\n",
            "     *    1 = cubic p (sc )      8 = orthor p (so )    *\n",
            "     *    2 = cubic f (fcc)      9 = orthor base-cent. *\n",
            "     *    3 = cubic i (bcc)     10 = orthor face-cent. *\n",
            "     *    4 = hex & trig p      11 = orthor body-cent. *\n",
            "     *    5 = trigonal   r      12 = monoclinic  p     *\n",
            "     *    6 = tetrag p (st )    13 = monocl base-cent. *\n",
            "     *    7 = tetrag i (bct)    14 = triclinic   p     *\n",
            "     ***************************************************\n\n",
        )
        .as_bytes(),
    )?;
    let mut celldm = [0.; 6];
    celldm[0] = 1.;
    let mut nshift = [0; 3];
    prompt(output, b"     bravais lattice  >> ")?;
    let [ibrav] = stream::integers(input)?;
    prompt(output, b"     filout [mesh_k]  >> ")?;
    let mut filout = stream::filename_record::<30>(input)?;
    if filout.trimmed_bytes().is_empty() {
        filout.assign(b"mesh_k");
    }
    let mut mesh_k = stream::open_unknown(filout.trimmed_bytes())?;
    let mut info = stream::open_unknown(b"info")?;

    let ibrav_ = ibrav.checked_abs().ok_or("Bravais index overflow")?;
    for (i, needed) in [
        (3_usize, ibrav_ == 4 || ibrav_ > 5),
        (2, ibrav_ >= 8),
        (4, ibrav_ == 5 || (12..=14).contains(&ibrav_)),
        (5, ibrav_ == 14),
        (6, ibrav_ == 14),
    ] {
        if !needed {
            continue;
        }
        let question = format!("     enter celldm({i})  >> ");
        if i == 5 {
            writeln!(output, "{question}cos(ac)")?;
        } else if i == 6 {
            writeln!(output, "{question}cos(ab)")?;
        }
        prompt(output, question.as_bytes())?;
        [celldm[i - 1]] = stream::reals::<1>(input)?;
    }
    prompt(output, b"     mesh: n1 n2 n3   >> ")?;
    let mut nmax = stream::integers(input)?;
    let nptot = grid_size(nmax)?;
    if nptot > nptx {
        writeln!(output, "     {nptx:6}")?;
        return Err(QeError {
            routine: "kpoints",
            message: "nptx too small for this mesh",
            code: 1,
        }
        .into());
    }
    prompt(output, b"     mesh: k1 k2 k3 (0 no shift, 1 shifted) >> ")?;
    nshift = stream::integers_or(input, nshift.map(Some))?;
    prompt(output, b"     write all k? [f] >> ")?;
    let answer = stream::filename_record::<1>(input)?;
    let aflag = matches!(answer.as_bytes()[0], b't' | b'T' | b'y' | b'Y' | b'1');

    // For the unique-b settings the program reads celldm(4), but latgen
    // needs the undefined celldm(5) after its two length checks.
    if matches!(ibrav, -12 | -13) && !(celldm[1] <= 0. || celldm[2] <= 0.) {
        return Err(format!("undefined celldm(5) for ibrav={ibrav}").into());
    }
    let mut at = [[0.; 3]; 3];
    let lattice = latgen(ibrav, &mut celldm, &mut at)?;
    let omega = lattice.omega;
    for message in lattice.messages {
        write_info(output, message)?;
    }
    for i in 0..3 {
        for column in &mut at {
            column[i] /= celldm[0];
        }
    }
    let bg = recips(at[0], at[1], at[2]);
    let axes = Format::parse(b"(3(2x,'(',3f7.4,')  ',/))")?;
    for (label, vectors) in [("crystal", &at), ("reciprocal", &bg)] {
        writeln!(info, "  {label} axis:  ")?;
        stream::record(&mut info, &axes, vectors.as_flattened())?;
    }
    writeln!(info, "  Omega (in a^3 units) = {}", list_number(omega))?;

    let s = set_sym_bl(&at)?;
    let nrot = s.len();
    writeln!(info, "\n\n {nrot:3}  symmetry operations")?;
    let rotations = Format::parse(b"(6(3i3,2x))")?;
    for n6 in 0..nrot.div_ceil(6) {
        let nf = (nrot - 6 * n6).min(6);
        writeln!(info)?;
        for i in 0..3 {
            let mut row = Vec::with_capacity(3 * nf);
            for n in 0..nf {
                for j in 0..3 {
                    row.push(Integer(Some(s[6 * n6 + n][j][i])));
                }
            }
            info.write_all(&write_formatted(&rotations, &row)?)?;
        }
    }

    let mut nstart = [0; 3];
    let mut sflag = false;
    for i in 0..3 {
        if nshift[i] == 1 {
            nshift[i] = 2;
            nmax[i] *= nshift[i];
            nstart[i] = 1;
            sflag = true;
        } else {
            nshift[i] = 1;
        }
    }
    let mut k = Vec::with_capacity(nptot as usize);
    let mut kw = Vec::with_capacity(nptot as usize);
    let mut ieq = Vec::with_capacity(nptot as usize);
    let mut n = 0;
    for n3 in (nstart[2]..nmax[2]).step_by(nshift[2] as usize) {
        for n2 in (nstart[1]..nmax[1]).step_by(nshift[1] as usize) {
            for n1 in (nstart[0]..nmax[0]).step_by(nshift[0] as usize) {
                n += 1;
                k.push([n1, n2, n3]);
                kw.push(1);
                ieq.push(0);
                check(n, &k, &mut kw, &mut ieq, &s, nrot, &nmax);
            }
        }
    }

    let mut nk = 0;
    let mut xk: Vec<[f64; 3]> = Vec::new();
    let mut xkw = Vec::new();
    let folding = Format::parse(
        b"('  k(',i3,')=( ',i2,' ',i2,' ',i2,' ) --- weight=',i3,' |folds in point #',i3)",
    )?;
    info.write_all(b"\n\n")?;
    for j in 0..n {
        if kw[j] > 0 || aflag {
            nk += 1;
            xkw.push(f64::from(kw[j]));
            // Multiply before dividing each term, then add it to the sum.
            xk.push(std::array::from_fn(|l| {
                let mut component = 0.;
                for i in 0..3 {
                    component += f64::from(k[j][i]) * bg[i][l] / f64::from(nmax[i]);
                }
                component
            }));
            let [n1, n2, n3] = k[j];
            let fields = [(j + 1) as i32, n1, n2, n3, kw[j], ieq[j] as i32];
            info.write_all(&write_formatted(
                &folding,
                &fields.map(|v| Integer(Some(v))),
            )?)?;
        }
    }
    writeln!(output, "\n     # of k-points   == {nk:5}  of {n:5}")?;
    writeln!(output, "     NOTE: k-points are given in 2\\pi/a units\n")?;
    writeln!(mesh_k, "{nk:5}")?;
    let mesh = Format::parse(b"(i5,1x,3f11.7,f7.2,i4)")?;
    for j in 0..nk {
        let [x, y, z] = xk[j];
        let fields = [
            Integer(Some((j + 1) as i32)),
            Real(Some(x)),
            Real(Some(y)),
            Real(Some(z)),
            Real(Some(xkw[j])),
            Integer(Some(ieq[j] as i32)),
        ];
        let count = if aflag && kw[j] == 0 { 6 } else { 5 };
        mesh_k.write_all(&write_formatted(&mesh, &fields[..count])?)?;
    }
    if !sflag && kw[0] != 1 {
        writeln!(
            output,
            "     !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
        )?;
        writeln!(
            output,
            "     !the considered mesh has not the correct symmetry!!"
        )?;
        writeln!(
            output,
            "     !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n"
        )?;
    }
    mesh_k.flush()?;
    info.flush()?;
    Ok(())
}

/// Compare grid point n with its predecessors. The first matching image
/// may itself have folded, so follow ieq to the point carrying the weight.
fn check(
    n: usize,
    k: &[[i32; 3]],
    kw: &mut [i32],
    ieq: &mut [usize],
    s: &[[[i32; 3]; 3]],
    nrot: usize,
    nmax: &[i32; 3],
) {
    let mut irot = 0;
    let mut flag = true;
    while irot < nrot && flag {
        let mut kr = [0; 3];
        ruotaijk(&s[irot], k[n - 1][0], k[n - 1][1], k[n - 1][2], &mut kr);
        for j in 0..3 {
            while kr[j] >= nmax[j] {
                kr[j] -= nmax[j];
            }
            while kr[j] < 0 {
                kr[j] += nmax[j];
            }
        }
        let mut np = 1;
        while flag && np < n {
            if kr == k[np - 1] {
                kw[n - 1] = 0;
                let mut naux = np;
                while kw[naux - 1] == 0 {
                    naux = ieq[naux - 1];
                }
                ieq[n - 1] = naux;
                kw[naux - 1] += 1;
                flag = false;
            }
            np += 1;
        }
        irot += 1;
    }
}

/// Fortran s(i,j) is stored as s[j-1][i-1]. Each result uses a row,
/// exactly as in rotate_index, with no FFT scaling or translation.
fn ruotaijk(s: &[[i32; 3]; 3], i: i32, j: i32, k: i32, [ri, rj, rk]: &mut [i32; 3]) {
    [*ri, *rj, *rk] = rotate_index(s, [i, j, k]);
}

#[cfg(test)]
mod tests {
    use super::check;

    #[test]
    fn the_first_rotation_folds_through_an_earlier_image() {
        // (j,-i,k) maps point 4 to point 3, already folded into point 1.
        // Taking the transpose first would select point 2 instead.
        let s = [
            [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
            [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
        ];
        let k = [[2, 1, 0], [2, 2, 0], [3, 2, 0], [2, 3, 0]];
        let mut kw = [1; 4];
        let mut ieq = [0; 4];
        for n in 1..=k.len() {
            check(n, &k, &mut kw, &mut ieq, &s, s.len(), &[5, 4, 1]);
        }
        assert_eq!(kw, [3, 1, 0, 0]);
        assert_eq!(ieq, [0, 0, 1, 1]);
    }
}
