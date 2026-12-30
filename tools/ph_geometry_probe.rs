//! Exercise PHonon mode, tensor and Cartesian conversions on three atoms.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, read_values, vectors, word_record};
use qe_rs::fortran::Complex64;
use qe_rs::ph::geometry::*;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|header, lines, out| {
        let [linear_nat, nsym, iflg] =
            fields::<3>(header).ok_or("expected atom, symmetry and basis controls")?;
        let v = read_values(lines, 543)?;
        let tau = vectors(&v, 0);
        let sr = vectors(&v, 9);
        let at = vectors(&v, 18);
        let bg = vectors(&v, 27);
        let xq = v[36..39].try_into()?;
        let mut rtau = [[[0.0; 3]; 48]; 3];
        let mut irt = [[0; 48]; 3];
        for (na, shift) in vectors(&v, 39).into_iter().enumerate() {
            rtau[na][1] = shift;
            for ns in 0..3 {
                irt[na][ns] = v[48 + 3 * na + ns] as i32;
            }
        }
        let mut s = [[[0; 3]; 3]; 48];
        s[2] = sr.map(|column| column.map(|x| x as i32));
        let mut invs = [0; 48];
        invs[1] = 3;
        let u = complex_pairs::<f64>(&v[57..219]);
        let matrix = complex_pairs::<f64>(&v[219..381]);
        let dynwrk = complex_pairs::<f64>(&v[381..543]);
        let linear = is_linear(linear_nat.parse()?, &tau)?;
        let (mut flags, mut count, mut lengths, mut sites) = ([-1; 3], -1, [-1; 3], [-1; 9]);
        find_equiv_sites(
            3,
            nsym.parse()?,
            &irt,
            &mut flags,
            &mut count,
            &mut lengths,
            &mut sites,
        )?;

        let mut rmode = [Complex64::default(); 81];
        rotate_mod(&u, &mut rmode, &sr, &irt, &rtau, &xq, 3, 2)?;
        let mut compact = [Complex64::default(); 81];
        let mut blocks = [Complex64::default(); 81];
        compact_dyn(3, &mut compact, &matrix)?;
        scompact_dyn(3, &dynwrk, &mut blocks)?;
        let mut added = matrix.clone();
        rotate_pattern_add(3, &u, &mut added, &dynwrk)?;
        let mut cart = [Complex64::default(); 81];
        dyn_pattern_to_cart(3, &u, &matrix, &mut cart)?;
        let mut epf = [Complex64::default(); 9];
        let mut packed = [Complex64::default(); 9];
        epf_pattern_to_cart(3, &u, &matrix[..9], &mut epf)?;
        compact_epf(3, &mut packed, &dynwrk[..9])?;
        let mut tensor = dynwrk[..9].try_into()?;
        trntnsc(&mut tensor, &at, &bg, iflg.parse()?)?;
        let mut rotated = dynwrk.clone();
        rotate_and_add_dyn(&matrix, &mut rotated, 3, 2, &s, &invs, &irt, &rtau, &xq)?;
        let integers = [i32::from(linear)]
            .into_iter()
            .chain(flags)
            .chain([count])
            .chain(lengths)
            .chain(sites);
        let arrays: [&[Complex64]; 9] = [
            &rmode, &compact, &blocks, &added, &cart, &epf, &packed, &tensor, &rotated,
        ];
        word_record(
            out,
            integers
                .map(f64::from)
                .chain(arrays.into_iter().flat_map(complex_words)),
        )?;
        Ok(())
    })
}
