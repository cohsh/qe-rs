//! Compare mode selection and the defined matrix and force-constant results.
pub mod probe_values;

use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, vectors, word_record,
};
use qe_rs::fortran::FArray;
use qe_rs::ph::dynamics::*;
use qe_rs::ph::geometry::find_equiv_sites;

fn main() -> probe_values::ProbeResult {
    let mut irt = [[0; 48]; 2];
    irt[0][..4].copy_from_slice(&[1, 2, 1, 2]);
    irt[1][..4].copy_from_slice(&[2, 1, 2, 1]);
    let mut s = [[[0; 3]; 3]; 48];
    s[0] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    s[1] = [[0, 1, 0], [1, 0, 0], [0, 0, -1]];
    s[2] = [[-1, 0, 0], [0, -1, 0], [0, 0, 1]];
    s[3] = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]];
    let mut invs = [0; 48];
    invs[..4].copy_from_slice(&[1, 2, 3, 4]);
    let at = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]];
    let bg = [[1.0, 0.0, 0.0], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.5]];
    let ind_v = [[1, 2], [2, 1], [1, 2], [1, 3], [3, 2], [2, 1], [1, 2]];
    let shape = [2, 2, 2, 3, 3, 2, 2];
    probe_values::records(|line, _, output| {
        let words = fields::<787>(line).ok_or("expected 787 words for two atoms")?;
        let v = parse_values(words)?;
        let [
            nsymq,
            nat_todo,
            a,
            b,
            start_irr,
            last_irr,
            ldiag,
            modenum,
            nq,
            m1,
            m2,
            m3,
            i,
            na,
        ] = integer_fields(&v[..14])?;
        let atomo = [a, b];
        let parameters = PartialCalculation {
            nat: 2,
            irt: &irt,
            nat_todo,
            atomo: &atomo,
            nsymq,
            start_irr,
            last_irr,
            ldiag: ldiag != 0,
            modenum,
        };
        let q = v[14..17].try_into()?;
        let epsil = vectors(&v, 17);
        let zeu = [vectors(&v, 26), vectors(&v, 35)];
        let zev = [vectors(&v, 44), vectors(&v, 53)];
        let omega = v[62];
        let modes = complex_pairs::<f64>(&v[63..135]);
        let d = complex_pairs::<f64>(&v[135..207]);
        let u = FArray::from_vec(shape, [1; 7], v[207..495].to_vec())?;
        let w = FArray::from_vec(shape, [1; 7], v[495..783].to_vec())?;
        let et = FArray::from_vec([6, 2], [1; 2], v[44..56].to_vec())?;
        let zq = FArray::from_vec([2, 6, 6], [1; 3], v[207..279].to_vec())?;
        let mut comp_irr = [false; 7];
        check_if_partial_dyn(&modes, 3, &[2, 1, 3, 0, 0, 0], &mut comp_irr, &parameters)?;
        let mut ifat = [0; 2];
        set_ifat(2, nat_todo, &atomo, nsymq, &irt, &mut ifat)?;
        let atomo_l = set_local_atomo(2, nat_todo, &atomo, nsymq, &irt)?;
        let mut padded = [-1; 2];
        padded[..atomo_l.len()].copy_from_slice(&atomo_l);
        let mut out = Vec::with_capacity(449);
        out.extend(comp_irr.map(|flag| f64::from(u8::from(flag))));
        out.extend(ifat.map(f64::from));
        out.push(atomo_l.len() as f64);
        out.extend(padded.map(f64::from));
        out.extend([
            sp_zeu(&zeu, &zev, 2)?,
            sp1(&u, &w, 2, 2, 2, 2)?,
            sp2(&u, &[0.75, -0.5], &ind_v, 2, 2, 2, 2)?,
            sp3(&u, &w, i, na, 2, 2, 2, 2)?,
            dos_broad(na, 6, 2, &et, &zq, &v[783..785], v[785], v[786])?,
        ]);
        let mut sites = 0;
        let mut flags = [0; 2];
        let mut classes = [0; 4];
        find_equiv_sites(
            2,
            nsymq,
            &irt,
            &mut flags,
            &mut sites,
            &mut [0; 2],
            &mut classes,
        )?;
        let mut generated = d.clone();
        generate_dynamical_matrix(
            2,
            nsymq,
            &s,
            &invs,
            &irt,
            &at,
            &bg,
            sites,
            &classes,
            &flags,
            &mut generated,
        )?;
        let mut split = d.clone();
        let mut unchanged = d.clone();
        let mut f_of_q = d.clone();
        let mut removed = d.clone();
        let direct = nonanal(2, 2, &[2, 1], &epsil, &q, &zeu, omega, &mut split)?;
        let reciprocal = nonanal_ifc(
            2,
            2,
            &[2, 1],
            &epsil,
            &q,
            &zeu,
            omega,
            &mut unchanged,
            2,
            2,
            2,
            &mut f_of_q,
        )?;
        if [direct, reciprocal] != [Splitting::Applied; 2] {
            return Err("unexpected directional limit".into());
        }
        remove_dyn_interaction(&mut removed, 2)?;
        for matrix in [generated, split, unchanged, f_of_q, removed] {
            out.extend(complex_words(&matrix));
        }
        let phiq = [d, modes].concat();
        let mut phid = FArray::uninitialized(shape, [1; 7])?;
        trasl(&mut phid, &phiq, nq, 2, 2, 2, 2, m1, m2, m3)?;
        let first = phid.offset([m1, m2, m3, 1, 1, 1, 1])?;
        for (index, &defined) in phid.defined().iter().enumerate() {
            if defined != (index % 8 == first) {
                return Err("unexpected q-point definedness".into());
            }
            if defined {
                let value = phid.data()[index];
                out.extend([value.re, value.im]);
            }
        }
        word_record(output, out)?;
        Ok(())
    })
}
