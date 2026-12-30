//! Independent serial q-star and phonon-symmetry caller.
mod ph_probe_data;
pub mod probe_values;

use probe_values::{
    complex_pairs, complex_words, fields, integer_fields, parse_values, vectors, word_record,
};
use qe_rs::fortran::{Complex64, FChar};
use qe_rs::ph::geometry::find_equiv_sites;
use qe_rs::ph::symmetry::*;

fn main() -> probe_values::ProbeResult {
    let mut s = ph_probe_data::rotations();
    for (rotation, diagonal) in s
        .iter_mut()
        .skip(1)
        .zip([[1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    {
        for i in 0..3 {
            rotation[i][i] = diagonal[i];
        }
    }
    let (irt, invs) = ph_probe_data::permutations();
    let (at, bg) = (ph_probe_data::AT, ph_probe_data::BG);
    probe_values::records(|line, _, output| {
        let v = parse_values(fields::<254>(line).ok_or("expected 254 symmetry words")?)?;
        let [
            nsym,
            nsymq,
            minus,
            lgamma,
            reverse,
            search,
            nasr,
            nr,
            lgamma_gamma,
        ] = integer_fields(&v[..9])?;
        let minus_q = minus != 0;
        let mut t_rev = [0; 48];
        t_rev[2..4].fill(reverse);
        let group = Symmetry {
            at: &at,
            bg: &bg,
            nsym,
            s: &s,
            invs: &invs,
            t_rev: &t_rev,
        };
        let xq = v[9..12].try_into()?;
        let cartesian = |i: usize| -> [f64; 3] { v[i..i + 3].try_into().expect("complete vector") };
        let ft: [_; 4] = std::array::from_fn(|i| cartesian(12 + 3 * i));
        let mut rtau = [[[0.0; 3]; 48]; 2];
        for (i, shift) in rtau
            .iter_mut()
            .flat_map(|atom| atom[..4].iter_mut())
            .enumerate()
        {
            *shift = cartesian(24 + 3 * i);
        }
        let upert = complex_pairs::<f64>(&v[48..80]);
        let upert_mq = complex_pairs::<f64>(&v[80..88]);
        let mut def = complex_pairs::<f64>(&v[88..92]);
        let u = complex_pairs::<f64>(&v[92..164]);
        let mut d = complex_pairs::<f64>(&v[164..236]);
        let mut gamma = [vectors(&v, 236), vectors(&v, 245)];
        let mut full = gamma;
        let mut out = Vec::with_capacity(783);
        for star in [star_q(xq, &group)?, star_q1(xq, &group)?] {
            out.extend([star.nq, star.imq].map(f64::from));
            out.extend(star.isq.map(f64::from));
            for iq in 1..=4 {
                for i in 1..=3 {
                    out.push(if iq <= star.nq {
                        *star.sxq.get([i, iq])?
                    } else {
                        0.0
                    });
                }
            }
            for i in 1..=3 {
                out.push(*star.sxq.get([i, 48])?);
            }
        }
        let accepted = check_q_points_sym(&[xq], &group, [nr, 2, 2])?;
        let QImages { irotmq, gi, gimq } = set_giq(xq, &group, nsymq, minus_q, lgamma != 0)?;
        let nzb = symmorphic_or_nzb(&at, &ft[..nsymq as usize], &gi)?;
        out.extend(gi.into_iter().flatten());
        out.extend(gimq);
        out.extend([irotmq, i32::from(accepted), i32::from(nzb)].map(f64::from));
        let mut num = [-1; 6];
        let mut labels = [FChar::from("?"); 6];
        let mut npert = [0; 6];
        let mut nirr = 0;
        let mut identity = [Complex64::default(); 36];
        set_irr_nosym_new(
            &mut identity,
            &mut npert,
            &mut nirr,
            2,
            search != 0,
            &mut num,
            &mut labels,
        )?;
        out.push(f64::from(nirr));
        out.extend(npert.into_iter().chain(num).map(f64::from));
        out.extend(
            labels
                .iter()
                .flat_map(|s| s.as_bytes().iter().copied().map(f64::from)),
        );
        out.extend(complex_words(&identity));
        sym_def(
            2,
            &mut def,
            lgamma_gamma != 0,
            minus_q,
            nsymq,
            2,
            &upert,
            &upert_mq,
        )?;
        let context = ModeSymmetry {
            group: &group,
            xq,
            rtau: &rtau,
            irt: &irt,
            nat: 2,
            nsymq,
            irotmq,
            minus_q,
        };
        let mut acoustic = d.clone();
        let mut rotated = d.clone();
        let mut phi = d.clone();
        set_asr_c(2, nasr, &mut acoustic)?;
        symm(&mut rotated, &u, nsym.min(2), &context)?;
        symdynph_gq_new(&mut phi, &context)?;
        symdyn_munu_new(&mut d, &u, &context)?;
        for values in [def, acoustic, rotated, phi, d] {
            out.extend(complex_words(&values));
        }

        let mut flags = [0; 2];
        let mut sites = 0;
        let mut equiv = [0; 4];
        find_equiv_sites(
            2,
            nsym,
            &irt,
            &mut flags,
            &mut sites,
            &mut [0; 2],
            &mut equiv,
        )?;
        let classes = Sites {
            nat: 2,
            irt: &irt,
            n_diff_sites: sites,
            equiv_atoms: &equiv,
            has_equivalent: &flags,
        };
        generate_effective_charges(&group, &classes, &mut gamma)?;
        generate_effective_charges_c(&group, &classes, nasr > 0, nasr, &[2.0], &[1, 1], &mut full)?;
        out.extend(gamma.into_iter().chain(full).flatten().flatten());
        word_record(output, out)?;
        Ok(())
    })
}
