//! Real spectral helper calls, including split intervals and stored one-based indices.
pub mod paired_probe;
pub mod probe_values;

use probe_values::ProbeReal;
use qe_rs::lapack::spectrum::*;

fn main() -> probe_values::ProbeResult {
    paired_probe::compare::<70, 11>(|header, v, result| {
        let [n, iw, _, _, _, n1, inc1, inc2, tree, msub, count] = header;
        let [jobt, job, dir] = [header[2], header[3], header[4]].map(|c| c as u8);
        macro_rules! observe {
            ($r:ty,$merge:ident,$tree:ident,$sort:ident,$sep:ident,$rel:ident,$count:ident,$rank:ident,$split:ident) => {{
                let data: Vec<_> = v.iter().copied().map(<$r>::from_input).collect();
                let d = &data[8..14];
                let mut e: [_; 6] = data[14..20].try_into()?;
                let mut e2 = e.map(|x| x * x);
                let mut sorted: [_; 27] = data[26..53].try_into()?;
                let (mut w, mut we) = (-21., -22.);
                let (mut isplit, mut idx, mut sep) = ([-14; 6], [-15; 6], [-16.; 6]);
                let (mut node, mut nl, mut nr) = ([-11; 15], [-12; 15], [-13; 15]);
                let [mut nsplit, mut lc, mut rc, mut eig, mut lvl, mut nd] =
                    [-17, -18, -19, -20, 0, 0];
                $merge(n1, n - n1, &data[53..], inc1, inc2, &mut idx)?;
                $tree(tree, &mut lvl, &mut nd, &mut node, &mut nl, &mut nr, msub)?;
                let info = [
                    $sort(dir, count, &mut sorted)?,
                    $sep(
                        job,
                        n + i32::from(job == b'L'),
                        n + i32::from(job == b'R'),
                        &data[20..26],
                        &mut sep,
                    )?,
                    $rel(n, d, &e)?,
                    $count(
                        jobt, n, data[4], data[5], d, &e, data[2], &mut eig, &mut lc, &mut rc,
                    )?,
                    $rank(
                        n, iw, data[6], data[7], d, &e2, data[2], data[3], &mut w, &mut we,
                    )?,
                    $split(
                        n,
                        d,
                        &mut e,
                        &mut e2,
                        data[0],
                        data[1],
                        &mut nsplit,
                        &mut isplit,
                    )?,
                ];
                for list in [
                    &info[..],
                    &idx,
                    &isplit,
                    &node,
                    &nl,
                    &nr,
                    &[nsplit, lc, rc, eig, lvl, nd],
                ] {
                    result.extend(list.iter().copied().map(f64::from));
                }
                result.extend(
                    sorted
                        .into_iter()
                        .chain(sep)
                        .chain(e)
                        .chain(e2)
                        .chain([w, we])
                        .map(f64::from),
                );
            }};
        }
        observe!(
            f32, SLAMRG, SLASDT, SLASRT, SDISNA, SLARRR, SLARRC, SLARRK, SLARRA
        );
        observe!(
            f64, DLAMRG, DLASDT, DLASRT, DDISNA, DLARRR, DLARRC, DLARRK, DLARRA
        );
        Ok(())
    })
}
