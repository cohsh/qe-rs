//! Exercise the serial q-point, wave-derivative and response operators.
mod ph_probe_data;
pub mod probe_values;
use probe_values::{complex_pairs, complex_words, fields, parse_values, vectors, word_record};
use qe_rs::fortran::Complex64 as Z;
use qe_rs::ph::{response::*, response_operators::*, symmetry::Symmetry};

fn main() -> probe_values::ProbeResult {
    let (at, bg) = (ph_probe_data::AT, ph_probe_data::BG);
    let mut s = ph_probe_data::rotations();
    s[1] = [[0, 1, 0], [-1, 0, 0], [0, 0, 1]];
    s[2] = s[0].map(|c| c.map(|a| -a));
    s[3] = s[1].map(|c| c.map(|a| -a));
    let (irt, _) = ph_probe_data::permutations();
    let group = Symmetry {
        at: &at,
        bg: &bg,
        s: &s,
        nsym: 4,
        invs: &[0; 48],
        t_rev: &[0; 48],
    };
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<295>(line).ok_or("invalid response input")?)?;
        let npol = if v[0] != 0. { 2 } else { 1 };
        let gstart = v[3] as i32;
        let xq = v[11..14].try_into()?;
        let xk = vectors(&v, 14);
        let triples = |input: &[f64]| {
            input
                .chunks_exact(3)
                .map(|a| <[f64; 3]>::try_from(a).unwrap())
                .collect::<Vec<_>>()
        };
        let tau = triples(&v[23..29]);
        let g = triples(&v[29..44]);
        let mut vec: [[_; 2]; 6] = std::array::from_fn(|i| [v[44 + 2 * i], v[45 + 2 * i]]);
        let mut dpqq = v[56..68].to_vec();
        let mut so = complex_pairs(&v[68..164]);
        let psi = complex_pairs(&v[164..224]);
        let dv = complex_pairs(&v[224..264]);
        let g2kin = &v[289..294];
        let mut result = Vec::<f64>::new();
        for (points, wk) in [
            generate_k_along_lines(&xk, &[3, 0, 0])?,
            generate_k_in_plane(&xk, &[0, 2, 3])?,
        ] {
            result.extend(points.into_iter().flatten());
            result.extend(wk);
        }
        cryst_to_cart_2d(&mut vec, &at, v[7] as i32);
        result.extend(vec.into_iter().flatten());
        let mut points = [[19.; 3]; 12];
        points[..3].copy_from_slice(&xk);
        let mut wk = [17.; 12];
        wk[..3].copy_from_slice(&[0.25, 0.5, 1.25]);
        let mut nks = 3;
        set_kplusq_nc(&mut points, &mut wk, xq, &mut nks)?;
        result.push(nks as f64);
        result.extend(points.into_iter().flatten());
        result.extend(wk);
        let (qmod, qpg) = setqmod(xq, &g);
        result.extend(&qmod);
        result.extend(qpg.into_iter().flatten());
        let rtau = sgam_lr(&group, &irt, &tau)?;
        result.extend(rtau.iter().flatten().flatten().copied());
        let mut sym = [true; 48];
        sym[1] = v[6] != 0.;
        mode_group(v[5] as i32, xq, &group, &irt, v[6] != 0., &rtau, &mut sym)?;
        result.extend(sym.map(|flag| f64::from(u8::from(flag))));
        qdipol_cryst(
            &at,
            gstart as usize,
            2,
            &mut dpqq,
            (v[10] != 0.).then_some(so.as_mut_slice()),
        )?;
        result.extend(dpqq);
        result.extend(complex_words(&so));
        let wave = WaveDerivative {
            g: &g,
            igk_: &[5, 2, 1, 3],
            xk: xk[1],
            tpiba: v[294],
        };
        let first = v[8] as i32;
        result.extend(complex_words(&wave.dwfc(first, &psi[..5])?));
        result.extend(complex_words(&wave.d2wfc(first, v[9] as i32, &psi[..5])?));
        let mut aux = psi[..10].to_vec();
        apply_dpot(5, &mut aux, &dv, v[4] as i32, npol, v[1] != 0.)?;
        result.extend(complex_words(&aux));
        let mut scaled = [Z { re: 16., im: -16. }; 15];
        zvscal(5, 3, &g2kin[..4], &psi, &mut scaled)?;
        result.extend(complex_words(&scaled));
        result.extend(pw_dot(4, 3, &psi, 5, &scaled, 5, gstart)?);
        result.extend([
            rms_residual(9, &qmod)?,
            rms_residual(0, &qmod)?,
            rms_residual(5, &[])?,
        ]);
        let operator = ResponseBands {
            npwx: 5,
            npwq: 4,
            npol,
            nbnd: 3,
            nbnd_occ: 2,
        };
        let mut h_diag = operator.h_prec(&psi, g2kin, v[2] != 0., gstart)?;
        h_diag.resize(30, 41.);
        result.extend(h_diag);
        let omega = Z {
            re: v[287],
            im: v[288],
        };
        let mut freq = operator.h_prec_freq(omega, &v[284..287], &v[264..274], &v[274..284])?;
        freq.resize(30, Z { re: 17., im: -13. });
        result.extend(complex_words(&freq));
        word_record(out, result)?;
        Ok(())
    })
}
