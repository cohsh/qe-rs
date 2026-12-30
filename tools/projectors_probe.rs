//! Scalar Ar projectors, Fourier tables and actions on padded PW bands.
pub mod probe_values;

use probe_values::{complex_pairs, complex_words, fields, parse_values, word_record};
use qe_rs::fortran::{Complex64, FArray};
use qe_rs::pw::becmod::{deallocate_bec_type, is_allocated_bec_type};
use qe_rs::pw::nonlocal::{
    AtomicProjectors, ProjectorContext, Projectors, init_us_2, newd_nous, s_psi, struc_fact,
};
use qe_rs::pw::vloc_mod::LocalTable;
use std::path::Path;

fn main() -> probe_values::ProbeResult {
    let input = std::env::var_os("QE_RS_PROJECTOR_INPUT").ok_or("missing projector input")?;
    let omega = 512.0;
    let tpiba = qe_rs::constants::tpi / 8.0;
    let mut atom = AtomicProjectors::from_upf(Path::new(&input), 1.0, omega)?;
    for (qmax, status) in [(0.5, -2), (2.0, -1)] {
        if atom
            .beta
            .init_tab_beta(qmax, omega, &atom.upf, &atom.rgrid)?
            != status
        {
            return Err("unexpected radial table status".into());
        }
    }
    let local = LocalTable::new(&atom, 3.0, omega)?;
    let bg = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let nkb = atom.indv.len();
    let lda = 53;
    let m = 3;
    probe_values::records(|line, _, output| {
        let words = fields::<923>(line).ok_or("expected a 923-word projector record")?;
        let v = parse_values(words)?;
        let n = v[0] as usize;
        if n > 50 {
            return Err("invalid active count".into());
        }
        let q = v[1..4].try_into()?;
        let tau = v[4..7].try_into()?;
        let mill = FArray::from_vec(
            [3, 50],
            [1; 2],
            v[7..157].iter().map(|&i| i as i32).collect(),
        )?;
        let g = FArray::from_vec([3, 50], [1; 2], v[7..157].to_vec())?;
        let igk: Vec<_> = v[157..157 + n].iter().map(|&i| i as i32).collect();
        let qg = &v[207..215];
        let gl = &v[215..223];
        let psi = complex_pairs::<f64>(&v[223..541]);
        let mut hpsi = complex_pairs::<f64>(&v[541..859]);
        let mut h1 = hpsi[..lda].to_vec();
        let mut other = hpsi.clone();
        let mut out = Vec::with_capacity(2334);
        out.extend([
            f64::from(atom.upf.mesh.ok_or("undefined mesh")?),
            nkb as f64,
            nkb as f64,
            f64::from(atom.upf.nbeta.ok_or("undefined nbeta")?),
            f64::from(atom.lmaxkb),
            f64::from(atom.upf.kkbeta.ok_or("undefined kkbeta")?),
        ]);
        for indices in [&atom.nhtol, &atom.nhtolm, &atom.indv, &atom.ijtoh] {
            out.extend(indices.iter().copied().map(f64::from));
        }
        let deeq = newd_nous(&atom);
        out.extend_from_slice(&deeq);
        out.extend(atom.beta.interp_beta(1, qg)?);
        out.extend(atom.beta.interp_dbeta(1, qg)?);
        atom.beta.scale_tab_beta(4.0)?;
        out.extend(atom.beta.interp_beta(1, qg)?);
        atom.beta.scale_tab_beta(0.25)?;
        out.extend(local.vloc_of_g(gl, tpiba * tpiba)?);
        let phases = struc_fact(tau, &bg, &mill)?;
        out.extend(complex_words(&phases.strf));
        let context = ProjectorContext {
            atom: &atom,
            npwx: lda,
            g: &g,
            phases: &phases,
            tau,
            tpiba,
        };
        let vkb = init_us_2(&igk, q, context)?;
        let mut projectors = Projectors { nkb, vkb, deeq };
        out.extend(complex_words(&projectors.vkb));
        for (count, destination) in [(1, &mut h1), (m, &mut hpsi)] {
            let mut becp = projectors.overlaps(lda, n, count, &psi)?;
            if !is_allocated_bec_type(&becp) {
                return Err("unallocated overlap".into());
            }
            out.extend(complex_words(
                becp.k.as_ref().ok_or("missing bec%k")?.as_defined_slice()?,
            ));
            projectors.add_vuspsi(lda, n, count, destination, &becp)?;
            out.extend(complex_words(destination));
            deallocate_bec_type(&mut becp);
            if is_allocated_bec_type(&becp) {
                return Err("retained overlap".into());
            }
        }
        let mut spsi = vec![Complex64::default(); lda * m];
        s_psi(lda, n, m, &psi, &mut spsi)?;
        out.extend(complex_words(&spsi));
        projectors.deeq.copy_from_slice(&v[859..]);
        projectors.add_hpsi(lda, n, m, &psi, &mut other)?;
        out.extend(complex_words(&other));
        word_record(output, out)?;
        Ok(())
    })?;
    atom.beta.deallocate_tab_beta();
    Ok(())
}
