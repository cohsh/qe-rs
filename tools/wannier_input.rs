//! Common input gauge and k topology for the serial Wannier and EPW probes.
use crate::probe_values::{self, complex_pairs, fields, parse_values};
use qe_rs::fortran::{Complex64 as Z, FArray};
use qe_rs::w90_wannierise::Localisation;
use qe_rs::w90_wannierise::{Controls, Gauge, Mesh, Step, wann_main};

pub fn run(
    mut observe: impl FnMut(
        &[f64],
        Localisation,
        &mut probe_values::Output,
    ) -> probe_values::ProbeResult,
) -> probe_values::ProbeResult {
    let mut bk = Vec::new();
    let mut nnlist = Vec::new();
    for k in 1..=3 {
        nnlist.extend([k % 3 + 1, (k + 1) % 3 + 1, k, k, k, k]);
        for axis in 0..3 {
            let mut point = [0.; 3];
            point[axis] = 1.;
            bk.push(point);
            point[axis] = -1.;
            bk.push(point);
        }
    }
    let identity = FArray::from_vec(
        [2, 2],
        [1, 1],
        vec![
            Z::from_real(1.),
            Z::default(),
            Z::default(),
            Z::from_real(1.),
        ],
    )?;
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<150>(line).ok_or("invalid localisation input")?)?;
        let mut m_matrix = Vec::new();
        for m in v[6..].chunks_exact(8) {
            m_matrix.push(FArray::from_vec([2, 2], [1, 1], complex_pairs(m))?);
        }
        let mesh = Mesh {
            wb: &[0.5; 6],
            bk: &bk,
            nnlist: &nnlist,
        };
        let gauge = Gauge {
            u_matrix: vec![identity.clone(); 3],
            m_matrix,
        };
        let step = if v[0] == 0. {
            Step::Parabolic(v[1])
        } else {
            Step::Fixed(v[1])
        };
        let controls = Controls {
            step,
            num_iter: v[2] as usize,
            num_cg_steps: v[3] as usize,
            conv_window: v[4] as usize,
            conv_tol: v[5],
        };
        let result = wann_main(mesh, gauge, controls)?;
        observe(&v, result, out)
    })
}
