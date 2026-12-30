//! Wannier90 minimisation and EPW rotation-file round trip.
pub mod probe_values;
mod wannier_input;
use probe_values::{complex_words, word_record};
use qe_rs::{
    epw::{
        bloch2wannier::BlochMesh,
        io::loadumat,
        pw2wan::{BandWindow, write_filukk},
    },
    fortran::{Complex64 as Z, FArray},
};
fn main() -> probe_values::ProbeResult {
    let cell = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
    let irvec = [[0, 0, 0], [1, 0, 0], [-1, 0, 0]];
    let mut opt = vec![
        FArray::from_vec(
            [3, 2],
            [1, 1],
            [1., 0., 0., 0., 1., 0.].map(Z::from_real).to_vec()
        )?;
        3
    ];
    opt[0].set_linear(0, Z::from_real(0.8))?;
    opt[0].set_linear(2, Z { re: 0., im: 0.6 })?;
    let windows = [
        vec![true; 3],
        vec![false, true, true],
        vec![true, true, false],
    ];
    let et = FArray::from_vec(
        [4, 3],
        [1; 2],
        (1..=12).map(|x| f64::from(x) / 16. - 0.25).collect(),
    )?;
    let dmec = FArray::from_vec(
        [3, 3, 3, 3],
        [1; 4],
        (1..=81)
            .map(|x| Z {
                re: f64::from(x % 9) / 32.,
                im: f64::from(x % 5) / 64.,
            })
            .collect(),
    )?;
    wannier_input::run(|v, result, out| {
        let mut window = BandWindow {
            u_mat_opt: &opt,
            lwindow: &windows,
            excluded_band: &[false, true, false, false],
            ibndkept: &[1, 3, 4],
            nbndskip: 1,
            lsda: v[3] > 0.,
        };
        let mut data = Vec::new();
        let moments = result.history.last().ok_or("missing Wannier centres")?;
        write_filukk(
            &mut data,
            &result.gauge.u_matrix,
            &moments.wannier_centres,
            &mut window,
            4.5,
        )?;
        let mut q = [(v[3] - 1.) / 3., 0., 0.];
        let mut xk = [[2. / 3., 0., 0.], [0.; 3], [1. / 3., 0., 0.]];
        let rotations = loadumat(
            &mut &data[..],
            4,
            3,
            2,
            &mut q,
            &mut xk,
            [3, 1, 1],
            &cell,
            &cell,
        )?;
        let mut values = vec![f64::from(window.nbndskip)];
        values.extend(rotations.map.kmap.iter().map(|&x| x as f64));
        let mut masks = Vec::new();
        for shifted in [false, true] {
            for i in 0..3 {
                let (u, w) = if shifted {
                    rotations.shifted(i + 1).ok_or("missing translated bands")?
                } else {
                    (&rotations.cu[i], rotations.lwin[i].as_slice())
                };
                values.extend(complex_words(u.as_defined_slice()?));
                masks.extend(w.iter().copied());
            }
        }
        values.extend(
            masks
                .into_iter()
                .chain(rotations.exband.iter().copied())
                .map(|x| f64::from(u8::from(x))),
        );
        values.extend(rotations.w_centers.iter().flatten().copied());
        values.extend(q);
        values.extend(rotations.map.xkq.iter().flatten().copied());
        let mut mesh = BlochMesh {
            xk: &mut xk,
            at: &cell,
            bg: &cell,
            irvec: &irvec,
        };
        for m in rotations.hambloch2wan(&mut mesh, &et)? {
            values.extend(complex_words(m.as_defined_slice()?));
        }
        let dipole = rotations.dmebloch2wan(&mut mesh, &dmec)?;
        values.extend(complex_words(dipole.as_defined_slice()?));
        values.extend(xk.into_iter().flatten());
        word_record(out, values)?;
        Ok(())
    })
}
