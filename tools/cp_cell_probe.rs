//! Serial CP cell update and reciprocal augmentation box probe.
pub mod probe_values;
use probe_values::{complex_words, fields, parse_values, vectors, word_record};
use qe_rs::{
    cpv::{
        cell_base::*,
        cell_nose::CellThermostat,
        fft_smallbox_type::fft_box_descriptor,
        small_box::small_box_set,
        smallbox_grid_dim::smallbox_grid_init,
        smallbox_lib::{initbox, phbox},
    },
    lattice::recips,
    pw::{FftDimensions, fft_support::FftBackend},
};

fn main() -> probe_values::ProbeResult {
    let flags = [[1, 0, 1], [0, 1, 0], [1, 1, 1]];
    let dense = FftDimensions {
        nr1: 48,
        nr2: 36,
        nr3: 40,
    };
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<70>(line).ok_or("invalid cell controls")?)?;
        let (isotropic, tsdc, tnoseh) = (v[0] != 0., v[1] != 0., v[2] != 0.);
        let (alat, delt, press, wmass, frich) = (v[3], v[4], v[5], v[6], v[7]);
        let (at, stress, v0, tau0) = (
            vectors(&v, 10),
            vectors(&v, 19),
            vectors(&v, 28),
            vectors(&v, 37),
        );
        let bg = recips(at[0], at[1], at[2]);
        let (h, ainv) = set_h_ainv(alat, at, bg);
        let mut now = cell_init_a(alat, at)?;
        let omega = now.omega;
        let (cell, ang) = get_cell_param(&now);
        let mut words: Vec<_> = [h, ainv, bg, now.m1, now.g]
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        words.extend([omega, get_volume(h)]);
        words.extend(cell);
        words.extend(ang);
        let scaled = r_to_s3(&tau0, &now.hinv);
        let cart = s_to_r3(&scaled, &now.hmat);
        let mut t = r_to_s1(tau0[0], &now);
        let mut r = s_to_r1(t, &now);
        t = r_to_s1b(r, &now.hinv);
        r = s_to_r1b(t, &now.hmat);
        words.extend(scaled.into_iter().chain(cart).flatten());
        words.extend([r, t, pbc(tau0[1], at, bg, alat)].into_iter().flatten());
        let fcell = cell_force(&ainv, &stress, omega, press, Some(wmass), isotropic)?;
        let direct = cell_force(&ainv, &stress, omega, press, None, isotropic)?;
        let step = CellStep {
            h: &h,
            fcell: &fcell,
            iforceh: &flags,
            delt,
            isotropic,
        };
        let hold = step.cell_hmove();
        let hnew = step.cell_move(&hold, frich, tnoseh.then_some(&v0), &v0, tsdc);
        let htm = cell_init_ht(b'T', qe_rs::cell::transpose(hold))?;
        let mut htp = cell_init_ht(b'h', hnew)?;
        let velh = cell_update_vel(&mut htp, &mut now, &htm, delt);
        let hgamma = cell_gamma(ainv, h, velh);
        let (ekinh, temphh) = cell_kinene(wmass, &velh);
        words.extend(
            [fcell, direct, hold, hnew, velh, htp.gvel, hgamma, temphh]
                .into_iter()
                .flatten()
                .flatten(),
        );
        let mut nose = CellThermostat::cell_nose_init(v[8], v[9]);
        nose.cell_nosezero();
        nose.xnhh0 = vectors(&v, 46);
        nose.xnhhm = vectors(&v, 55);
        nose.cell_noseupd(delt, &temphh);
        let energy = nose.cell_nose_nrg(&flags);
        let vstep = nose.vnhh;
        nose.cell_nose_shiftvar();
        nose.cell_nosevel(delt);
        words.extend([ekinh, nose.qnh, energy]);
        words.extend(
            [nose.xnhhp, vstep, nose.vnhh]
                .into_iter()
                .flatten()
                .flatten(),
        );
        let small = small_box_set(alat, omega, &at, v[64..67].try_into()?)?;
        words.extend([small.alatb, small.tpibab, small.omegab]);
        words.extend([small.atb, small.bgb].into_iter().flatten().flatten());
        let dimensions = FftDimensions {
            nr1: v[67] as i32,
            nr2: v[68] as i32,
            nr3: v[69] as i32,
        };
        let mut grid = fft_box_descriptor::fft_box_allocate(3, dimensions);
        smallbox_grid_init(dense, &mut grid, FftBackend::Fftw)?;
        let (taub, iabox) = initbox(
            &tau0,
            alat,
            &at,
            &ainv,
            &[true, false, true],
            dense,
            &mut grid,
        )?;
        let phase = phbox(&taub, &small, &grid, &[[0, 0, 0], [2, -1, 3], [-3, 1, 0]])?;
        for d in [grid.dimensions, grid.leading] {
            words.extend([d.nr1, d.nr2, d.nr3].map(f64::from));
        }
        words.push(f64::from(grid.nnr));
        words.extend(grid.irb.iter().flatten().copied().map(f64::from));
        for axis in 0..2 {
            for part in 0..3 {
                for atom in &grid.sections {
                    let s = atom[axis];
                    words.push(f64::from([s.imin, s.imax, s.np][part]));
                }
            }
        }
        words.push(iabox.len() as f64);
        words.extend(iabox.into_iter().map(|x| x as f64));
        words.extend(taub.into_iter().flatten());
        words.extend(complex_words(&phase));
        grid.fft_box_deallocate();
        if !grid.irb.is_empty() || !grid.sections.is_empty() {
            return Err("unreleased small box".into());
        }
        word_record(out, words)?;
        Ok(())
    })
}
