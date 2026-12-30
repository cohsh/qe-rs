//! Coupled CP electronic and phase-factor observations.
pub mod probe_values;
use probe_values::{complex_pairs, complex_words, fields, parse_values, vectors, word_record};
use qe_rs::cpv::{
    cp_electronic_mass::emass_precond,
    electrons_nose::Thermostat,
    entropy, entropy_s,
    phasefactor::{phfacs_x, strucf_x},
    wave_base::{wave_speed2, wave_steepest, wave_verlet},
};
use qe_rs::fortran::Complex64;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<84>(line).ok_or("expected CP dynamics inputs")?)?;
        let occupations = &v[10..15];
        let mut values = vec![entropy(occupations, v[0]), entropy_s(occupations, v[0])];
        let ema0bg = emass_precond(&v[15..20], v[1], v[2]);
        values.extend(&ema0bg);
        let c0 = complex_pairs::<f64>(&v[25..35]);
        let mut cm = complex_pairs::<f64>(&v[35..45]);
        let grad = complex_pairs::<f64>(&v[45..75]);
        let mut cp = [Complex64::default(); 5];
        let idx = v[9] as usize;
        let block = if idx == 0 { None } else { Some((5, idx)) };
        let g = if idx == 0 { &grad[..5] } else { &grad };
        wave_steepest(&mut cp, &c0, &ema0bg, g, block)?;
        wave_verlet(&mut cm, &c0, v[7], v[8], &ema0bg, g, block)?;
        let speed = wave_speed2(&cp, &cm, &v[20..25], v[6])?;
        values.extend(complex_words(&cp));
        values.extend(complex_words(&cm));
        values.push(speed);
        let mut thermostat = Thermostat::electrons_nose_init(v[3], v[4]);
        values.push(thermostat.qne);
        for step in 1..=2 {
            thermostat.electrons_noseupd(v[5], speed / step as f64);
            values.extend([
                thermostat.xnhep,
                thermostat.vnhe,
                thermostat.electrons_nose_nrg(),
            ]);
            thermostat.electrons_nose_shiftvar();
            thermostat.electrons_nosevel(v[5]);
            values.extend([
                thermostat.xnhe0,
                thermostat.xnhem,
                thermostat.vnhe,
                thermostat.electrons_nose_nrg(),
            ]);
        }
        let mill = [
            [0, 0, 0],
            [1, 2, 3],
            [-1, -2, -3],
            [-3, 1, 0],
            [2, -3, 1],
            [3, 0, -1],
        ];
        let phases = phfacs_x(&vectors(&v, 75), [3; 3], &mill, 6)?;
        for axis in &phases.axes {
            values.extend(complex_words(axis));
        }
        values.extend(complex_words(&phases.eigr));
        values.extend(complex_words(&strucf_x(&phases, &[1, 2, 1], 2)?));
        word_record(out, values)?;
        Ok(())
    })
}
