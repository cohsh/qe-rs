//! Two-species CP ionic updates and NEB engine transfer.
pub mod probe_values;
use probe_values::{complex_pairs, fields, parse_values, vectors, word_record};
use qe_rs::{
    cpv::{
        berryion::{Coupling, Field, enberry, g_mes},
        ions_base::{Atoms, compute_eextfor, ions_cofmsub, ions_vel},
        ions_nose::Chain,
        ions_positions::{Dynamics, Motion, set_velocities},
    },
    neb::engine::Images,
    pw::random_numbers::RandomNumbers,
};

fn main() -> probe_values::ProbeResult {
    let ityp = [1, 2, 1];
    let atoms = Atoms::new(&ityp, &[2., 5.])?;
    let zv = [2., 3.];
    let flags = [[1, 0, 1], [0, 1, 1], [1, 1, 1]];
    let at = [[1., 0., 0.], [0.25, 1., 0.], [0., 0., 1.]];
    let bg = [[1., -0.25, 0.], [0., 1., 0.], [0., 0., 1.]];
    let ainv = qe_rs::cell::transpose(bg);
    let alat = 5.25;
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<175>(line).ok_or("expected CP ionic controls")?)?;
        let (ipol, tfor, delt, ef) = (v[3] as i32, v[4] > 0., v[6], v[7]);
        let initial = vectors(&v, 8);
        let vels = vectors(&v, 17);
        let mut fion = vectors(&v, 26);
        let velsm = vectors(&v, 35);
        let hgamma = vectors(&v, 44);
        let mut chain = Chain {
            nhpcl: 2,
            xnhp0: v[53..59].to_vec(),
            xnhpm: v[59..65].to_vec(),
            vnhp: v[65..71].to_vec(),
            qnp: v[71..77].to_vec(),
        };
        let setup = atoms.set_atmnhp(&[v[2] as i32, 5])?;
        let mut vstart = initial;
        let previous = set_velocities(&mut vstart, &vels, &flags, delt)?;
        let step = Motion {
            iforce: &flags,
            fion: &fion,
            ainv,
            delt,
        };
        let half = atoms.ions_hmove(&step, &previous)?;
        let mut fionm = [[-41.; 3]; 3];
        let first_velocities: Vec<_> = chain.vnhp.iter().step_by(2).copied().collect();
        let mode = match v[0] as i32 {
            0 => Dynamics::Damped(0.02),
            1 => Dynamics::Steepest,
            2 => Dynamics::Nose {
                vnhp: &first_velocities,
                atm2nhp: &setup.atm2nhp,
            },
            _ => return Err("unknown CP motion".into()),
        };
        let next = atoms.ions_move(
            &step, &vstart, &previous, &hgamma, &vels, &velsm, &mut fionm, mode,
        )?;
        let velsp = next.velsp.unwrap_or_else(|| vec![[-17.; 3]; 3]);
        let tausp = next.tausp;
        let mut words = Vec::<f64>::new();
        for matrix in [
            &previous[..],
            &vstart[..],
            &half,
            &tausp,
            &velsp,
            &fionm[..],
        ] {
            words.extend(matrix.iter().flatten().copied());
        }
        let velocity = ions_vel(&tausp, &previous, delt)?;
        let (cdmi, taui) = atoms.ions_reference_positions(&initial)?;
        let dis = atoms.ions_displacement(&tausp, &taui)?;
        let com = atoms.ions_cofmass(&tausp)?;
        let mut shifted = tausp.clone();
        ions_cofmsub(&mut shifted, &flags, com, cdmi)?;
        words.extend(dis);
        words.extend(velocity.into_iter().flatten());
        words.extend(com);
        words.extend(shifted.into_iter().flatten());
        words.extend(cdmi);
        let energy = atoms.ions_kinene(&vels, &at)?;
        let mut t = atoms.ions_temp(&vels, &at, 6, 3, &setup.atm2nhp)?;
        let mut stress = hgamma;
        let nstress = atoms.ions_thermal_stress(&mut stress, 9., &at, &vels)?;
        words.extend([energy, t.tempp]);
        words.extend(&t.temps);
        words.push(t.ekinpr);
        words.extend([stress, nstress].into_iter().flatten().flatten());
        words.push(compute_eextfor(&tausp, &fion)?);
        words.extend(setup.atm2nhp.into_iter().map(|x| x as f64));
        words.extend([setup.nhpdim as f64, setup.nhpbeg as f64]);
        let gk = [0.25, 0.125, 0.375];
        let xp = chain.ions_noseupd(
            delt,
            &mut t.ekin2nhp,
            &gk,
            0.125,
            setup.nhpbeg,
            v[1] as usize,
        )?;
        words.extend(&xp);
        words.extend(&chain.vnhp);
        words.push(chain.ions_nose_nrg(&gk, 0.125)?);
        chain.ions_nose_shiftvar(&xp)?;
        chain.ions_nosevel(delt)?;
        words.extend(chain.xnhp0);
        words.extend(chain.xnhpm);
        words.extend(chain.vnhp);
        words.extend(t.ekin2nhp);
        let mut rng = RandomNumbers::default();
        words.push(rng.randy(Some(v[5] as i32)));
        let mut randomized = initial;
        atoms.randpos(
            &mut randomized,
            &[true, false],
            &[0.5, 0.25],
            &ainv,
            &flags,
            &mut rng,
        )?;
        let taum = atoms.randvel(300., &initial, &flags, delt, &mut rng)?;
        let mut scaled = tausp.clone();
        atoms.ions_vrescal(
            tfor,
            300.,
            t.tempp,
            &mut scaled,
            &initial,
            &taum,
            &fion,
            &flags,
            delt,
            &mut rng,
        )?;
        words.extend(randomized.into_iter().chain(taum).chain(scaled).flatten());
        words.extend(atoms.cofcharge(&initial, &zv)?);
        let field = Field {
            ipol,
            alat,
            at: &at,
            evalue: ef,
            tfor,
        };
        words.push(g_mes(ipol, &at, alat)?);
        words.push(enberry(complex_pairs(&v[173..175])[0], 1, ipol, &at, alat)?);
        words.push(atoms.berryion(&initial, &mut fion, &zv, &field)?);
        words.extend(fion.into_iter().flatten());
        let coupling = Coupling {
            nh: &[2, 1],
            nhm: 2,
            nax: 3,
            tvanp: &[true, false],
            ofsbeta: &[0, 2, 3],
            nkb: 5,
            nbsp: 2,
            nbspx: 2,
            qmatinv: &complex_pairs(&v[77..85]),
            bec0: &v[85..95],
            becdr: &v[95..125],
            gqq: &complex_pairs(&v[125..173]),
        };
        atoms.bforceion(&mut fion, &field, &coupling)?;
        words.extend(fion.into_iter().flatten());
        atoms.noforce(&mut fion, ipol, &zv)?;
        words.extend(fion.into_iter().flatten());
        let mut images = Images::new(1., true, at, bg);
        images.engine_to_path_nat(ityp.len())?;
        images.engine_to_path_alat(alat)?;
        images.allocate_path_input_ions(2)?;
        for (i, tau) in [&initial[..], &tausp].into_iter().enumerate() {
            images.engine_to_path_tot_charge(i + 1, v[i + 8])?;
            images.engine_to_path_pos(tau, &ityp)?;
        }
        words.extend([images.nat as f64, images.alat]);
        words.extend(&images.tot_charge);
        words.extend(&images.pos);
        words.extend(images.typ.iter().copied().map(f64::from));
        images.deallocate_path_input_ions();
        if !images.tot_charge.is_empty() || !images.pos.is_empty() || !images.typ.is_empty() {
            return Err("path storage retained".into());
        }
        word_record(out, words)?;
        Ok(())
    })
}
