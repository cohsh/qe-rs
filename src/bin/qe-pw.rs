//! Restricted serial SCF from PW input. Energies are in Ry and rho(G) is
//! the Fourier amplitude in electrons per cubic bohr, indexed by Miller triplet.
//! With PAW data the line paw holds the one-center energy and its four parts.
//! With --ph FILE the phonons of the ph.x input FILE follow the ground state.
//! Dynamical matrices are in Ry / bohr^2 and squared frequencies in Ry^2.
use qe_rs::ph::dfpt_kernels::Iteration;
use qe_rs::ph::phonon::{PhononOutput, phonon};
use qe_rs::pw::electrons::Result;
use qe_rs::pw::read_cards_module::read_cards;
use qe_rs::pw::read_namelists_module::split_input;
use std::{
    env, fs,
    io::{self, Read, Write},
    path::Path,
};

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let mut input = String::new();
    match args.next() {
        Some(opt) if qe_rs::tools::open_close_input_file::input_option(&opt) => {
            input = fs::read_to_string(args.next().ok_or("missing input filename")?)?;
        }
        None => {
            io::stdin().read_to_string(&mut input)?;
        }
        _ => return Err("expected qe-pw -in FILE or standard input".into()),
    }
    let (mut density, mut extra, mut dos, mut ph) = (None, None, None, None);
    while let Some(opt) = args.next() {
        let filename = args.next().ok_or("missing filename")?;
        match opt.to_str() {
            Some("--bands") if extra.is_none() => extra = Some(fs::read_to_string(filename)?),
            Some("--density") if density.is_none() => density = Some(filename),
            Some("--dos") if dos.is_none() => dos = Some(fs::read_to_string(filename)?),
            Some("--ph") if ph.is_none() => ph = Some(fs::read_to_string(filename)?),
            _ => return Err("unsupported or repeated calculation option".into()),
        }
    }
    let (params, cards) = split_input(&input)?;
    if dos.is_some() && !params.lnscf {
        return Err("--dos requires calculation='nscf'".into());
    }
    let mut ions = read_cards(&cards, &params, Path::new("."))?;
    if let Some(control) = params.relax {
        if density.is_some() || extra.is_some() || dos.is_some() || ph.is_some() {
            return Err("relax does not accept electronic restart options".into());
        }
        let alat = ions.cell.alat;
        let history = ions.relax(params.control, params.mixing_ndim, control)?;
        for (step, item) in history.iter().enumerate() {
            println!("ionic {} {} {:.17e}", step + 1, item.iterations, item.etot);
            for (i, (position, [fx, fy, fz])) in item.tau.iter().zip(&item.force).enumerate() {
                let [x, y, z] = position.map(|a| a * alat);
                println!(
                    "atom {} {x:.17e} {y:.17e} {z:.17e} {fx:.17e} {fy:.17e} {fz:.17e}",
                    i + 1
                );
            }
        }
        return Ok(());
    }
    if let Some(nbnd) = params.bands {
        if extra.is_some() || ph.is_some() {
            return Err("--bands and --ph must follow an SCF calculation".into());
        }
        let file = fs::File::open(density.ok_or("supply --density FILE for a fixed-density run")?)?;
        let rho = ions.read_rhog(&mut io::BufReader::new(file))?;
        let bands = ions.bands_from_density(&rho, nbnd, params.control.ethr)?;
        if params.lnscf {
            let (wg, ef, demet) = ions.weights(&bands.e)?;
            println!("fermi {ef:.17e} {demet:.17e}");
            write_bands(&ions, "", &bands.e, Some(&wg))?;
            if let Some(text) = dos {
                qe_rs::dosg::write_dos(&text, &ions, &bands.e, ef)?;
            }
        } else {
            write_bands(&ions, "path_", &bands.e, None)?;
        }
        return Ok(());
    }
    let result = ions.crystal_scf(params.control, params.mixing_ndim)?;
    let grid = ions.basis.dimensions();
    println!("grid {} {} {}", grid.nr1, grid.nr2, grid.nr3);
    if ions.basis.doublegrid() {
        let grid = ions.basis.smooth_dimensions();
        println!("smooth_grid {} {} {}", grid.nr1, grid.nr2, grid.nr3);
    }
    println!("volume {:.17e}", ions.omega);
    for (i, e) in result.iterations.iter().enumerate() {
        println!(
            "step {} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
            i + 1,
            e.etot,
            e.dr2,
            e.ethr,
            e.eband,
            e.ehart,
            e.etxc,
            e.ewld,
            e.deband,
            e.descf
        );
    }
    if !result.converged {
        return Err("SCF iteration limit reached".into());
    }
    if let Some(one_center) = &result.potential.paw {
        // The one-center energy of the PAW method, then its Hartree and xc
        // parts, each with the all-electron and the pseudized sum over atoms.
        let sum = |i: usize, j: usize| one_center.e_cmp.iter().fold(0., |sum, e| sum + e[i][j]);
        println!(
            "paw {:.17e} {:.17e} {:.17e} {:.17e} {:.17e}",
            one_center.energy,
            sum(0, 0),
            sum(0, 1),
            sum(1, 0),
            sum(1, 1)
        );
    }
    if let (Some(core), Some(last)) = (ions.total_core_energy(), result.iterations.last()) {
        println!("all_electron {:.17e}", last.etot + core);
    }
    if params.tprnfor {
        let contributions = ions.forces(&result)?;
        for (label, forces) in [
            ("force", contributions.force),
            ("local", contributions.forcelc),
            ("nonlocal", contributions.forcenl),
            ("ionic", contributions.forceion),
            ("correction", contributions.forcescc),
            ("core", contributions.forcecc),
        ] {
            if label == "core" && !ions.has_nlcc() {
                continue;
            }
            for (i, [x, y, z]) in forces.into_iter().enumerate() {
                println!("{label} {} {x:.17e} {y:.17e} {z:.17e}", i + 1);
            }
        }
    }
    if params.tstress {
        for (i, [x, y, z]) in ions.stress(&result)?.into_iter().enumerate() {
            println!("stress {} {x:.17e} {y:.17e} {z:.17e}", i + 1);
        }
    }
    let state = &result.state;
    println!("fermi {:.17e} {:.17e}", state.ef, state.demet);
    write_bands(&ions, "", &state.solver.e, Some(&state.wg))?;
    if let Some(filename) = density {
        let mut file = io::BufWriter::new(fs::File::create_new(filename)?);
        ions.write_rhog(&mut file, &state.rho)?;
        file.flush()?;
    }
    if let Some(text) = extra {
        let (options, cards) = split_input(&text)?;
        if options.lnscf {
            return Err("use separate invocations with --density for NSCF".into());
        }
        let nbnd = options.bands.ok_or("expected calculation='bands'")?;
        let target = read_cards(&cards, &options, Path::new("."))?;
        let energies = target.non_scf(&ions, &result, nbnd, options.control.ethr)?;
        write_bands(&target, "path_", &energies.e, None)?;
    }
    println!("electrons {:.17e}", state.charge);
    if ions.nspin == 2 {
        let (total, absolute) = ions.compute_magnetization(&state.rho)?;
        println!("magnetization {total:.17e} {absolute:.17e}");
    }
    let mill = ions.basis.mill().as_defined_slice()?;
    for (index, density) in state
        .rho
        .of_g
        .chunks_exact(ions.basis.gg().len())
        .enumerate()
    {
        let key = if index == 0 { "rho" } else { "rho_spin" };
        for (m, z) in mill.chunks_exact(3).zip(density) {
            println!(
                "{key} {} {} {} {:.17e} {:.17e}",
                m[0], m[1], m[2], z.re, z.im
            );
        }
    }
    if let Some(text) = ph {
        let points = phonon(&mut ions, &result, &text, |ions, out| {
            // The records of each q point begin with its number in the list.
            println!("ph_iq {}", out.iq);
            if let Some(bands) = &out.nscf {
                println!("ph_fermi {:.17e} {:.17e}", bands.ef, bands.demet);
                write_bands(ions, "ph_", &bands.et, Some(&bands.wg))?;
            }
            write_phonon(out);
            Ok(())
        })?;
        for (iq, [x, y, z]) in (1..).zip(&points) {
            println!("ph_x_q {iq} {x:.17e} {y:.17e} {z:.17e}");
        }
    }
    Ok(())
}

/// One line per value with one-based indices: the q point, the Ewald
/// alpha, the representations, dyn_rec after dynmat0 and after each
/// representation in the pattern basis, the iteration history, the wave
/// vectors of the star of q with their Cartesian matrices phi(i,j,na,nb)
/// and the modes at q. With epsil ph_iter_e is the history of the electric
/// field, ph_epsil(i,j) the dielectric tensor and ph_zeu(i,j,na) the
/// effective charges, whose first index is the field. Those of ph_zue come
/// from the displacements, their first index. With search_sym ph_name_rap
/// is the name of each representation and ph_mode_sym precedes every line
/// of the original list of the modes with their symmetry.
fn write_phonon(out: &PhononOutput) {
    let [x, y, z] = out.xq;
    println!("ph_xq {x:.17e} {y:.17e} {z:.17e}");
    println!("ph_ewald_alpha {:.17e}", out.alpha);
    println!("ph_group {} {}", out.nsymq, i32::from(out.minus_q));
    let nirr = out.iterations.len();
    println!("ph_nirr {nirr}");
    for (irr, npert) in out.npert.iter().take(nirr).enumerate() {
        println!("ph_npert {} {npert}", irr + 1);
    }
    let nmodes = out.w2.len();
    let nat = nmodes / 3;
    for (name, matrix) in [("u", &out.u), ("dyn0", &out.dyn0)] {
        for nu in 0..nmodes {
            for mu in 0..nmodes {
                let value = matrix[mu + nmodes * nu];
                println!(
                    "ph_{name} {} {} {:.17e} {:.17e}",
                    mu + 1,
                    nu + 1,
                    value.re,
                    value.im
                );
            }
        }
    }
    let history = |step: &Iteration| {
        format!(
            "{} {:.17e} {:.17e} {:.17e} {:.17e}",
            step.iter, step.thresh, step.alpha_mix, step.dr2, step.averlt
        )
    };
    if let Some(field) = &out.electric {
        for step in &field.iterations {
            println!("ph_iter_e {}", history(step));
        }
        for (i, row) in field.epsilon.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                println!("ph_epsil {} {} {value:.17e}", i + 1, j + 1);
            }
        }
        write_charges("ph_zeu", field.zstareu.as_deref());
    }
    for (irr, (steps, record)) in out.iterations.iter().zip(&out.dyn_rec).enumerate() {
        for step in steps {
            println!("ph_iter {} {}", irr + 1, history(step));
            // The shift of the Fermi energy in Ry, for metals only.
            for (ipert, def) in (1..=out.npert[irr]).zip(step.def.iter().flatten()) {
                println!(
                    "ph_def {} {} {ipert} {:.17e} {:.17e}",
                    irr + 1,
                    step.iter,
                    def.re,
                    def.im
                );
            }
        }
        for nu in 0..nmodes {
            for mu in 0..nmodes {
                let value = record[mu + nmodes * nu];
                println!(
                    "ph_rec {} {} {} {:.17e} {:.17e}",
                    irr + 1,
                    mu + 1,
                    nu + 1,
                    value.re,
                    value.im
                );
            }
        }
    }
    write_charges("ph_zue", out.zstarue.as_deref());
    for (iq, ([x, y, z], phi)) in (1..).zip(&out.star) {
        println!("ph_star {iq} {x:.17e} {y:.17e} {z:.17e}");
        for nb in 0..nat {
            for na in 0..nat {
                for j in 0..3 {
                    for i in 0..3 {
                        let value = phi[i + 3 * j + 9 * (na + nat * nb)];
                        println!(
                            "ph_phi {iq} {} {} {} {} {:.17e} {:.17e}",
                            na + 1,
                            nb + 1,
                            i + 1,
                            j + 1,
                            value.re,
                            value.im
                        );
                    }
                }
            }
        }
    }
    for (nu, (w2, [thz, cmm1])) in out.w2.iter().zip(&out.freq).enumerate() {
        println!("ph_w2 {} {w2:.17e}", nu + 1);
        println!("ph_freq {} {thz:.17e} {cmm1:.17e}", nu + 1);
    }
    if let Some(found) = &out.representations {
        let mut imode0 = 0;
        for (irr, &npert) in out.npert.iter().take(nirr).enumerate() {
            println!("ph_name_rap {} {}", irr + 1, out.name_rap_mode[imode0]);
            imode0 += npert as usize;
        }
        let listing = String::from_utf8_lossy(&found.mode_symmetry);
        for line in listing.lines().filter(|line| !line.is_empty()) {
            println!("ph_mode_sym {line}");
        }
    }
}

/// The effective charges name(i,j,na) of each atom, if there are any.
fn write_charges(name: &str, charges: Option<&[[[f64; 3]; 3]]>) {
    for (na, charge) in charges.into_iter().flatten().enumerate() {
        for (i, row) in charge.iter().enumerate() {
            for (j, value) in row.iter().enumerate() {
                println!("{name} {} {} {} {value:.17e}", i + 1, j + 1, na + 1);
            }
        }
    }
}

/// The k points of ions with their bands et(nbnd,nks), one line per value
/// whose name starts with prefix. Without weights only the energies follow.
fn write_bands(
    ions: &qe_rs::pw::electrons::StationaryIons,
    prefix: &str,
    et: &[f64],
    wg: Option<&[f64]>,
) -> Result<()> {
    let nbnd = et.len() / ions.points.len();
    let list = ions.basis.klist();
    let wk = list.wk.as_ref().ok_or("missing weights")?;
    for (i, point) in ions.points.iter().enumerate() {
        let ik = (i + 1) as i32;
        println!(
            "{prefix}k {} {} {:.17e} {:.17e} {:.17e} {:.17e}",
            ik,
            point.npw,
            wk.get([ik])?,
            list.xk.get([1, ik])?,
            list.xk.get([2, ik])?,
            list.xk.get([3, ik])?
        );
        for j in 0..nbnd {
            let k = i * nbnd + j;
            if let Some(weights) = wg {
                println!(
                    "{prefix}band {} {} {:.17e} {:.17e}",
                    ik,
                    j + 1,
                    et[k],
                    weights[k]
                );
            } else {
                println!("{prefix}band {} {} {:.17e}", ik, j + 1, et[k]);
            }
        }
    }
    Ok(())
}
