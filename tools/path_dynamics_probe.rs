//! Serial path gradients, motion, interpolation and charge response.
pub mod probe_values;
use probe_values::{fields, parse_values, word_record};
use qe_rs::basic_algebra_routines::{
    dot_product_, external_product_, identity, matrix, matrix_times_vector, norm,
    vector_times_matrix,
};
use qe_rs::neb::{
    Path, Scheme,
    engine::Images,
    fcp_opt_routines::{ChargeHistory, fcp_opt_scale},
    path_base::fcp_compute_error,
    path_reparametrisation::{spline_interpolation_1D, spline_interpolation_2D},
};
fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, out| {
        let v = parse_values(fields::<122>(line).ok_or("invalid NEB input")?)?;
        let (first, freeze) = (v[1] != 0., v[2] != 0.);
        let scheme = match v[6] as i32 {
            1 => Scheme::SteepestDescent,
            2 => Scheme::QuickMin,
            3 => Scheme::Langevin,
            _ => return Err("unknown scheme".into()),
        };
        let (a, b, mat) = (&v[107..110], &v[110..113], &v[113..122]);
        let mut values = vec![dot_product_(a, b)?, norm(a)?];
        values.extend(external_product_(a.try_into()?, b.try_into()?));
        values.extend(matrix_times_vector(mat, a)?);
        values.extend(vector_times_matrix(a, mat)?);
        values.extend(matrix(a, b)?);
        values.extend(identity(3)?);
        let cell = [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let mut images = Images::new(v[9], v[8] != 0., cell, cell);
        for position in v[98..107].chunks_exact(3) {
            images.engine_to_path_pos(&[position.try_into()?], &[2])?;
        }
        images.engine_to_path_fix_atom_pos(&[[1, 0, 1]])?;
        let mut flags = Vec::new();
        images.path_to_engine_fix_atom_pos(&mut flags)?;
        values.extend(&images.pos);
        values.extend(images.typ.into_iter().map(f64::from));
        values.extend(flags.into_iter().flatten().map(f64::from));
        let mut path = Path::path_allocation(3, 5)?;
        let pos = &v[10..25];
        path.pos.copy_from_slice(pos);
        let mut charges = v[78..83].to_vec();
        values.push(path.initial_guess(3, Some(&mut charges))?);
        values.extend(&path.pos);
        values.extend(&charges);
        let mut scalar = v[78..83].to_vec();
        spline_interpolation_1D(&mut scalar, 1, 5, Some(3))?;
        values.extend(scalar);
        path.pos.copy_from_slice(pos);
        spline_interpolation_2D(&mut path.pos, 3, 1, 5, Some(3))?;
        values.extend(&path.pos);
        path.pos.copy_from_slice(pos);
        path.cubic_interpolation(1, 5)?;
        values.extend(&path.pos);
        path.pos.copy_from_slice(pos);
        if v[7] > 0. {
            path.climbing[v[7] as usize - 1] = true;
        }
        path.reparametrise()?;
        values.extend(&path.pos);
        path.pos.copy_from_slice(pos);
        path.grad_pes.copy_from_slice(&v[25..40]);
        path.posold.copy_from_slice(&v[40..55]);
        path.mass.copy_from_slice(&v[70..73]);
        path.pes.copy_from_slice(&v[73..78]);
        path.new_tangent()?;
        values.extend(&path.tangent);
        path.smd_gradient()?;
        values.extend(&path.grad);
        let emin = path.pes.iter().copied().fold(f64::INFINITY, f64::min);
        let emax = path.pes.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        path.neb_gradient(v[4], v[5], emin, emax)?;
        values.extend(&path.k);
        values.extend(&path.elastic_grad);
        values.extend(&path.grad);
        let error = path.compute_error(first, freeze, v[3], scheme == Scheme::QuickMin)?;
        values.extend(&path.error);
        values.push(error);
        values.extend(path.frozen.iter().map(|&flag| u8::from(flag) as f64));
        let (fcp, largest) = fcp_compute_error(0.5, &v[83..88], first)?;
        values.extend(fcp);
        values.push(largest);
        let mut history = ChargeHistory::default();
        charges.copy_from_slice(&v[78..83]);
        values.push(fcp_opt_scale(0.25, 0.8));
        for ef in [&v[83..88], &v[93..98]] {
            history.fcp_line_minimization(
                &mut charges,
                0.5,
                ef,
                &v[88..93],
                &path.frozen,
                0.1,
                0.8,
            )?;
            values.extend(&charges);
        }
        path.lang.copy_from_slice(&v[55..70]);
        path.optimisation_step(scheme, v[0])?;
        values.extend(&path.pos);
        values.extend(&path.posold);
        word_record(out, values)?;
        Ok(())
    })
}
