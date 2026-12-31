//! Cubic symmetry tables, reduced meshes and a full 3 by 3 by 3 G sphere.
pub mod probe_values;
use probe_values::{complex_pairs, complex_words, word_record};
use qe_rs::fortran::Complex64;
use qe_rs::pw::{FftDimensions, start_k::StartK, symm_base::Symmetry};

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, out| {
        let data = probe_values::parse_values(
            probe_values::fields::<82>(line).ok_or("missing symmetry records")?,
        )?;
        let (mesh, shift, noinv, nat) = (
            data[0] as i32,
            data[1] as i32,
            data[2] != 0.,
            data[3] as usize,
        );
        let triples = |v: &[f64]| {
            v.chunks_exact(3)
                .map(|w| [w[0], w[1], w[2]])
                .collect::<Vec<_>>()
        };
        let tau = triples(&data[4..16]);
        let mut vect = triples(&data[16..28]);
        let mut group = Symmetry::cubic(&tau[..nat])?;
        group.apply_switches(false, false, noinv);
        let mut start = StartK::default();
        if !start.reset_grid(mesh, mesh, mesh, shift, shift, shift) {
            return Err("invalid automatic mesh".into());
        }
        let mut grid = start.starting_points(group.nrot, &group, false)?;
        group.irreducible_BZ(group.nrot, group.nsym, group.time_reversal, &mut grid)?;
        let mut row = vec![group.nsym as f64, grid.nks as f64];
        row.extend(
            group
                .rotations()
                .iter()
                .flatten()
                .flatten()
                .map(|&x| f64::from(x)),
        );
        row.extend(group.inverses().iter().map(|&x| f64::from(x)));
        row.extend(group.atom_images().iter().flatten().map(|&x| f64::from(x)));
        row.resize(2 + 9 * 48 + 48 + 4 * 48, 0.);
        let nks = grid.nks as usize;
        if nks > 10 {
            return Err("unexpected number of representatives".into());
        }
        let mut xk = [0.; 30];
        let mut wk = [0.; 10];
        xk[..3 * nks].copy_from_slice(&grid.xk.data()[..3 * nks]);
        wk[..nks].copy_from_slice(&grid.wk.as_ref().ok_or("missing weights")?.data()[..nks]);
        row.extend(xk);
        row.extend(wk);
        group.symvector(&mut vect[..nat])?;
        row.extend(vect.into_iter().flatten());
        let basis = probe_values::cubic_basis(
            grid,
            FftDimensions {
                nr1: 4,
                nr2: 4,
                nr3: 4,
            },
            27,
            3.5,
            1.,
        )?;
        group.sym_rho_init(&basis)?;
        let mut input = complex_pairs::<f64>(&data[28..]);
        let mut indices = Vec::new();
        for m in basis.mill().as_defined_slice()?.chunks_exact(3) {
            indices.push(usize::try_from(m[0] + 3 * m[1] + 9 * m[2] + 13)?);
        }
        let mut rho: Vec<Complex64> = indices.iter().map(|&i| input[i]).collect();
        group.sym_rho(&mut rho)?;
        for (&i, z) in indices.iter().zip(rho) {
            input[i] = z;
        }
        row.extend(complex_words(&input));
        word_record(out, row)?;
        Ok(())
    })
}
