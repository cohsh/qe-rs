//! Exercise Wannier90 lattice, metric, coordinate and home-cell transformations.
pub mod probe_values;

use probe_values::{fields, parse_values, vectors, word_record};
use qe_rs::w90_utility::{
    utility_cart_to_frac, utility_det3, utility_frac_to_cart, utility_metric,
    utility_recip_lattice, utility_translate_home,
};

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, output| {
        let data = parse_values(fields::<21>(line).ok_or("expected two lattices and a vector")?)?;
        let real_lat = vectors(&data, 0);
        let recip_lat = vectors(&data, 9);
        let mut vec: [f64; 3] = data[18..].try_into()?;
        let mut frac = [0.0; 3];
        let mut cart = [0.0; 3];
        utility_cart_to_frac(&vec, &mut frac, &recip_lat);
        utility_frac_to_cart(&frac, &mut cart, &real_lat);
        utility_translate_home(&mut vec, &real_lat, &recip_lat)
            .map_err(|_| "fractional coordinate outside integer range")?;
        let det = utility_det3(&real_lat);
        let mut computed = [[0.0; 3]; 3];
        let mut volume = 0.0;
        utility_recip_lattice(&real_lat, &mut computed, &mut volume)?;
        let mut real_metric = [[0.0; 3]; 3];
        let mut recip_metric = [[0.0; 3]; 3];
        utility_metric(&real_lat, &computed, &mut real_metric, &mut recip_metric);
        word_record(
            output,
            frac.into_iter()
                .chain(cart)
                .chain(vec)
                .chain([det, volume])
                .chain(computed.into_iter().flatten())
                .chain(real_metric.into_iter().flatten())
                .chain(recip_metric.into_iter().flatten()),
        )?;
        Ok(())
    })
}
