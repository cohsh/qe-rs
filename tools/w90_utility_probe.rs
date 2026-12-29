//! Exercise Wannier90 coordinate and home-cell transformations.
pub mod probe_values;

use probe_values::{fields, parse_values, vectors, word_record};
use qe_rs::w90_utility::{utility_cart_to_frac, utility_frac_to_cart, utility_translate_home};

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
        word_record(output, frac.into_iter().chain(cart).chain(vec))?;
        Ok(())
    })
}
