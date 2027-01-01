//! Programs distributed with the pinned QE sources.
pub mod abcoeff_to_eps;
pub mod create_qlist;
pub mod date_and_tim;
pub mod inpfile;
pub mod jdos_gaus;
pub mod kpoints;
pub mod kpoints_band_str_unfold;
pub mod memory_pw4gww;
pub mod open_close_input_file;
pub mod plotproj;
pub mod rotate;

use crate::fortran::{
    format::Format,
    formatted_write::write_formatted,
    list_read::ListValue::{Integer, Real},
    stream::Result,
};
use std::io::Write;

fn point_record(out: &mut impl Write, fmt: &Format, [x, y, z]: [f64; 3], n: i32) -> Result<()> {
    out.write_all(&write_formatted(
        fmt,
        &[
            Real(Some(x)),
            Real(Some(y)),
            Real(Some(z)),
            Integer(Some(n)),
        ],
    )?)?;
    Ok(())
}
