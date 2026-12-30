//! Serial PW geometry probe using the shared cell comparison protocol.
pub mod probe_values;
use probe_values::{
    complex_pairs, complex_words, error_record, hex, parse_values, vectors, write_line,
};
use qe_rs::fortran::{Complex64, FArray};
use qe_rs::pw::PwKernelError;
use qe_rs::pw::geometry::{AtomError, check_atoms, cryst_to_cart, eqvect, kpoint_grid, trnvecc};
use std::io::Write;

fn main() -> probe_values::ProbeResult {
    probe_values::records(|line, _, out| {
        let mut fields = line.split_whitespace();
        let op = fields.next().ok_or("missing operation")?;
        let control = fields.next().ok_or("missing control")?.parse::<i32>()?;
        let v = parse_values(fields)?;
        let mut code = 0;
        let mut info = String::from("-");
        let mut words = Vec::new();
        match op {
            "grid" if (0..=48).contains(&control) && v.len() == 19 + 10 * control as usize => {
                let nrot = control as usize;
                let s: Vec<_> = (0..nrot)
                    .map(|ns| vectors(&v, 19 + 9 * ns).map(|col| col.map(|x| x as i32)))
                    .collect();
                let t_rev: Vec<_> = v[19 + 9 * nrot..].iter().map(|x| *x as i32).collect();
                let [time, skip, mag, npk, k1, k2, k3, nk1, nk2, nk3] =
                    probe_values::integer_fields(&v[..10])?;
                let mut grid = match kpoint_grid(
                    control,
                    time != 0,
                    skip != 0,
                    &s,
                    &t_rev,
                    &vectors(&v, 10),
                    npk,
                    k1,
                    k2,
                    k3,
                    nk1,
                    nk2,
                    nk3,
                    mag,
                ) {
                    Ok(grid) => grid,
                    Err(PwKernelError::Qe(error)) => {
                        writeln!(out, "{}", error_record(error))?;
                        return Ok(());
                    }
                    Err(error) => return Err(error.into()),
                };
                code = grid.nks;
                match grid.messages.as_slice() {
                    [] => {}
                    [event] => info = hex(&format!("{}:{}", event.routine, event.message)),
                    _ => return Err("unexpected additional grid diagnostic".into()),
                }
                let nks = usize::try_from(code)?;
                words.extend_from_slice(grid.xk.defined_prefix_mut(3 * nks)?);
                words.extend_from_slice(
                    grid.wk
                        .as_mut()
                        .ok_or("missing weights")?
                        .defined_prefix_mut(nks)?,
                );
            }
            "cryst" if v.len() == 15 => {
                let mut vec = FArray::from_vec([3, 2], [1, 1], v[9..].to_vec())?;
                cryst_to_cart(2, &mut vec, &vectors(&v, 0), control)?;
                words.extend_from_slice(vec.as_defined_slice()?);
            }
            "trnvecc" if v.len() == 24 => {
                let mut u: [Complex64; 3] = complex_pairs(&v[18..])
                    .try_into()
                    .map_err(|_| "invalid displacement")?;
                trnvecc(&mut u, &vectors(&v, 0), &vectors(&v, 9), control);
                words.extend(complex_words(&u));
            }
            "eqvect" if v.len() == 10 => {
                let [x, y, f] = vectors(&v, 0);
                code = i32::from(eqvect(&x, &y, &f, v[9])?);
            }
            "atoms" if (0..=3).contains(&control) && v.len() == 9 + 3 * control as usize => {
                let vec = FArray::from_vec([3, control as usize], [1, 1], v[9..].to_vec())?;
                match check_atoms(control, &vec, &vectors(&v, 0)) {
                    Ok(()) => words.extend_from_slice(vec.as_defined_slice()?),
                    Err(AtomError::Conflict(message)) => {
                        let diagnostic = format!("check_atoms:{}", std::str::from_utf8(&message)?);
                        writeln!(out, "ERR 1 {}", hex(&diagnostic))?;
                        return Ok(());
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            _ => return Err("unexpected geometry record".into()),
        }
        write!(out, "OK {code} - {info} {}", words.len())?;
        write_line(out, words)?;
        Ok(())
    })
}
