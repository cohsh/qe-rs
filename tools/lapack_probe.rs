//! Standalone reference comparison protocol, not a QE application.
use qe_rs::lapack::{self, LapackError};
use std::io::{self, BufRead, Write};

fn bytes(text: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if text == "-" {
        return Ok(Vec::new());
    }
    if text.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    (0..text.len())
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&text[i..i + 2], 16)?))
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut output = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let line = line?;
        let mut tokens = line.split_whitespace();
        let op = tokens.next().ok_or("missing operation")?;
        let fields: Vec<_> = tokens.collect();
        match op {
            "ilaenv" | "iparmq" => {
                let ispec = fields[0].parse()?;
                let name = bytes(fields[1])?;
                let opts = bytes(fields[2])?;
                let dims: Vec<i32> = fields[3..7]
                    .iter()
                    .map(|x| x.parse())
                    .collect::<Result<_, _>>()?;
                let result = if op == "ilaenv" {
                    lapack::ILAENV(ispec, &name, &opts, dims[0], dims[1], dims[2], dims[3])
                } else {
                    lapack::IPARMQ(ispec, &name, &opts, dims[0], dims[1], dims[2], dims[3])
                };
                match result {
                    Ok(value) => writeln!(output, "I {value}")?,
                    Err(error) => writeln!(output, "SAFE {error}")?,
                }
            }
            "ieeeck" => {
                let ispec = fields[0].parse()?;
                let zero = f32::from_bits(u32::from_str_radix(fields[1], 16)?);
                let one = f32::from_bits(u32::from_str_radix(fields[2], 16)?);
                writeln!(output, "I {}", lapack::IEEECK(ispec, zero, one))?;
            }
            "xerbla" => {
                output.write_all(&lapack::XERBLA(&bytes(fields[1])?, fields[0].parse()?).stdout)?;
                return Ok(());
            }
            "dptsv" | "dpttrf" | "dpttrs" | "dptts2" => {
                let n = fields[0].parse()?;
                let nrhs = fields[1].parse()?;
                let ldb = fields[2].parse()?;
                let nd: usize = fields[3].parse()?;
                let ne: usize = fields[4].parse()?;
                let nb: usize = fields[5].parse()?;
                let mut values = fields[6..]
                    .iter()
                    .map(|s| {
                        Ok::<_, Box<dyn std::error::Error>>(f64::from_bits(u64::from_str_radix(
                            s, 16,
                        )?))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if values.len() != nd + ne + nb {
                    return Err("storage count mismatch".into());
                }
                let (d, rest) = values.split_at_mut(nd);
                let (e, b) = rest.split_at_mut(ne);
                let result = match op {
                    "dptsv" => lapack::DPTSV(n, nrhs, d, e, b, ldb),
                    "dpttrf" => lapack::DPTTRF(n, d, e),
                    "dpttrs" => lapack::DPTTRS(n, nrhs, d, e, b, ldb),
                    _ => lapack::DPTTS2(n, nrhs, d, e, b, ldb).map(|()| 0),
                };
                match result {
                    Ok(info) => {
                        write!(output, "OK {info} {nd} {ne} {nb}")?;
                        for value in values {
                            write!(output, " {:016X}", value.to_bits())?;
                        }
                        writeln!(output)?;
                    }
                    Err(LapackError::Xerbla { event, .. }) => {
                        output.write_all(&event.stdout)?;
                        return Ok(());
                    }
                    Err(error) => writeln!(output, "SAFE {error}")?,
                }
            }
            _ => return Err("unknown operation".into()),
        }
    }
    Ok(())
}
