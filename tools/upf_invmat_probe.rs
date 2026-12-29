//! Independent-process HEX protocol; production errors remain structured.
use qe_rs::fortran::FArray;
use qe_rs::lapack::LapackError;
use qe_rs::upf::error::{UpfStop, upf_error};
use qe_rs::upf::upf_invmat::{InvmatError, invmat};
use std::io::{self, Read, Write};

fn stop(event: UpfStop) -> Result<(), Box<dyn std::error::Error>> {
    io::stdout().write_all(&event.stdout)?;
    io::stdout().flush()?;
    io::stderr().write_all(b"STOP 1\n")?;
    std::process::exit(1);
}

fn hex_bytes(text: &str, len: usize) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if text.len() != 2 * len {
        return Err("wrong byte length".into());
    }
    (0..len)
        .map(|i| Ok(u8::from_str_radix(&text[2 * i..2 * i + 2], 16)?))
        .collect()
}

fn array(
    words: &str,
    shape: [usize; 2],
    lower: [i32; 2],
) -> Result<FArray<f64, 2>, Box<dyn std::error::Error>> {
    let values = words
        .split_whitespace()
        .map(|word| Ok(f64::from_bits(u64::from_str_radix(word, 16)?)))
        .collect::<Result<Vec<_>, Box<dyn std::error::Error>>>()?;
    Ok(FArray::from_vec(shape, lower, values)?)
}

fn dump(name: &str, a: &FArray<f64, 2>) -> Result<(), Box<dyn std::error::Error>> {
    let s = a.shape();
    let l = a.lower_bounds();
    println!("{name} {} {} {} {}", s[0], s[1], l[0], l[1]);
    print!("DATA");
    for (i, &defined) in a.defined().iter().enumerate() {
        if defined {
            print!(" {:016X}", a.data()[i].to_bits());
        } else {
            print!(" UNDEFINED");
        }
    }
    println!();
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut lines = input.lines();
    let h = lines
        .next()
        .ok_or("missing header")?
        .split_whitespace()
        .map(str::parse::<i32>)
        .collect::<Result<Vec<_>, _>>()?;
    if h.len() != 13 {
        return Err("wrong header length".into());
    }
    let a = array(
        lines.next().ok_or("missing a")?,
        [usize::try_from(h[2])?, usize::try_from(h[3])?],
        [h[4], h[5]],
    )?;
    let mut b = array(
        lines.next().ok_or("missing b")?,
        [usize::try_from(h[6])?, usize::try_from(h[7])?],
        [h[8], h[9]],
    )?;
    let calling = hex_bytes(
        lines.next().ok_or("missing calling bytes")?,
        usize::try_from(h[11])?,
    )?;
    let message = hex_bytes(
        lines.next().ok_or("missing message bytes")?,
        usize::try_from(h[12])?,
    )?;
    match h[0] {
        1 => match invmat(h[1], &a, &mut b) {
            Ok(()) => {
                println!("OK");
                dump("A", &a)?;
                dump("B", &b)?;
            }
            Err(InvmatError::Stop(event)) => return stop(event),
            Err(InvmatError::Lapack(LapackError::Xerbla { event, .. })) => {
                io::stdout().write_all(&event.stdout)?;
            }
            Err(error) => return Err(error.into()),
        },
        2 => match upf_error(&calling, &message, h[10]) {
            Ok(()) => println!("OK"),
            Err(event) => return stop(event),
        },
        _ => return Err("unknown operation".into()),
    }
    Ok(())
}
