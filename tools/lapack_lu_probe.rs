//! Standalone binary64-HEX protocol for the independent LAPACK oracle.
use qe_rs::lapack::{LapackError, lu::*};
use std::io::{self, Read, Write};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut words = input.split_whitespace();
    let mut number = || -> Result<i32, Box<dyn std::error::Error>> {
        Ok(words.next().ok_or("missing header")?.parse()?)
    };
    let op = number()?;
    let m = number()?;
    let n = number()?;
    let lda = number()?;
    let k1 = number()?;
    let k2 = number()?;
    let incx = number()?;
    let cmach = number()?;
    let na = usize::try_from(number()?)?;
    let np = usize::try_from(number()?)?;
    let mut a = Vec::with_capacity(na);
    for _ in 0..na {
        a.push(f64::from_bits(u64::from_str_radix(
            words.next().ok_or("missing array")?,
            16,
        )?));
    }
    let mut piv = Vec::with_capacity(np);
    for _ in 0..np {
        piv.push(words.next().ok_or("missing pivot")?.parse::<i32>()?);
    }
    if words.next().is_some() {
        return Err("trailing input".into());
    }
    let mut scalar = 0.0;
    let result = match op {
        1 => {
            scalar = DLAMCH(u8::try_from(cmach)?);
            Ok(0)
        }
        2 => {
            scalar = DLAMC3(
                *a.first().ok_or("missing a")?,
                *a.get(1).ok_or("missing b")?,
            );
            Ok(0)
        }
        3 => DLASWP(n, &mut a, lda, k1, k2, &piv, incx).map(|()| 0),
        4 => DGETRF2(m, n, &mut a, lda, &mut piv),
        5 => DGETRF(m, n, &mut a, lda, &mut piv),
        _ => return Err("unknown operation".into()),
    };
    let info = match result {
        Ok(info) => info,
        Err(LapackError::Xerbla { event, .. }) => {
            io::stdout().write_all(&event.stdout)?;
            return Ok(());
        }
        Err(error) => return Err(error.into()),
    };
    println!("OK {info}");
    print!("A");
    for v in a {
        print!(" {:016X}", v.to_bits());
    }
    println!();
    print!("P");
    for v in piv {
        print!(" {v}");
    }
    println!();
    println!("V {:016X}", scalar.to_bits());
    Ok(())
}
