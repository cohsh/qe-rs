//! Separate-process validation entry; production code never runs the oracle.
use qe_rs::lapack::{LapackError, inverse, lu};
use std::io::{self, BufRead, Write};

fn values(line: &str, count: usize) -> Vec<f64> {
    let values: Vec<_> = line
        .split_whitespace()
        .map(|v| f64::from_bits(u64::from_str_radix(v, 16).expect("binary64")))
        .collect();
    assert_eq!(values.len(), count);
    values
}
fn output(name: &str, values: &[f64]) {
    print!("{name}");
    for v in values {
        print!(" {:016X}", v.to_bits());
    }
    println!();
}
fn main() {
    let mut lines = io::stdin().lock().lines();
    while let Some(line) = lines.next() {
        let line = line.expect("header");
        if line.trim().is_empty() {
            continue;
        }
        let h: Vec<i32> = line
            .split_whitespace()
            .map(|s| s.parse().expect("header integer"))
            .collect();
        assert_eq!(h.len(), 9);
        let (op, n, lda, uplo, diag, lwork, na, nw, np) = (
            h[0],
            h[1],
            h[2],
            h[3],
            h[4],
            h[5],
            h[6] as usize,
            h[7] as usize,
            h[8] as usize,
        );
        let mut a = values(&lines.next().expect("a record").expect("a"), na);
        let mut work = values(&lines.next().expect("work record").expect("work"), nw);
        let mut ipiv: Vec<i32> = lines
            .next()
            .expect("pivot record")
            .expect("pivot")
            .split_whitespace()
            .map(|s| s.parse().expect("pivot integer"))
            .collect();
        assert_eq!(ipiv.len(), np);
        let result = match op {
            1 => inverse::DTRTI2(uplo as u8, diag as u8, n, &mut a, lda),
            2 => inverse::DTRTRI(uplo as u8, diag as u8, n, &mut a, lda),
            3 => inverse::DGETRI(n, &mut a, lda, &ipiv, &mut work, lwork),
            4 => lu::DGETRF(n, n, &mut a, lda, &mut ipiv).and_then(|info| {
                if info == 0 {
                    inverse::DGETRI(n, &mut a, lda, &ipiv, &mut work, lwork)
                } else {
                    Ok(info)
                }
            }),
            _ => panic!("operation"),
        };
        match result {
            Ok(info) => {
                println!("OK {info} {na} {nw} {np}");
                output("A", &a);
                output("W", &work);
                print!("P");
                for p in ipiv {
                    print!(" {p}");
                }
                println!();
            }
            Err(LapackError::Xerbla { event, .. }) => {
                io::stdout()
                    .write_all(&event.stdout)
                    .expect("XERBLA stdout");
                return;
            }
            Err(error) => {
                eprintln!("SAFE_ERROR {error:?}");
                std::process::exit(2);
            }
        }
    }
}
