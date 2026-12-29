//! Validation-only ASCII hex protocol; production routines never invoke an oracle.
use qe_rs::blas::matrix::{DGEMM, DGEMV, DGER, LSAME, MatrixError};
use std::io::{self, BufRead, Write};

fn array(line: &str, size: usize) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    let values: Vec<_> = line
        .split_whitespace()
        .map(|s| f64::from_bits(u64::from_str_radix(s, 16).expect("hex float")))
        .collect();
    assert_eq!(values.len(), size);
    values
}
fn real(word: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(word, 16).expect("hex float"))
}
fn print_array(output: &mut impl Write, name: &str, values: &[f64]) {
    write!(output, "{name}").unwrap();
    for value in values {
        write!(output, " {:016X}", value.to_bits()).unwrap();
    }
    writeln!(output).unwrap();
}
fn main() {
    let shared = std::env::args().skip(1).any(|arg| arg == "--shared");
    let input = io::stdin();
    let mut lines = input.lock().lines();
    let output = io::stdout();
    let mut output = io::BufWriter::new(output.lock());
    while let Some(header) = lines.next() {
        let header = header.expect("header");
        if header.trim().is_empty() {
            continue;
        }
        let t: Vec<_> = header.split_whitespace().collect();
        assert_eq!(t.len(), 16);
        let int = |i: usize| t[i].parse::<i32>().expect("integer");
        let (op, m, n, k, lda, ldb, ldc, incx, incy) = (
            int(0),
            int(1),
            int(2),
            int(3),
            int(4),
            int(5),
            int(6),
            int(7),
            int(8),
        );
        let (ta, tb) = (
            u8::try_from(int(9)).unwrap(),
            u8::try_from(int(10)).unwrap(),
        );
        let (alpha, beta) = (real(t[11]), real(t[12]));
        let (na, nb, nc) = (int(13) as usize, int(14) as usize, int(15) as usize);
        let mut a = array(&lines.next().expect("a").expect("a"), na);
        let mut b = array(&lines.next().expect("b").expect("b"), nb);
        let mut c = array(&lines.next().expect("c").expect("c"), nc);
        let mut code = 0;
        let result = match op {
            1 if shared => qe_rs::blas::matrix::probe_dgemm_shared(
                ta, tb, m, n, k, alpha, &mut a, lda, &mut b, ldb, beta, &mut c, ldc,
            ),
            2 if shared => qe_rs::blas::matrix::probe_dgemv_shared(
                ta, m, n, alpha, &mut a, lda, &mut b, incx, beta, &mut c, incy,
            ),
            1 => DGEMM(ta, tb, m, n, k, alpha, &a, lda, &b, ldb, beta, &mut c, ldc),
            2 => DGEMV(ta, m, n, alpha, &a, lda, &b, incx, beta, &mut c, incy),
            3 => DGER(m, n, alpha, &b, incx, &c, incy, &mut a, lda),
            4 => {
                code = i32::from(LSAME(ta, tb));
                Ok(())
            }
            _ => panic!("operation"),
        };
        match result {
            Ok(()) => {}
            Err(MatrixError::Xerbla { event }) => {
                output.write_all(&event.stdout).unwrap();
                output.flush().unwrap();
                std::process::exit(0);
            }
            Err(error) => {
                writeln!(output, "SAFE {error}").unwrap();
                output.flush().unwrap();
                std::process::exit(2);
            }
        }
        writeln!(output, "OK {code} {na} {nb} {nc}").unwrap();
        print_array(&mut output, "A", &a);
        print_array(&mut output, "B", &b);
        print_array(&mut output, "C", &c);
    }
}
