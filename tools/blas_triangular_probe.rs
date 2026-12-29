//! Validation-only hex protocol. Production BLAS never invokes an oracle.
use qe_rs::blas::matrix::MatrixError;
use qe_rs::blas::triangular::{DTRMM, DTRMV, DTRSM};
use std::io::{self, BufRead, Write};

fn array(line: &str, size: usize) -> Vec<f64> {
    if size == 0 {
        return Vec::new();
    }
    let values: Vec<_> = line
        .split_whitespace()
        .map(|x| f64::from_bits(u64::from_str_radix(x, 16).expect("hex word")))
        .collect();
    assert_eq!(values.len(), size);
    values
}
fn write_array(output: &mut impl Write, label: &str, values: &[f64]) {
    write!(output, "{label}").unwrap();
    for value in values {
        write!(output, " {:016X}", value.to_bits()).unwrap();
    }
    writeln!(output).unwrap();
}
fn main() {
    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    let stdout = io::stdout();
    let mut output = io::BufWriter::new(stdout.lock());
    while let Some(line) = lines.next() {
        let line = line.expect("header");
        if line.trim().is_empty() {
            continue;
        }
        let words: Vec<_> = line.split_whitespace().collect();
        assert_eq!(words.len(), 13);
        let int = |i: usize| words[i].parse::<i32>().expect("integer");
        let byte = |i: usize| u8::try_from(int(i)).expect("byte");
        let (op, side, uplo, trans, diag) = (int(0), byte(1), byte(2), byte(3), byte(4));
        let (m, n, lda, ldb, incx) = (int(5), int(6), int(7), int(8), int(9));
        let alpha = f64::from_bits(u64::from_str_radix(words[10], 16).expect("alpha"));
        let (na, nb) = (int(11) as usize, int(12) as usize);
        let a = array(&lines.next().expect("a").expect("a"), na);
        let mut b = array(&lines.next().expect("b").expect("b"), nb);
        let result = match op {
            1 => DTRMV(uplo, trans, diag, n, &a, lda, &mut b, incx),
            2 => DTRMM(side, uplo, trans, diag, m, n, alpha, &a, lda, &mut b, ldb),
            3 => DTRSM(side, uplo, trans, diag, m, n, alpha, &a, lda, &mut b, ldb),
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
        writeln!(output, "OK {na} {nb}").unwrap();
        write_array(&mut output, "A", &a);
        write_array(&mut output, "B", &b);
    }
}
