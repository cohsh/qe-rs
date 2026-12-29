//! Validation entry through the production Rust library.
use qe_rs::math;
use std::io::{self, BufRead};

fn main() {
    for line in io::stdin().lock().lines() {
        let line = line.expect("input read");
        for token in line.split_whitespace() {
            let word = u64::from_str_radix(token, 16).expect("binary64 input word");
            let result = math::erf(f64::from_bits(word));
            println!("{word:016X} {:016X}", result.to_bits());
        }
    }
}
