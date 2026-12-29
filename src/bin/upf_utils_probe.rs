use qe_rs::upf::upf_utils::*;
use std::io::{self, Read};
fn decode(s: &str) -> Vec<u8> {
    if s == "-" {
        return vec![];
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|x| format!("{x:02X}")).collect()
}
fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    for line in input.lines() {
        let v: Vec<&str> = line.split_whitespace().collect();
        match v[0] {
            "B" => {
                let b: u8 = v[1].parse().unwrap();
                println!(
                    "{} {} {}",
                    lowercase(b),
                    i32::from(isnumeric(b)),
                    spdf_to_l(b)
                );
            }
            "C" => println!("{}", hex(&capital(&decode(v[1])))),
            "M" => {
                let a = decode(v[1]);
                let b = decode(v[2]);
                println!(
                    "{} {}",
                    i32::from(matches(&a, &b)),
                    i32::from(imatches(&a, &b))
                );
            }
            "L" => {
                let l = v[1].parse().unwrap();
                let flag = match v[2] {
                    "-" => None,
                    "0" => Some(false),
                    _ => Some(true),
                };
                println!("{}", l_to_spdf(l, flag));
            }
            "V" => match version_compare(&decode(v[1]), &decode(v[2])) {
                Ok(v) => println!("{}", hex(v.as_bytes())),
                Err(error) => println!("ERROR {error:?}"),
            },
            _ => panic!("unknown operation"),
        }
    }
}
