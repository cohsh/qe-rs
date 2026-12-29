//! Standalone rustc probe: uses the unchanged production module files.
#![allow(dead_code, unused_imports)]
#[path = "../src/fortran/mod.rs"]
mod fortran;
use fortran::list_read::{ListValue, RecordFile};
use std::io::{self, BufRead, Write};

fn main() {
    let mut output = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let fields: Vec<_> = line.split_whitespace().collect();
        let mode = fields[0].parse::<u8>().unwrap();
        let kind = fields[1].parse::<u8>().unwrap();
        let n = fields[2].parse::<usize>().unwrap();
        let nbyte = fields[3].parse::<usize>().unwrap();
        let mut data: Vec<_> = (0..nbyte)
            .map(|i| u8::from_str_radix(&fields[4][2 * i..2 * i + 2], 16).unwrap())
            .collect();
        if mode == 0 {
            data.resize(80, b' ');
        } else if mode == 1 {
            data.push(b'\n');
        }
        let mut file = if mode == 0 {
            RecordFile::from_internal_bytes(&data)
        } else {
            RecordFile::from_bytes(&data)
        };
        let mut values: Vec<_> = (0..n)
            .map(|i| match kind {
                0 => ListValue::Integer(Some(-777)),
                1 => ListValue::Real(Some(17.25)),
                _ => ListValue::Logical(Some(i % 2 == 1)),
            })
            .collect();
        let result = file.read_values(&mut values);
        write!(output, "{}", result.iostat).unwrap();
        if result.iostat != 0 {
            assert!(values.iter().all(|v| matches!(
                v,
                ListValue::Integer(None) | ListValue::Real(None) | ListValue::Logical(None)
            )));
            writeln!(output, " UNDEFINED").unwrap();
            continue;
        }
        for value in values {
            match value {
                ListValue::Integer(Some(v)) => write!(output, " I{v}").unwrap(),
                ListValue::Real(Some(v)) => write!(output, " R{:016X}", v.to_bits()).unwrap(),
                ListValue::Logical(Some(v)) => write!(output, " L{}", u8::from(v)).unwrap(),
                _ => panic!("seeded destination unexpectedly undefined after successful READ"),
            }
        }
        writeln!(output).unwrap();
    }
}
