//! Separate-process numerical probe; this is not a QE application.
use qe_rs::{cell, constants, diagnostics::InfoMessage};
use std::io::{self, BufRead};

fn hex(text: &str) -> String {
    if text.is_empty() {
        return "-".to_owned();
    }
    text.bytes().map(|byte| format!("{byte:02x}")).collect()
}

fn info(messages: &[InfoMessage]) -> String {
    hex(&messages
        .iter()
        .map(|m| format!("{}:{}", m.routine, m.message))
        .collect::<Vec<_>>()
        .join("\n"))
}

fn main_result() -> Result<(), String> {
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        let words: Vec<_> = line.split_whitespace().collect();
        if words.len() < 2 {
            return Err("Expected operation and ibrav".into());
        }
        let op = words[0];
        let ibrav: i32 = words[1]
            .parse()
            .map_err(|e| format!("Invalid ibrav: {e}"))?;
        let values: Vec<_> = words[2..]
            .iter()
            .map(|word| {
                u64::from_str_radix(word, 16)
                    .map(f64::from_bits)
                    .map_err(|e| e.to_string())
            })
            .collect::<Result<_, _>>()?;
        let expected = match op {
            "gen" => 15,
            "vol" | "at" => 10,
            "identify" => 9,
            "abc" | "toabc" => 6,
            "constants" => 0,
            _ => return Err(format!("Unknown operation: {op}")),
        };
        if values.len() != expected {
            return Err(format!("{op}: expected {expected} values"));
        }
        let vectors =
            |offset| std::array::from_fn(|i| std::array::from_fn(|j| values[offset + i * 3 + j]));
        let mut code = 0;
        let mut error = "-".to_owned();
        let mut messages = "-".to_owned();
        let out: Vec<f64> = match op {
            "gen" => {
                let mut celldm = std::array::from_fn(|i| values[i]);
                let mut a = vectors(6);
                let result = cell::latgen_lib(ibrav, &mut celldm, &mut a);
                code = result.ierr;
                error = hex(result.errormsg);
                messages = info(&result.messages);
                celldm
                    .into_iter()
                    .chain(a.into_iter().flatten())
                    .chain([result.omega])
                    .collect()
            }
            "vol" => {
                let result = cell::volume(values[0], vectors(1));
                messages = info(&result.messages);
                vec![result.omega]
            }
            "at" => {
                let (celldm, diagnostics) = cell::at2celldm(ibrav, values[0], vectors(1));
                messages = info(&diagnostics);
                celldm.to_vec()
            }
            "identify" => {
                code = cell::at2ibrav(vectors(0));
                Vec::new()
            }
            "abc" => match cell::abc2celldm(
                ibrav, values[0], values[1], values[2], values[3], values[4], values[5],
            ) {
                Ok(celldm) => celldm.to_vec(),
                Err(e) => {
                    println!(
                        "ERR {} {}",
                        e.code,
                        hex(&format!("{}:{}", e.routine, e.message))
                    );
                    continue;
                }
            },
            "toabc" => cell::celldm2abc(ibrav, std::array::from_fn(|i| values[i])).to_vec(),
            "constants" => constants::ALL.iter().map(|(_, value)| *value).collect(),
            _ => unreachable!(),
        };
        print!("OK {code} {error} {messages} {}", out.len());
        for value in out {
            print!(" {:016x}", value.to_bits());
        }
        println!();
    }
    Ok(())
}

fn main() {
    if let Err(error) = main_result() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
