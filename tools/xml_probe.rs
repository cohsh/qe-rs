//! Independent-process probe for the stateful XML port; hexadecimal text is raw bytes.
use qe_rs::fortran::{Complex64, FArray, FChar};
use qe_rs::upf::xmltools::{XmlError, XmlTools, i2c, l2c, r2c, xml_protect};
use std::io::{self, BufRead, Write};
use std::path::Path;
fn decode(text: &str) -> Vec<u8> {
    if text == "_" {
        return vec![];
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}
fn hex(data: &[u8]) -> String {
    if data.is_empty() {
        return "_".into();
    }
    data.iter().map(|v| format!("{v:02x}")).collect()
}
fn array<const R: usize, T: Default + Clone>(shape: [usize; R]) -> FArray<T, R> {
    FArray::uninitialized(shape, [1; R]).unwrap()
}
fn reals<const R: usize>(a: &FArray<f64, R>) -> String {
    a.data()
        .iter()
        .zip(a.defined())
        .map(|(v, d)| {
            if *d {
                format!(" {:016x}", v.to_bits())
            } else {
                " ?".into()
            }
        })
        .collect()
}
fn complex<const R: usize>(a: &FArray<Complex64, R>, mask: &[[bool; 2]]) -> String {
    a.data()
        .iter()
        .zip(mask)
        .map(|(v, d)| {
            let re = if d[0] {
                format!(" {:016x}", v.re.to_bits())
            } else {
                " ?".into()
            };
            let im = if d[1] {
                format!(" {:016x}", v.im.to_bits())
            } else {
                " ?".into()
            };
            re + &im
        })
        .collect()
}

fn execute(x: &mut XmlTools, p: &[&str]) -> Result<String, XmlError> {
    let text = |i: usize| decode(p[i]);
    let n = |i: usize| p[i].parse::<usize>().unwrap();
    let bit = |i: usize| f64::from_bits(u64::from_str_radix(p[i], 16).unwrap());
    let tag = if p.len() > 1 && !matches!(p[0], "I2C" | "L2C" | "R2C") {
        text(1)
    } else {
        vec![]
    };
    let output = match p[0] {
        "OPEN" => {
            let path = String::from_utf8(tag).unwrap();
            format!("{}", i32::from(x.xml_open_file(Path::new(&path)) != -1))
        }
        "CLOSE" => {
            x.xml_closefile()?;
            "0".into()
        }
        "REWIND" => {
            x.rewind()?;
            "0".into()
        }
        "BACKSPACE" => {
            x.backspace()?;
            "0".into()
        }
        "RO" => format!("{}", x.xmlr_opentag(&tag, n(2) != 0)?),
        "RC" => format!(
            "{}",
            x.xmlr_closetag(if p[1] == "_" { None } else { Some(&tag) }, n(2) != 0)?
        ),
        "GC" => format!("0 {}", hex(x.get_c_attr::<80>(&tag).as_bytes())),
        "GI" | "GIN" => format!(
            "0 {}",
            x.get_i_attr_option(&tag)?
                .map_or("?".into(), |v| v.to_string())
        ),
        "GR" | "GRN" => format!(
            "0 {}",
            x.get_r_attr_option(&tag)?
                .map_or("?".into(), |v| format!("{:016x}", v.to_bits()))
        ),
        "GL" | "GLN" => format!(
            "0 {}",
            x.get_l_attr_option(&tag)?
                .map_or("?".into(), |v| i32::from(v).to_string())
        ),
        "SC" => {
            let mut v = FChar::<80>::blank();
            let s = x.readtag_c(&tag, &mut v, n(2) != 0)?;
            format!("{s} {}", hex(v.as_bytes()))
        }
        "SI" | "SIN" => {
            let mut v = None;
            let s = x.readtag_i_option(&tag, &mut v, n(2) != 0)?;
            format!("{s} {}", v.map_or("?".into(), |v| v.to_string()))
        }
        "SR" => {
            let mut v = None;
            let s = x.readtag_r_option(&tag, &mut v, n(2) != 0)?;
            format!(
                "{s} {}",
                v.map_or("?".into(), |v| format!("{:016x}", v.to_bits()))
            )
        }
        "SL" => {
            let mut v = None;
            let s = x.readtag_l_option(&tag, &mut v, n(2) != 0)?;
            format!("{s} {}", v.map_or("?".into(), |v| i32::from(v).to_string()))
        }
        "IV" => {
            let mut a = array([n(2)]);
            let s = x.readtag_iv(&tag, &mut a, true)?;
            format!(
                "{s}{}",
                a.data()
                    .iter()
                    .zip(a.defined())
                    .map(|(v, d)| if *d { format!(" {v}") } else { " ?".into() })
                    .collect::<String>()
            )
        }
        "RV" | "RVU" | "RVN" => {
            let mut a = array([n(2)]);
            let s = x.readtag_rv(&tag, &mut a, true)?;
            format!("{s}{}", reals(&a))
        }
        "RM" => {
            let mut a = array([n(2), n(3)]);
            let s = x.readtag_rm(&tag, &mut a, true)?;
            format!("{s}{}", reals(&a))
        }
        "RT" => {
            let mut a = array([n(2), n(3), n(4)]);
            let s = x.readtag_rt(&tag, &mut a, true)?;
            format!("{s}{}", reals(&a))
        }
        "ZV" | "ZVN" => {
            let mut a = array([n(2)]);
            let s = x.readtag_zv(&tag, &mut a, true)?;
            format!("{s}{}", complex(&a, x.complex_component_defined()))
        }
        "ZM" => {
            let mut a = array([n(2), n(3)]);
            let s = x.readtag_zm(&tag, &mut a, true)?;
            format!("{s}{}", complex(&a, x.complex_component_defined()))
        }
        "ZT" => {
            let mut a = array([n(2), n(3), n(4)]);
            let s = x.readtag_zt(&tag, &mut a, true)?;
            format!("{s}{}", complex(&a, x.complex_component_defined()))
        }
        "AC" => {
            x.add_c_attr(&tag, &text(2));
            "0".into()
        }
        "AI" => {
            x.add_i_attr(&tag, p[2].parse().unwrap());
            "0".into()
        }
        "AL" => {
            x.add_l_attr(&tag, n(2) != 0);
            "0".into()
        }
        "AR" => {
            x.add_r_attr(&tag, bit(2));
            "0".into()
        }
        "AIV" => {
            x.add_iv_attr(
                &tag,
                &p[2..]
                    .iter()
                    .map(|v| v.parse().unwrap())
                    .collect::<Vec<i32>>(),
            );
            "0".into()
        }
        "WO" => format!("{}", x.xmlw_opentag(&tag, true, n(2) != 0)?),
        "WX" => {
            x.xmlw_closetag(if p[1] == "_" { None } else { Some(&tag) }, n(2) != 0)?;
            "0".into()
        }
        "WC" => format!("{}", x.writetag_c(&tag, &text(2), true)?),
        "WI" => format!("{}", x.writetag_i(&tag, p[2].parse().unwrap(), true)?),
        "WL" => format!("{}", x.writetag_l(&tag, n(2) != 0, true)?),
        "WR" => format!("{}", x.writetag_r(&tag, bit(2), true)?),
        "WIV" => {
            let a = FArray::from_vec(
                [p.len() - 2],
                [1],
                p[2..].iter().map(|v| v.parse::<i32>().unwrap()).collect(),
            )
            .unwrap();
            format!("{}", x.writetag_iv(&tag, &a, true)?)
        }
        "WRV" | "WRM" | "WRT" => {
            let v: Vec<f64> = (2..p.len()).map(bit).collect();
            match p[0] {
                "WRV" => format!(
                    "{}",
                    x.writetag_rv(&tag, &FArray::from_vec([v.len()], [1], v).unwrap(), true)?
                ),
                "WRM" => format!(
                    "{}",
                    x.writetag_rm(
                        &tag,
                        &FArray::from_vec([v.len(), 1], [1; 2], v).unwrap(),
                        true
                    )?
                ),
                _ => format!(
                    "{}",
                    x.writetag_rt(
                        &tag,
                        &FArray::from_vec([v.len(), 1, 1], [1; 3], v).unwrap(),
                        true
                    )?
                ),
            }
        }
        "WZV" | "WZM" | "WZT" => {
            let v: Vec<_> = (2..p.len())
                .step_by(2)
                .map(|i| Complex64 {
                    re: bit(i),
                    im: bit(i + 1),
                })
                .collect();
            match p[0] {
                "WZV" => format!(
                    "{}",
                    x.writetag_zv(&tag, &FArray::from_vec([v.len()], [1], v).unwrap(), true)?
                ),
                "WZM" => format!(
                    "{}",
                    x.writetag_zm(
                        &tag,
                        &FArray::from_vec([v.len(), 1], [1; 2], v).unwrap(),
                        true
                    )?
                ),
                _ => format!(
                    "{}",
                    x.writetag_zt(
                        &tag,
                        &FArray::from_vec([v.len(), 1, 1], [1; 3], v).unwrap(),
                        true
                    )?
                ),
            }
        }
        "PROTECT" => format!("0 {}", hex(&xml_protect(&tag))),
        "I2C" => format!("0 {}", hex(&i2c(p[1].parse().unwrap()))),
        "L2C" => format!("0 {}", hex(&l2c(n(1) != 0))),
        "R2C" => format!("0 {}", hex(&r2c(bit(1)))),
        _ => panic!("unknown operation {}", p[0]),
    };
    Ok(output)
}
fn main() {
    let mut x = XmlTools::new();
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let p: Vec<_> = line.split_whitespace().collect();
        if p.is_empty() {
            continue;
        }
        let result = execute(&mut x, &p);
        for message in x.take_message_bytes() {
            io::stdout().write_all(&message).unwrap();
            println!();
        }
        match result {
            Ok(value) => println!("@ {value}"),
            Err(error) => {
                println!("! {error}");
                break;
            }
        }
    }
}
