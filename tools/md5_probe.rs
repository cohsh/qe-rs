//! Separate-process validation protocol for the pure Rust MD5 implementation.
use qe_rs::clib_wrappers::md5_from_file;
use qe_rs::md5::{
    Md5FileError, fatal, get_md5, md5_append, md5_finish, md5_init, md5_process, md5_state_t,
    readFile, xcmalloc,
};
use std::fmt::Write as _;
use std::io::{Read, Seek, Write};

fn hex(bytes: &[u8]) -> String {
    let mut output = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(output, "{byte:02x}").unwrap();
    }
    output
}
fn unhex(word: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    if word == "-" {
        return Ok(Vec::new());
    }
    if word.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    (0..word.len())
        .step_by(2)
        .map(|i| Ok(u8::from_str_radix(&word[i..i + 2], 16)?))
        .collect()
}
fn terminal(error: Md5FileError) -> ! {
    match error {
        Md5FileError::OriginalExit(exit) => {
            std::io::stderr().write_all(&exit.stderr).unwrap();
            std::process::exit(exit.code);
        }
        error => {
            eprintln!("@@SAFE {error}");
            std::process::exit(80);
        }
    }
}
fn file(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    if args.len() != 5 {
        return Err("file protocol expects mode, err, filename hex".into());
    }
    let mode = &args[2];
    let err: i32 = args[3].parse()?;
    let input = unhex(&args[4])?;
    match mode.as_str() {
        "G" | "N" => {
            let result = get_md5((mode == "G").then_some(input.as_slice()), err)
                .unwrap_or_else(|error| terminal(error));
            println!("@@FILE {} {}", result.caller_err, hex(&result.output));
        }
        "W" => {
            let result = md5_from_file(&input).unwrap_or_else(|error| terminal(error));
            println!("@@WRAPPER {}", hex(result.as_bytes()));
        }
        "R" | "Z" => {
            #[cfg(unix)]
            let path = {
                use std::os::unix::ffi::OsStringExt;
                std::ffi::OsString::from_vec(input)
            };
            #[cfg(not(unix))]
            let path = std::ffi::OsString::from(String::from_utf8(input)?);
            let stream = if mode == "R" {
                Some(std::fs::File::open(path)?)
            } else {
                None
            };
            let mut result = readFile(stream).unwrap_or_else(|error| terminal(error));
            println!(
                "@@READ {} {}",
                result.file.stream_position()?,
                hex(&result.data)
            );
        }
        "F" => terminal(Md5FileError::OriginalExit(fatal(&input))),
        "X" => {
            let size: usize = std::str::from_utf8(&input)?.parse()?;
            let data = xcmalloc(size).unwrap_or_else(|error| terminal(error));
            println!("@@ALLOC {}", hex(&data));
        }
        _ => return Err("unknown file protocol mode".into()),
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.get(1).is_some_and(|arg| arg == "file") {
        return file(&args);
    }
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text)?;
    let mut words = text.split_whitespace();
    while let Some(case) = words.next() {
        let case: usize = case.parse()?;
        let count = [
            u32::from_str_radix(words.next().ok_or("count0")?, 16)?,
            u32::from_str_radix(words.next().ok_or("count1")?, 16)?,
        ];
        let mut state = md5_state_t::new();
        state.count = count;
        for value in &mut state.abcd {
            *value = u32::from_str_radix(words.next().ok_or("register")?, 16)?;
        }
        let buf = unhex(words.next().ok_or("buffer")?)?;
        state.buf.copy_from_slice(&buf);
        state.buf_defined.fill(true);
        let operations: usize = words.next().ok_or("operation count")?.parse()?;
        for step in 0..operations {
            let operation = words.next().ok_or("operation")?;
            let mut digest = None;
            match operation {
                "I" => md5_init(&mut state),
                "A" | "P" => {
                    let count: i32 = words.next().ok_or("count")?.parse()?;
                    let offset: usize = words.next().ok_or("alignment offset")?.parse()?;
                    let input = unhex(words.next().ok_or("data")?)?;
                    let mut storage = vec![0xa5; offset];
                    storage.extend_from_slice(&input);
                    if operation == "A" {
                        md5_append(&mut state, &storage[offset..], count)?;
                    } else {
                        let mut block = [0; 64];
                        block.copy_from_slice(&storage[offset..offset + 64]);
                        md5_process(&mut state, &block);
                    }
                }
                "F" => digest = Some(md5_finish(&mut state)?),
                _ => return Err("unknown operation".into()),
            }
            let registers = state
                .count
                .iter()
                .chain(state.abcd.iter())
                .map(|value| format!(" {value:08x}"))
                .collect::<String>();
            println!(
                "@@STATE {case} {step} {operation}{registers} {} {} {}",
                (state.count[0] >> 3) & 63,
                hex(&state.buf),
                digest.as_ref().map_or_else(|| "-".into(), |v| hex(v))
            );
            if state.buf_defined != [true; 64] {
                return Err("seeded buffer became undefined".into());
            }
        }
    }
    Ok(())
}
