//! Integer probe for the shared GNU TYPE_3 random number generator.

#![forbid(unsafe_code)]

#[path = "../src/xc/glibc_random.rs"]
mod glibc_random;

#[cfg(not(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64",
    target_pointer_width = "64"
)))]
compile_error!("This frozen harness profile requires x86_64 Linux GNU LP64");

use std::error::Error;
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

const MAX_INPUT_BYTES: u64 = 16384;
const SEED_COUNT: usize = 99;
const CHECKPOINT_COUNT: usize = 17;
const GLOBAL_COUNT: usize = 7;
const DRAWS: u32 = 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Action {
    Default,
    Srandom,
    Srand,
}

impl Action {
    fn spelling(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Srandom => "srandom",
            Self::Srand => "srand",
        }
    }
}

struct Protocol {
    seeds: Vec<u32>,
    checkpoints: Vec<u32>,
    globals: Vec<(Action, u32)>,
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn decimal(value: &str) -> io::Result<u32> {
    if value.is_empty()
        || (value.len() > 1 && value.starts_with('0'))
        || !value.bytes().all(|byte| byte.is_ascii_digit())
    {
        return Err(invalid("noncanonical decimal field"));
    }
    value.parse().map_err(|_| invalid("u32 field overflow"))
}

fn literal(lines: &mut std::str::SplitTerminator<'_, char>, expected: &str) -> io::Result<()> {
    if lines.next() != Some(expected) {
        return Err(invalid("missing or incorrect protocol line"));
    }
    Ok(())
}

fn field(lines: &mut std::str::SplitTerminator<'_, char>, prefix: &str) -> io::Result<u32> {
    let value = lines
        .next()
        .and_then(|line| line.strip_prefix(prefix))
        .ok_or_else(|| invalid("missing protocol field"))?;
    decimal(value)
}

fn parse(input: &[u8]) -> io::Result<Protocol> {
    if input.len() as u64 > MAX_INPUT_BYTES
        || input.last() != Some(&b'\n')
        || !input
            .iter()
            .all(|byte| *byte == b'\n' || (32..=126).contains(byte))
    {
        return Err(invalid(
            "stdin must be bounded canonical ASCII with final LF",
        ));
    }
    let text = std::str::from_utf8(input).map_err(|_| invalid("stdin is not ASCII"))?;
    let mut lines = text.split_terminator('\n');
    literal(&mut lines, "GLIBC_RANDOM_INTEGER_V1")?;
    literal(&mut lines, "DRAWS 1024")?;
    literal(&mut lines, "SEEDS 99")?;
    let mut seeds = Vec::with_capacity(SEED_COUNT);
    for _ in 0..SEED_COUNT {
        let seed = field(&mut lines, "SEED ")?;
        if seeds.last().is_some_and(|previous| *previous >= seed) {
            return Err(invalid("seeds must be strictly increasing"));
        }
        seeds.push(seed);
    }
    literal(&mut lines, "CHECKPOINTS 17")?;
    let mut checkpoints = Vec::with_capacity(CHECKPOINT_COUNT);
    for _ in 0..CHECKPOINT_COUNT {
        let count = field(&mut lines, "CHECKPOINT ")?;
        if count > DRAWS
            || checkpoints
                .last()
                .is_some_and(|previous| *previous >= count)
        {
            return Err(invalid("invalid checkpoint order or bound"));
        }
        checkpoints.push(count);
    }
    if checkpoints.first() != Some(&0) || checkpoints.last() != Some(&DRAWS) {
        return Err(invalid("checkpoint endpoints must be0 and1024"));
    }
    literal(&mut lines, "GLOBAL_SEGMENTS 7")?;
    let required = [
        (Action::Default, 0),
        (Action::Srandom, 0),
        (Action::Srand, u32::MAX),
        (Action::Srandom, 1),
        (Action::Srand, 2),
        (Action::Srandom, 2147483648),
        (Action::Srand, 0),
    ];
    let mut globals = Vec::with_capacity(GLOBAL_COUNT);
    for expected in required {
        let line = lines
            .next()
            .ok_or_else(|| invalid("missing global segment"))?;
        let body = line
            .strip_prefix("GLOBAL ")
            .ok_or_else(|| invalid("invalid global line"))?;
        let (name, value) = body
            .split_once(' ')
            .ok_or_else(|| invalid("missing global seed"))?;
        let action = match name {
            "default" => Action::Default,
            "srandom" => Action::Srandom,
            "srand" => Action::Srand,
            _ => return Err(invalid("unknown global action")),
        };
        let seed = decimal(value)?;
        if (action, seed) != expected {
            return Err(invalid(
                "global operation order differs from frozen protocol",
            ));
        }
        globals.push((action, seed));
    }
    literal(&mut lines, "END")?;
    if lines.next().is_some() {
        return Err(invalid("trailing input"));
    }
    Ok(Protocol {
        seeds,
        checkpoints,
        globals,
    })
}

fn state(
    out: &mut impl Write,
    case: usize,
    count: u32,
    buf: &glibc_random::random_data,
) -> io::Result<()> {
    let snapshot = buf.snapshot();
    // The owned Rust state's base is index0. Original pointer fields are
    // normalized to indices relative to that base, including end_ptr=31.
    write!(
        out,
        "STATE {case} {count} {} {} 0 {} {} {} {}",
        snapshot.fptr,
        snapshot.rptr,
        snapshot.rand_type,
        snapshot.rand_deg,
        snapshot.rand_sep,
        snapshot.end_ptr
    )?;
    for word in snapshot.state {
        write!(out, " {word}")?;
    }
    writeln!(out)?;
    out.flush()
}

fn run() -> Result<(), Box<dyn Error>> {
    if std::env::args_os().count() != 1 {
        return Err(invalid("no command-line arguments are accepted").into());
    }
    let mut input = Vec::new();
    io::stdin()
        .lock()
        .take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut input)?;
    // Complete protocol validation precedes construction/use of RNG owners.
    let protocol = parse(&input)?;
    eprintln!("META language rust provider included-candidate profile x86_64-linux-gnu-lp64");
    eprintln!(
        "META candidate_sha256 dec231ccab2e41be5722a607cf7a9e2f8558a3b618df655a4b7770aaad74120b"
    );
    eprintln!(
        "META global_descriptor opaque-unobserved reentrant_setup owned-default-then-srandom_r"
    );
    let mut out = BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "BEGIN GLIBC_RANDOM_INTEGER_V1 {SEED_COUNT} {DRAWS} {CHECKPOINT_COUNT} {GLOBAL_COUNT}"
    )?;
    out.flush()?;
    let host = glibc_random::GlibcRandomHost::default();
    for (segment, &(action, seed)) in protocol.globals.iter().enumerate() {
        writeln!(out, "GLOBAL_BEGIN {segment} {} {seed}", action.spelling())?;
        out.flush()?;
        match action {
            Action::Default => {}
            Action::Srandom => glibc_random::srandom(seed, &host),
            Action::Srand => glibc_random::srand(seed, &host),
        }
        // Default performs no seed call; the original seed functions return
        // void. Neither situation is represented by an invented0 status.
        let effect = if action == Action::Default {
            "NONE"
        } else {
            "VOID"
        };
        writeln!(
            out,
            "GLOBAL_ACTION {segment} {} {seed} {effect}",
            action.spelling()
        )?;
        out.flush()?;
        for count in 1..=DRAWS {
            let (api, value) = if count % 2 == 1 {
                ("random", glibc_random::random(&host))
            } else {
                ("rand", i64::from(glibc_random::rand(&host)))
            };
            writeln!(out, "GLOBAL_DRAW {segment} {count} {api} {value}")?;
            out.flush()?;
        }
        writeln!(out, "GLOBAL_END {segment} {DRAWS}")?;
        out.flush()?;
    }
    for (case, &seed) in protocol.seeds.iter().enumerate() {
        writeln!(out, "REENTRANT_BEGIN {case} {seed}")?;
        out.flush()?;
        let mut buf = glibc_random::random_data::default();
        let status = glibc_random::srandom_r(seed, &mut buf);
        writeln!(out, "REENTRANT_SEED {case} {seed} {status}")?;
        out.flush()?;
        if status != 0 {
            return Err(invalid("srandom_r failed in valid TYPE3 case").into());
        }
        state(&mut out, case, 0, &buf)?;
        let mut next_checkpoint = 1;
        for count in 1..=DRAWS {
            let mut result: i32 = 0;
            let status = glibc_random::random_r(&mut buf, &mut result);
            if status != 0 {
                writeln!(out, "ERROR_DRAW {case} {count} {status}")?;
                out.flush()?;
                return Err(invalid("random_r failed in valid TYPE3 case").into());
            }
            writeln!(out, "DRAW {case} {count} {status} {result}")?;
            out.flush()?;
            if protocol.checkpoints.get(next_checkpoint) == Some(&count) {
                state(&mut out, case, count, &buf)?;
                next_checkpoint += 1;
            }
        }
        writeln!(out, "REENTRANT_END {case} {DRAWS} {next_checkpoint}")?;
        out.flush()?;
    }
    writeln!(
        out,
        "END {SEED_COUNT} {DRAWS} {CHECKPOINT_COUNT} {GLOBAL_COUNT} {} {}",
        SEED_COUNT as u32 * DRAWS,
        GLOBAL_COUNT as u32 * DRAWS
    )?;
    out.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("ERROR {error}");
            ExitCode::from(2)
        }
    }
}
