//! Finite validation driver: actual production Rust calculations plus a separate
//! source-derived INTEGER shadow stream. The shadow never supplies a value to
//! the actual host, any normal/ensemble calculation, or its input Cell bank.
//! Actual macro-internal per-draw values are unobserved. Actual public scalar
//! returns, witnesses and full provider endpoints are observed separately.

#![forbid(unsafe_code)]

#[cfg(not(all(
    target_os = "linux",
    target_env = "gnu",
    target_arch = "x86_64",
    target_pointer_width = "64"
)))]
compile_error!("This finite validation target requires x86_64 Linux GNU LP64");

use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use qe_rs::xc::beefleg_validation_access::{original_beefmat, original_rng_constants};
use qe_rs::xc::beefun::{
    BeefNormrandDrawOrder, GlibcRandomHost, beefensemble_, beefrandinit_, beefrandinitdef_,
    normrand, unirandex0, unirandinc0,
};
use qe_rs::xc::glibc_random::{GlibcRandomSnapshot, RAND_MAX, rand, random, srand, srandom};

const CELLS: usize = 2048;
const MAX_INPUT: u64 = 1024 * 1024;
const MAX_STDOUT: usize = 16 * 1024 * 1024;
const MAX_STDERR: usize = 4 * 1024 * 1024;
const MAX_DISPATCHES: u64 = 65536;
const MAX_DISPATCH_DRAWS: u64 = 124000;
const MAX_DRAWS: u64 = 10000000;
const MAX_SEEDS: u64 = 1000000;
const MAX_RECORDS: u64 = 11131074;
const INITIAL_SEED: [u32; 4] = [0x51EE_D00D, 0, 0xC0DE_C0DE, 0xF00D_BAAD];

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn require(value: bool, message: &str) -> io::Result<()> {
    if value { Ok(()) } else { Err(invalid(message)) }
}

fn decimal(word: &str) -> io::Result<u64> {
    let value: u64 = word.parse().map_err(|_| invalid("decimal integer"))?;
    require(value.to_string() == word, "canonical decimal integer")?;
    Ok(value)
}

fn hex(word: &str, digits: usize) -> io::Result<u64> {
    require(
        word.len() == digits
            && word
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b)),
        "canonical uppercase raw word",
    )?;
    u64::from_str_radix(word, 16).map_err(|_| invalid("raw integer word"))
}

#[derive(Clone, Copy)]
struct Roles {
    direct: BeefNormrandDrawOrder,
    ensemble: BeefNormrandDrawOrder,
}

fn role(word: &str) -> io::Result<BeefNormrandDrawOrder> {
    match word {
        "radius-then-angle" => Ok(BeefNormrandDrawOrder::RadiusThenAngle),
        "angle-then-radius" => Ok(BeefNormrandDrawOrder::AngleThenRadius),
        _ => Err(invalid("explicit admitted draw role required")),
    }
}

struct Options {
    roles: Roles,
    trace: PathBuf,
}

fn options() -> io::Result<Options> {
    let words: Vec<String> = std::env::args().skip(1).collect();
    require(
        words.len() == 6,
        "--direct-role ROLE --ensemble-role ROLE --trace NEWFILE",
    )?;
    let (mut direct, mut ensemble, mut trace) = (None, None, None);
    for pair in words.chunks_exact(2) {
        match pair[0].as_str() {
            "--direct-role" if direct.is_none() => direct = Some(role(&pair[1])?),
            "--ensemble-role" if ensemble.is_none() => ensemble = Some(role(&pair[1])?),
            "--trace" if trace.is_none() => trace = Some(PathBuf::from(&pair[1])),
            _ => return Err(invalid("duplicate or unknown driver option")),
        }
    }
    Ok(Options {
        roles: Roles {
            direct: direct.ok_or_else(|| invalid("missing direct role"))?,
            ensemble: ensemble.ok_or_else(|| invalid("missing ensemble role"))?,
        },
        trace: trace.ok_or_else(|| invalid("missing trace path"))?,
    })
}

#[derive(Clone, Copy)]
enum DrawKind {
    Random,
    Rand,
    Witness,
    Inc,
    Ex,
    Normal,
}

impl DrawKind {
    fn name(self) -> &'static str {
        match self {
            Self::Random => "RANDOM",
            Self::Rand => "RAND",
            Self::Witness => "WITNESS",
            Self::Inc => "UNIRANDINC0",
            Self::Ex => "UNIRANDEX0",
            Self::Normal => "NORMRAND",
        }
    }
}

struct Ensemble {
    input: usize,
    output: usize,
    bank: [u64; CELLS],
}

enum Operation {
    Draw(DrawKind, usize),
    Seed([u32; 4], usize),
    Default,
    Srandom(u32),
    Srand(u32),
    Ensemble(Box<Ensemble>),
}

struct Command {
    id: u64,
    expected: u64,
    arguments: String,
    operation: Operation,
}

impl Command {
    fn name(&self) -> &'static str {
        match self.operation {
            Operation::Draw(kind, _) => kind.name(),
            Operation::Seed(_, _) => "BEEF_SEED",
            Operation::Default => "BEEF_DEFAULT",
            Operation::Srandom(_) => "SRANDOM",
            Operation::Srand(_) => "SRAND",
            Operation::Ensemble(_) => "ENSEMBLE",
        }
    }
}

struct History {
    id: u64,
    expected: u64,
    commands: Vec<Command>,
}

fn fields(line: &str) -> io::Result<Vec<&str>> {
    let words: Vec<&str> = line.split(' ').collect();
    require(
        words.iter().all(|word| !word.is_empty()),
        "single spaces and nonempty lines",
    )?;
    Ok(words)
}

fn parse(raw: &[u8]) -> io::Result<History> {
    require(
        raw.last() == Some(&b'\n') && raw.iter().all(|b| *b == b'\n' || (b' '..=b'~').contains(b)),
        "canonical ASCII input ending LF",
    )?;
    let text = std::str::from_utf8(raw).map_err(|_| invalid("ASCII input"))?;
    let mut lines = text.lines();
    require(
        lines.next() == Some("BEEFUN_RNG_CASES_V1"),
        "input protocol",
    )?;
    let header = fields(lines.next().ok_or_else(|| invalid("missing HISTORY"))?)?;
    require(header.len() == 4 && header[0] == "HISTORY", "HISTORY frame")?;
    let id = decimal(header[1])?;
    let count = decimal(header[2])?;
    let expected = decimal(header[3])?;
    require(
        id < 62 && (1..=MAX_DISPATCHES).contains(&count) && expected <= MAX_DRAWS,
        "bounded frozen history",
    )?;
    // This upper bound is checked before constructing either provider or
    // dispatching any calculation. Actual output has its own write bound too.
    require(
        count
            .checked_mul(100000)
            .is_some_and(|n| n <= MAX_STDOUT as u64),
        "stdout preflight bound",
    )?;
    let mut commands = Vec::new();
    let mut total = 0_u64;
    for dispatch in 0..count {
        let row = fields(lines.next().ok_or_else(|| invalid("missing CMD"))?)?;
        require(
            row.len() >= 4 && row[0] == "CMD" && decimal(row[1])? == dispatch,
            "sequential CMD frame",
        )?;
        let declared = decimal(row[3])?;
        let mut source_count = 0_u64;
        let operation = match row[2] {
            "RANDOM" | "RAND" | "WITNESS" | "UNIRANDINC0" | "UNIRANDEX0" | "NORMRAND" => {
                require(row.len() == 5, "direct draw arguments")?;
                let n = decimal(row[4])?;
                require((1..=1024).contains(&n), "direct draw bound")?;
                let kind = match row[2] {
                    "RANDOM" => DrawKind::Random,
                    "RAND" => DrawKind::Rand,
                    "WITNESS" => DrawKind::Witness,
                    "UNIRANDINC0" => DrawKind::Inc,
                    "UNIRANDEX0" => DrawKind::Ex,
                    _ => DrawKind::Normal,
                };
                source_count = n * if matches!(kind, DrawKind::Normal) {
                    2
                } else {
                    1
                };
                Operation::Draw(kind, n as usize)
            }
            "BEEF_SEED" => {
                require(
                    row.len() == 10 && row[4] == "4" && row[5] == "1",
                    "four-word unsigned seed bank/index1",
                )?;
                let mut bank = [0_u32; 4];
                for (cell, word) in bank.iter_mut().zip(&row[6..]) {
                    *cell = hex(word, 8)? as u32;
                }
                Operation::Seed(bank, 1)
            }
            "BEEF_DEFAULT" => {
                require(row.len() == 4, "default seed takes no arguments")?;
                Operation::Default
            }
            "SRANDOM" | "SRAND" => {
                require(row.len() == 5, "external unsigned seed argument")?;
                let seed = hex(row[4], 8)? as u32;
                if row[2] == "SRANDOM" {
                    Operation::Srandom(seed)
                } else {
                    Operation::Srand(seed)
                }
            }
            "ENSEMBLE" => {
                require(
                    row.len() == 9
                        && decimal(row[4])? < 50
                        && matches!(row[5], "Ry" | "Ha")
                        && matches!(row[6], "ordinary" | "ieee-stress"),
                    "ensemble identity/unit/class framing",
                )?;
                let input = decimal(row[7])?;
                let output = decimal(row[8])?;
                require(
                    input <= (CELLS - 32) as u64 && output <= (CELLS - 2000) as u64,
                    "complete legal ensemble extents",
                )?;
                let data = fields(
                    lines
                        .next()
                        .ok_or_else(|| invalid("missing complete BANK"))?,
                )?;
                require(
                    data.len() == CELLS + 2 && data[0] == "BANK" && data[1] == "2048",
                    "fully initialized BANK2048",
                )?;
                let mut bank = [0_u64; CELLS];
                for (cell, word) in bank.iter_mut().zip(&data[2..]) {
                    *cell = hex(word, 16)?;
                }
                source_count = MAX_DISPATCH_DRAWS;
                Operation::Ensemble(Box::new(Ensemble {
                    input: input as usize,
                    output: output as usize,
                    bank,
                }))
            }
            _ => return Err(invalid("unknown opcode")),
        };
        require(
            declared == source_count && declared <= MAX_DISPATCH_DRAWS,
            "declared/source draw count",
        )?;
        total = total
            .checked_add(declared)
            .ok_or_else(|| invalid("draw count overflow"))?;
        require(total <= MAX_DRAWS, "history public draw ceiling")?;
        commands.push(Command {
            id: dispatch,
            expected: declared,
            arguments: if row.len() == 4 {
                "-".to_owned()
            } else {
                row[4..].join(" ")
            },
            operation,
        });
    }
    require(
        lines.next() == Some(format!("END {id}").as_str())
            && lines.next().is_none()
            && total == expected,
        "complete END and exact total",
    )?;
    Ok(History {
        id,
        expected,
        commands,
    })
}

struct Bounded<W> {
    inner: W,
    written: usize,
    maximum: usize,
}

impl<W: Write> Write for Bounded<W> {
    fn write(&mut self, raw: &[u8]) -> io::Result<usize> {
        require(
            raw.len() <= self.maximum.saturating_sub(self.written),
            "output byte ceiling",
        )?;
        let n = self.inner.write(raw)?;
        self.written += n;
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct ShadowTrace {
    writer: BufWriter<File>,
    path: PathBuf,
    device: u64,
    inode: u64,
    owner: u32,
    draws: u64,
    seeds: u64,
    records: u64,
    completed: u64,
    active: Option<(u64, u64)>,
    broken: bool,
    finished: bool,
}

impl ShadowTrace {
    fn open(path: &Path) -> io::Result<Self> {
        require(path.is_absolute(), "absolute new trace path")?;
        let parent = path.parent().ok_or_else(|| invalid("trace parent"))?;
        require(
            fs::canonicalize(parent)? == parent
                && fs::metadata(parent)?.permissions().mode() & 0o7777 == 0o700,
            "canonical private trace parent",
        )?;
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)?;
        let metadata = file.metadata()?;
        require(
            metadata.is_file()
                && metadata.nlink() == 1
                && metadata.permissions().mode() & 0o7777 == 0o600
                && metadata.uid() == fs::metadata(parent)?.uid(),
            "new regular private trace file",
        )?;
        let mut result = Self {
            writer: BufWriter::with_capacity(4096, file),
            path: path.to_owned(),
            device: metadata.dev(),
            inode: metadata.ino(),
            owner: metadata.uid(),
            draws: 0,
            seeds: 0,
            records: 0,
            completed: 0,
            active: None,
            broken: false,
            finished: false,
        };
        let mut header = [0_u8; 64];
        header[..8].copy_from_slice(b"BFRNGT01");
        for (offset, value) in [
            (8, 1),
            (12, 64),
            (16, 24),
            (20, MAX_DISPATCHES as u32),
            (40, RAND_MAX as u32),
            (44, 32),
            (48, 64),
            (52, 32),
            (56, MAX_SEEDS as u32),
            (60, MAX_RECORDS as u32),
        ] {
            header[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        for (offset, value) in [(24, MAX_DISPATCH_DRAWS), (32, MAX_DRAWS)] {
            header[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        result.writer.write_all(&header)?;
        result.writer.flush()?;
        result.identity()?;
        Ok(result)
    }

    fn identity(&self) -> io::Result<()> {
        let metadata = self.writer.get_ref().metadata()?;
        let named = fs::symlink_metadata(&self.path)?;
        for value in [&metadata, &named] {
            require(
                value.is_file()
                    && value.dev() == self.device
                    && value.ino() == self.inode
                    && value.uid() == self.owner
                    && value.nlink() == 1
                    && value.permissions().mode() & 0o7777 == 0o600
                    && value.len() == 64 + 24 * self.records,
                "trace regular/dev/inode/owner/mode/link/length identity",
            )?;
        }
        Ok(())
    }

    fn emit(&mut self, kind: u8, flags: u8, value: u32, dispatch: u64) -> io::Result<()> {
        require(
            !self.broken && !self.finished && self.records < MAX_RECORDS,
            "trace record state/ceiling",
        )?;
        let mut frame = [0_u8; 24];
        frame[0] = kind;
        frame[1] = flags;
        frame[4..8].copy_from_slice(&value.to_le_bytes());
        frame[8..16].copy_from_slice(&self.draws.to_le_bytes());
        frame[16..24].copy_from_slice(&dispatch.to_le_bytes());
        if let Err(error) = self.writer.write_all(&frame) {
            self.broken = true;
            return Err(error);
        }
        self.records += 1;
        Ok(())
    }

    fn begin(&mut self, id: u64) -> io::Result<()> {
        require(
            self.active.is_none() && id == self.completed && id < MAX_DISPATCHES,
            "sequential nonoverlapping shadow dispatch",
        )?;
        self.active = Some((id, self.draws));
        self.emit(5, 0, 0, id)
    }

    fn draw(&mut self, kind: u8, value: u32) -> io::Result<()> {
        let (id, start) = self
            .active
            .ok_or_else(|| invalid("draw outside shadow dispatch"))?;
        require(
            matches!(kind, 1 | 2)
                && value <= RAND_MAX as u32
                && self.draws < MAX_DRAWS
                && self.draws - start < MAX_DISPATCH_DRAWS,
            "shadow public event/value ceilings",
        )?;
        self.draws += 1;
        self.emit(kind, 0, value, id)
    }

    fn seed(&mut self, kind: u8, value: u32) -> io::Result<()> {
        let (id, _) = self
            .active
            .ok_or_else(|| invalid("seed outside shadow dispatch"))?;
        require(
            matches!(kind, 3 | 4) && self.seeds < MAX_SEEDS,
            "shadow seed ceiling",
        )?;
        self.seeds += 1;
        self.emit(kind, 0, value, id)
    }

    fn end(&mut self, expected: u64) -> io::Result<()> {
        let (id, start) = self
            .active
            .ok_or_else(|| invalid("missing active shadow dispatch"))?;
        require(
            expected <= MAX_DISPATCH_DRAWS && self.draws - start == expected,
            "shadow actual generated count versus declared count",
        )?;
        self.emit(6, 0, expected as u32, id)?;
        self.completed += 1;
        self.active = None;
        self.writer.flush()?;
        self.identity()
    }

    fn finish(&mut self, successful: bool) -> io::Result<()> {
        require(!self.finished, "trace finished once")?;
        let healthy = successful && !self.broken && self.active.is_none() && self.completed > 0;
        let mut first = None;
        if !self.broken {
            if !healthy {
                // Generic Rust validation-error code1, not an observed C errno.
                if let Err(error) = self.emit(8, 1, 1, self.active.map_or(u64::MAX, |v| v.0)) {
                    first = Some(error);
                }
            }
            if let Err(error) = self.emit(7, u8::from(!healthy), self.completed as u32, u64::MAX) {
                first.get_or_insert(error);
            }
        }
        if let Err(error) = self.writer.flush() {
            first.get_or_insert(error);
        }
        if let Err(error) = self.writer.get_ref().sync_all() {
            first.get_or_insert(error);
        }
        if let Err(error) = self.identity() {
            first.get_or_insert(error);
        }
        self.finished = true;
        if let Some(error) = first {
            return Err(error);
        }
        require(healthy, "partial/failed shadow trace is invalid")
        // Safe std File drop cannot observe close errors. This is explicitly
        // weaker than the C recorder's checked close and never claimed equal.
    }
}

enum Outcome {
    Void,
    Integer(Vec<u64>),
    F64(Vec<u64>),
}

fn checked_provider(value: i64) -> io::Result<u32> {
    require(
        (0..=i64::from(RAND_MAX)).contains(&value),
        "actual provider integer range",
    )?;
    Ok(value as u32)
}

fn actual(
    command: &Command,
    host: &GlibcRandomHost,
    bank: &[Cell<f64>; CELLS],
    seed: &[Cell<u32>; 4],
    roles: Roles,
) -> io::Result<Outcome> {
    match &command.operation {
        Operation::Seed(_, index) => {
            beefrandinit_(host, Some(&seed[*index])).map_err(|e| invalid(e.to_string()))?;
            Ok(Outcome::Void)
        }
        Operation::Default => {
            beefrandinitdef_(host);
            Ok(Outcome::Void)
        }
        Operation::Srandom(value) => {
            srandom(*value, host);
            Ok(Outcome::Void)
        }
        Operation::Srand(value) => {
            srand(*value, host);
            Ok(Outcome::Void)
        }
        Operation::Ensemble(value) => {
            // Both slices point into the SAME live Cell bank. The production
            // function performs its own reached per-sample rereads.
            beefensemble_(
                host,
                roles.ensemble,
                Some(&bank[value.input..value.input + 32]),
                Some(&bank[value.output..value.output + 2000]),
            )
            .map_err(|e| invalid(e.to_string()))?;
            Ok(Outcome::Void)
        }
        Operation::Draw(kind, count) => {
            let mut values = Vec::with_capacity(*count);
            for _ in 0..*count {
                values.push(match kind {
                    DrawKind::Random | DrawKind::Witness => {
                        u64::from(checked_provider(random(host))?)
                    }
                    DrawKind::Rand => u64::from(checked_provider(i64::from(rand(host)))?),
                    DrawKind::Inc => unirandinc0(host).to_bits(),
                    DrawKind::Ex => unirandex0(host).to_bits(),
                    DrawKind::Normal => normrand(host, roles.direct).to_bits(),
                });
            }
            if matches!(kind, DrawKind::Random | DrawKind::Rand | DrawKind::Witness) {
                Ok(Outcome::Integer(values))
            } else {
                Ok(Outcome::F64(values))
            }
        }
    }
}

fn shadow(
    command: &Command,
    host: &GlibcRandomHost,
    trace: &mut ShadowTrace,
) -> io::Result<Vec<u64>> {
    match &command.operation {
        Operation::Seed(words, index) => {
            srandom(words[*index], host);
            trace.seed(3, words[*index])?;
        }
        Operation::Default => {
            srandom(1, host);
            trace.seed(3, 1)?;
        }
        Operation::Srandom(value) => {
            srandom(*value, host);
            trace.seed(3, *value)?;
        }
        Operation::Srand(value) => {
            srand(*value, host);
            trace.seed(4, *value)?;
        }
        Operation::Draw(kind, count)
            if matches!(kind, DrawKind::Random | DrawKind::Rand | DrawKind::Witness) =>
        {
            let mut values = Vec::with_capacity(*count);
            for _ in 0..*count {
                let value = checked_provider(if matches!(kind, DrawKind::Rand) {
                    i64::from(rand(host))
                } else {
                    random(host)
                })?;
                trace.draw(if matches!(kind, DrawKind::Rand) { 2 } else { 1 }, value)?;
                values.push(u64::from(value));
            }
            return Ok(values);
        }
        Operation::Draw(_, _) | Operation::Ensemble(_) => {
            // This is source-derived consumption replay, NOT observation of
            // actual macro-internal draws and NOT a second FP implementation.
            for _ in 0..command.expected {
                let value = checked_provider(random(host))?;
                trace.draw(1, value)?;
            }
        }
    }
    Ok(Vec::new())
}

fn bank_line(
    out: &mut impl Write,
    label: &str,
    id: u64,
    bank: &[Cell<f64>; CELLS],
) -> io::Result<()> {
    write!(out, "{label} {id} 2048")?;
    for value in bank {
        write!(out, " {:016X}", value.get().to_bits())?;
    }
    writeln!(out)
}

fn seed_line(out: &mut impl Write, label: &str, id: u64, seed: &[Cell<u32>; 4]) -> io::Result<()> {
    write!(out, "{label} {id} 4")?;
    for value in seed {
        write!(out, " {:08X}", value.get())?;
    }
    writeln!(out)
}

fn state_line(
    out: &mut impl Write,
    id: u64,
    phase: &str,
    owner: &str,
    state: &GlibcRandomSnapshot,
) -> io::Result<()> {
    write!(
        out,
        "RUST_STATE {id} {phase} {owner} {} {} {} {} {} {} 31",
        state.rand_type, state.rand_deg, state.rand_sep, state.end_ptr, state.fptr, state.rptr
    )?;
    for value in state.state {
        write!(out, " {:08X}", value as u32)?;
    }
    writeln!(out)
}

fn states(
    out: &mut impl Write,
    id: u64,
    phase: &str,
    actual_host: &GlibcRandomHost,
    shadow_host: &GlibcRandomHost,
) -> io::Result<()> {
    let actual = actual_host.snapshot();
    let shadow = shadow_host.snapshot();
    state_line(out, id, phase, "ACTUAL", &actual)?;
    state_line(out, id, phase, "SHADOW_SOURCE_DERIVED", &shadow)?;
    require(
        actual == shadow,
        "actual/shadow full provider endpoint mismatch",
    )
}

fn outcome_line(out: &mut impl Write, id: u64, value: &Outcome) -> io::Result<()> {
    match value {
        Outcome::Void => writeln!(out, "RESULT {id} VOID"),
        Outcome::Integer(words) | Outcome::F64(words) => {
            let kind = if matches!(value, Outcome::Integer(_)) {
                "INTEGER"
            } else {
                "F64"
            };
            write!(out, "RESULT {id} {kind} {}", words.len())?;
            for word in words {
                write!(out, " {word:016X}")?;
            }
            writeln!(out)
        }
    }
}

fn compiled_metadata(err: &mut impl Write) -> io::Result<()> {
    // Borrow the actual constant storage. No copied coefficient literals,
    // sampler, arithmetic calibration or primitive-DAG equivalence claim.
    let table = original_beefmat();
    require(table.len() == 961, "actual compiled BEEF table extent")?;
    write!(err, "TABLE_COMPILED_BINARY64 961")?;
    for value in table {
        write!(err, " {:016X}", value.to_bits())?;
    }
    writeln!(err)?;
    let (pi, rand_max) = original_rng_constants();
    writeln!(
        err,
        "RNG_COMPILED_CONSTANTS M_PI {:016X} RAND_MAX {rand_max}",
        pi.to_bits()
    )?;
    err.flush()
}

fn dispatch(
    history: &History,
    roles: Roles,
    trace: &mut ShadowTrace,
    out: &mut impl Write,
    err: &mut impl Write,
) -> io::Result<()> {
    // One owner for all actual operations in this fresh history. The second
    // owner is ONLY the explicitly labelled validation shadow, never BEEF's
    // private provider and never used to supply actual inputs/results.
    let host = GlibcRandomHost::default();
    let shadow_host = GlibcRandomHost::default();
    let bank: [Cell<f64>; CELLS] = std::array::from_fn(|_| Cell::new(f64::from_bits(0)));
    let seed: [Cell<u32>; 4] = INITIAL_SEED.map(Cell::new);
    writeln!(
        out,
        "BEGIN BEEFUN_RNG_RESULTS_V1 {} {} {}",
        history.id,
        history.commands.len(),
        history.expected
    )?;
    writeln!(out, "SOURCE_CORE_STATIC 0 -1")?;
    writeln!(
        err,
        "PROFILE BEEFUN_RNG_RESULTS_V1 language=Rust pointer_bits=64 int_profile=32 long_profile=64 RAND_MAX={RAND_MAX} direct_role={:?} ensemble_role={:?} FP_controls=unobserved fresh_default_startup_assumption=1",
        roles.direct, roles.ensemble
    )?;
    writeln!(
        err,
        "TRACE_PROVENANCE source_derived_shadow_canonical_provider actual_macro_per_draw_observation=0 actual_full_endpoints=1 actual_public_scalar_witnesses=1 wire=BFRNGT01 close_status=unobserved_std_drop"
    )?;
    for command in &history.commands {
        match &command.operation {
            Operation::Seed(words, _) => {
                for (cell, value) in seed.iter().zip(words) {
                    cell.set(*value);
                }
            }
            Operation::Ensemble(value) => {
                for (cell, word) in bank.iter().zip(&value.bank) {
                    cell.set(f64::from_bits(*word));
                }
            }
            _ => {}
        }
        let before_bank: Vec<u64> = bank.iter().map(|cell| cell.get().to_bits()).collect();
        let before_seed = seed.each_ref().map(Cell::get);
        states(err, command.id, "BEFORE", &host, &shadow_host)?;
        writeln!(
            out,
            "CMD_BEGIN {} {} {}",
            command.id,
            command.name(),
            command.expected
        )?;
        writeln!(out, "ARGS {} {}", command.id, command.arguments)?;
        seed_line(out, "SEED_BEFORE", command.id, &seed)?;
        bank_line(out, "BANK_BEFORE", command.id, &bank)?;
        let start = trace.draws;
        trace.begin(command.id)?;
        let result = actual(command, &host, &bank, &seed, roles);
        match &result {
            Ok(value) => outcome_line(out, command.id, value)?,
            Err(error) => writeln!(out, "RESULT {} ERROR {error}", command.id)?,
        }
        // Keep actual partial storage even if the safe production API fails.
        bank_line(out, "BANK_AFTER", command.id, &bank)?;
        seed_line(out, "SEED_AFTER", command.id, &seed)?;
        if result.is_err() {
            state_line(err, command.id, "AFTER_FAILURE", "ACTUAL", &host.snapshot())?;
            state_line(
                err,
                command.id,
                "AFTER_FAILURE",
                "SHADOW_SOURCE_DERIVED_UNADVANCED",
                &shadow_host.snapshot(),
            )?;
        }
        let result = result?;
        let integers = shadow(command, &shadow_host, trace)?;
        states(err, command.id, "AFTER", &host, &shadow_host)?;
        if let Outcome::Integer(words) = &result {
            require(
                *words == integers,
                "actual public scalar returns versus source-derived shadow",
            )?;
        }
        require(
            seed.each_ref().map(Cell::get) == before_seed,
            "caller seed/input canary mutation",
        )?;
        for (index, before) in before_bank.iter().enumerate() {
            let writable = match &command.operation {
                Operation::Ensemble(value) => (value.output..value.output + 2000).contains(&index),
                _ => false,
            };
            if !writable {
                require(
                    bank[index].get().to_bits() == *before,
                    "untouched double-bank mutation",
                )?;
            }
        }
        trace.end(command.expected)?;
        writeln!(
            out,
            "EXPECTED_COUNTS {} {} {} {}",
            command.id, command.expected, start, trace.draws
        )?;
        writeln!(out, "CMD_END {}", command.id)?;
    }
    require(
        trace.completed == history.commands.len() as u64 && trace.draws == history.expected,
        "complete shadow history counts",
    )?;
    out.flush()?;
    err.flush()
}

fn run() -> io::Result<()> {
    let options = options()?;
    let mut input = Vec::new();
    io::stdin().take(MAX_INPUT + 1).read_to_end(&mut input)?;
    require(input.len() as u64 <= MAX_INPUT, "bounded stdin")?;
    // Entire history, shapes, pointers and integer source counts preflight
    // before trace creation, provider construction or any RNG/FP dispatch.
    let history = parse(&input)?;
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut out = Bounded {
        inner: BufWriter::with_capacity(65536, stdout.lock()),
        written: 0,
        maximum: MAX_STDOUT,
    };
    let mut err = Bounded {
        inner: BufWriter::with_capacity(16384, stderr.lock()),
        written: 0,
        maximum: MAX_STDERR,
    };
    compiled_metadata(&mut err)?;
    let mut trace = ShadowTrace::open(&options.trace)?;
    let result = dispatch(&history, options.roles, &mut trace, &mut out, &mut err);
    // Always attempt cleanup. A successful END is emitted only after all known
    // dispatch/output/state/count/trace flush/sync/identity failures are absent.
    let cleanup = trace.finish(result.is_ok());
    if let Err(error) = &cleanup {
        let _ = writeln!(err, "TRACE_FINISH_ERROR {error}");
    }
    if let Err(error) = &result {
        let _ = writeln!(err, "DISPATCH_ERROR {error}");
    }
    let output_flush = out.flush();
    let error_flush = err.flush();
    result?;
    cleanup?;
    output_flush?;
    error_flush?;
    writeln!(
        out,
        "END {} {} {} ERRORS 0",
        history.id,
        history.commands.len(),
        history.expected
    )?;
    out.flush()
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            let _ = writeln!(io::stderr(), "ERROR {error}");
            ExitCode::FAILURE
        }
    }
}
