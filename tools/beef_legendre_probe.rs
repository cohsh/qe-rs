// SPDX-License-Identifier: GPL-2.0-or-later
//! Validation-only caller for actual production BEEF Legendre helpers.
//! No coefficient, recurrence, dot-product or square formula is copied here.
//! All extra names/protocol/safety checks belong to the measurement adapter.
//! Private N-macro final results use the actual Ln/LdLn body; full arrays use
//! the existing macro access. Additional array tails are not observed (TAIL0).
use qe_rs::xc::beefleg_validation_access::{
    BeefLegendreProbeAccess, BeefLegendreProbeError, call_LdLn, call_LdLnACC, call_Ln,
    call_calcleg, call_calclegdleg, call_ddot1, call_sq, original_beefmat,
    original_integer_metadata, original_mi, original_real_metadata, original_string_metadata,
};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::error::Error;
use std::io::{self, BufRead, Write};

type AnyResult<T> = Result<T, Box<dyn Error>>;
const MAX_CALLS: usize = 100_000;
const MAX_POOLS: usize = 1024;
const MAX_POOL_EXTENT: usize = 4100;
const MAX_TOTAL_POOL_WORDS: usize = 1_048_576;
const MAX_BANKS: usize = 16;
const MAX_CELLS: usize = 3;
const MAX_LINE: usize = 70_016;

enum Storage {
    Raw(Vec<f64>),
    Original(&'static [f64]),
}

struct Pool {
    id: String,
    symbol: String,
    storage: Storage,
}

impl Pool {
    fn values(&self) -> &[f64] {
        match &self.storage {
            Storage::Raw(values) => values,
            Storage::Original(values) => values,
        }
    }

    fn origin(&self) -> &'static str {
        match &self.storage {
            Storage::Raw(_) => "RAW",
            Storage::Original(_) => "STATIC",
        }
    }
}

struct View {
    pool: usize,
    offset: usize,
    length: usize,
}

struct Bank {
    initialized: bool,
    cells: [Cell<f64>; MAX_CELLS],
}

struct Call {
    id: String,
    op: String,
    symbol: String,
    integer: i32,
    bank: usize,
    mode: String,
    reals: Vec<f64>,
    vectors: Vec<Option<View>>,
    pointers: Vec<Option<usize>>,
    ncell: usize,
    seeds: Vec<u64>,
}

enum DispatchError {
    Production(BeefLegendreProbeError),
    // Rust-only validation safety for C's out-of-bounds table subscript.
    // Negative i32 cannot be faithfully cast to a source table index.
    TableIndex { table: String, index: i32 },
}

impl From<BeefLegendreProbeError> for DispatchError {
    fn from(error: BeefLegendreProbeError) -> Self {
        Self::Production(error)
    }
}

fn line(reader: &mut impl BufRead) -> AnyResult<Option<String>> {
    let mut value = Vec::new();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return if value.is_empty() {
                Ok(None)
            } else {
                Err("unterminated input record".into())
            };
        }
        let byte = available[0];
        reader.consume(1);
        if byte == b'\n' {
            return Ok(Some(String::from_utf8(value)?));
        }
        if !(0x20..=0x7e).contains(&byte) || value.len() + 1 >= MAX_LINE {
            return Err("non-ASCII, CR, or oversized input record".into());
        }
        value.push(byte);
    }
}

fn required_line(reader: &mut impl BufRead) -> AnyResult<String> {
    line(reader)?.ok_or_else(|| "missing input record".into())
}

fn fields(value: &str, count: usize) -> AnyResult<Vec<&str>> {
    let tokens: Vec<_> = value.split(' ').collect();
    if tokens.len() != count || tokens.iter().any(|token| token.is_empty()) {
        return Err("noncanonical field count/spacing".into());
    }
    Ok(tokens)
}

fn optional_fields(value: &str, count: usize) -> AnyResult<Vec<&str>> {
    if count == 0 {
        if value != "-" {
            return Err("zero-field record must be '-'".into());
        }
        Ok(Vec::new())
    } else {
        fields(value, count)
    }
}

fn decimal(token: &str, maximum: usize) -> AnyResult<usize> {
    let value: usize = token.parse()?;
    if value > maximum || value.to_string() != token {
        return Err("noncanonical/out-of-bound unsigned decimal".into());
    }
    Ok(value)
}

fn integer(token: &str) -> AnyResult<i32> {
    let value: i32 = token.parse()?;
    if value.to_string() != token {
        return Err("noncanonical signed i32".into());
    }
    Ok(value)
}

fn identifier(value: &str, prefix: u8) -> bool {
    let bytes = value.as_bytes();
    bytes.len() == 21
        && bytes[0] == prefix
        && bytes[1..]
            .iter()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(byte))
}

fn word(token: &str) -> AnyResult<u64> {
    if token.len() != 16
        || !token
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'A'..=b'F').contains(&b))
    {
        return Err("noncanonical uppercase raw64 word".into());
    }
    Ok(u64::from_str_radix(token, 16)?)
}

fn words_line(reader: &mut impl BufRead, count: usize) -> AnyResult<Vec<u64>> {
    let value = required_line(reader)?;
    optional_fields(&value, count)?
        .into_iter()
        .map(word)
        .collect()
}

fn emit_words(out: &mut impl Write, values: &[f64]) -> io::Result<()> {
    if values.is_empty() {
        write!(out, " -")?;
    }
    for value in values {
        write!(out, " {:016X}", value.to_bits())?;
    }
    Ok(())
}

fn emit_pool(
    out: &mut impl Write,
    phase: &str,
    step: Option<usize>,
    pool: &Pool,
) -> io::Result<()> {
    write!(out, "@@POOL_{phase}")?;
    if let Some(step) = step {
        write!(out, " {step}")?;
    }
    write!(
        out,
        " {} {} {} {}",
        pool.id,
        pool.origin(),
        pool.values().len(),
        pool.symbol
    )?;
    emit_words(out, pool.values())?;
    writeln!(out)
}

fn emit_static(out: &mut impl Write, phase: &str) -> io::Result<()> {
    for (name, value) in original_integer_metadata() {
        writeln!(out, "@@STATIC_INT {phase} {name} {value}")?;
    }
    for (name, value) in original_string_metadata() {
        write!(out, "@@STATIC_STRING {phase} {name} {} ", value.len())?;
        if value.is_empty() {
            write!(out, "-")?;
        }
        for byte in value.bytes() {
            write!(out, "{byte:02X}")?;
        }
        writeln!(out)?;
    }
    for (name, value) in original_real_metadata() {
        writeln!(out, "@@STATIC_REAL {phase} {name} {:016X}", value.to_bits())?;
    }
    for (name, values) in [("mi", original_mi()), ("beefmat", original_beefmat())] {
        write!(out, "@@STATIC_VECTOR {phase} {name} {}", values.len())?;
        emit_words(out, values)?;
        writeln!(out)?;
    }
    Ok(())
}

fn read_pools(reader: &mut impl BufRead, count: usize) -> AnyResult<Vec<Pool>> {
    let mut pools: Vec<Pool> = Vec::new();
    let mut total = 0usize;
    for _ in 0..count {
        let header = required_line(reader)?;
        let tokens = fields(&header, 5)?;
        if tokens[0] != "@@POOL"
            || !identifier(tokens[1], b'V')
            || pools.last().is_some_and(|p| p.id.as_str() >= tokens[1])
        {
            return Err("pool header/ID order mismatch".into());
        }
        let extent = decimal(tokens[3], MAX_POOL_EXTENT)?;
        total = total.checked_add(extent).ok_or("pool extent overflow")?;
        if total > MAX_TOTAL_POOL_WORDS {
            return Err("total pool limit".into());
        }
        let storage = match tokens[2] {
            "RAW" if tokens[4] == "-" => Storage::Raw(
                words_line(reader, extent)?
                    .into_iter()
                    .map(f64::from_bits)
                    .collect(),
            ),
            "STATIC" => {
                if pools
                    .iter()
                    .any(|p| p.origin() == "STATIC" && p.symbol == tokens[4])
                {
                    return Err("duplicate actual static pool identity".into());
                }
                let actual = match tokens[4] {
                    "mi" => original_mi(),
                    "beefmat" => original_beefmat(),
                    _ => return Err("unknown original static pool".into()),
                };
                if actual.len() != extent || required_line(reader)? != "-" {
                    return Err("static pool extent/word sentinel mismatch".into());
                }
                Storage::Original(actual)
            }
            _ => return Err("unknown pool origin/symbol".into()),
        };
        pools.push(Pool {
            id: tokens[1].to_owned(),
            symbol: tokens[4].to_owned(),
            storage,
        });
    }
    Ok(pools)
}

fn read_call(reader: &mut impl BufRead, pools: &[Pool]) -> AnyResult<Call> {
    let header = required_line(reader)?;
    let tokens = fields(&header, 10)?;
    if !identifier(tokens[0], b'C') || !matches!(tokens[5], "SET" | "KEEP") {
        return Err("case ID/bank mode mismatch".into());
    }
    let nreal = decimal(tokens[6], 1)?;
    let nv = decimal(tokens[7], 2)?;
    let np = decimal(tokens[8], 2)?;
    let nc = decimal(tokens[9], MAX_CELLS)?;
    let reals = words_line(reader, nreal)?
        .into_iter()
        .map(f64::from_bits)
        .collect();
    let vector_line = required_line(reader)?;
    let mut vectors = Vec::new();
    for token in optional_fields(&vector_line, nv)? {
        if token == "N" {
            vectors.push(None);
            continue;
        }
        let parts: Vec<_> = token.split(':').collect();
        if parts.len() != 3 || !identifier(parts[0], b'V') {
            return Err("vector descriptor syntax".into());
        }
        let pool = pools
            .binary_search_by(|p| p.id.as_str().cmp(parts[0]))
            .map_err(|_| "unknown vector pool")?;
        let offset = decimal(parts[1], MAX_POOL_EXTENT)?;
        let length = decimal(parts[2], MAX_POOL_EXTENT)?;
        if offset.checked_add(length).ok_or("view overflow")? > pools[pool].values().len() {
            return Err("view escapes physical allocation".into());
        }
        vectors.push(Some(View {
            pool,
            offset,
            length,
        }));
    }
    let alias_line = required_line(reader)?;
    let pointers = optional_fields(&alias_line, np)?
        .into_iter()
        .map(|token| {
            if token == "N" {
                Ok(None)
            } else {
                decimal(token, 1).map(Some)
            }
        })
        .collect::<AnyResult<Vec<_>>>()?;
    let seed_line = required_line(reader)?;
    let seeds = if tokens[5] == "KEEP" || nc == 0 {
        if seed_line != "-" {
            return Err("KEEP/zero-cell seed sentinel".into());
        }
        Vec::new()
    } else {
        optional_fields(&seed_line, nc)?
            .into_iter()
            .map(word)
            .collect::<AnyResult<_>>()?
    };
    let call = Call {
        id: tokens[0].to_owned(),
        op: tokens[1].to_owned(),
        symbol: tokens[2].to_owned(),
        integer: integer(tokens[3])?,
        bank: decimal(tokens[4], MAX_BANKS - 1)?,
        mode: tokens[5].to_owned(),
        reals,
        vectors,
        pointers,
        ncell: nc,
        seeds,
    };
    validate_call(&call)?;
    Ok(call)
}

fn validate_call(call: &Call) -> AnyResult<()> {
    let count = (
        call.reals.len(),
        call.vectors.len(),
        call.pointers.len(),
        call.ncell,
    );
    let scalar = count == (1, 0, 0, 0);
    let pointer = count == (1, 0, 2, 3);
    let bounded_order = (0..30).contains(&call.integer);
    let valid = match call.op.as_str() {
        "L" => scalar && bounded_order && call.symbol == format!("L{}", call.integer),
        "LDL" => pointer && bounded_order && call.symbol == format!("LdL{}", call.integer),
        "ACC" => pointer && call.symbol == "LdLnACC",
        "TABLE_L" => scalar && call.symbol == "Ln",
        "TABLE_LDL" => pointer && call.symbol == "LdLn",
        "DOT" => count == (0, 2, 0, 0) && call.symbol == "ddot1",
        "SQ" => scalar && call.symbol == "sq" && call.integer == 0,
        "MACRO" => {
            scalar
                && match call.symbol.as_str() {
                    "calcleg" | "calclegdleg" => call.integer == 30,
                    "calcNleg" | "calcNlegdleg" => (2..30).contains(&call.integer),
                    _ => false,
                }
        }
        "MI_CONTEXT" => scalar && call.symbol == "ddot1" && call.integer == 30,
        "STATIC" => {
            count == (0, 0, 0, 0)
                && call.integer == 0
                && matches!(call.symbol.as_str(), "mi" | "beefmat" | "constants")
        }
        _ => false,
    };
    if !valid {
        return Err("opcode/source symbol/arity/control mismatch".into());
    }
    if pointer
        && !matches!(
            call.pointers.as_slice(),
            [None, None]
                | [Some(0), None]
                | [None, Some(0)]
                | [Some(0), Some(0)]
                | [Some(0), Some(1)]
        )
    {
        return Err("noncanonical source two-pointer alias map".into());
    }
    Ok(())
}

fn emit_args(out: &mut impl Write, phase: &str, step: usize, call: &Call) -> io::Result<()> {
    write!(
        out,
        "@@{phase} {step} {:08X} {}",
        call.integer as u32,
        call.reals.len()
    )?;
    emit_words(out, &call.reals)?;
    writeln!(out)
}

fn emit_cells(
    out: &mut impl Write,
    phase: &str,
    step: usize,
    bank: &Bank,
    nc: usize,
) -> io::Result<()> {
    write!(out, "@@{phase} {step} {nc}")?;
    if nc == 0 {
        write!(out, " -")?;
    }
    for cell in &bank.cells[..nc] {
        write!(out, " {:016X}", cell.get().to_bits())?;
    }
    writeln!(out)
}

fn source_store_mask(call: &Call) -> u64 {
    let active = matches!(call.op.as_str(), "LDL" | "TABLE_LDL") && (0..30).contains(&call.integer)
        || call.op == "ACC" && (0..30).contains(&call.integer);
    let mut mask = 0u64;
    if active {
        for pointer in &call.pointers {
            if let Some(index) = pointer {
                mask |= 1u64 << *index;
            } else {
                break;
            }
        }
    }
    // Metadata from the original reached store-prefix contract, not runtime
    // store instrumentation. The independent checker must reconstruct it.
    mask
}

fn dispatch(call: &Call, pools: &[Pool], bank: &Bank) -> Result<Vec<f64>, DispatchError> {
    let x = call.reals.first().copied().unwrap_or(0.0);
    let pointer = |n: usize| call.pointers[n].map(|index| &bank.cells[index]);
    let order = || -> Result<usize, DispatchError> {
        if !(0..30).contains(&call.integer) {
            Err(DispatchError::TableIndex {
                table: call.symbol.clone(),
                index: call.integer,
            })
        } else {
            Ok(call.integer as usize)
        }
    };
    match call.op.as_str() {
        "L" | "TABLE_L" => Ok(vec![call_Ln(order()?, x)?]),
        "LDL" | "TABLE_LDL" => {
            call_LdLn(order()?, x, pointer(0), pointer(1))?;
            Ok(Vec::new())
        }
        "ACC" => {
            call_LdLnACC(x, pointer(0), pointer(1), call.integer)?;
            Ok(Vec::new())
        }
        "DOT" => {
            let view = |i: usize| {
                call.vectors[i]
                    .as_ref()
                    .map(|v| &pools[v.pool].values()[v.offset..v.offset + v.length])
            };
            Ok(vec![call_ddot1(view(0), view(1), call.integer)?])
        }
        "SQ" => Ok(vec![call_sq(x)]),
        "MACRO" => match call.symbol.as_str() {
            "calcleg" => Ok(call_calcleg(x).to_vec()),
            "calclegdleg" => {
                let (values, derivatives) = call_calclegdleg(x);
                Ok(values.into_iter().chain(derivatives).collect())
            }
            "calcNleg" => Ok(vec![call_Ln(order()?, x)?]),
            "calcNlegdleg" => {
                let y = Cell::new(0.0);
                let z = Cell::new(0.0);
                call_LdLn(order()?, x, Some(&y), Some(&z))?;
                Ok(vec![y.get(), z.get()])
            }
            _ => unreachable!("validated original macro"),
        },
        "MI_CONTEXT" => {
            let (values, derivatives) = call_calclegdleg(x);
            let first = call_ddot1(Some(original_mi()), Some(&values), 30)?;
            let second = call_ddot1(Some(original_mi()), Some(&derivatives), 30)?;
            Ok(vec![first, second])
        }
        "STATIC" => Ok(match call.symbol.as_str() {
            "mi" => original_mi().to_vec(),
            "beefmat" => original_beefmat().to_vec(),
            "constants" => original_real_metadata()
                .into_iter()
                .map(|(_, value)| value)
                .collect(),
            _ => unreachable!("validated source metadata symbol"),
        }),
        _ => unreachable!("validated opcode"),
    }
}

// Validation-only arithmetic calibration, never a copied BEEF expression.
// Standard safe Rust has no FP register/trap-mask getter. Raw arithmetic and
// normal return witness the selected behavior, not all compiler DAGs/sticky flags.
fn fp_add(a: u64, b: u64) -> u64 {
    std::hint::black_box(
        std::hint::black_box(f64::from_bits(a)) + std::hint::black_box(f64::from_bits(b)),
    )
    .to_bits()
}
fn fp_mul(a: u64, b: u64) -> u64 {
    std::hint::black_box(
        std::hint::black_box(f64::from_bits(a)) * std::hint::black_box(f64::from_bits(b)),
    )
    .to_bits()
}
fn fp_div(a: u64, b: u64) -> u64 {
    std::hint::black_box(
        std::hint::black_box(f64::from_bits(a)) / std::hint::black_box(f64::from_bits(b)),
    )
    .to_bits()
}

fn emit_fp(out: &mut impl Write) -> AnyResult<()> {
    let words = [
        fp_add(0x3FF0000000000000, 0x3CA0000000000000),
        fp_add(0x3FF0000000000001, 0x3CA0000000000000),
        fp_add(0xBFF0000000000000, 0xBCA0000000000000),
        fp_add(0xBFF0000000000001, 0xBCA0000000000000),
        fp_mul(0x0000000000000001, 0x4330000000000000),
        fp_mul(0x8000000000000001, 0x4330000000000000),
        fp_mul(0x0010000000000000, 0x3FE0000000000001),
        fp_mul(0x8010000000000000, 0x3FE0000000000001),
        fp_div(0, 0),
        fp_div(0x3FF0000000000000, 0),
        fp_mul(0x7FEFFFFFFFFFFFFF, 0x4000000000000000),
    ];
    let nearest = words[..4]
        == [
            0x3FF0000000000000,
            0x3FF0000000000002,
            0xBFF0000000000000,
            0xBFF0000000000002,
        ];
    let daz = words[4..6] == [0, 0x8000000000000000];
    let ftz = words[6..8] == [0, 0x8000000000000000];
    writeln!(
        out,
        "@@FP_RUST BEEF_LEGENDRE {} {} {}",
        u8::from(nearest),
        u8::from(daz),
        u8::from(ftz)
    )?;
    write!(out, "@@FP_WORDS BEEF_LEGENDRE")?;
    for value in words {
        write!(out, " {value:016X}")?;
    }
    writeln!(out)?;
    out.flush()?;
    let invalid_nan =
        words[8] & 0x7FF0000000000000 == 0x7FF0000000000000 && words[8] & 0x000FFFFFFFFFFFFF != 0;
    if !nearest
        || words[4..6] != [0x0010000000000000, 0x8010000000000000]
        || words[6..8] != [0x0008000000000000, 0x8008000000000000]
        || !invalid_nan
        || words[9..] != [0x7FF0000000000000, 0x7FF0000000000000]
    {
        return Err("actual arithmetic FP calibration differs from required nearest/gradual/masked observations".into());
    }
    Ok(())
}

fn emit_error(out: &mut impl Write, step: usize, error: DispatchError) -> io::Result<()> {
    match error {
        DispatchError::TableIndex { table, index } => {
            writeln!(out, "@@ERROR {step} TableIndex {table} {index} 0 29")
        }
        DispatchError::Production(BeefLegendreProbeError::Null {
            routine,
            argument,
            access,
        }) => {
            let access = match access {
                BeefLegendreProbeAccess::Load => "Load",
                BeefLegendreProbeAccess::Store => "Store",
            };
            writeln!(out, "@@ERROR {step} Null {routine} {argument} {access}")
        }
        DispatchError::Production(BeefLegendreProbeError::Bounds {
            routine,
            argument,
            index,
            length,
        }) => {
            writeln!(
                out,
                "@@ERROR {step} Bounds {routine} {argument} {index} {length}"
            )
        }
    }
}

fn run() -> AnyResult<()> {
    if std::env::args_os().len() != 1 {
        return Err("no command-line arguments accepted".into());
    }
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let first = required_line(&mut reader)?;
    let tokens = fields(&first, 4)?;
    if tokens[..2] != ["BEEF_LEGENDRE", "1"] {
        return Err("wire version mismatch".into());
    }
    let npool = decimal(tokens[2], MAX_POOLS)?;
    let ncall = decimal(tokens[3], MAX_CALLS)?;
    let pools = read_pools(&mut reader, npool)?;
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    let widths = [
        std::mem::size_of::<f64>() * 8,
        std::mem::size_of::<i32>() * 8,
        std::mem::size_of::<u32>() * 8,
        std::mem::size_of::<usize>() * 8,
    ];
    writeln!(
        out,
        "@@CONFIG BEEF_LEGENDRE 1 {} {} {} {}",
        widths[0], widths[1], widths[2], widths[3]
    )?;
    out.flush()?;
    if widths != [64, 32, 32, 64] {
        return Err("unsupported actual numeric/integer/pointer widths".into());
    }
    emit_fp(&mut out)?;
    emit_static(&mut out, "BEGIN")?;
    for pool in &pools {
        emit_pool(&mut out, "BEGIN", None, pool)?;
    }
    out.flush()?;
    let mut banks: [Bank; MAX_BANKS] = std::array::from_fn(|_| Bank {
        initialized: false,
        cells: std::array::from_fn(|_| Cell::new(0.0)),
    });
    for step in 0..ncall {
        let call = read_call(&mut reader, &pools)?;
        let bank = &mut banks[call.bank];
        // Zero-cell scalar SET/KEEP does not erase, resize or initialize a bank.
        if call.ncell != 0 {
            if call.mode == "SET" {
                for (cell, value) in bank.cells.iter().zip(&call.seeds) {
                    cell.set(f64::from_bits(*value));
                }
                bank.initialized = true;
            } else if !bank.initialized {
                return Err("KEEP requires earlier three-cell SET on this bank".into());
            }
        }
        let referenced: BTreeSet<usize> = call
            .vectors
            .iter()
            .filter_map(|v| v.as_ref().map(|v| v.pool))
            .collect();
        writeln!(
            out,
            "@@CALL {step} {} {} {} {} {} {} {} {} {} {}",
            call.id,
            call.op,
            call.symbol,
            call.integer,
            call.bank,
            call.mode,
            call.reals.len(),
            call.vectors.len(),
            call.pointers.len(),
            call.ncell
        )?;
        emit_args(&mut out, "BEFORE", step, &call)?;
        write!(out, "@@VECTORS {step} {}", call.vectors.len())?;
        if call.vectors.is_empty() {
            write!(out, " -")?;
        }
        for view in &call.vectors {
            if let Some(view) = view {
                write!(
                    out,
                    " {}:{}:{}",
                    pools[view.pool].id, view.offset, view.length
                )?;
            } else {
                write!(out, " N")?;
            }
        }
        writeln!(out)?;
        write!(out, "@@ALIAS {step} {}", call.pointers.len())?;
        if call.pointers.is_empty() {
            write!(out, " -")?;
        }
        for pointer in &call.pointers {
            if let Some(index) = pointer {
                write!(out, " {index}")?;
            } else {
                write!(out, " N")?;
            }
        }
        writeln!(out)?;
        emit_cells(&mut out, "CELLS_BEFORE", step, bank, call.ncell)?;
        for index in &referenced {
            emit_pool(&mut out, "BEFORE", Some(step), &pools[*index])?;
        }
        out.flush()?;
        let result = dispatch(&call, &pools, bank);
        emit_args(&mut out, "AFTER", step, &call)?;
        emit_cells(&mut out, "CELLS_AFTER", step, bank, call.ncell)?;
        for index in &referenced {
            emit_pool(&mut out, "AFTER", Some(step), &pools[*index])?;
        }
        let values = result.as_ref().map_or(&[][..], Vec::as_slice);
        write!(out, "@@RESULT {step} {}", values.len())?;
        emit_words(&mut out, values)?;
        writeln!(out)?;
        writeln!(
            out,
            "@@DEFINED {step} {} {} {:016X}",
            values.len(),
            call.ncell,
            source_store_mask(&call)
        )?;
        writeln!(out, "@@TAIL {step} 0 0 -")?;
        if let Err(error) = result {
            emit_error(&mut out, step, error)?;
        } else {
            writeln!(out, "@@OK {step}")?;
        }
        writeln!(out, "@@RETURNED {step}")?;
        out.flush()?;
    }
    if line(&mut reader)?.is_some() {
        return Err("extra input record".into());
    }
    for pool in &pools {
        emit_pool(&mut out, "END", None, pool)?;
    }
    emit_static(&mut out, "END")?;
    writeln!(out, "@@COMPLETE BEEF_LEGENDRE {npool} {ncall}")?;
    out.flush()?;
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("BEEF_LEGENDRE caller: {error}");
        std::process::exit(2);
    }
}
