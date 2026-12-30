//! Record-oriented list-directed input used by QE's UPF and XML readers.
//!
//! Null fields retain their destination; slash terminates the READ; a READ
//! discards the remainder of its final record. Failed input makes its input
//! list undefined, represented by None. IOSTAT values 5010/-1 describe the GNU reference
//! runtime used in validation, not a universal processor-independent number.

use super::Complex64;
use std::fmt;

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LexError {
    Empty,
    InvalidInteger(Vec<u8>),
    InvalidReal(Vec<u8>),
    InvalidLogical(Vec<u8>),
    InvalidComplex(Vec<u8>),
    InvalidRepeat,
    UnterminatedQuote,
    UnterminatedComplex,
    MissingSeparator,
    InvalidPosition { position: usize, records: usize },
}

impl LexError {
    #[must_use]
    pub fn iostat(&self) -> i32 {
        if matches!(self, Self::Empty) {
            -1
        } else {
            5010
        }
    }
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fortran list input: {self:?}")
    }
}

impl std::error::Error for LexError {}

fn is_list_space(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r' | b'\n')
}

fn trim(mut bytes: &[u8]) -> &[u8] {
    while bytes.first().is_some_and(|&byte| is_list_space(byte)) {
        bytes = &bytes[1..];
    }
    while bytes.last().is_some_and(|&byte| is_list_space(byte)) {
        bytes = &bytes[..bytes.len() - 1];
    }
    bytes
}

/// Parse one integer token, without list separators, repeats, nulls or quotes.
pub fn parse_i32(bytes: &[u8]) -> Result<i32, LexError> {
    let bytes = trim(bytes);
    if bytes.is_empty() {
        return Err(LexError::Empty);
    }
    let digits = if matches!(bytes[0], b'+' | b'-') {
        &bytes[1..]
    } else {
        bytes
    };
    if digits.is_empty() || !digits.iter().all(u8::is_ascii_digit) {
        return Err(LexError::InvalidInteger(bytes.to_vec()));
    }
    std::str::from_utf8(bytes)
        .ok()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| LexError::InvalidInteger(bytes.to_vec()))
}

/// Parse a binary64 token, including D/Q and markerless signed exponents.
pub fn parse_f64(bytes: &[u8]) -> Result<f64, LexError> {
    parse_real(bytes, false)
}

fn parse_real(bytes: &[u8], single: bool) -> Result<f64, LexError> {
    let bytes = trim(bytes);
    if bytes.is_empty() {
        return Err(LexError::Empty);
    }
    let negative = bytes[0] == b'-';
    let unsigned = if matches!(bytes[0], b'+' | b'-') {
        &bytes[1..]
    } else {
        bytes
    };
    if unsigned.eq_ignore_ascii_case(b"inf") || unsigned.eq_ignore_ascii_case(b"infinity") {
        return Ok(if negative {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        });
    }
    if unsigned.eq_ignore_ascii_case(b"nan")
        || (unsigned.len() >= 5
            && unsigned[..4].eq_ignore_ascii_case(b"nan(")
            && unsigned.last() == Some(&b')'))
    {
        return Ok(f64::from_bits(
            0x7ff8_0000_0000_0000 | if negative { 1_u64 << 63 } else { 0 },
        ));
    }
    let invalid = || LexError::InvalidReal(bytes.to_vec());
    let mut normalized = Vec::with_capacity(bytes.len() + 1);
    let mut i = 0;
    if matches!(bytes[0], b'+' | b'-') {
        normalized.push(bytes[0]);
        i += 1;
    }
    let mut digits = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        normalized.push(bytes[i]);
        digits += 1;
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'.' {
        normalized.push(b'.');
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            normalized.push(bytes[i]);
            digits += 1;
            i += 1;
        }
    }
    if digits == 0 {
        return Err(invalid());
    }
    if i < bytes.len() {
        if matches!(bytes[i], b'e' | b'E' | b'd' | b'D' | b'q' | b'Q') {
            normalized.push(b'e');
            i += 1;
        } else if matches!(bytes[i], b'+' | b'-') {
            normalized.push(b'e');
        } else {
            return Err(invalid());
        }
        if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
            normalized.push(bytes[i]);
            i += 1;
        }
        let start = i;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            normalized.push(bytes[i]);
            i += 1;
        }
        if start == i {
            return Err(invalid());
        }
    }
    if i != bytes.len() {
        return Err(invalid());
    }
    let text = std::str::from_utf8(&normalized).map_err(|_| invalid())?;
    if single {
        // Round decimal input to the destination kind before widening it
        // for the common list-value transport.
        text.parse::<f32>().map(f64::from).map_err(|_| invalid())
    } else {
        text.parse::<f64>().map_err(|_| invalid())
    }
}

/// GNU list-directed logical input accepts a leading T/F, optionally dotted.
pub fn parse_logical(bytes: &[u8]) -> Result<bool, LexError> {
    let bytes = trim(bytes);
    if bytes.is_empty() {
        return Err(LexError::Empty);
    }
    let word = bytes.strip_prefix(b".").unwrap_or(bytes);
    match word.first() {
        Some(b'T' | b't') => Ok(true),
        Some(b'F' | b'f') => Ok(false),
        _ => Err(LexError::InvalidLogical(bytes.to_vec())),
    }
}

fn parse_complex(bytes: &[u8]) -> Result<Complex64, LexError> {
    let inner = bytes
        .strip_prefix(b"(")
        .and_then(|b| b.strip_suffix(b")"))
        .ok_or_else(|| LexError::InvalidComplex(bytes.to_vec()))?;
    let mut parts = inner.split(|&b| b == b',');
    let re = parts
        .next()
        .ok_or_else(|| LexError::InvalidComplex(bytes.to_vec()))?;
    let im = parts
        .next()
        .ok_or_else(|| LexError::InvalidComplex(bytes.to_vec()))?;
    if parts.next().is_some() {
        return Err(LexError::InvalidComplex(bytes.to_vec()));
    }
    Ok(Complex64 {
        re: parse_f64(re).map_err(|_| LexError::InvalidComplex(bytes.to_vec()))?,
        im: parse_f64(im).map_err(|_| LexError::InvalidComplex(bytes.to_vec()))?,
    })
}

/// A typed destination; None records a value that was not yet defined.
#[derive(Clone, Debug, PartialEq)]
pub enum ListValue {
    Integer(Option<i32>),
    Real(Option<f64>),
    Logical(Option<bool>),
    Character {
        width: usize,
        value: Option<Vec<u8>>,
    },
    Complex(Option<Complex64>),
}

impl ListValue {
    pub(crate) fn undefine(&mut self) {
        match self {
            Self::Integer(v) => *v = None,
            Self::Real(v) => *v = None,
            Self::Logical(v) => *v = None,
            Self::Character { value, .. } => *value = None,
            Self::Complex(v) => *v = None,
        }
    }
    fn assign(&mut self, value: &Token, single: bool) -> Result<(), LexError> {
        match self {
            Self::Integer(slot) => {
                if value.quoted {
                    return Err(LexError::InvalidInteger(value.bytes.clone()));
                }
                *slot = Some(parse_i32(&value.bytes)?);
            }
            Self::Real(slot) => {
                if value.quoted {
                    return Err(LexError::InvalidReal(value.bytes.clone()));
                }
                *slot = Some(parse_real(&value.bytes, single)?);
            }
            Self::Logical(slot) => {
                if value.quoted {
                    return Err(LexError::InvalidLogical(value.bytes.clone()));
                }
                *slot = Some(parse_logical(&value.bytes)?);
            }
            Self::Character { width, value: slot } => {
                let mut bytes = vec![b' '; *width];
                let length = (*width).min(value.bytes.len());
                bytes[..length].copy_from_slice(&value.bytes[..length]);
                *slot = Some(bytes);
            }
            Self::Complex(slot) => {
                if value.quoted {
                    return Err(LexError::InvalidComplex(value.bytes.clone()));
                }
                *slot = Some(parse_complex(&value.bytes)?);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct ReadResult {
    pub iostat: i32,
    pub assigned: usize,
    pub consumed_values: usize,
}

/// Safe constraints of the count-dependent numeric READ used by GTH. These
/// errors are distinct from Fortran IOSTAT, and do not invent a defined value
/// for an implied-DO bound that failed input left undefined.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CountedReadError {
    InternalFile,
    InvalidCountIndex { index: usize, prefix_len: usize },
    UnsupportedPrefix { item: usize },
    CountIsNotInteger { item: usize },
    UndefinedCount { item: usize },
    TailBounds { index: usize, extent: usize },
}

impl fmt::Display for CountedReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fortran count-dependent input: {self:?}")
    }
}
impl std::error::Error for CountedReadError {}

/// Physical formatted records; each list READ starts at a fresh record.
#[derive(Clone, Debug, Default)]
pub struct RecordFile {
    records: Vec<Vec<u8>>,
    next_record: usize,
    endfile: bool,
    final_record_terminated: bool,
    internal: bool,
    numeric_bytes: Vec<u8>,
    record_starts: Vec<usize>,
    // GNU recovery observation after a counted READ's positive error. Only
    // raw/fixed READ consumes this remaining column; a new list READ advances
    // past it. This is not a portable Fortran error-position guarantee.
    counted_raw_offset: Option<usize>,
}

impl RecordFile {
    #[must_use]
    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut records: Vec<Vec<u8>> = bytes
            .split(|&b| b == b'\n')
            .map(|r| r.strip_suffix(b"\r").unwrap_or(r).to_vec())
            .collect();
        if bytes.is_empty() || bytes.ends_with(b"\n") {
            records.pop();
        }
        let final_record_terminated = bytes.ends_with(b"\n");
        // Cache the normalized external numeric view once, so old UPF's
        // line-by-line READs borrow input instead of copying all remaining
        // file bytes on every statement.
        let mut numeric_bytes = Vec::with_capacity(bytes.len());
        let mut record_starts = Vec::with_capacity(records.len());
        for (index, record) in records.iter().enumerate() {
            record_starts.push(numeric_bytes.len());
            numeric_bytes.extend_from_slice(record);
            if index + 1 < records.len() || final_record_terminated {
                numeric_bytes.push(b'\n');
            }
        }
        Self {
            records,
            next_record: 0,
            endfile: false,
            final_record_terminated,
            internal: false,
            numeric_bytes,
            record_starts,
            counted_raw_offset: None,
        }
    }

    /// A scalar KIND=1 internal formatted record, with its exact declared
    /// character length (callers provide any required blank padding).
    /// GNU's signed-byte input and one-character replay state differ from
    /// external file input. Each READ starts again at this internal record.
    /// Numeric/logical byte semantics are independently checked against GNU;
    /// character/complex control-byte equivalence is not yet validated.
    #[must_use]
    pub fn from_internal_bytes(bytes: &[u8]) -> Self {
        Self {
            records: vec![bytes.to_vec()],
            next_record: 0,
            endfile: false,
            final_record_terminated: true,
            internal: true,
            numeric_bytes: Vec::new(),
            record_starts: Vec::new(),
            counted_raw_offset: None,
        }
    }

    #[must_use]
    pub const fn position(&self) -> usize {
        self.next_record
    }
    #[must_use]
    pub fn record_count(&self) -> usize {
        self.records.len()
    }
    /// Termination of the physical record most recently returned by the raw
    /// record API, for the external formatted reader's GNU EOF observations.
    pub(crate) fn current_record_terminated(&self) -> bool {
        self.next_record < self.records.len() || self.final_record_terminated
    }

    pub(crate) fn is_internal(&self) -> bool {
        self.internal
    }
    pub fn set_position(&mut self, position: usize) -> Result<(), LexError> {
        if position > self.records.len() {
            return Err(LexError::InvalidPosition {
                position,
                records: self.records.len(),
            });
        }
        self.next_record = position;
        self.counted_raw_offset = None;
        self.endfile = false;
        Ok(())
    }
    pub fn rewind(&mut self) {
        self.counted_raw_offset = None;
        self.next_record = 0;
        self.endfile = false;
    }
    pub fn backspace(&mut self) {
        self.counted_raw_offset = None;
        if self.endfile {
            self.endfile = false;
        } else {
            self.next_record = self.next_record.saturating_sub(1);
        }
    }
    pub fn read_record(&mut self) -> Option<Vec<u8>> {
        self.read_raw_result().1
    }

    /// External sequential advancing input with a parsed fixed format. The
    /// list-directed path and this path share the physical record/EOF state.
    pub fn read_formatted(
        &mut self,
        format: &super::format::Format,
        destinations: &mut [ListValue],
    ) -> Result<ReadResult, super::format::FormatError> {
        super::formatted_read::read_formatted(self, format, destinations)
    }

    /// IOSTAT and the next physical record. Endfile is a separate position.
    pub fn read_raw_result(&mut self) -> (i32, Option<Vec<u8>>) {
        if self.endfile {
            return (5001, None);
        }
        if let Some(result) = self.records.get(self.next_record) {
            self.next_record += 1;
            let offset = self
                .counted_raw_offset
                .take()
                .unwrap_or(0)
                .min(result.len());
            (0, Some(result[offset..].to_vec()))
        } else {
            self.endfile = true;
            (-1, None)
        }
    }

    // A new list-directed statement starts at a fresh physical record. A
    // pending positive-error recovery column is consumed exactly once by a
    // raw/fixed READ, or discarded here. Rewind/backspace/set_position clear
    // it. Cross-statement error recovery is a documented Rust convention;
    // only raw recovery is measured against GNU in the counted oracle.
    fn discard_counted_remainder(&mut self) {
        if self.counted_raw_offset.take().is_some() {
            self.next_record += 1;
        }
    }

    /// Execute one external numeric list-directed READ whose final implied-DO
    /// has an integer bound transferred by the prefix of that same statement.
    ///
    /// This narrowly supports GTH's `radius, count, (real(j),j=1,count)` input;
    /// one lexer owns all phases, including repeat/null/slash state. A
    /// nonpositive bound transfers no tail elements. Null and slash preserve
    /// initialized values, and unselected suffix elements are unchanged.
    ///
    /// With a defined bound, a failed READ undefines the whole prefix and the
    /// selected tail, but not the unselected suffix. If failure precedes bound
    /// evaluation, its selection is unknown: the supplied tail is conservatively
    /// marked undefined, not presented as a portable original mask. GTH does not
    /// use those locals after its positive-IOSTAT ERR branch. An undefined bound
    /// after an otherwise successful prefix is a separate safe error.
    ///
    /// A bound beyond storage is checked when the next element is selected,
    /// after preceding in-bounds updates. Those safe-error partial states and
    /// recovery positions are Rust observations, not original post-error values.
    pub fn read_counted_reals(
        &mut self,
        prefix: &mut [ListValue],
        count_index: usize,
        tail: &mut [Option<f64>],
    ) -> Result<ReadResult, CountedReadError> {
        if self.internal {
            return Err(CountedReadError::InternalFile);
        }
        let count = prefix
            .get(count_index)
            .ok_or(CountedReadError::InvalidCountIndex {
                index: count_index,
                prefix_len: prefix.len(),
            })?;
        if !matches!(count, ListValue::Integer(_)) {
            return Err(CountedReadError::CountIsNotInteger { item: count_index });
        }
        for (item, value) in prefix.iter().enumerate() {
            if !matches!(
                value,
                ListValue::Integer(_) | ListValue::Real(_) | ListValue::Logical(_)
            ) {
                return Err(CountedReadError::UnsupportedPrefix { item });
            }
        }
        self.discard_counted_remainder();
        if self.endfile {
            prefix.iter_mut().for_each(ListValue::undefine);
            tail.fill(None);
            return Ok(ReadResult {
                iostat: 5001,
                ..ReadResult::default()
            });
        }
        let offset = self
            .record_starts
            .get(self.next_record)
            .copied()
            .unwrap_or(self.numeric_bytes.len());
        let bytes = &self.numeric_bytes[offset..];
        let mut reader = NumericStatement::new_counted(bytes);
        // This is an internal phase of the same lexer/READ, not a second
        // RecordFile::read_values call or an independently finalized prefix.
        let mut result = reader.read(prefix);
        let mut selected = None;
        let mut error = None;
        if result.iostat == 0 {
            let count = match prefix[count_index] {
                ListValue::Integer(Some(value)) => Some(value.max(0) as usize),
                _ => None,
            };
            if let Some(count) = count {
                selected = Some(count);
                for index in 0..count {
                    let Some(slot) = tail.get_mut(index) else {
                        error = Some(CountedReadError::TailBounds {
                            index: index + 1,
                            extent: tail.len(),
                        });
                        break;
                    };
                    let mut destination = [ListValue::Real(*slot)];
                    let next = reader.read(&mut destination);
                    let ListValue::Real(value) = destination[0] else {
                        unreachable!("real input destination")
                    };
                    *slot = value;
                    result.assigned += next.assigned;
                    result.consumed_values += next.consumed_values;
                    if next.iostat != 0 {
                        result.iostat = next.iostat;
                        break;
                    }
                }
            } else {
                error = Some(CountedReadError::UndefinedCount { item: count_index });
            }
        }
        if result.iostat > 0 && reader.error_discards_record {
            // Invalid real/integer syntax consumes the rest of its physical
            // record in GNU. Repeat-count and saved-type errors return at the
            // physical cursor instead; their raw recovery is kept below.
            while !reader.at_eol && reader.cursor < bytes.len() {
                let _ = reader.get();
            }
        }
        let consumed = reader.cursor.min(bytes.len());
        self.next_record = self
            .record_starts
            .partition_point(|&start| start < offset + consumed);
        if result.iostat > 0 {
            // GNU raw input ignores the list lexer's replay byte. Retain the
            // physical stream position, including consumed lookahead, instead
            // of inventing a record-boundary position after an error.
            let absolute = offset + consumed;
            if absolute < self.numeric_bytes.len() {
                let record = self
                    .record_starts
                    .partition_point(|&start| start <= absolute)
                    .saturating_sub(1);
                self.next_record = record;
                let column = absolute - self.record_starts[record];
                self.counted_raw_offset = (column != 0).then_some(column);
            }
        }
        if error.is_none()
            && result.iostat == 0
            && reader.complete
            && !self.final_record_terminated
            && reader.cursor == bytes.len()
        {
            result.iostat = -1;
        }
        if result.iostat != 0 {
            prefix.iter_mut().for_each(ListValue::undefine);
            if let Some(count) = selected {
                let count = count.min(tail.len());
                tail[..count].fill(None);
            } else {
                tail.fill(None);
            }
        }
        if result.iostat == -1 {
            self.endfile = true;
        }
        match error {
            Some(error) => Err(error),
            None => Ok(result),
        }
    }

    pub fn read_values(&mut self, destinations: &mut [ListValue]) -> ReadResult {
        self.read_list_kind(destinations, false)
    }

    /// External list READ with binary32 REAL destinations and ordinary
    /// integer and character fields.
    pub(crate) fn read_single(&mut self, destinations: &mut [ListValue]) -> ReadResult {
        self.read_list_kind(destinations, true)
    }

    fn read_list_kind(&mut self, destinations: &mut [ListValue], single: bool) -> ReadResult {
        self.discard_counted_remainder();
        if !single
            && self.is_internal()
            && destinations.iter().all(|v| {
                matches!(
                    v,
                    ListValue::Integer(_) | ListValue::Real(_) | ListValue::Logical(_)
                )
            })
        {
            self.next_record = 1;
            return NumericStatement::new(&self.records[0], true).read(destinations);
        }
        if !single
            && !self.is_internal()
            && !destinations.is_empty()
            && destinations.iter().all(|v| {
                matches!(
                    v,
                    ListValue::Integer(_) | ListValue::Real(_) | ListValue::Logical(_)
                )
            })
        {
            if self.endfile {
                destinations.iter_mut().for_each(ListValue::undefine);
                return ReadResult {
                    iostat: 5001,
                    ..ReadResult::default()
                };
            }
            let offset = self
                .record_starts
                .get(self.next_record)
                .copied()
                .unwrap_or(self.numeric_bytes.len());
            let bytes = &self.numeric_bytes[offset..];
            let mut reader = NumericStatement::new(bytes, false);
            let mut result = reader.read(destinations);
            let consumed = reader.cursor.min(bytes.len());
            self.next_record = self
                .record_starts
                .partition_point(|&start| start < offset + consumed);
            if result.iostat == 0
                && reader.complete
                && !self.final_record_terminated
                && reader.cursor == bytes.len()
            {
                result.iostat = -1;
                destinations.iter_mut().for_each(ListValue::undefine);
            }
            if result.iostat == -1 {
                self.endfile = true;
            }
            return result;
        }
        let mut result = ReadResult::default();
        if self.endfile {
            result.iostat = 5001;
            destinations.iter_mut().for_each(ListValue::undefine);
            return result;
        }
        if destinations.is_empty() {
            if self.read_record().is_none() {
                result.iostat = -1;
            }
            return result;
        }
        let mut scanner = Scanner::new(&self.records, self.next_record);
        for destination in destinations.iter_mut() {
            let token = match scanner.next() {
                Ok(Item::Value(value)) => Some(value),
                Ok(Item::Null) => None,
                Ok(Item::End) => {
                    if !self.final_record_terminated
                        && scanner.record + 1 == self.records.len()
                        && scanner.offset + 1 == self.records[scanner.record].len()
                    {
                        result.iostat = -1;
                    }
                    break;
                }
                Ok(Item::Eof) => {
                    result.iostat = -1;
                    break;
                }
                Err(error) => {
                    result.iostat = error.iostat();
                    break;
                }
            };
            result.consumed_values += 1;
            if let Some(token) = token {
                // GNU's extended undotted logical words consume their first
                // blank without consuming a subsequent comma. Preserve that
                // observable distinction from one-letter/dotted logicals.
                if matches!(destination, ListValue::Logical(_))
                    && !token.quoted
                    && token.bytes.len() > 1
                    && token.bytes[0] != b'.'
                    && scanner.peek().is_some_and(is_list_space)
                {
                    scanner.after_value = false;
                }
                if matches!(destination, ListValue::Logical(_))
                    && !token.quoted
                    && token.bytes.len() > 1
                    && token.bytes.len() < 65
                    && matches!(token.bytes[0], b'T' | b't' | b'F' | b'f')
                    && !self.final_record_terminated
                    && scanner.record + 1 == self.records.len()
                    && scanner.offset == self.records[scanner.record].len()
                {
                    result.iostat = -1;
                    break;
                }
                match destination.assign(&token, single) {
                    Ok(()) => result.assigned += 1,
                    Err(error) => {
                        result.iostat = error.iostat();
                        break;
                    }
                }
            }
        }
        self.next_record = scanner.next_record_after_read();
        if result.iostat == -1 {
            self.endfile = true;
        }
        if result.iostat != 0 {
            destinations.iter_mut().for_each(ListValue::undefine);
        }
        result
    }
}

// Independently written state model for scalar numeric/logical READ.
// Its signed byte and replay behavior is anchored by the recorded GNU probes;
// this is not GNU runtime source incorporated into the Rust implementation.
struct NumericStatement<'a> {
    bytes: &'a [u8],
    cursor: usize,
    replay: Option<i16>,
    at_eol: bool,
    complete: bool,
    comma: bool,
    first: bool,
    repeat_left: usize,
    saved: Option<ListValue>,
    internal: bool,
    counted: bool,
    error_discards_record: bool,
}

impl<'a> NumericStatement<'a> {
    fn new(bytes: &'a [u8], internal: bool) -> Self {
        Self {
            bytes,
            cursor: 0,
            replay: None,
            at_eol: false,
            complete: false,
            comma: false,
            first: true,
            repeat_left: 0,
            saved: None,
            internal,
            counted: false,
            error_discards_record: false,
        }
    }
    fn new_counted(bytes: &'a [u8]) -> Self {
        let mut statement = Self::new(bytes, false);
        statement.counted = true;
        statement
    }
    fn get(&mut self) -> i16 {
        if let Some(c) = self.replay.take() {
            if c != 0 {
                self.at_eol = matches!(c, -1 | 10 | 13);
                return c;
            }
        }
        let c = if let Some(&byte) = self.bytes.get(self.cursor) {
            self.cursor += 1;
            if self.internal {
                i16::from(byte as i8)
            } else {
                i16::from(byte)
            }
        } else if self.internal && self.cursor == self.bytes.len() {
            self.cursor += 1;
            10
        } else {
            -1
        };
        self.at_eol = matches!(c, -1 | 10);
        c
    }
    fn put(&mut self, c: i16) {
        // -2 denotes an empty replay slot in the measured GNU implementation.
        self.replay = if c == -2 { None } else { Some(c) };
    }
    fn spaces(&mut self) -> i16 {
        loop {
            let c = self.get();
            if !matches!(c, 9 | 13 | 32) {
                self.put(c);
                return c;
            }
        }
    }
    fn separator(c: i16) -> bool {
        matches!(c, 9 | 10 | 13 | 32 | 44 | 47 | 59)
    }
    fn consume_separator(&mut self) -> Result<(), i32> {
        self.comma = false;
        let mut c = self.get();
        if matches!(c, 9 | 32) {
            self.spaces();
            c = self.get();
        }
        match c {
            44 => {
                self.comma = true;
                self.spaces();
            }
            59 => return Err(5010),
            47 => self.complete = true,
            13 => {
                let next = self.get();
                if next == -1 {
                    return Err(-1);
                }
                if next != 10 {
                    self.put(next);
                }
            }
            10 => self.at_eol = true,
            _ => self.put(c),
        }
        Ok(())
    }
    fn finish_separator(&mut self) -> Result<(), i32> {
        loop {
            self.spaces();
            let c = self.get();
            match c {
                -1 => return Err(-1),
                44 => {
                    if self.comma {
                        self.put(c);
                    } else if self.spaces() == -1 {
                        return Err(-1);
                    } else if self.at_eol {
                        continue;
                    }
                }
                47 => self.complete = true,
                10 | 13 => continue,
                _ => self.put(c),
            }
            return Ok(());
        }
    }
    fn end_token(&mut self, c: i16) -> Result<(), i32> {
        self.put(c);
        // Typed conversion ignores a returned END from separator lookahead;
        // explicit separator errors still set the statement's IOSTAT.
        match self.consume_separator() {
            Err(e) if e > 0 => Err(e),
            _ => Ok(()),
        }
    }
    fn prepare(&mut self) -> Result<bool, i32> {
        if self.first {
            self.first = false;
            let c = self.spaces();
            if c == -1 {
                return Err(-1);
            }
            if Self::separator(c) {
                self.end_token(c)?;
                if matches!(c, 10 | 13) {
                    self.finish_separator()?;
                } else {
                    return Ok(false);
                }
            }
        } else {
            if self.complete {
                return Ok(false);
            }
            if self.at_eol {
                if let Err(e) = self.finish_separator() {
                    if e > 0 {
                        return Err(e);
                    }
                }
            } else {
                self.spaces();
                if self.at_eol {
                    if let Err(e) = self.finish_separator() {
                        if e > 0 {
                            return Err(e);
                        }
                    }
                }
            }
        }
        Ok(true)
    }
    fn repeat_count(bytes: &[u8]) -> Result<usize, i32> {
        let count = parse_i32(bytes).map_err(|_| 5010)?;
        if !(1..=200_000_000).contains(&count) {
            return Err(5010);
        }
        Ok(count as usize)
    }
    fn numeric(&mut self, real: bool) -> Result<(Option<ListValue>, usize), i32> {
        let mut c = self.get();
        if c == -1 {
            return Err(-1);
        }
        if Self::separator(c) {
            self.end_token(c)?;
            return Ok((None, 1));
        }
        let mut token = Vec::new();
        let mut count = 1;
        let mut has_repeat = false;
        loop {
            if c == -1 || Self::separator(c) {
                break;
            }
            if c == 42 && !has_repeat && !token.is_empty() && token.iter().all(u8::is_ascii_digit) {
                count = Self::repeat_count(&token)?;
                has_repeat = true;
                token.clear();
                c = self.get();
                if c == -1 {
                    return Err(-1);
                }
                if Self::separator(c) {
                    self.end_token(c)?;
                    return Ok((None, count));
                }
                // A literal '*' in the repeated value is invalid, not another repeat.
                token.push(c as u8);
            } else {
                token.push(c as u8);
            }
            c = self.get();
        }
        if real {
            match parse_f64(&token) {
                Ok(value) => {
                    self.end_token(c)?;
                    Ok((Some(ListValue::Real(Some(value))), count))
                }
                Err(_) => {
                    self.error_discards_record = true;
                    // EOF while a sign, exponent or special-value prefix is
                    // waiting for its next required character is END, whereas
                    // an already invalid token remains a positive read error.
                    let lower: Vec<_> = token.iter().map(u8::to_ascii_lowercase).collect();
                    let unsigned = lower
                        .strip_prefix(b"+")
                        .or_else(|| lower.strip_prefix(b"-"))
                        .unwrap_or(&lower);
                    let sign_only = token == b"+" || token == b"-";
                    let special_prefix = !unsigned.is_empty()
                        && [b"nan".as_slice(), b"inf".as_slice(), b"infinity".as_slice()]
                            .iter()
                            .any(|word| word.starts_with(unsigned));
                    let exponent_prefix = token
                        .iter()
                        .position(|b| matches!(b, b'e' | b'E' | b'd' | b'D' | b'q' | b'Q'))
                        .is_some_and(|i| {
                            parse_f64(&token[..i]).is_ok()
                                && (token[i + 1..].is_empty()
                                    || token[i + 1..] == *b"+"
                                    || token[i + 1..] == *b"-")
                        });
                    Err(
                        if c == -1 && (sign_only || special_prefix || exponent_prefix) {
                            -1
                        } else {
                            5010
                        },
                    )
                }
            }
        } else {
            match parse_i32(&token) {
                Ok(value) => {
                    self.end_token(c)?;
                    Ok((Some(ListValue::Integer(Some(value))), count))
                }
                Err(_) => {
                    let digits = if matches!(token.first(), Some(b'+' | b'-')) {
                        &token[1..]
                    } else {
                        &token
                    };
                    let range_error = !digits.is_empty() && digits.iter().all(u8::is_ascii_digit);
                    if range_error && self.counted {
                        // GNU's integer range check follows separator lookahead;
                        // its positive error does not consume the rest of line.
                        let _ = self.end_token(c);
                    } else {
                        self.error_discards_record = !range_error;
                    }
                    Err(if c == -1 && (token == b"+" || token == b"-") {
                        -1
                    } else {
                        5010
                    })
                }
            }
        }
    }
    fn logical(&mut self) -> Result<(Option<ListValue>, usize), i32> {
        let mut c = self.get();
        if c == -1 {
            return Err(-1);
        }
        let mut count = 1;
        if Self::separator(c) {
            self.end_token(c)?;
            return Ok((None, count));
        }
        if (48..=57).contains(&c) {
            let mut digits = Vec::new();
            while (48..=57).contains(&c) {
                digits.push(c as u8);
                c = self.get();
            }
            if c != 42 {
                return Err(if c == -1 { -1 } else { 5010 });
            }
            count = Self::repeat_count(&digits)?;
        } else {
            self.put(c);
        }
        // GNU's logical case fold passes through unsigned char first. An EOF
        // sentinel fetched here is therefore 255, unlike parse-repeat's EOF.
        c = i16::from((self.get() as u8).to_ascii_lowercase());
        let value;
        if matches!(c, 116 | 102) {
            value = c == 116;
            c = self.get();
            if c != -1 && !Self::separator(c) {
                // Undotted extended words consume their final separator;
                // unlike dotted logicals they have no replay of that byte.
                for _ in 0..63 {
                    c = self.get();
                    if Self::separator(c) {
                        return Ok((Some(ListValue::Logical(Some(value))), count));
                    }
                }
                return Err(if c == -1 { -1 } else { 5010 });
            }
            self.put(c);
        } else if c == 46 {
            c = i16::from((self.get() as u8).to_ascii_lowercase());
            if !matches!(c, 116 | 102) {
                return Err(5010);
            }
            value = c == 116;
        } else if Self::separator(c) {
            self.end_token(c)?;
            return Ok((None, count));
        } else {
            return Err(5010);
        }
        loop {
            c = self.get();
            if c == -1 || Self::separator(c) {
                break;
            }
        }
        self.end_token(c)?;
        Ok((Some(ListValue::Logical(Some(value))), count))
    }
    fn assign(destination: &mut ListValue, value: &ListValue) -> Result<(), i32> {
        match (destination, value) {
            (ListValue::Integer(a), ListValue::Integer(b)) => *a = *b,
            (ListValue::Real(a), ListValue::Real(b)) => *a = *b,
            (ListValue::Logical(a), ListValue::Logical(b)) => *a = *b,
            _ => return Err(5010),
        }
        Ok(())
    }
    fn read(&mut self, destinations: &mut [ListValue]) -> ReadResult {
        let mut result = ReadResult::default();
        for destination in destinations.iter_mut() {
            let item = if self.repeat_left > 0 {
                self.repeat_left -= 1;
                Ok(self.saved.clone())
            } else {
                self.prepare().and_then(|read| {
                    if !read {
                        return Ok(None);
                    }
                    let (value, count) = match destination {
                        ListValue::Integer(_) => self.numeric(false)?,
                        ListValue::Real(_) => self.numeric(true)?,
                        ListValue::Logical(_) => self.logical()?,
                        _ => unreachable!("internal numeric/logical dispatch"),
                    };
                    self.repeat_left = count - 1;
                    self.saved = value.clone();
                    Ok(value)
                })
            };
            match item {
                Ok(value) => {
                    result.consumed_values += 1;
                    if let Some(value) = value {
                        if let Err(error) = Self::assign(destination, &value) {
                            result.iostat = error;
                            break;
                        }
                        result.assigned += 1;
                    }
                }
                Err(error) => {
                    result.iostat = error;
                    break;
                }
            }
        }
        if result.iostat != 0 {
            destinations.iter_mut().for_each(ListValue::undefine);
        }
        result
    }
}

#[derive(Clone, Debug)]
struct Token {
    bytes: Vec<u8>,
    quoted: bool,
}

enum Item {
    Value(Token),
    Null,
    End,
    Eof,
}

struct Scanner<'a> {
    records: &'a [Vec<u8>],
    record: usize,
    offset: usize,
    after_value: bool,
    repeated: Option<Token>,
    repeats_left: usize,
}

impl<'a> Scanner<'a> {
    fn new(records: &'a [Vec<u8>], record: usize) -> Self {
        Self {
            records,
            record,
            offset: 0,
            after_value: false,
            repeated: None,
            repeats_left: 0,
        }
    }
    fn peek(&self) -> Option<u8> {
        self.records
            .get(self.record)
            .map(|line| line.get(self.offset).copied().unwrap_or(b'\n'))
    }
    fn advance(&mut self) {
        if let Some(line) = self.records.get(self.record) {
            if self.offset == line.len() {
                self.record += 1;
                self.offset = 0;
            } else {
                self.offset += 1;
            }
        }
    }
    fn spaces(&mut self) {
        while self.peek().is_some_and(is_list_space) {
            self.advance();
        }
    }
    fn next_record_after_read(&self) -> usize {
        if self.record < self.records.len() {
            self.record + 1
        } else {
            self.records.len()
        }
    }
    fn next(&mut self) -> Result<Item, LexError> {
        if self.repeats_left != 0 {
            self.repeats_left -= 1;
            return Ok(self.repeated.clone().map_or(Item::Null, Item::Value));
        }
        self.spaces();
        if self.after_value && self.peek() == Some(b',') {
            self.advance();
            self.after_value = false;
            self.spaces();
        }
        // GNU's replay buffer uses zero to mean "no buffered character".
        // A leading NUL fetched by the field-prefix lookahead is consequently
        // consumed before the typed conversion. NUL inside a token is kept.
        if self.peek() == Some(0) {
            self.advance();
        }
        match self.peek() {
            None => return Ok(Item::Eof),
            Some(b'/') => return Ok(Item::End),
            Some(b',') => {
                self.advance();
                self.after_value = false;
                return Ok(Item::Null);
            }
            _ => {}
        }
        // A repeat count cannot cross a physical record boundary or contain
        // blanks. If the digits are not followed by '*', rewind this lookahead.
        let saved = (self.record, self.offset);
        let mut digits = Vec::new();
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            digits.push(self.peek().expect("digit lookahead"));
            self.advance();
        }
        let repeat = if !digits.is_empty() && self.peek() == Some(b'*') {
            self.advance();
            let count = parse_i32(&digits).map_err(|_| LexError::InvalidRepeat)?;
            if count <= 0 {
                return Err(LexError::InvalidRepeat);
            }
            count as usize
        } else {
            self.record = saved.0;
            self.offset = saved.1;
            1
        };
        let null = self
            .peek()
            .is_none_or(|b| is_list_space(b) || b == b',' || b == b'/');
        let token = if null { None } else { Some(self.token()?) };
        self.after_value = true;
        self.repeats_left = repeat - 1;
        self.repeated = token.clone();
        Ok(token.map_or(Item::Null, Item::Value))
    }
    fn token(&mut self) -> Result<Token, LexError> {
        let first = self.peek().ok_or(LexError::Empty)?;
        let mut bytes = Vec::new();
        let quoted = matches!(first, b'\'' | b'"');
        if quoted {
            self.advance();
            while let Some(value) = self.peek() {
                self.advance();
                if value == first {
                    if self.peek() == Some(first) {
                        self.advance();
                        bytes.push(first);
                    } else {
                        break;
                    }
                } else if value != b'\n' {
                    bytes.push(value);
                }
            }
            if self
                .peek()
                .is_some_and(|b| !is_list_space(b) && b != b',' && b != b'/')
            {
                return Err(LexError::MissingSeparator);
            }
        } else if first == b'(' {
            loop {
                let value = self.peek().ok_or(LexError::UnterminatedComplex)?;
                self.advance();
                bytes.push(if value == b'\n' { b' ' } else { value });
                if value == b')' {
                    break;
                }
            }
            if self
                .peek()
                .is_some_and(|b| !is_list_space(b) && b != b',' && b != b'/')
            {
                return Err(LexError::MissingSeparator);
            }
        } else {
            while let Some(value) = self.peek() {
                if is_list_space(value) || value == b',' || value == b'/' {
                    break;
                }
                bytes.push(value);
                self.advance();
            }
        }
        Ok(Token { bytes, quoted })
    }
}
