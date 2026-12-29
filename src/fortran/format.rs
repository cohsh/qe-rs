//! Independently authored Fortran format representation used by QE ports.
//!
//! Finite repetition is lazy: even a very large repeat count does not expand
//! the syntax tree. Reversion reuses the last parenthesized item of the outer
//! list, including its repetition (F2018 13.4). I/O engines own record changes
//! and changeable modes. Recognizing a descriptor does not claim that every
//! engine implements it or that this is a complete Fortran runtime.

use std::fmt;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RealKind {
    F,
    E,
    D,
    Es,
    En,
    G,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Edit {
    Integer {
        width: usize,
        minimum: Option<usize>,
    },
    Real {
        width: usize,
        precision: usize,
        exponent: Option<usize>,
        kind: RealKind,
    },
    Character {
        width: Option<usize>,
    },
    Logical {
        width: usize,
    },
    Scale(i32),
    Space(usize),
    Slash,
    Literal(Vec<u8>),
    Colon,
    Group {
        repeat: usize,
        edits: Vec<Edit>,
    },
}

impl Edit {
    fn has_data(&self) -> bool {
        match self {
            Self::Integer { .. }
            | Self::Real { .. }
            | Self::Character { .. }
            | Self::Logical { .. } => true,
            Self::Group { repeat, edits } => *repeat > 0 && edits.iter().any(Self::has_data),
            _ => false,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum FormatErrorKind {
    Syntax { offset: usize },
    UnsupportedEdit(Vec<u8>),
    TypeMismatch { item: usize, expected: &'static str },
    UndefinedInput { item: usize },
    InternalOverflow,
    IntegerOverflow,
    AllocationFailure,
    NoDataEdit,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FormatError {
    pub kind: FormatErrorKind,
    /// Bytes produced before an output error; not fabricated undefined values.
    pub partial_output: Vec<u8>,
}

impl FormatError {
    pub fn new(kind: FormatErrorKind) -> Self {
        Self {
            kind,
            partial_output: Vec::new(),
        }
    }
    pub fn with_partial_output(mut self, bytes: Vec<u8>) -> Self {
        self.partial_output = bytes;
        self
    }
}
impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Fortran format: {:?}", self.kind)
    }
}
impl std::error::Error for FormatError {}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Format {
    pub edits: Vec<Edit>,
    /// Index of the last syntactically parenthesized item, or zero.
    pub reversion: usize,
}

impl Format {
    pub fn parse(bytes: &[u8]) -> Result<Self, FormatError> {
        Parser { bytes, offset: 0 }.parse()
    }
    pub fn cursor(&self) -> FormatCursor<'_> {
        FormatCursor {
            format: self,
            stack: vec![Frame {
                edits: &self.edits,
                next: 0,
                remaining: 1,
            }],
        }
    }
    pub fn has_data(&self) -> bool {
        self.edits.iter().any(Edit::has_data)
    }
}

struct Frame<'a> {
    edits: &'a [Edit],
    next: usize,
    remaining: usize,
}

pub struct FormatCursor<'a> {
    format: &'a Format,
    stack: Vec<Frame<'a>>,
}

impl<'a> FormatCursor<'a> {
    /// Returns terminal descriptors; repeated groups remain lazy.
    pub fn next_edit(&mut self) -> Option<&'a Edit> {
        loop {
            let frame = self.stack.last_mut()?;
            if frame.next == frame.edits.len() {
                if frame.remaining > 1 {
                    frame.remaining -= 1;
                    frame.next = 0;
                } else {
                    self.stack.pop();
                }
                continue;
            }
            let edit = &frame.edits[frame.next];
            frame.next += 1;
            if let Edit::Group { repeat, edits } = edit {
                if *repeat > 0 && !edits.is_empty() {
                    self.stack.push(Frame {
                        edits,
                        next: 0,
                        remaining: *repeat,
                    });
                }
            } else {
                return Some(edit);
            }
        }
    }
    /// Record advancement and scale/other mode persistence belong to the I/O
    /// engine. This only resets control to the standard reversion item.
    pub fn revert(&mut self) -> Result<(), FormatError> {
        let edits = self
            .format
            .edits
            .get(self.format.reversion..)
            .ok_or_else(|| FormatError::new(FormatErrorKind::NoDataEdit))?;
        if !edits.iter().any(Edit::has_data) {
            return Err(FormatError::new(FormatErrorKind::NoDataEdit));
        }
        self.stack.clear();
        self.stack.push(Frame {
            edits,
            next: 0,
            remaining: 1,
        });
        Ok(())
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    offset: usize,
}
struct Building {
    edits: Vec<Edit>,
    repeat: usize,
    last_group: usize,
}

impl Parser<'_> {
    fn spaces(&mut self) {
        while self
            .bytes
            .get(self.offset)
            .is_some_and(|b| matches!(b, b' ' | b'\t'))
        {
            self.offset += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.spaces();
        self.bytes.get(self.offset).copied()
    }
    fn syntax(&self) -> FormatError {
        FormatError::new(FormatErrorKind::Syntax {
            offset: self.offset,
        })
    }
    fn integer(&mut self) -> Result<Option<usize>, FormatError> {
        let mut value = None::<usize>;
        while let Some(b @ b'0'..=b'9') = self.peek() {
            self.offset += 1;
            value = Some(
                value
                    .unwrap_or(0)
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(usize::from(b - b'0')))
                    .ok_or_else(|| FormatError::new(FormatErrorKind::IntegerOverflow))?,
            );
        }
        Ok(value)
    }
    fn required_integer(&mut self) -> Result<usize, FormatError> {
        self.integer()?.ok_or_else(|| self.syntax())
    }
    fn expect(&mut self, byte: u8) -> Result<(), FormatError> {
        if self.peek() != Some(byte) {
            return Err(self.syntax());
        }
        self.offset += 1;
        Ok(())
    }
    fn push(frame: &mut Building, edit: Edit) -> Result<(), FormatError> {
        frame
            .edits
            .try_reserve(1)
            .map_err(|_| FormatError::new(FormatErrorKind::AllocationFailure))?;
        frame.edits.push(edit);
        Ok(())
    }
    fn literal(&mut self, quote: u8) -> Result<Vec<u8>, FormatError> {
        let mut out = Vec::new();
        loop {
            let byte = *self.bytes.get(self.offset).ok_or_else(|| self.syntax())?;
            self.offset += 1;
            if byte == quote {
                if self.bytes.get(self.offset) == Some(&quote) {
                    self.offset += 1;
                } else {
                    return Ok(out);
                }
            }
            out.try_reserve(1)
                .map_err(|_| FormatError::new(FormatErrorKind::AllocationFailure))?;
            out.push(byte);
        }
    }
    fn parse(mut self) -> Result<Format, FormatError> {
        self.expect(b'(')?;
        let mut stack = vec![Building {
            edits: Vec::new(),
            repeat: 1,
            last_group: 0,
        }];
        loop {
            let token = self.peek().ok_or_else(|| self.syntax())?;
            if token == b',' {
                self.offset += 1;
                continue;
            }
            if token == b')' {
                self.offset += 1;
                let child = stack.pop().ok_or_else(|| self.syntax())?;
                if let Some(parent) = stack.last_mut() {
                    parent.last_group = parent.edits.len();
                    Self::push(
                        parent,
                        Edit::Group {
                            repeat: child.repeat,
                            edits: child.edits,
                        },
                    )?;
                    continue;
                }
                // A character FORMAT uses only the initial parenthesized
                // specification; bytes after its closing parenthesis are ignored.
                return Ok(Format {
                    edits: child.edits,
                    reversion: child.last_group,
                });
            }
            let sign = match token {
                b'-' => {
                    self.offset += 1;
                    -1_i64
                }
                b'+' => {
                    self.offset += 1;
                    1
                }
                _ => 1,
            };
            let signed = matches!(token, b'+' | b'-');
            let number = self.integer()?;
            let byte = self.peek().ok_or_else(|| self.syntax())?;
            self.offset += 1;
            if byte == b'(' {
                if signed || number == Some(0) {
                    return Err(self.syntax());
                }
                stack
                    .try_reserve(1)
                    .map_err(|_| FormatError::new(FormatErrorKind::AllocationFailure))?;
                stack.push(Building {
                    edits: Vec::new(),
                    repeat: number.unwrap_or(1),
                    last_group: 0,
                });
                continue;
            }
            if signed && !byte.eq_ignore_ascii_case(&b'P') {
                return Err(self.syntax());
            }
            let mut repeat = number.unwrap_or(1);
            let edit = match byte.to_ascii_uppercase() {
                b'P' => {
                    let n = number.ok_or_else(|| self.syntax())?;
                    let n = i64::try_from(n)
                        .ok()
                        .and_then(|n| n.checked_mul(sign))
                        .and_then(|n| i32::try_from(n).ok())
                        .ok_or_else(|| FormatError::new(FormatErrorKind::IntegerOverflow))?;
                    repeat = 1;
                    Edit::Scale(n)
                }
                b'X' => {
                    repeat = 1;
                    Edit::Space(number.unwrap_or(1))
                }
                b'/' => Edit::Slash,
                b':' => {
                    if number.is_some() {
                        return Err(self.syntax());
                    }
                    Edit::Colon
                }
                b'\'' | b'"' => {
                    if number.is_some() {
                        return Err(self.syntax());
                    }
                    Edit::Literal(self.literal(byte)?)
                }
                b'I' => {
                    let width = self.required_integer()?;
                    let minimum = if self.peek() == Some(b'.') {
                        self.offset += 1;
                        Some(self.required_integer()?)
                    } else {
                        None
                    };
                    if width != 0 && minimum.is_some_and(|m| m > width) {
                        return Err(self.syntax());
                    }
                    Edit::Integer { width, minimum }
                }
                b'L' => Edit::Logical {
                    width: self.required_integer()?,
                },
                b'A' => Edit::Character {
                    width: self.integer()?,
                },
                letter @ (b'F' | b'E' | b'D' | b'G') => {
                    let kind = if letter == b'E'
                        && matches!(self.peek(), Some(b'S' | b's' | b'N' | b'n'))
                    {
                        let suffix = self.peek().unwrap().to_ascii_uppercase();
                        self.offset += 1;
                        if suffix == b'S' {
                            RealKind::Es
                        } else {
                            RealKind::En
                        }
                    } else {
                        match letter {
                            b'F' => RealKind::F,
                            b'E' => RealKind::E,
                            b'D' => RealKind::D,
                            _ => RealKind::G,
                        }
                    };
                    let width = self.required_integer()?;
                    self.expect(b'.')?;
                    let precision = self.required_integer()?;
                    let exponent = if matches!(self.peek(), Some(b'E' | b'e')) {
                        self.offset += 1;
                        Some(self.required_integer()?)
                    } else {
                        None
                    };
                    Edit::Real {
                        width,
                        precision,
                        exponent,
                        kind,
                    }
                }
                _ => {
                    return Err(FormatError::new(FormatErrorKind::UnsupportedEdit(vec![
                        byte,
                    ])));
                }
            };
            if repeat == 0 {
                return Err(self.syntax());
            }
            let frame = stack.last_mut().ok_or_else(|| self.syntax())?;
            Self::push(
                frame,
                if repeat == 1 {
                    edit
                } else {
                    Edit::Group {
                        repeat,
                        edits: vec![edit],
                    }
                },
            )?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_reversion_includes_the_parenthesized_repeat() {
        let f = Format::parse(b"(1X,2(3F8.2,I5),A2)").unwrap();
        let mut c = f.cursor();
        let mut before = Vec::new();
        while let Some(e) = c.next_edit() {
            before.push(e.clone());
        }
        assert_eq!(before.len(), 10);
        c.revert().unwrap();
        let mut after = Vec::new();
        while let Some(e) = c.next_edit() {
            after.push(e.clone());
        }
        assert_eq!(after, before[1..]);
    }
    #[test]
    fn huge_repeat_is_lazy_and_literals_preserve_raw_bytes() {
        let f = Format::parse(b"(2147483647(I1),'a''b\xff',-2P,3E19.11)").unwrap();
        assert_eq!(f.edits.len(), 4);
        assert_eq!(f.edits[1], Edit::Literal(b"a'b\xff".to_vec()));
        let mut c = f.cursor();
        for _ in 0..3 {
            assert!(matches!(
                c.next_edit(),
                Some(Edit::Integer { width: 1, .. })
            ));
        }
    }
    #[test]
    fn literal_only_formats_stop_and_invalid_reversion_is_separate() {
        let f = Format::parse(b"(/4x,60('='),:)").unwrap();
        assert!(!f.has_data());
        assert!(matches!(
            f.cursor().revert().unwrap_err().kind,
            FormatErrorKind::NoDataEdit
        ));
        for s in [b"(0I5)".as_slice(), b"(I5", b"('missing)"] {
            assert!(Format::parse(s).is_err());
        }
        assert_eq!(
            Format::parse(b"(I5)garbage\xff\0").unwrap(),
            Format::parse(b"(I5)").unwrap()
        );
    }
}
