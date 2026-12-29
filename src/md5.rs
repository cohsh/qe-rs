/*
 Copyright (C) 1999, 2000, 2002 Aladdin Enterprises.  All rights reserved.

 This software is provided 'as-is', without any express or implied
 warranty.  In no event will the authors be held liable for any damages
 arising from the use of this software.

 Permission is granted to anyone to use this software for any purpose,
 including commercial applications, and to alter it and redistribute it
 freely, subject to the following restrictions:

 1. The origin of this software must not be misrepresented; you must not
    claim that you wrote the original software. If you use this software
    in a product, an acknowledgment in the product documentation would be
    appreciated but is not required.
 2. Altered source versions must be plainly marked as such, and must not be
    misrepresented as being the original software.
 3. This notice may not be removed or altered from any source distribution.

 L. Peter Deutsch
 ghost@aladdin.com

*/
/*
 Copyright (C) 1999, 2002 Aladdin Enterprises.  All rights reserved.

 This software is provided 'as-is', without any express or implied
 warranty.  In no event will the authors be held liable for any damages
 arising from the use of this software.

 Permission is granted to anyone to use this software for any purpose,
 including commercial applications, and to alter it and redistribute it
 freely, subject to the following restrictions:

 1. The origin of this software must not be misrepresented; you must not
    claim that you wrote the original software. If you use this software
    in a product, an acknowledgment in the product documentation would be
    appreciated but is not required.
 2. Altered source versions must be plainly marked as such, and must not be
    misrepresented as being the original software.
 3. This notice may not be removed or altered from any source distribution.

 L. Peter Deutsch
 ghost@aladdin.com

*/
/*
 Copyright (C) 2011-2013 Quantum ESPRESSO group
 This file is distributed under the terms of the
 GNU General Public License. See the file `License'
 in the root directory of the present distribution,
 or http://www.gnu.org/copyleft/gpl.txt .

------------------------------------------------------
*/

/*
Original Fortran wrapper notice:
!
! Copyright (C) 2004-2013 Quantum ESPRESSO group
! This file is distributed under the terms of the
! GNU General Public License. See the file `License'
! in the root directory of the present distribution,
! or http://www.gnu.org/copyleft/gpl.txt .
!
!--------------------------------------------------------------------------
*/
// Altered version: safe Rust translation of QE 7.6 UtilXlib/md5.c/md5.h.
// Original algorithm: L. Peter Deutsch. This is not the original C source.
// QE reference: 9f93ddec427d2b9a45bb72d828c6d324f62fcabd.
// C file helpers: Copyright (C) 2011-2013 Quantum ESPRESSO group;
// GPL-2.0-or-later, see License and the original UtilXlib/md5_from_file.c.
// Fortran wrapper: Copyright (C) 2004-2013 Quantum ESPRESSO group;
// GPL-2.0-or-later, see the original UtilXlib/clib_wrappers.f90 notice above.

//! MD5 state and the QE file-checksum helper, without C calls or dependencies.
//! Integer and byte operations retain the source order. C undefined behavior
//! (pointer subtraction from null, signed shifts, the Fortran ABI mismatch and
//! its short error buffer) is not reproduced as memory corruption.

#![allow(
    non_snake_case,
    non_camel_case_types,
    reason = "Retain upstream C declaration spellings"
)]

use crate::fortran::FChar;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct md5_state_s {
    pub count: [md5_word_t; 2],
    pub abcd: [md5_word_t; 4],
    /// Source storage, including stale bytes beyond the active partial block.
    pub buf: [md5_byte_t; 64],
    /// md5_init does not initialize buf. Never read those bytes as input.
    pub buf_defined: [bool; 64],
}

pub type md5_byte_t = u8;
pub type md5_word_t = u32;

// Original C preprocessor constants, with identical 32-bit values.
const T_MASK: md5_word_t = !0;
const T1: md5_word_t = T_MASK ^ 0x28955b87;
const T2: md5_word_t = T_MASK ^ 0x173848a9;
const T3: md5_word_t = 0x242070db;
const T4: md5_word_t = T_MASK ^ 0x3e423111;
const T5: md5_word_t = T_MASK ^ 0x0a83f050;
const T6: md5_word_t = 0x4787c62a;
const T7: md5_word_t = T_MASK ^ 0x57cfb9ec;
const T8: md5_word_t = T_MASK ^ 0x02b96afe;
const T9: md5_word_t = 0x698098d8;
const T10: md5_word_t = T_MASK ^ 0x74bb0850;
const T11: md5_word_t = T_MASK ^ 0x0000a44e;
const T12: md5_word_t = T_MASK ^ 0x76a32841;
const T13: md5_word_t = 0x6b901122;
const T14: md5_word_t = T_MASK ^ 0x02678e6c;
const T15: md5_word_t = T_MASK ^ 0x5986bc71;
const T16: md5_word_t = 0x49b40821;
const T17: md5_word_t = T_MASK ^ 0x09e1da9d;
const T18: md5_word_t = T_MASK ^ 0x3fbf4cbf;
const T19: md5_word_t = 0x265e5a51;
const T20: md5_word_t = T_MASK ^ 0x16493855;
const T21: md5_word_t = T_MASK ^ 0x29d0efa2;
const T22: md5_word_t = 0x02441453;
const T23: md5_word_t = T_MASK ^ 0x275e197e;
const T24: md5_word_t = T_MASK ^ 0x182c0437;
const T25: md5_word_t = 0x21e1cde6;
const T26: md5_word_t = T_MASK ^ 0x3cc8f829;
const T27: md5_word_t = T_MASK ^ 0x0b2af278;
const T28: md5_word_t = 0x455a14ed;
const T29: md5_word_t = T_MASK ^ 0x561c16fa;
const T30: md5_word_t = T_MASK ^ 0x03105c07;
const T31: md5_word_t = 0x676f02d9;
const T32: md5_word_t = T_MASK ^ 0x72d5b375;
const T33: md5_word_t = T_MASK ^ 0x0005c6bd;
const T34: md5_word_t = T_MASK ^ 0x788e097e;
const T35: md5_word_t = 0x6d9d6122;
const T36: md5_word_t = T_MASK ^ 0x021ac7f3;
const T37: md5_word_t = T_MASK ^ 0x5b4115bb;
const T38: md5_word_t = 0x4bdecfa9;
const T39: md5_word_t = T_MASK ^ 0x0944b49f;
const T40: md5_word_t = T_MASK ^ 0x4140438f;
const T41: md5_word_t = 0x289b7ec6;
const T42: md5_word_t = T_MASK ^ 0x155ed805;
const T43: md5_word_t = T_MASK ^ 0x2b10cf7a;
const T44: md5_word_t = 0x04881d05;
const T45: md5_word_t = T_MASK ^ 0x262b2fc6;
const T46: md5_word_t = T_MASK ^ 0x1924661a;
const T47: md5_word_t = 0x1fa27cf8;
const T48: md5_word_t = T_MASK ^ 0x3b53a99a;
const T49: md5_word_t = T_MASK ^ 0x0bd6ddbb;
const T50: md5_word_t = 0x432aff97;
const T51: md5_word_t = T_MASK ^ 0x546bdc58;
const T52: md5_word_t = T_MASK ^ 0x036c5fc6;
const T53: md5_word_t = 0x655b59c3;
const T54: md5_word_t = T_MASK ^ 0x70f3336d;
const T55: md5_word_t = T_MASK ^ 0x00100b82;
const T56: md5_word_t = T_MASK ^ 0x7a7ba22e;
const T57: md5_word_t = 0x6fa87e4f;
const T58: md5_word_t = T_MASK ^ 0x01d3191f;
const T59: md5_word_t = T_MASK ^ 0x5cfebceb;
const T60: md5_word_t = 0x4e0811a1;
const T61: md5_word_t = T_MASK ^ 0x08ac817d;
const T62: md5_word_t = T_MASK ^ 0x42c50dca;
const T63: md5_word_t = 0x2ad7d2bb;
const T64: md5_word_t = T_MASK ^ 0x14792c6e;
pub type md5_state_t = md5_state_s;

impl Default for md5_state_t {
    fn default() -> Self {
        Self::new()
    }
}
impl md5_state_t {
    #[must_use]
    pub fn new() -> Self {
        let mut state = Self {
            count: [0; 2],
            abcd: [0; 4],
            buf: [0; 64],
            buf_defined: [false; 64],
        };
        md5_init(&mut state);
        state
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Md5Error {
    InputBounds { requested: usize, available: usize },
    UndefinedBuffer { offset: usize },
}
impl fmt::Display for Md5Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MD5: {self:?}")
    }
}
impl std::error::Error for Md5Error {}

/// Initialize count/registers and preserve every existing buffer byte.
pub fn md5_init(pms: &mut md5_state_t) {
    pms.count = [0, 0];
    pms.abcd = [0x67452301, !0x10325476, !0x67452301, 0x10325476];
}

/// The source's static block procedure, with explicit little-endian decoding.
/// This preserves byte-order behavior without the C alignment/aliasing tests.
pub fn md5_process(pms: &mut md5_state_t, data: &[u8; 64]) {
    let mut X = [0_u32; 16];
    for (word, bytes) in X.iter_mut().zip(data.chunks_exact(4)) {
        *word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    }
    let [mut a, mut b, mut c, mut d] = pms.abcd;
    fn F(x: u32, y: u32, z: u32) -> u32 {
        (x & y) | (!x & z)
    }
    fn G(x: u32, y: u32, z: u32) -> u32 {
        (x & z) | (y & !z)
    }
    fn H(x: u32, y: u32, z: u32) -> u32 {
        x ^ y ^ z
    }
    fn I(x: u32, y: u32, z: u32) -> u32 {
        y ^ (x | !z)
    }
    macro_rules! ROTATE_LEFT {
        ($x:expr, $n:expr) => {
            $x.rotate_left($n)
        };
    }
    macro_rules! SET {
        ($a:ident, $b:ident, $c:ident, $d:ident, $k:literal, $s:literal, $Ti:ident, $fun:ident) => {
            let t = $a
                .wrapping_add($fun($b, $c, $d))
                .wrapping_add(X[$k])
                .wrapping_add($Ti);
            $a = ROTATE_LEFT!(t, $s).wrapping_add($b);
        };
    }
    SET!(a, b, c, d, 0, 7, T1, F);
    SET!(d, a, b, c, 1, 12, T2, F);
    SET!(c, d, a, b, 2, 17, T3, F);
    SET!(b, c, d, a, 3, 22, T4, F);
    SET!(a, b, c, d, 4, 7, T5, F);
    SET!(d, a, b, c, 5, 12, T6, F);
    SET!(c, d, a, b, 6, 17, T7, F);
    SET!(b, c, d, a, 7, 22, T8, F);
    SET!(a, b, c, d, 8, 7, T9, F);
    SET!(d, a, b, c, 9, 12, T10, F);
    SET!(c, d, a, b, 10, 17, T11, F);
    SET!(b, c, d, a, 11, 22, T12, F);
    SET!(a, b, c, d, 12, 7, T13, F);
    SET!(d, a, b, c, 13, 12, T14, F);
    SET!(c, d, a, b, 14, 17, T15, F);
    SET!(b, c, d, a, 15, 22, T16, F);
    SET!(a, b, c, d, 1, 5, T17, G);
    SET!(d, a, b, c, 6, 9, T18, G);
    SET!(c, d, a, b, 11, 14, T19, G);
    SET!(b, c, d, a, 0, 20, T20, G);
    SET!(a, b, c, d, 5, 5, T21, G);
    SET!(d, a, b, c, 10, 9, T22, G);
    SET!(c, d, a, b, 15, 14, T23, G);
    SET!(b, c, d, a, 4, 20, T24, G);
    SET!(a, b, c, d, 9, 5, T25, G);
    SET!(d, a, b, c, 14, 9, T26, G);
    SET!(c, d, a, b, 3, 14, T27, G);
    SET!(b, c, d, a, 8, 20, T28, G);
    SET!(a, b, c, d, 13, 5, T29, G);
    SET!(d, a, b, c, 2, 9, T30, G);
    SET!(c, d, a, b, 7, 14, T31, G);
    SET!(b, c, d, a, 12, 20, T32, G);
    SET!(a, b, c, d, 5, 4, T33, H);
    SET!(d, a, b, c, 8, 11, T34, H);
    SET!(c, d, a, b, 11, 16, T35, H);
    SET!(b, c, d, a, 14, 23, T36, H);
    SET!(a, b, c, d, 1, 4, T37, H);
    SET!(d, a, b, c, 4, 11, T38, H);
    SET!(c, d, a, b, 7, 16, T39, H);
    SET!(b, c, d, a, 10, 23, T40, H);
    SET!(a, b, c, d, 13, 4, T41, H);
    SET!(d, a, b, c, 0, 11, T42, H);
    SET!(c, d, a, b, 3, 16, T43, H);
    SET!(b, c, d, a, 6, 23, T44, H);
    SET!(a, b, c, d, 9, 4, T45, H);
    SET!(d, a, b, c, 12, 11, T46, H);
    SET!(c, d, a, b, 15, 16, T47, H);
    SET!(b, c, d, a, 2, 23, T48, H);
    SET!(a, b, c, d, 0, 6, T49, I);
    SET!(d, a, b, c, 7, 10, T50, I);
    SET!(c, d, a, b, 14, 15, T51, I);
    SET!(b, c, d, a, 5, 21, T52, I);
    SET!(a, b, c, d, 12, 6, T53, I);
    SET!(d, a, b, c, 3, 10, T54, I);
    SET!(c, d, a, b, 10, 15, T55, I);
    SET!(b, c, d, a, 1, 21, T56, I);
    SET!(a, b, c, d, 8, 6, T57, I);
    SET!(d, a, b, c, 15, 10, T58, I);
    SET!(c, d, a, b, 6, 15, T59, I);
    SET!(b, c, d, a, 13, 21, T60, I);
    SET!(a, b, c, d, 4, 6, T61, I);
    SET!(d, a, b, c, 11, 10, T62, I);
    SET!(c, d, a, b, 2, 15, T63, I);
    SET!(b, c, d, a, 9, 21, T64, I);

    for (word, value) in pms.abcd.iter_mut().zip([a, b, c, d]) {
        *word = word.wrapping_add(value);
    }
}

/// Append nbytes, including the original nonpositive-count no-op behavior.
/// The C expression nbytes << 3 has undefined signed shifts for negative or
/// large positive counts; this safe translation uses explicit u32 wrapping.
/// An out-of-bounds supplied slice is rejected before mutating the state.
pub fn md5_append(pms: &mut md5_state_t, data: &[u8], nbytes: i32) -> Result<(), Md5Error> {
    if nbytes <= 0 {
        return Ok(());
    }
    let n = nbytes as usize;
    if data.len() < n {
        return Err(Md5Error::InputBounds {
            requested: n,
            available: data.len(),
        });
    }
    let mut left = n;
    let mut p = 0;
    let offset = ((pms.count[0] >> 3) & 63) as usize;
    let nbits = (nbytes as u32).wrapping_shl(3);
    pms.count[1] = pms.count[1].wrapping_add((nbytes >> 29) as u32);
    pms.count[0] = pms.count[0].wrapping_add(nbits);
    if pms.count[0] < nbits {
        pms.count[1] = pms.count[1].wrapping_add(1);
    }
    if offset != 0 {
        let copy = if offset + n > 64 { 64 - offset } else { n };
        pms.buf[offset..offset + copy].copy_from_slice(&data[..copy]);
        pms.buf_defined[offset..offset + copy].fill(true);
        if offset + copy < 64 {
            return Ok(());
        }
        p += copy;
        left -= copy;
        if let Some(offset) = pms.buf_defined.iter().position(|v| !v) {
            return Err(Md5Error::UndefinedBuffer { offset });
        }
        let block = pms.buf;
        md5_process(pms, &block);
    }
    while left >= 64 {
        let mut block = [0_u8; 64];
        block.copy_from_slice(&data[p..p + 64]);
        md5_process(pms, &block);
        p += 64;
        left -= 64;
    }
    if left != 0 {
        pms.buf[..left].copy_from_slice(&data[p..p + left]);
        pms.buf_defined[..left].fill(true);
    }
    Ok(())
}

/// Finish in place: count/registers/buffer remain in their post-padding state.
/// Calling finish twice or appending afterwards is not silently reinitialized.
pub fn md5_finish(pms: &mut md5_state_t) -> Result<[u8; 16], Md5Error> {
    let mut data = [0_u8; 8];
    for (i, byte) in data.iter_mut().enumerate() {
        *byte = (pms.count[i >> 2] >> ((i & 3) << 3)) as u8;
    }
    let mut pad = [0_u8; 64];
    pad[0] = 0x80;
    let padding = ((55_u32.wrapping_sub(pms.count[0] >> 3)) & 63) + 1;
    md5_append(pms, &pad, padding as i32)?;
    md5_append(pms, &data, 8)?;
    let mut digest = [0_u8; 16];
    for (i, byte) in digest.iter_mut().enumerate() {
        *byte = (pms.abcd[i >> 2] >> ((i & 3) << 3)) as u8;
    }
    Ok(digest)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Md5Exit {
    /// Original exit argument; -1 is normally observed as process status 255.
    pub code: i32,
    pub stderr: Vec<u8>,
}
#[derive(Debug)]
pub enum Md5FileError {
    OriginalExit(Md5Exit),
    Io(std::io::Error),
    SizeOverflow,
    AppendCountOverflow(usize),
    FilenameEncoding,
    Algorithm(Md5Error),
}
impl fmt::Display for Md5FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MD5 file: {self:?}")
    }
}
impl std::error::Error for Md5FileError {}

fn exit(code: i32, stderr: &[u8]) -> Md5FileError {
    Md5FileError::OriginalExit(Md5Exit {
        code,
        stderr: stderr.to_vec(),
    })
}

/// Original fatal request (does not terminate the Rust process itself).
#[must_use]
pub fn fatal(msg: &[u8]) -> Md5Exit {
    let msg = msg.split(|b| *b == 0).next().unwrap_or_default();
    Md5Exit {
        code: -1,
        stderr: [
            b"fatal: ".as_slice(),
            if msg.is_empty() { b"Oops!" } else { msg },
        ]
        .concat(),
    }
}

/// Original zero-filled allocation, with allocation failure represented by its
/// fatal exit request rather than process termination or an unchecked access.
pub fn xcmalloc(size: usize) -> Result<Vec<u8>, Md5FileError> {
    let mut ptr = Vec::new();
    ptr.try_reserve_exact(size).map_err(|_| {
        Md5FileError::OriginalExit(fatal(b"md5_from_file: virtual memory exhausted"))
    })?;
    ptr.resize(size, 0);
    Ok(ptr)
}

pub struct ReadFileResult {
    pub file: File,
    /// Exactly fileLen + 1 zero-initialized bytes, including the C terminator.
    pub data: Vec<u8>,
}

/// Own the input stream so the original failed fread path closes it. A normal
/// result returns the connected stream positioned after the consumed bytes.
/// Non-seekable streams/ftell failures are safe errors: the C source ignores
/// those error returns and does not define a portable allocation size.
pub fn readFile(file: Option<File>) -> Result<ReadFileResult, Md5FileError> {
    let Some(mut file) = file else {
        return Err(exit(1, b""));
    };
    let fileLen = file.seek(SeekFrom::End(0)).map_err(Md5FileError::Io)?;
    file.seek(SeekFrom::Start(0)).map_err(Md5FileError::Io)?;
    let fileLen = usize::try_from(fileLen).map_err(|_| Md5FileError::SizeOverflow)?;
    let mut out = xcmalloc(fileLen.checked_add(1).ok_or(Md5FileError::SizeOverflow)?)?;
    // fread(out, 0, 1, file) returns zero: an empty file is a fatal read error.
    if fileLen == 0 || file.read_exact(&mut out[..fileLen]).is_err() {
        return Err(exit(1, b"Read error!"));
    }
    Ok(ReadFileResult { file, data: out })
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Md5FileResult {
    /// All bytes written by C, including its final NUL (33 or 34 bytes).
    pub output: Vec<u8>,
    /// The original C argument is passed by value and cannot update its caller.
    pub caller_err: i32,
}
impl Md5FileResult {
    #[must_use]
    pub fn fixed_output(&self) -> FChar<32> {
        FChar::from_bytes(&self.output[..32])
    }
}

fn path(bytes: &[u8]) -> Result<PathBuf, Md5FileError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStringExt;
        Ok(std::ffi::OsString::from_vec(bytes.to_vec()).into())
    }
    #[cfg(not(unix))]
    {
        std::str::from_utf8(bytes)
            .map(PathBuf::from)
            .map_err(|_| Md5FileError::FilenameEncoding)
    }
}

/// C helper semantics, with adequate storage for its 34-byte error result.
/// The Fortran caller's 33-byte buffer and missing VALUE on cierr are original
/// ABI/memory errors, not a behavior implemented through unsafe Rust.
pub fn get_md5(file: Option<&[u8]>, err: i32) -> Result<Md5FileResult, Md5FileError> {
    let Some(file) = file else {
        return Ok(Md5FileResult {
            output: b"Not computed, file name is empty\n\0".to_vec(),
            caller_err: err,
        });
    };
    let file = file.split(|b| *b == 0).next().unwrap_or_default();
    let file = path(file)?;
    let fp = match File::open(file) {
        Ok(fp) => fp,
        Err(_) => {
            return Ok(Md5FileResult {
                output: b"Not computed, couldn't open file\n\0".to_vec(),
                caller_err: err,
            });
        }
    };
    let ReadFileResult { file: fp, data } = readFile(Some(fp))?;
    let length = data.iter().position(|b| *b == 0).unwrap_or(data.len());
    let count = i32::try_from(length).map_err(|_| Md5FileError::AppendCountOverflow(length))?;
    let mut state = md5_state_t::new();
    md5_append(&mut state, &data, count).map_err(Md5FileError::Algorithm)?;
    let digest = md5_finish(&mut state).map_err(Md5FileError::Algorithm)?;
    let mut md5 = Vec::with_capacity(33);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for byte in digest {
        md5.push(HEX[(byte >> 4) as usize]);
        md5.push(HEX[(byte & 15) as usize]);
    }
    md5.push(0);
    drop(fp);
    Ok(Md5FileResult {
        output: md5,
        caller_err: err,
    })
}
