// GNU C Library 2.39, commit ef321e23c20eebc6d6fb4044425c00e6df27b05f.
// Copyright (C) 1995-2024 Free Software Foundation, Inc.
// Copyright (C) 1991-2024 Free Software Foundation, Inc. (rand.c).
// Copyright (C) 1983 Regents of the University of California.
// GNU reworking: Roland McGrath; reentrant implementation: Ulrich Drepper.
// SPDX-License-Identifier: LGPL-2.1-or-later AND BSD-3-Clause
// Full applicable notices: licenses/glibc-random-NOTICES.txt.
// Original-source/notice identities: reference/glibc-random-source-lock.json.
//
// The supported TYPE_3 branch uses the integer state layout of GNU libc.
// The private representation maintains degree31/separation3 and valid indices;
// callers cannot construct another source rand_type or a malformed C pointer.
// Other types/providers/interfaces remain pending, without fallback algorithms.
//
// One GlibcRandomHost represents one shared original host-provider instance.
// Every ported random/srandom/rand/srand consumer, including future BEEF callers,
// must share that owner. Do not create a private generator for each BEEF call,
// thread or ensemble. This module does not call the machine's libc or claim
// its source matches Ubuntu's patched runtime image merely from version2.39.
#![allow(
    non_camel_case_types,
    non_upper_case_globals,
    dead_code,
    unused_imports,
    unused_mut,
    unused_assignments,
    reason = "Preserve GNU C declarations, field names and integer statement order"
)]
#![allow(
    clippy::needless_late_init,
    reason = "Keep the original C local declaration and statement order"
)]

use std::sync::Mutex;

// Original constants. The other type declarations do not implement their
// configuration/interface paths; only TYPE_3 is constructible below.
pub const TYPE_0: i32 = 0;
pub const BREAK_0: i32 = 8;
pub const DEG_0: i32 = 0;
pub const SEP_0: i32 = 0;
pub const TYPE_1: i32 = 1;
pub const BREAK_1: i32 = 32;
pub const DEG_1: i32 = 7;
pub const SEP_1: i32 = 3;
pub const TYPE_2: i32 = 2;
pub const BREAK_2: i32 = 64;
pub const DEG_2: i32 = 15;
pub const SEP_2: i32 = 1;
pub const TYPE_3: i32 = 3;
pub const BREAK_3: i32 = 128;
pub const DEG_3: i32 = 31;
pub const SEP_3: i32 = 3;
pub const TYPE_4: i32 = 4;
pub const BREAK_4: i32 = 256;
pub const DEG_4: i32 = 63;
pub const SEP_4: i32 = 1;
pub const MAX_TYPES: i32 = 5;
pub const RAND_MAX: i32 = 2147483647;

// The actual original randtbl static initializer, not sampled or computed
// expected output. Element0 is the source state-header TYPE_3; state points at
// element1. Const storage serves as the initializer of the owned mutable state.
const randtbl: [i32; DEG_3 as usize + 1] = [
    TYPE_3,
    -1726662223,
    379960547,
    1735697613,
    1040273694,
    1313901226,
    1627687941,
    -179304937,
    -2073333483,
    1780058412,
    -1989503057,
    -615974602,
    344556628,
    939512070,
    -1249116260,
    1507946756,
    -812545463,
    154635395,
    1388815473,
    -1926676823,
    525320961,
    -1009028674,
    968117788,
    -123449607,
    1284210865,
    435012392,
    -2017506339,
    -911064859,
    -370259173,
    1132637927,
    1398500161,
    -205601318,
];

/// Original struct tag and fields; C pointers become indices into the owned
/// thirty-one-word state. These private fields only admit the TYPE_3 invariant.
#[derive(Clone, Debug)]
pub struct random_data {
    fptr: usize,
    rptr: usize,
    state: [i32; DEG_3 as usize],
    rand_type: i32,
    rand_deg: i32,
    rand_sep: i32,
    end_ptr: usize,
}

impl Default for random_data {
    fn default() -> Self {
        // Zero backing is overwritten by all31 actual source initializer words
        // before this owner can be used. No RNG call is executed here.
        let mut state = [0; DEG_3 as usize];
        state.copy_from_slice(&randtbl[1..]);
        Self {
            fptr: SEP_3 as usize,
            rptr: 0,
            state,
            rand_type: TYPE_3,
            rand_deg: DEG_3,
            rand_sep: SEP_3,
            end_ptr: DEG_3 as usize,
        }
    }
}

/// Additional read-only evidence value. It cannot mutate the provider or make
/// an invalid descriptor. This is not an implemented C export-state interface.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GlibcRandomSnapshot {
    pub fptr: usize,
    pub rptr: usize,
    pub state: [i32; DEG_3 as usize],
    pub rand_type: i32,
    pub rand_deg: i32,
    pub rand_sep: i32,
    pub end_ptr: usize,
}

impl random_data {
    pub fn snapshot(&self) -> GlibcRandomSnapshot {
        GlibcRandomSnapshot {
            fptr: self.fptr,
            rptr: self.rptr,
            state: self.state,
            rand_type: self.rand_type,
            rand_deg: self.rand_deg,
            rand_sep: self.rand_sep,
            end_ptr: self.end_ptr,
        }
    }
}

/// stdlib/random_r.c __srandom_r: valid-reference TYPE_3 source branch.
///
/// Linux GNU unsigned-int32 -> int32 conversion is explicit bit truncation.
/// Source long-int temporaries/i use LP64 i64. No seed abs(), floating-point
/// modulus or mathematically similar generator replaces the signed recurrence.
pub fn __srandom_r(mut seed: u32, buf: &mut random_data) -> i32 {
    let r#type: i32;
    let state: &mut [i32; DEG_3 as usize];
    let mut i: i64;
    let mut word: i32;
    let mut dst: usize;
    let mut kc: i32;

    r#type = buf.rand_type;
    debug_assert_eq!(r#type, TYPE_3);
    state = &mut buf.state;
    if seed == 0 {
        seed = 1;
    }
    state[0] = seed as i32;

    dst = 0;
    word = seed as i32;
    kc = buf.rand_deg;
    i = 1;
    while i < i64::from(kc) {
        let hi: i64 = i64::from(word / 127773);
        let lo: i64 = i64::from(word % 127773);
        word = (16807 * lo - 2836 * hi) as i32;
        if word < 0 {
            word += 2147483647;
        }
        dst += 1;
        state[dst] = word;
        i += 1;
    }

    buf.fptr = buf.rand_sep as usize;
    buf.rptr = 0;
    kc *= 10;
    while {
        kc -= 1;
        kc >= 0
    } {
        // The real valid TYPE_3 call stores this word before returning. Backing
        // zero is not used as a replacement draw or an expected RNG result.
        let mut discard: i32 = 0;
        let _ = __random_r(buf, &mut discard);
    }
    0
}

/// stdlib/random_r.c __random_r: valid-reference TYPE_3 source branch.
/// The source result cell here is disjoint from its private descriptor/state,
/// as in original __random and the seeding warm-up. Full C _r result aliases,
/// NULL/errno behavior and initstate/setstate buffers remain pending interfaces.
pub fn __random_r(buf: &mut random_data, result: &mut i32) -> i32 {
    let state: &mut [i32; DEG_3 as usize];
    debug_assert_eq!(buf.rand_type, TYPE_3);
    state = &mut buf.state;

    let mut fptr: usize = buf.fptr;
    let mut rptr: usize = buf.rptr;
    let end_ptr: usize = buf.end_ptr;
    let val: u32;

    // C += promotes both words to uint32, adds modulo2^32, stores the low
    // int32 representation, then converts that value back to uint32 val.
    val = (state[fptr] as u32).wrapping_add(state[rptr] as u32);
    state[fptr] = val as i32;
    *result = (val >> 1) as i32;
    fptr += 1;
    if fptr >= end_ptr {
        fptr = 0;
        rptr += 1;
    } else {
        rptr += 1;
        if rptr >= end_ptr {
            rptr = 0;
        }
    }
    buf.fptr = fptr;
    buf.rptr = rptr;
    0
}

pub use __random_r as random_r;
pub use __srandom_r as srandom_r;

/// Additional runtime owner of original unsafe_state and its lock. Share one
/// owner across every consumer of one host-provider instance. Poison recovery
/// preserves the current bytes rather than reseeding or fabricating a draw.
#[derive(Debug, Default)]
pub struct GlibcRandomHost {
    lock: Mutex<random_data>,
}

impl GlibcRandomHost {
    pub fn snapshot(&self) -> GlibcRandomSnapshot {
        let unsafe_state = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        unsafe_state.snapshot()
    }
}

/// stdlib/random.c __srandom; x is the original argument, host an added owner.
pub fn __srandom(x: u32, host: &GlibcRandomHost) {
    let mut unsafe_state = host.lock.lock().unwrap_or_else(|error| error.into_inner());
    let _ = __srandom_r(x, &mut unsafe_state);
}

/// stdlib/random.c __random; source long-int return is LP64 i64.
pub fn __random(host: &GlibcRandomHost) -> i64 {
    let mut retval: i32 = 0;
    {
        let mut unsafe_state = host.lock.lock().unwrap_or_else(|error| error.into_inner());
        let _ = __random_r(&mut unsafe_state, &mut retval);
    }
    i64::from(retval)
}

pub use __random as random;
pub use __srandom as srand;
pub use __srandom as srandom;

/// stdlib/rand.c uses the same __random provider stream, not a separate LCG.
pub fn rand(host: &GlibcRandomHost) -> i32 {
    __random(host) as i32
}
