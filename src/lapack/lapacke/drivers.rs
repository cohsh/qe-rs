// LAPACKE, external/lapack 12d825396fcef1e0a1b27be9f119f9e554621e55.
// Copyright (c) 2010, 2014, 2015, 2017 Intel Corp.
// All rights reserved. See licenses/lapacke-LICENSE.txt.
// Rust translation, 2026-12-30.

//! High-level NaN checks and middle-level matrix layout adaptation.
//! Column-major calls borrow the original storage, including its padding.
//! Row-major calls transfer the exact regions selected by each interface.

use super::*;
use crate::fortran::workspace;
use crate::lapack::LapackError;
use std::sync::atomic::{AtomicI32, Ordering};

const LAPACK_WORK_MEMORY_ERROR: i32 = -1010;
const LAPACK_TRANSPOSE_MEMORY_ERROR: i32 = -1011;

static NANCHECK_FLAG: AtomicI32 = AtomicI32::new(-1);

pub fn LAPACKE_set_nancheck(flag: i32) {
    NANCHECK_FLAG.store(i32::from(flag != 0), Ordering::Relaxed);
}

pub fn LAPACKE_get_nancheck() -> i32 {
    let flag = NANCHECK_FLAG.load(Ordering::Relaxed);
    if flag != -1 {
        return flag;
    }
    let enabled = std::env::var_os("LAPACKE_NANCHECK").is_none_or(|env| {
        // Only the zero/nonzero result of atoi is observed.
        let s = env.as_encoded_bytes().trim_ascii_start();
        let digits = match s {
            [b'+' | b'-', digits @ ..] => digits,
            _ => s,
        };
        digits
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .any(|&b| b != b'0')
    });
    let flag = i32::from(enabled);
    NANCHECK_FLAG
        .compare_exchange(-1, flag, Ordering::Relaxed, Ordering::Relaxed)
        .map_or_else(|other| other, |_| flag)
}

pub fn LAPACKE_xerbla(name: &str, info: i32) {
    match info {
        LAPACK_WORK_MEMORY_ERROR => println!("Not enough memory to allocate work array in {name}"),
        LAPACK_TRANSPOSE_MEMORY_ERROR => {
            println!("Not enough memory to transpose matrix in {name}")
        }
        ..0 => println!("Wrong parameter {} in {name}", info.unsigned_abs()),
        _ => (),
    }
}

fn report(name: &str, info: i32) -> Outcome<i32> {
    LAPACKE_xerbla(name, info);
    Ok(info)
}

fn adjust(info: Outcome<i32>) -> Outcome<i32> {
    // A returned negative INFO refers to the Fortran list without the
    // layout argument. XERBLA STOP remains an independent Rust error.
    info.map(|i| if i < 0 { i - 1 } else { i })
}

impl Format {
    fn cols(self) -> i32 {
        match self {
            General(_, n)
            | Band(_, n, ..)
            | Triangular(_, _, n)
            | TriBand(_, _, n, _)
            | Hessenberg(n) => n,
            Packed(..) | PositivePacked(..) | Rectangle(..) => 1,
        }
    }

    fn leading(self) -> Outcome<i32> {
        let m = match self {
            General(m, _) | Triangular(_, _, m) | Hessenberg(m) => m,
            Band(_, _, kl, ku) => kl
                .checked_add(ku)
                .and_then(|k| k.checked_add(1))
                .ok_or(LapackError::IntegerOverflow)?,
            TriBand(_, _, _, kd) => super::super::linear::width(kd)?,
            Packed(_, _, n) | PositivePacked(_, n) | Rectangle(_, _, _, n) => {
                packed_size(n)? as i32
            }
        };
        Ok(m.max(1))
    }
}

struct Column<T> {
    format: Format,
    leading: i32,
    data: Vec<T>,
}

impl<T: Copy + Default> Column<T> {
    fn load(format: Format, src: &[T], ld: i32) -> Outcome<Self> {
        let leading = format.leading()?;
        let len = (leading as usize)
            .checked_mul(dim(format.cols()).max(1))
            .ok_or(LapackError::IntegerOverflow)?;
        let mut data = workspace(len, LapackError::AllocationFailure)?;
        format.trans(LAPACK_ROW_MAJOR, src, ld, &mut data, leading)?;
        Ok(Self {
            format,
            leading,
            data,
        })
    }

    fn restore(&self, dst: &mut [T], ld: i32) -> Outcome<()> {
        self.format
            .trans(LAPACK_COL_MAJOR, &self.data, self.leading, dst, ld)
    }
}

// An operand binds its argument number, transfer direction, optional leading
// dimension, and active storage. The same description is used for NaN checks,
// the two transfers and parameter errors in every precision.
macro_rules! adapt {
    (@copy out,$buf:ident,$x:ident,$ld:expr) => { $buf.restore($x,$ld)?; };
    (@copy read,$buf:ident,$x:ident,$ld:expr) => {};
    (@scan $layout:ident,[$(($pos:literal,$mode:ident,$x:ident,$buf:ident,[$($ld:ident)?],$shape:expr)),+]) => {{
        if LAPACKE_get_nancheck()!=0 {
            $(if $shape.check($layout,$x,interface!(@ld $($ld)?))? {return Ok(-$pos);})+
        }
    }};
    (@run $name:ident,$layout:ident,$call:expr,
       [$(($pos:literal,$mode:ident,$x:ident,$buf:ident,[$($ld:ident)?],$shape:expr)),+]) => {{
        match order($layout) {
            None=>report(stringify!($name),-1),
            Some(true)=> adjust($call),
            Some(false)=>{
                $(if interface!(@ld $($ld)?) < $shape.cols() {
                    return report(stringify!($name),-($pos+1));
                })+
                $(let mut $buf=match Column::load($shape,$x,interface!(@ld $($ld)?)) {
                    Ok(v)=>v,
                    Err(LapackError::AllocationFailure)=>return report(stringify!($name),LAPACK_TRANSPOSE_MEMORY_ERROR),
                    Err(e)=>return Err(e)
                };)+
                let info={
                    $($(let $ld=$buf.leading;)? let $x=&mut $buf.data[..];)+
                    adjust($call)?
                };
                $(adapt!(@copy $mode,$buf,$x,interface!(@ld $($ld)?));)+
                Ok(info)
            }
        }
    }};
}

macro_rules! bindings {
    (@one $src:literal,$t:ident,$high:ident,$work:ident,$op:ident,$args:tt,
        {$family:literal,$owner:ident,[$matrix:tt,rhs($position:literal,$b:ident,$ldb:ident,$n:ident,$nrhs:ident)]}) => {
        bindings!(@one $src,$t,$high,$work,$op,$args,
            {$family,$owner,[$matrix,($position,out,$b,b_t,[$ldb],General($n,$nrhs))]});
    };
    (@one $src:literal,$t:ident,$high:ident,$work:ident,$op:ident,
        ($layout:ident,$($arg:ident $(:$role:ident)?),+),
        {$family:literal,$owner:ident,$operands:tt}) => {
        #[doc=concat!("High-level LAPACKE ",$family," with optional NaN checks. Source: ",$src,".c.")]
        pub fn $high($layout:i32,$($arg:interface!(@t $t,$($role)?)),+) -> Outcome<i32> {
            if order($layout).is_none() {return report(stringify!($high),-1)}
            adapt!(@scan $layout,$operands);
            $work($layout,$($arg),+)
        }
        #[doc=concat!("Middle-level LAPACKE ",$family," with explicit layout conversion. Source: ",$src,"_work.c.")]
        pub fn $work($layout:i32,$($arg:interface!(@t $t,$($role)?)),+) -> Outcome<i32> {
            adapt!(@run $work,$layout,$owner::$op($($arg),+),$operands)
        }
    };
    (fn $s:ident,fn $sw:ident => $S:ident $s_src:literal
     fn $c:ident,fn $cw:ident => $C:ident $c_src:literal
     fn $d:ident,fn $dw:ident => $D:ident $d_src:literal
     fn $z:ident,fn $zw:ident => $Z:ident $z_src:literal
     $args:tt $cfg:tt) => {
        bindings!(@one $s_src,f32,$s,$sw,$S,$args,$cfg);
        bindings!(@one $c_src,Complex32,$c,$cw,$C,$args,$cfg);
        bindings!(@one $d_src,f64,$d,$dw,$D,$args,$cfg);
        bindings!(@one $z_src,Complex64,$z,$zw,$Z,$args,$cfg);
    };
}

fn band_fill(kl: i32, ku: i32) -> Outcome<i32> {
    kl.checked_add(ku).ok_or(LapackError::IntegerOverflow)
}

mod factor;
pub use factor::*;
mod solve;
pub use solve::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_major_argument_indices_precede_transfers() {
        let mut a = [3.; 9];
        let mut b = [4.; 6];
        assert_eq!(
            LAPACKE_dposv_work(LAPACK_ROW_MAJOR, b'L', 3, 2, &mut a, 2, &mut b, 1),
            Ok(-6)
        );
        assert_eq!(
            LAPACKE_dposv_work(LAPACK_ROW_MAJOR, b'L', 3, 2, &mut a, 3, &mut b, 1),
            Ok(-8)
        );
        assert_eq!(LAPACKE_dposv(0, b'L', 3, 2, &mut a, 3, &mut b, 2), Ok(-1));
        assert_eq!(a, [3.; 9]);
        assert_eq!(b, [4.; 6]);
    }
}
