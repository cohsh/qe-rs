//! Shared column-major fixture for the blocked and elementary QR families.
use crate::paired_probe::Native;
use crate::probe_values::ProbeResult;

pub fn run(
    mut observe: impl FnMut(Shape, [i32; 4], &[f64], &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    crate::paired_probe::compare::<146, 6>(|[form, nq, k, side, trans, inc], v, out| {
        observe(Shape::new(form, nq, k, side)?, [nq, k, trans, inc], v, out)
    })
}

pub struct Shape {
    pub which: usize,
    pub m: i32,
    pub n: i32,
    pub mc: i32,
    pub nc: i32,
    pub side: u8,
}

impl Shape {
    pub fn new(form: i32, nq: i32, k: i32, side: i32) -> Result<Self, &'static str> {
        Self::with_width(form, nq, k, side, k, 5)
    }
    pub fn with_width(
        form: i32,
        nq: i32,
        k: i32,
        side: i32,
        width: i32,
        maximum: i32,
    ) -> Result<Self, &'static str> {
        if !(1..=4).contains(&form) || !(0..=maximum).contains(&nq) || !(0..=nq).contains(&k) {
            return Err("invalid reflector shape");
        }
        let side = side as u8;
        let (m, n) = if form <= 2 { (nq, k) } else { (k, nq) };
        let (mc, nc) = if side == b'L' {
            (nq, width)
        } else {
            (width, nq)
        };
        Ok(Self {
            which: form as usize - 1,
            m,
            n,
            mc,
            nc,
            side,
        })
    }
}

pub struct Buffers<T, const W: usize> {
    pub a: [T; 30],
    pub c: [T; 30],
    pub tau: [T; 5],
    pub w: [[T; 6]; W],
}

impl<T: Native, const W: usize> Buffers<T, W> {
    pub fn read(v: &[f64]) -> Self {
        Self {
            a: T::read(v),
            c: T::read(&v[60..]),
            tau: [T::read::<1>(&[-17., 0.])[0]; 5],
            w: [[T::read::<1>(&[-19., 0.])[0]; 6]; W],
        }
    }
}
