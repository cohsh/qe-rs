//! Serial inputs shared by the high and middle-level LAPACKE system tests.
use crate::paired_probe::Native;
use crate::probe_values::ProbeResult;
use qe_rs::lapack::lapacke::{LAPACK_ROW_MAJOR, LAPACKE_get_nancheck, LAPACKE_set_nancheck};

#[derive(Clone, Copy)]
pub struct Case<'a> {
    pub layout: i32,
    pub n: i32,
    pub m: i32,
    pub nrhs: i32,
    pub kd: i32,
    pub kl: i32,
    pub ku: i32,
    pub uplo: u8,
    pub trans: u8,
    pub diag: u8,
    pub middle: bool,
    pub ldb: i32,
    values: &'a [f64],
}

impl Case<'_> {
    pub fn arrays<T: Native>(&self, slot: usize) -> ([T; 35], [T; 20]) {
        (
            T::read(&self.values[slot * 70..]),
            T::read(&self.values[280..]),
        )
    }
}

pub fn systems(
    factors: bool,
    mut visit: impl FnMut(Case<'_>, &mut Vec<f64>) -> ProbeResult,
) -> ProbeResult {
    crate::paired_probe::compare::<332, 12>(
        |[
            layout,
            n,
            m,
            nrhs,
            kd,
            kl,
            ku,
            uplo,
            trans,
            diag,
            middle,
            flag,
        ],
         v,
         result| {
            LAPACKE_set_nancheck(flag);
            if !factors {
                result.push(f64::from(LAPACKE_get_nancheck()));
            }
            visit(
                Case {
                    layout,
                    n,
                    m,
                    nrhs,
                    kd,
                    kl,
                    ku,
                    uplo: uplo as u8,
                    trans: trans as u8,
                    diag: diag as u8,
                    middle: middle != 0,
                    ldb: if layout == LAPACK_ROW_MAJOR { 4 } else { 6 },
                    values: v,
                },
                result,
            )
        },
    )
}

/// Additional outputs of LU and equilibration. Initial values guard early returns.
pub struct Factors<R> {
    pub ipiv: [i32; 5],
    pub r: [R; 5],
    pub c: [R; 5],
    pub row: R,
    pub col: R,
    pub amax: R,
}

impl<R: Copy + From<i16> + Into<f64>> Factors<R> {
    pub fn new(n: i32) -> Self {
        Self {
            ipiv: [n.max(1), 2, 3, 4, 5],
            r: [R::from(-31); 5],
            c: [R::from(-33); 5],
            row: R::from(-21),
            col: R::from(-23),
            amax: R::from(-25),
        }
    }
    pub fn append(&self, out: &mut Vec<f64>) {
        out.extend(self.ipiv.map(f64::from));
        out.extend(
            self.r
                .into_iter()
                .chain(self.c)
                .chain([self.row, self.col, self.amax])
                .map(Into::<f64>::into),
        );
    }
}

// Use the same guard layout for all precisions, retaining immutable inputs.
// Each precision's result stream is emitted in original driver order.
#[macro_export]
macro_rules! system_cases {
    (@one $spec:ident,$result:expr,$t:ty,$r:ty,$label:literal,$slot:literal,
      ($a:ident,$b:ident,$aux:ident),
      [$m:ident,$n:ident,$($band:ident,)* &$array:ident,$ld:literal,$scales:ident],
      $high:ident,$work:ident) => {
        system_cases!(@one $spec,$result,$t,$r,$label,$slot,($a,$b,$aux),
            [$m,$n,$($band,)* &$array,$ld,&mut $scales.r,&mut $scales.c,&mut $scales.row,
             &mut $scales.col,&mut $scales.amax],$high,$work);
    };
    (@one $spec:ident,$result:expr,$t:ty,$r:ty,$label:literal,$slot:literal,
     ($a:ident,$b:ident $(,$aux:ident)?),[$($args:expr),+],$high:ident,$work:ident) => {{
        #[allow(unused_mut, reason="Some calls leave one or both matrices read-only")]
        let (mut $a,mut $b)=$spec.arrays::<$t>($slot);
        $(#[allow(unused_mut,reason="Only factorizations update pivots")]
          let mut $aux=$crate::lapacke_cases::Factors::<$r>::new($spec.n);)?
        let function=if $spec.middle {$work} else {$high};
        let info=function($spec.layout,$($args),+).map_err(|e|format!("{}: {e}",$label))?;
        let output=&mut $result;
        output.push(f64::from(info));
        $($aux.append(output);)?
        <$t>::append(output,&$a);
        <$t>::append(output,&$b);
    }};
    ($spec:ident,$result:ident,$bindings:tt, $(
       $label:literal $slot:literal $args:tt
       $s:ident $sw:ident $c:ident $cw:ident $d:ident $dw:ident $z:ident $zw:ident
    )+) => {{
        let mut groups:[Vec<f64>;4]=std::array::from_fn(|_|Vec::new());
        $(
            system_cases!(@one $spec,groups[0],f32,f32,$label,$slot,$bindings,$args,$s,$sw);
            system_cases!(@one $spec,groups[1],Complex32,f32,$label,$slot,$bindings,$args,$c,$cw);
            system_cases!(@one $spec,groups[2],f64,f64,$label,$slot,$bindings,$args,$d,$dw);
            system_cases!(@one $spec,groups[3],Complex64,f64,$label,$slot,$bindings,$args,$z,$zw);
        )+
        for group in groups { $result.extend(group); }
    }};
}
