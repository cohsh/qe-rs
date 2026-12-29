//! Rust-only source-contract controls for the original Fortran adapter.
//! Direct core comparisons check wiring/alias identity within one Rust profile,
//! not C/Fortran numerical fidelity, ABI qualification or a fitted tolerance.
//! No enabled ensemble, Gaussian or uniform-FP routine is invoked here.

use qe_rs::xc::beef_interface::{
    self, BeefInterfaceConfiguration, BeefInterfaceContext, BeefInterfaceError,
};
use qe_rs::xc::beefun::{self, BeefNormrandDrawOrder, BeefState};
use qe_rs::xc::error::xclib_error;
use qe_rs::xc::glibc_random::{GlibcRandomHost, rand, random, srand};
use std::cell::Cell;
use std::io::{self, Write};

const CANARY: u64 = 0x7ff8_0000_0000_0087;

fn enabled<'a>(state: &'a BeefState, host: &'a GlibcRandomHost) -> BeefInterfaceContext<'a> {
    BeefInterfaceContext::new(BeefInterfaceConfiguration::Enabled {
        state,
        host,
        // Explicit API context only; these tests never invoke enabled ensemble.
        draw_order: BeefNormrandDrawOrder::AngleThenRadius,
    })
}

#[derive(Default)]
struct Output {
    bytes: Vec<u8>,
    writes: usize,
    flushes: usize,
    fail: bool,
}

impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.writes += 1;
        if self.fail {
            return Err(io::Error::other("deliberate source stdio failure"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flushes += 1;
        if self.fail {
            Err(io::Error::other("deliberate source flush failure"))
        } else {
            Ok(())
        }
    }
}

fn raw<const N: usize>(cells: &[Cell<f64>; N]) -> [u64; N] {
    std::array::from_fn(|i| cells[i].get().to_bits())
}

#[test]
fn saved_ionode_is_sticky_and_c_return_is_converted_to_logical() {
    let state = BeefState::default();
    let host = GlibcRandomHost::default();
    let context = enabled(&state, &host);
    let before_host = host.snapshot();
    let mut output = Output::default();
    // Source starts SAVE0. Unsupported type still returns C1 when no printing.
    assert!(
        beef_interface::beef_set_type(
            &context,
            Some(&Cell::new(7)),
            Some(&Cell::new(false)),
            &mut output,
        )
        .unwrap()
    );
    assert_eq!((output.writes, output.flushes), (0, 0));
    assert!(output.bytes.is_empty());
    assert_eq!(state.beeftype.get(), 7);

    output = Output::default();
    assert!(
        beef_interface::beef_set_type(
            &context,
            Some(&Cell::new(0)),
            Some(&Cell::new(true)),
            &mut output,
        )
        .unwrap()
    );
    assert_eq!((output.writes, output.flushes), (5, 1));
    assert!(!output.bytes.is_empty());

    output = Output::default();
    assert!(
        !beef_interface::beef_set_type(
            &context,
            Some(&Cell::new(7)),
            Some(&Cell::new(false)),
            &mut output,
        )
        .unwrap()
    );
    assert_eq!((output.writes, output.flushes), (2, 0));
    assert!(!output.bytes.is_empty());
    assert_eq!(state.beeftype.get(), 7);

    // False did not reset SAVE1. Even write/flush failure preserves the
    // original C success and every later stdio attempt for supported type0.
    output = Output {
        fail: true,
        ..Output::default()
    };
    assert!(
        beef_interface::beef_set_type(
            &context,
            Some(&Cell::new(0)),
            Some(&Cell::new(false)),
            &mut output,
        )
        .unwrap()
    );
    assert_eq!((output.writes, output.flushes), (5, 1));
    assert!(output.bytes.is_empty());
    assert_eq!(state.beeftype.get(), 0);
    assert_eq!(state.beeforder.get(), -1);
    assert_eq!(host.snapshot(), before_host);
}

#[test]
fn interface_save_owners_are_separate_while_c_settings_are_shared() {
    let state = BeefState::default();
    let host = GlibcRandomHost::default();
    let first = enabled(&state, &host);
    let second = enabled(&state, &host);
    let before_host = host.snapshot();
    let mut output = Output::default();
    assert!(
        beef_interface::beef_set_type(
            &first,
            Some(&Cell::new(0)),
            Some(&Cell::new(true)),
            &mut output,
        )
        .unwrap()
    );
    assert_eq!((output.writes, output.flushes), (5, 1));
    output = Output::default();
    assert!(
        beef_interface::beef_set_type(
            &second,
            Some(&Cell::new(7)),
            Some(&Cell::new(false)),
            &mut output,
        )
        .unwrap()
    );
    assert_eq!((output.writes, output.flushes), (0, 0));
    assert_eq!(state.beeftype.get(), 7);
    output = Output::default();
    assert!(
        !beef_interface::beef_set_type(
            &first,
            Some(&Cell::new(7)),
            Some(&Cell::new(false)),
            &mut output,
        )
        .unwrap()
    );
    assert_eq!((output.writes, output.flushes), (2, 0));
    beef_interface::beefsetmode(&first, Some(&Cell::new(29))).unwrap();
    assert_eq!(state.beeforder.get(), 29);
    beef_interface::beefsetmode(&second, Some(&Cell::new(-3))).unwrap();
    assert_eq!(state.beeforder.get(), -3);
    assert_eq!(host.snapshot(), before_host);
}

#[test]
fn no_beef_seven_empty_routines_preserve_words_spans_and_external_state() {
    let context = BeefInterfaceContext::new(BeefInterfaceConfiguration::NoBeef);
    let state = BeefState::default();
    state.beeforder.set(29);
    state.beeftype.set(7);
    let host = GlibcRandomHost::default();
    let _ = random(&host);
    let before_host = host.snapshot();
    let initial = [
        0,
        0x8000_0000_0000_0000,
        1,
        0x0010_0000_0000_0000,
        0x3ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        CANARY,
    ];
    let cells: [Cell<f64>; 8] = std::array::from_fn(|i| Cell::new(f64::from_bits(initial[i])));
    let seed = Cell::new(i32::MIN);
    let mode = Cell::new(-4);
    let addlda = Cell::new(1);
    beef_interface::beefx(
        &context,
        Some(&cells[0]),
        Some(&cells[1]),
        Some(&cells[0]),
        Some(&cells[1]),
        Some(&cells[3]),
        Some(&addlda),
    )
    .unwrap();
    beef_interface::beeflocalcorr(
        &context,
        Some(&cells[4]),
        Some(&cells[5]),
        Some(&cells[4]),
        Some(&cells[5]),
        Some(&cells[6]),
        Some(&addlda),
    )
    .unwrap();
    beef_interface::beeflocalcorrspin(
        &context,
        Some(&cells[0]),
        Some(&cells[2]),
        Some(&cells[1]),
        Some(&cells[0]),
        Some(&cells[2]),
        Some(&cells[0]),
        Some(&cells[2]),
        Some(&addlda),
    )
    .unwrap();
    beef_interface::beefsetmode(&context, Some(&mode)).unwrap();
    beef_interface::beefrandinit(&context, Some(&seed)).unwrap();
    beef_interface::beefrandinitdef(&context).unwrap();
    // Disabled source is assumed-shape and empty, even for short/empty spans.
    beef_interface::beefensemble(&context, Some(&cells[..2]), Some(&cells[1..1])).unwrap();
    assert_eq!(raw(&cells), initial);
    assert_eq!(seed.get(), i32::MIN);
    assert_eq!(mode.get(), -4);
    assert_eq!(addlda.get(), 1);
    assert_eq!((state.beeforder.get(), state.beeftype.get()), (29, 7));
    assert_eq!(host.snapshot(), before_host);

    // Extra safe-Rust unused-NULL controls, not Fortran ABI/association credit.
    beef_interface::beefx(&context, None, None, None, None, None, None).unwrap();
    beef_interface::beeflocalcorr(&context, None, None, None, None, None, None).unwrap();
    beef_interface::beeflocalcorrspin(&context, None, None, None, None, None, None, None, None)
        .unwrap();
    beef_interface::beefsetmode(&context, None).unwrap();
    beef_interface::beefrandinit(&context, None).unwrap();
    beef_interface::beefrandinitdef(&context).unwrap();
    beef_interface::beefensemble(&context, None, None).unwrap();
    assert_eq!(raw(&cells), initial);
    assert_eq!(host.snapshot(), before_host);
}

#[test]
fn no_beef_type_setting_retains_original_fatal_request_and_diagnostic() {
    let context = BeefInterfaceContext::new(BeefInterfaceConfiguration::NoBeef);
    let mut stdout = Output::default();
    let expected = xclib_error(
        b"beef_set_type",
        b"no beef! support for BEEF not compiled",
        1,
    )
    .unwrap_err();
    for inputs in [false, true] {
        let tbeef = Cell::new(0);
        let ionode = Cell::new(true);
        let result = beef_interface::beef_set_type(
            &context,
            inputs.then_some(&tbeef),
            inputs.then_some(&ionode),
            &mut stdout,
        );
        match result {
            Err(BeefInterfaceError::Stop(stop)) => assert_eq!(stop, expected),
            other => panic!("disabled source must request fatal STOP, got {other:?}"),
        }
        assert_eq!(tbeef.get(), 0);
        assert!(ionode.get());
        assert_eq!((stdout.writes, stdout.flushes), (0, 0));
        assert!(stdout.bytes.is_empty());
    }
}

#[test]
fn signed_seed_bits_and_default_seed_use_the_callers_external_shared_stream() {
    let state = BeefState::default();
    let host = GlibcRandomHost::default();
    let control = GlibcRandomHost::default();
    let first = enabled(&state, &host);
    let second = enabled(&state, &host);
    for value in [i32::MIN, -1, 0, 1, i32::MAX] {
        let seed = Cell::new(value);
        let _ = random(&host);
        beef_interface::beefrandinit(&first, Some(&seed)).unwrap();
        srand(u32::from_ne_bytes(value.to_ne_bytes()), &control);
        assert_eq!(seed.get(), value);
        assert_eq!(host.snapshot(), control.snapshot());
        assert_eq!(random(&host), i64::from(rand(&control)));
        assert_eq!(i64::from(rand(&host)), random(&control));
        assert_eq!(host.snapshot(), control.snapshot());
    }
    let _ = random(&host);
    let before = host.snapshot();
    assert!(matches!(
        beef_interface::beefrandinit(&second, None),
        Err(BeefInterfaceError::Null {
            routine: "beefrandinit",
            argument: "seed"
        })
    ));
    assert_eq!(host.snapshot(), before);
    beef_interface::beefrandinitdef(&second).unwrap();
    srand(1, &control);
    assert_eq!(host.snapshot(), control.snapshot());
    assert_eq!(random(&host), i64::from(rand(&control)));
    assert_eq!(host.snapshot(), control.snapshot());
    assert_eq!((state.beeforder.get(), state.beeftype.get()), (-1, 0));
}

fn numeric_bank() -> [Cell<f64>; 8] {
    let values = [
        0.9,
        0.013,
        0.31,
        f64::from_bits(CANARY),
        f64::from_bits(CANARY),
        f64::from_bits(CANARY),
        f64::from_bits(CANARY),
        f64::from_bits(CANARY),
    ];
    std::array::from_fn(|i| Cell::new(values[i]))
}

fn mapped_cells(bank: &[Cell<f64>; 8], indices: [usize; 8]) -> [Option<&Cell<f64>>; 8] {
    indices.map(|i| Some(&bank[i]))
}

#[test]
fn three_compute_delegates_keep_original_argument_and_alias_wiring() {
    let state = BeefState::default();
    let core_state = BeefState::default();
    let host = GlibcRandomHost::default();
    let context = enabled(&state, &host);
    let before_host = host.snapshot();
    for mode in [-1, -2, -3, 0] {
        for flag in [0, 1] {
            for alias in [false, true] {
                beef_interface::beefsetmode(&context, Some(&Cell::new(mode))).unwrap();
                beefun::beefsetmode_(&core_state, Some(&Cell::new(mode))).unwrap();
                let addlda = Cell::new(flag);
                for routine in 0..3 {
                    let actual = numeric_bank();
                    let expected = numeric_bank();
                    let (e, dr, dg, drup, drdown) = match (routine, alias) {
                        (0, true) => (1, 0, 0, 5, 6),
                        (1, true) => (0, 0, 1, 5, 6),
                        (2, true) => (0, 4, 2, 2, 0),
                        _ => (3, 4, 7, 5, 6),
                    };
                    let indices = [0, 1, 2, e, dr, drup, drdown, dg];
                    let [r, g, z, out, d, up, down, grad] = mapped_cells(&actual, indices);
                    let [cr, cg, cz, cout, cd, cup, cdown, cgrad] =
                        mapped_cells(&expected, indices);
                    match routine {
                        0 => {
                            beef_interface::beefx(&context, r, g, out, d, grad, Some(&addlda))
                                .unwrap();
                            beefun::beefx_(&core_state, cr, cg, cout, cd, cgrad, Some(&addlda))
                                .unwrap();
                        }
                        1 => {
                            beef_interface::beeflocalcorr(
                                &context,
                                r,
                                g,
                                out,
                                d,
                                grad,
                                Some(&addlda),
                            )
                            .unwrap();
                            beefun::beeflocalcorr_(
                                &core_state,
                                cr,
                                cg,
                                cout,
                                cd,
                                cgrad,
                                Some(&addlda),
                            )
                            .unwrap();
                        }
                        _ => {
                            beef_interface::beeflocalcorrspin(
                                &context,
                                r,
                                z,
                                g,
                                out,
                                up,
                                down,
                                grad,
                                Some(&addlda),
                            )
                            .unwrap();
                            beefun::beeflocalcorrspin_(
                                &core_state,
                                cr,
                                cz,
                                cg,
                                cout,
                                cup,
                                cdown,
                                cgrad,
                                Some(&addlda),
                            )
                            .unwrap();
                        }
                    }
                    // Exact identity within the same Rust backend catches
                    // argument order, output alias and current-r re-read wiring.
                    // This is not an independent numerical oracle or C/Fortran
                    // error test, and applies no new tolerance or class escape.
                    assert_eq!(raw(&actual), raw(&expected));
                }
            }
        }
    }
    assert_eq!(host.snapshot(), before_host);
}
