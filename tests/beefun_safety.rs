//! Original BEEF pointer, state and stdio contracts. These tests do not compare
//! C/Rust scientific outputs or establish a numerical acceptance threshold.
use qe_rs::xc::beefun::{
    BeefPointerAccess, BeefSafetyError, BeefState, beef_set_type_, beeflocalcorr_,
    beeflocalcorrpot_, beeflocalcorrpotspin_, beeflocalcorrspin_, beefsetmode_, beefx_, beefxpot_,
};
use std::cell::Cell;
use std::fmt::Debug;
use std::io::{self, Write};

const CANARY: u64 = 0x7ff8_0000_0000_0041;

fn canary() -> Cell<f64> {
    Cell::new(f64::from_bits(CANARY))
}

fn assert_null<T: Debug>(
    result: Result<T, BeefSafetyError>,
    expected_routine: &str,
    expected_argument: &str,
    expected_access: BeefPointerAccess,
) {
    match result {
        Err(BeefSafetyError::Null {
            routine,
            argument,
            access,
        }) => {
            assert_eq!(routine, expected_routine);
            assert_eq!(argument, expected_argument);
            assert_eq!(access, expected_access);
        }
        other => panic!("expected the reached source NULL access, received {other:?}"),
    }
}

#[derive(Default)]
struct Output {
    attempts: Vec<Vec<u8>>,
    bytes: Vec<u8>,
    flushes: usize,
    fail_writes: bool,
    fail_flush: bool,
}

impl Write for Output {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.attempts.push(bytes.to_vec());
        if self.fail_writes {
            return Err(io::Error::other("deliberate source stdio write failure"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flushes += 1;
        if self.fail_flush {
            Err(io::Error::other("deliberate source stdio flush failure"))
        } else {
            Ok(())
        }
    }
}

fn original_stdout_events() -> Vec<Vec<u8>> {
    // beefleg.h defines a 74-asterisk marker; puts appends its own newline.
    let marker = "*".repeat(74);
    vec![
        format!("\n     {marker}\n").into_bytes(),
        b"     Initializing libbeef V0.1.2 ".to_vec(),
        b"with the BEEF-vdW functional.\n".to_vec(),
        b"     Citation: Wellendorff et al., PRB 85, 235149 (2012).\n".to_vec(),
        format!("     {marker}\n\n").into_bytes(),
    ]
}

#[test]
fn settings_start_at_source_defaults_and_instances_do_not_reset_each_other() {
    let first = BeefState::default();
    let second = BeefState::default();
    assert_eq!(first.beeforder.get(), -1);
    assert_eq!(first.beeftype.get(), 0);
    assert_eq!(second.beeforder.get(), -1);
    assert_eq!(second.beeftype.get(), 0);
    for mode in [i32::MIN, -4, -3, -2, -1, 0, 29, 30, i32::MAX] {
        beefsetmode_(&first, Some(&Cell::new(mode))).unwrap();
        assert_eq!(first.beeforder.get(), mode);
        assert_eq!(second.beeforder.get(), -1);
    }
    let mut output = Output::default();
    assert_eq!(
        beef_set_type_(
            &first,
            Some(&Cell::new(i32::MIN)),
            Some(&Cell::new(0)),
            &mut output,
        )
        .unwrap(),
        1,
    );
    assert_eq!(first.beeftype.get(), i32::MIN);
    assert_eq!(first.beeforder.get(), i32::MAX);
    assert_eq!(second.beeftype.get(), 0);
    assert_eq!(second.beeforder.get(), -1);
}

#[test]
fn setter_null_loads_preserve_exactly_the_preceding_state_writes() {
    let state = BeefState::default();
    state.beeforder.set(-4);
    state.beeftype.set(7);
    assert_null(
        beefsetmode_(&state, None),
        "beefsetmode_",
        "mode",
        BeefPointerAccess::Load,
    );
    assert_eq!(state.beeforder.get(), -4);
    let mut output = Output::default();
    assert_null(
        beef_set_type_(&state, None, None, &mut output),
        "beef_set_type_",
        "tbeef",
        BeefPointerAccess::Load,
    );
    assert_eq!(state.beeftype.get(), 7);
    assert_null(
        beef_set_type_(&state, Some(&Cell::new(3)), None, &mut output),
        "beef_set_type_",
        "ionode",
        BeefPointerAccess::Load,
    );
    // beeftype is written before the original *ionode read; no rollback.
    assert_eq!(state.beeftype.get(), 3);
    assert_eq!(state.beeforder.get(), -4);
    assert!(output.attempts.is_empty());
    assert_eq!(output.flushes, 0);
}

#[test]
fn supported_type_prints_original_five_events_and_flushes_once() {
    let state = BeefState::default();
    state.beeftype.set(8);
    let mut output = Output::default();
    assert_eq!(
        beef_set_type_(
            &state,
            Some(&Cell::new(0)),
            Some(&Cell::new(-1)),
            &mut output,
        )
        .unwrap(),
        1,
    );
    let events = original_stdout_events();
    assert_eq!(output.attempts, events);
    assert_eq!(output.bytes, events.concat());
    assert_eq!(output.flushes, 1);
    assert_eq!(state.beeftype.get(), 0);
}

#[test]
fn stdio_errors_do_not_skip_later_events_flush_or_original_return() {
    let state = BeefState::default();
    let mut output = Output {
        fail_writes: true,
        fail_flush: true,
        ..Output::default()
    };
    assert_eq!(
        beef_set_type_(
            &state,
            Some(&Cell::new(0)),
            Some(&Cell::new(1)),
            &mut output,
        )
        .unwrap(),
        1,
    );
    assert_eq!(output.attempts, original_stdout_events());
    assert!(output.bytes.is_empty());
    assert_eq!(output.flushes, 1);

    let mut unsupported = Output {
        fail_writes: true,
        fail_flush: true,
        ..Output::default()
    };
    assert_eq!(
        beef_set_type_(
            &state,
            Some(&Cell::new(4)),
            Some(&Cell::new(1)),
            &mut unsupported,
        )
        .unwrap(),
        0,
    );
    assert_eq!(unsupported.attempts, original_stdout_events()[..2]);
    assert_eq!(unsupported.flushes, 0);
    assert_eq!(state.beeftype.get(), 4);
}

#[test]
fn partial_stdio_failure_keeps_prefix_and_attempts_all_remaining_events() {
    #[derive(Default)]
    struct PartialFailure {
        attempts: Vec<Vec<u8>>,
        bytes: Vec<u8>,
        flushes: usize,
    }
    impl Write for PartialFailure {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.attempts.push(bytes.to_vec());
            if self.attempts.len() == 1 {
                let length = bytes.len().min(3);
                self.bytes.extend_from_slice(&bytes[..length]);
                Ok(length)
            } else {
                Err(io::Error::other("deliberate failure after partial prefix"))
            }
        }
        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            Err(io::Error::other("deliberate flush failure"))
        }
    }
    let state = BeefState::default();
    let mut output = PartialFailure::default();
    assert_eq!(
        beef_set_type_(
            &state,
            Some(&Cell::new(0)),
            Some(&Cell::new(1)),
            &mut output,
        )
        .unwrap(),
        1,
    );
    let events = original_stdout_events();
    assert_eq!(output.bytes, events[0][..3]);
    assert_eq!(output.attempts.len(), 6);
    assert_eq!(output.attempts[0], events[0]);
    assert_eq!(output.attempts[1], events[0][3..]);
    assert_eq!(output.attempts[2..], events[1..]);
    assert_eq!(output.flushes, 1);
}

#[test]
fn unsupported_type_retains_state_prints_only_prefix_and_does_not_flush() {
    let state = BeefState::default();
    for tbeef in [i32::MIN, -1, 1, i32::MAX] {
        for ionode in [i32::MIN, -1, 1, i32::MAX] {
            let mut output = Output::default();
            assert_eq!(
                beef_set_type_(
                    &state,
                    Some(&Cell::new(tbeef)),
                    Some(&Cell::new(ionode)),
                    &mut output,
                )
                .unwrap(),
                0,
            );
            assert_eq!(state.beeftype.get(), tbeef);
            assert_eq!(state.beeforder.get(), -1);
            assert_eq!(output.attempts, original_stdout_events()[..2]);
            assert_eq!(output.flushes, 0);
        }
    }
}

#[test]
fn zero_ionode_returns_one_for_any_type_without_touching_stdout() {
    struct NoIo;
    impl Write for NoIo {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            panic!("ionode0 must not write stdout")
        }
        fn flush(&mut self) -> io::Result<()> {
            panic!("ionode0 must not flush stdout")
        }
    }
    let state = BeefState::default();
    state.beeforder.set(-3);
    for tbeef in [i32::MIN, -1, 0, 1, i32::MAX] {
        assert_eq!(
            beef_set_type_(
                &state,
                Some(&Cell::new(tbeef)),
                Some(&Cell::new(0)),
                &mut NoIo,
            )
            .unwrap(),
            1,
        );
        assert_eq!(state.beeftype.get(), tbeef);
        assert_eq!(state.beeforder.get(), -3);
    }
}

#[test]
fn integer_pointer_alias_is_read_after_the_original_state_store() {
    let state = BeefState::default();
    let mut output = Output::default();
    // ionode aliases the state cell initially containing0. The assignment of7
    // precedes *ionode, so the original branch observes nonzero and returns0.
    assert_eq!(
        beef_set_type_(
            &state,
            Some(&Cell::new(7)),
            Some(&state.beeftype),
            &mut output,
        )
        .unwrap(),
        0,
    );
    assert_eq!(output.attempts, original_stdout_events()[..2]);
    assert_eq!(output.flushes, 0);
    beefsetmode_(&state, Some(&state.beeftype)).unwrap();
    assert_eq!(state.beeforder.get(), 7);
    beefsetmode_(&state, Some(&state.beeforder)).unwrap();
    assert_eq!(state.beeforder.get(), 7);
}

#[test]
fn invalid_type_skips_source_switch_bodies_without_eager_access_checks() {
    let state = BeefState::default();
    for mode in [i32::MIN, -4, -3, -2, -1] {
        state.beeforder.set(mode);
        for tbeef in [i32::MIN, -1, 1, i32::MAX] {
            state.beeftype.set(tbeef);
            let cell = canary();
            beefx_(&state, None, None, None, None, None, None).unwrap();
            beeflocalcorr_(&state, None, None, None, None, None, None).unwrap();
            beefxpot_(&state, None, None, None, None).unwrap();
            beeflocalcorrpot_(&state, None, None, None, None).unwrap();
            beeflocalcorrspin_(&state, None, None, None, None, None, None, None, None).unwrap();
            beeflocalcorrpotspin_(&state, None, None, None, None, None).unwrap();
            beefx_(
                &state,
                None,
                None,
                Some(&cell),
                Some(&cell),
                Some(&cell),
                None,
            )
            .unwrap();
            beeflocalcorr_(
                &state,
                None,
                None,
                Some(&cell),
                Some(&cell),
                Some(&cell),
                None,
            )
            .unwrap();
            beefxpot_(&state, None, None, Some(&cell), None).unwrap();
            beeflocalcorrpot_(&state, None, None, Some(&cell), None).unwrap();
            beeflocalcorrspin_(
                &state,
                None,
                None,
                None,
                Some(&cell),
                Some(&cell),
                Some(&cell),
                Some(&cell),
                None,
            )
            .unwrap();
            beeflocalcorrpotspin_(&state, None, None, None, Some(&cell), None).unwrap();
            assert_eq!(cell.get().to_bits(), CANARY);
        }
    }
    // Exchange dispatches on type before using even an invalid positive order.
    // Correlation's positive-order zero path is tested separately below.
    state.beeftype.set(-1);
    for mode in [0, 30, i32::MAX] {
        state.beeforder.set(mode);
        let cell = canary();
        beefx_(
            &state,
            None,
            None,
            Some(&cell),
            Some(&cell),
            Some(&cell),
            None,
        )
        .unwrap();
        beefxpot_(&state, None, None, Some(&cell), None).unwrap();
        assert_eq!(cell.get().to_bits(), CANARY);
    }
}

#[test]
fn nonnegative_correlation_orders_zero_before_type_or_input_access() {
    let state = BeefState::default();
    for mode in [0, 1, 29, 30, i32::MAX] {
        state.beeforder.set(mode);
        for tbeef in [i32::MIN, -1, 0, 1, i32::MAX] {
            state.beeftype.set(tbeef);
            let e = canary();
            let dr = canary();
            let dg = canary();
            beeflocalcorr_(&state, None, None, Some(&e), Some(&dr), Some(&dg), None).unwrap();
            assert_eq!(
                [e.get().to_bits(), dr.get().to_bits(), dg.get().to_bits()],
                [0; 3]
            );
            e.set(f64::from_bits(CANARY));
            beeflocalcorrpot_(&state, None, None, Some(&e), None).unwrap();
            assert_eq!(e.get().to_bits(), 0);
            let drup = canary();
            let drdown = canary();
            e.set(f64::from_bits(CANARY));
            dg.set(f64::from_bits(CANARY));
            beeflocalcorrspin_(
                &state,
                None,
                None,
                None,
                Some(&e),
                Some(&drup),
                Some(&drdown),
                Some(&dg),
                None,
            )
            .unwrap();
            assert_eq!(
                [
                    e.get().to_bits(),
                    drup.get().to_bits(),
                    drdown.get().to_bits(),
                    dg.get().to_bits()
                ],
                [0; 4],
            );
            e.set(f64::from_bits(CANARY));
            beeflocalcorrpotspin_(&state, None, None, None, Some(&e), None).unwrap();
            assert_eq!(e.get().to_bits(), 0);
        }
    }
}

#[test]
fn correlation_zero_paths_keep_the_partial_stores_before_null_output() {
    let state = BeefState::default();
    state.beeforder.set(0);
    state.beeftype.set(i32::MIN);
    let e = canary();
    let dg = canary();
    assert_null(
        beeflocalcorr_(&state, None, None, Some(&e), None, Some(&dg), None),
        "beeflocalcorr_",
        "dr",
        BeefPointerAccess::Store,
    );
    assert_eq!(e.get().to_bits(), 0);
    assert_eq!(dg.get().to_bits(), CANARY);
    let drup = canary();
    e.set(f64::from_bits(CANARY));
    assert_null(
        beeflocalcorrspin_(
            &state,
            None,
            None,
            None,
            Some(&e),
            Some(&drup),
            None,
            Some(&dg),
            None,
        ),
        "beeflocalcorrspin_",
        "drdown",
        BeefPointerAccess::Store,
    );
    assert_eq!(e.get().to_bits(), 0);
    assert_eq!(drup.get().to_bits(), 0);
    assert_eq!(dg.get().to_bits(), CANARY);
    assert_null(
        beeflocalcorrpot_(&state, None, None, None, None),
        "beeflocalcorrpot_",
        "e",
        BeefPointerAccess::Store,
    );
    assert_null(
        beeflocalcorrpotspin_(&state, None, None, None, None, None),
        "beeflocalcorrpotspin_",
        "e",
        BeefPointerAccess::Store,
    );
}

#[test]
fn exchange_loads_density_then_gradient_even_when_outputs_will_be_zero() {
    let state = BeefState::default();
    state.beeforder.set(-4);
    let r = Cell::new(1.0);
    assert_null(
        beefx_(&state, None, None, None, None, None, None),
        "beefx_",
        "r",
        BeefPointerAccess::Load,
    );
    assert_null(
        beefx_(&state, Some(&r), None, None, None, None, None),
        "beefx_",
        "g",
        BeefPointerAccess::Load,
    );
    assert_null(
        beefxpot_(&state, None, None, None, None),
        "beefxpot_",
        "r",
        BeefPointerAccess::Load,
    );
    assert_null(
        beefxpot_(&state, Some(&r), None, None, None),
        "beefxpot_",
        "g",
        BeefPointerAccess::Load,
    );
}

#[test]
fn negative_correlation_zero_modes_still_read_setup_inputs() {
    let state = BeefState::default();
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    for mode in [i32::MIN, -4] {
        state.beeforder.set(mode);
        assert_null(
            beeflocalcorr_(&state, None, None, None, None, None, None),
            "beeflocalcorr_",
            "r",
            BeefPointerAccess::Load,
        );
        assert_null(
            beeflocalcorr_(&state, Some(&r), None, None, None, None, None),
            "beeflocalcorr_",
            "g",
            BeefPointerAccess::Load,
        );
        assert_null(
            beeflocalcorrpot_(&state, Some(&r), None, None, None),
            "beeflocalcorrpot_",
            "g",
            BeefPointerAccess::Load,
        );
        assert_null(
            beeflocalcorrspin_(
                &state,
                Some(&r),
                None,
                Some(&g),
                None,
                None,
                None,
                None,
                None,
            ),
            "beeflocalcorrspin_",
            "z",
            BeefPointerAccess::Load,
        );
        assert_null(
            beeflocalcorrpotspin_(&state, Some(&r), None, Some(&g), None, None),
            "beeflocalcorrpotspin_",
            "z",
            BeefPointerAccess::Load,
        );
    }
}

#[test]
fn negative_exchange_modes_retain_source_output_store_order() {
    let state = BeefState::default();
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    for mode in [i32::MIN, -4, -3, -2] {
        state.beeforder.set(mode);
        let e = canary();
        let dr = canary();
        assert_null(
            beefx_(&state, Some(&r), Some(&g), Some(&e), Some(&dr), None, None),
            "beefx_",
            "dg",
            BeefPointerAccess::Store,
        );
        assert_eq!(dr.get().to_bits(), 0);
        assert_eq!(e.get().to_bits(), CANARY);
        assert_null(
            beefxpot_(&state, Some(&r), Some(&g), None, None),
            "beefxpot_",
            "e",
            BeefPointerAccess::Store,
        );
    }
}

#[test]
fn standard_expansion_reads_addlda_before_any_external_output_store() {
    let state = BeefState::default();
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    let z = Cell::new(0.2);
    let cell = canary();
    assert_null(
        beefx_(
            &state,
            Some(&r),
            Some(&g),
            Some(&cell),
            Some(&cell),
            Some(&cell),
            None,
        ),
        "beefx_",
        "addlda",
        BeefPointerAccess::Load,
    );
    assert_null(
        beefxpot_(&state, Some(&r), Some(&g), Some(&cell), None),
        "beefxpot_",
        "addlda",
        BeefPointerAccess::Load,
    );
    assert_null(
        beeflocalcorr_(
            &state,
            Some(&r),
            Some(&g),
            Some(&cell),
            Some(&cell),
            Some(&cell),
            None,
        ),
        "beeflocalcorr_",
        "addlda",
        BeefPointerAccess::Load,
    );
    assert_null(
        beeflocalcorrpot_(&state, Some(&r), Some(&g), Some(&cell), None),
        "beeflocalcorrpot_",
        "addlda",
        BeefPointerAccess::Load,
    );
    assert_null(
        beeflocalcorrspin_(
            &state,
            Some(&r),
            Some(&z),
            Some(&g),
            Some(&cell),
            Some(&cell),
            Some(&cell),
            Some(&cell),
            None,
        ),
        "beeflocalcorrspin_",
        "addlda",
        BeefPointerAccess::Load,
    );
    assert_null(
        beeflocalcorrpotspin_(&state, Some(&r), Some(&z), Some(&g), Some(&cell), None),
        "beeflocalcorrpotspin_",
        "addlda",
        BeefPointerAccess::Load,
    );
    assert_eq!(cell.get().to_bits(), CANARY);
}

#[test]
fn other_negative_correlation_modes_do_not_read_addlda() {
    let state = BeefState::default();
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    let z = Cell::new(0.2);
    for mode in [i32::MIN, -4, -3, -2] {
        state.beeforder.set(mode);
        assert_null(
            beeflocalcorr_(&state, Some(&r), Some(&g), None, None, None, None),
            "beeflocalcorr_",
            "e",
            BeefPointerAccess::Store,
        );
        assert_null(
            beeflocalcorrpot_(&state, Some(&r), Some(&g), None, None),
            "beeflocalcorrpot_",
            "e",
            BeefPointerAccess::Store,
        );
        assert_null(
            beeflocalcorrspin_(
                &state,
                Some(&r),
                Some(&z),
                Some(&g),
                None,
                None,
                None,
                None,
                None,
            ),
            "beeflocalcorrspin_",
            "e",
            BeefPointerAccess::Store,
        );
        assert_null(
            beeflocalcorrpotspin_(&state, Some(&r), Some(&z), Some(&g), None, None),
            "beeflocalcorrpotspin_",
            "e",
            BeefPointerAccess::Store,
        );
    }
}

#[test]
fn every_valid_basis_reaches_the_original_first_store_without_addlda() {
    let state = BeefState::default();
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    for mode in 0..30 {
        state.beeforder.set(mode);
        assert_null(
            beefx_(&state, Some(&r), Some(&g), None, None, None, None),
            "beefx_",
            "dr",
            BeefPointerAccess::Store,
        );
        assert_null(
            beefxpot_(&state, Some(&r), Some(&g), None, None),
            "beefxpot_",
            "e",
            BeefPointerAccess::Store,
        );
    }
}

#[test]
fn invalid_basis_reports_unassigned_local_or_table_index_without_zero_answer() {
    let state = BeefState::default();
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    for mode in [30, 31, i32::MAX] {
        state.beeforder.set(mode);
        let cell = canary();
        assert!(matches!(
            beefx_(
                &state,
                Some(&r),
                Some(&g),
                Some(&cell),
                Some(&cell),
                Some(&cell),
                None
            ),
            Err(BeefSafetyError::UnassignedLocal {
                routine: "beefx_",
                variable: "dl"
            }),
        ));
        match beefxpot_(&state, Some(&r), Some(&g), Some(&cell), None) {
            Err(BeefSafetyError::TableIndex {
                routine,
                table,
                index,
                length,
            }) => {
                assert_eq!(routine, "beefxpot_");
                assert_eq!(table, "Ln");
                assert_eq!(index, mode);
                assert_eq!(length, 30);
            }
            other => panic!("expected the reached Ln bounds error, received {other:?}"),
        }
        assert_eq!(cell.get().to_bits(), CANARY);
        assert_eq!(state.beeforder.get(), mode);
    }
}

#[test]
fn correlation_density_is_reloaded_after_an_aliased_energy_store() {
    let state = BeefState::default();
    state.beeforder.set(-2);
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    let z = Cell::new(0.2);
    let e = canary();
    let dr = canary();
    let dg = canary();
    beeflocalcorr_(
        &state,
        Some(&r),
        Some(&g),
        Some(&e),
        Some(&dr),
        Some(&dg),
        None,
    )
    .unwrap();
    let shared = Cell::new(r.get());
    let alias_dr = canary();
    let alias_dg = canary();
    beeflocalcorr_(
        &state,
        Some(&shared),
        Some(&g),
        Some(&shared),
        Some(&alias_dr),
        Some(&alias_dg),
        None,
    )
    .unwrap();
    assert!(e.get().is_finite() && e.get() != 0.0 && e.get() != r.get());
    assert!(dg.get().is_finite() && dg.get() != 0.0);
    assert_eq!(shared.get().to_bits(), e.get().to_bits());
    assert_eq!(alias_dr.get().to_bits(), dr.get().to_bits());
    assert_ne!(alias_dg.get().to_bits(), dg.get().to_bits());

    let drup = canary();
    let drdown = canary();
    beeflocalcorrspin_(
        &state,
        Some(&r),
        Some(&z),
        Some(&g),
        Some(&e),
        Some(&drup),
        Some(&drdown),
        Some(&dg),
        None,
    )
    .unwrap();
    let shared = Cell::new(r.get());
    let alias_drup = canary();
    let alias_drdown = canary();
    beeflocalcorrspin_(
        &state,
        Some(&shared),
        Some(&z),
        Some(&g),
        Some(&shared),
        Some(&alias_drup),
        Some(&alias_drdown),
        Some(&alias_dg),
        None,
    )
    .unwrap();
    assert!(e.get().is_finite() && e.get() != 0.0 && e.get() != r.get());
    assert!(dg.get().is_finite() && dg.get() != 0.0);
    assert_eq!(shared.get().to_bits(), e.get().to_bits());
    assert_eq!(alias_drup.get().to_bits(), drup.get().to_bits());
    assert_eq!(alias_drdown.get().to_bits(), drdown.get().to_bits());
    assert_ne!(alias_dg.get().to_bits(), dg.get().to_bits());
}

#[test]
fn aliased_outputs_retain_the_last_source_store() {
    let state = BeefState::default();
    let r = Cell::new(1.0);
    let g = Cell::new(0.25);
    let z = Cell::new(0.2);
    let e = canary();
    let dr = canary();
    let dg = canary();
    let shared = canary();
    state.beeforder.set(0);
    beefx_(
        &state,
        Some(&r),
        Some(&g),
        Some(&e),
        Some(&dr),
        Some(&dg),
        None,
    )
    .unwrap();
    beefx_(
        &state,
        Some(&r),
        Some(&g),
        Some(&shared),
        Some(&shared),
        Some(&shared),
        None,
    )
    .unwrap();
    assert_eq!(shared.get().to_bits(), e.get().to_bits());

    state.beeforder.set(-2);
    beeflocalcorr_(
        &state,
        Some(&r),
        Some(&g),
        Some(&e),
        Some(&dr),
        Some(&dg),
        None,
    )
    .unwrap();
    beeflocalcorr_(
        &state,
        Some(&r),
        Some(&g),
        Some(&shared),
        Some(&shared),
        Some(&shared),
        None,
    )
    .unwrap();
    assert_eq!(shared.get().to_bits(), dg.get().to_bits());

    let drup = canary();
    let drdown = canary();
    beeflocalcorrspin_(
        &state,
        Some(&r),
        Some(&z),
        Some(&g),
        Some(&e),
        Some(&drup),
        Some(&drdown),
        Some(&dg),
        None,
    )
    .unwrap();
    beeflocalcorrspin_(
        &state,
        Some(&r),
        Some(&z),
        Some(&g),
        Some(&shared),
        Some(&shared),
        Some(&shared),
        Some(&shared),
        None,
    )
    .unwrap();
    assert_eq!(shared.get().to_bits(), dg.get().to_bits());
}
