//! Rust-only RNG ownership, reached-access and per-sample alias controls.
//! These checks cover state transitions and access rules. They do not establish statistical accuracy.
use qe_rs::xc::beefun::{
    BeefNormrandDrawOrder, BeefPointerAccess, BeefRngSafetyError, BeefSafetyError, beefensemble_,
    beefrandinit_, beefrandinitdef_, normrand, unirandex0, unirandinc0,
};
use qe_rs::xc::glibc_random::{GlibcRandomHost, rand, random, srand};
use std::cell::Cell;
use std::hint::black_box;

const CANARY: u64 = 0x7ff8_0000_0000_0063;
const DRAW_ORDERS: [BeefNormrandDrawOrder; 2] = [
    BeefNormrandDrawOrder::RadiusThenAngle,
    BeefNormrandDrawOrder::AngleThenRadius,
];
// Original nmax30, j<nmax+1, two random() calls/normrand, nsamples2000.
const DRAWS_PER_SAMPLE: usize = 62;
const SOURCE_SAMPLES: usize = 2000;

fn cells<const N: usize>(value: f64) -> [Cell<f64>; N] {
    std::array::from_fn(|_| Cell::new(value))
}

fn canaries<const N: usize>() -> [Cell<f64>; N] {
    cells(f64::from_bits(CANARY))
}

fn advance(host: &GlibcRandomHost, draws: usize) {
    // A separate production-provider instance is an integer state-consumption
    // control, never an independently reimplemented or precomputed generator.
    for _ in 0..draws {
        let _ = random(host);
    }
}

fn assert_draws_since_default(host: &GlibcRandomHost, draws: usize) {
    let control = GlibcRandomHost::default();
    advance(&control, draws);
    assert_eq!(host.snapshot(), control.snapshot());
}

fn expect_null(
    result: Result<(), BeefRngSafetyError>,
    routine: &str,
    argument: &str,
    access: BeefPointerAccess,
) {
    match result {
        Err(BeefRngSafetyError::Source(BeefSafetyError::Null {
            routine: actual_routine,
            argument: actual_argument,
            access: actual_access,
        })) => {
            assert_eq!(actual_routine, routine);
            assert_eq!(actual_argument, argument);
            assert_eq!(actual_access, access);
        }
        other => panic!("expected the reached source NULL access, received {other:?}"),
    }
}

fn expect_bounds(
    result: Result<(), BeefRngSafetyError>,
    argument: &str,
    index: usize,
    length: usize,
) {
    match result {
        Err(BeefRngSafetyError::Source(BeefSafetyError::Bounds {
            routine,
            argument: actual_argument,
            index: actual_index,
            length: actual_length,
        })) => {
            assert_eq!(routine, "beefensemble_");
            assert_eq!(actual_argument, argument);
            assert_eq!(actual_index, index);
            assert_eq!(actual_length, length);
        }
        other => panic!("expected the reached source bounds access, received {other:?}"),
    }
}

#[test]
fn seed_null_preserves_the_already_advanced_shared_provider() {
    let host = GlibcRandomHost::default();
    let other_instance = GlibcRandomHost::default();
    let _ = rand(&host);
    let before = host.snapshot();
    let untouched_other = other_instance.snapshot();
    expect_null(
        beefrandinit_(&host, None),
        "beefrandinit_",
        "seed",
        BeefPointerAccess::Load,
    );
    assert_eq!(host.snapshot(), before);
    assert_eq!(other_instance.snapshot(), untouched_other);
}

#[test]
fn explicit_and_default_seeds_rejoin_the_external_rand_random_stream() {
    // This annotation also prevents a private duplicate host type in beefun.
    let host: qe_rs::xc::beefun::GlibcRandomHost = GlibcRandomHost::default();
    let control = GlibcRandomHost::default();
    let seed = Cell::new(u32::MAX);
    let _ = random(&host);
    beefrandinit_(&host, Some(&seed)).unwrap();
    srand(u32::MAX, &control);
    assert_eq!(seed.get(), u32::MAX);
    assert_eq!(host.snapshot(), control.snapshot());
    assert_eq!(random(&host), i64::from(rand(&control)));

    let _ = black_box(unirandinc0(&host));
    let _ = rand(&control);
    assert_eq!(host.snapshot(), control.snapshot());
    assert_eq!(i64::from(rand(&host)), random(&control));
    let _ = black_box(unirandex0(&host));
    let _ = random(&control);
    assert_eq!(host.snapshot(), control.snapshot());

    // The original default is seed1. Neither a clock nor another provider is
    // permitted, and the caller's existing host is reset in place.
    beefrandinitdef_(&host);
    srand(1, &control);
    assert_eq!(host.snapshot(), control.snapshot());
    assert_eq!(random(&host), i64::from(rand(&control)));
}

#[test]
fn both_explicit_gaussian_orders_consume_two_fresh_draws_without_spares() {
    for order in DRAW_ORDERS {
        let host = GlibcRandomHost::default();
        let control = GlibcRandomHost::default();
        for _ in 0..3 {
            // The value is opaque: no expected Gaussian, class/range, libm
            // accuracy or C draw-role compatibility is asserted.
            let _ = black_box(normrand(&host, order));
            advance(&control, 2);
            assert_eq!(host.snapshot(), control.snapshot());
        }
    }
}

#[test]
fn missing_inputs_fail_after_the_first_vector_and_leave_outputs_untouched() {
    for order in DRAW_ORDERS {
        let host = GlibcRandomHost::default();
        // Input NULL wins over output NULL only after all31 source normals.
        expect_null(
            beefensemble_(&host, order, None, None),
            "beefensemble_",
            "beefxc",
            BeefPointerAccess::Load,
        );
        assert_draws_since_default(&host, DRAWS_PER_SAMPLE);

        let host = GlibcRandomHost::default();
        let short_input = cells::<31>(0.0);
        let output = canaries::<3>();
        expect_bounds(
            beefensemble_(&host, order, Some(&short_input), Some(&output)),
            "beefxc",
            31,
            31,
        );
        assert_draws_since_default(&host, DRAWS_PER_SAMPLE);
        assert!(short_input.iter().all(|cell| cell.get().to_bits() == 0));
        assert!(output.iter().all(|cell| cell.get().to_bits() == CANARY));
    }
}

#[test]
fn output_errors_keep_completed_stores_and_the_current_vector_draws() {
    for order in DRAW_ORDERS {
        let input = cells::<32>(0.0);
        let host = GlibcRandomHost::default();
        expect_null(
            beefensemble_(&host, order, Some(&input), None),
            "beefensemble_",
            "ensemble",
            BeefPointerAccess::Store,
        );
        assert_draws_since_default(&host, DRAWS_PER_SAMPLE);

        let host = GlibcRandomHost::default();
        let empty_output: [Cell<f64>; 0] = [];
        expect_bounds(
            beefensemble_(&host, order, Some(&input), Some(&empty_output)),
            "ensemble",
            0,
            0,
        );
        assert_draws_since_default(&host, DRAWS_PER_SAMPLE);

        let host = GlibcRandomHost::default();
        let storage = canaries::<3>();
        expect_bounds(
            beefensemble_(&host, order, Some(&input), Some(&storage[..1])),
            "ensemble",
            1,
            1,
        );
        // A complete second vector precedes the second reached store failure.
        assert_draws_since_default(&host, 2 * DRAWS_PER_SAMPLE);
        assert_ne!(storage[0].get().to_bits(), CANARY);
        assert_eq!(storage[1].get().to_bits(), CANARY);
        assert_eq!(storage[2].get().to_bits(), CANARY);
        assert!(input.iter().all(|cell| cell.get().to_bits() == 0));
    }
}

#[test]
fn aliases_are_reread_per_sample_and_keep_the_completed_output_prefix() {
    for order in DRAW_ORDERS {
        let host = GlibcRandomHost::default();
        let shared = cells::<33>(0.0);
        shared[0].set(1.0);
        shared[32].set(f64::from_bits(CANARY));
        expect_bounds(
            beefensemble_(&host, order, Some(&shared[..32]), Some(&shared[..2])),
            "ensemble",
            2,
            2,
        );
        let first_written = shared[0].get().to_bits();
        let second_written = shared[1].get().to_bits();
        assert!(shared[2..32].iter().all(|cell| cell.get().to_bits() == 0));
        assert_eq!(shared[32].get().to_bits(), CANARY);

        // Shift a separate provider by one vector of integer draws. Its first
        // sample now has the same provider state and raw input as the aliased
        // call's second sample, before that second sample's output write.
        // Exact same-profile repeat words catch an entry-wide input snapshot
        // without copying DGEMV/DDOT/normrand or encoding expected FP values.
        let shifted_host = GlibcRandomHost::default();
        advance(&shifted_host, DRAWS_PER_SAMPLE);
        let shifted_input = cells::<33>(0.0);
        shifted_input[0].set(f64::from_bits(first_written));
        shifted_input[32].set(f64::from_bits(CANARY));
        let shifted_output = canaries::<3>();
        expect_bounds(
            beefensemble_(
                &shifted_host,
                order,
                Some(&shifted_input[..32]),
                Some(&shifted_output[..1]),
            ),
            "ensemble",
            1,
            1,
        );
        assert_eq!(shifted_output[0].get().to_bits(), second_written);
        assert_eq!(shifted_output[1].get().to_bits(), CANARY);
        assert_eq!(shifted_output[2].get().to_bits(), CANARY);
        assert_eq!(shifted_input[0].get().to_bits(), first_written);
        assert!(
            shifted_input[1..32]
                .iter()
                .all(|cell| cell.get().to_bits() == 0)
        );
        assert_eq!(shifted_input[32].get().to_bits(), CANARY);
        // Three original vectors in the aliased call and one skipped plus two
        // actual vectors here must leave exactly the same advanced state.
        assert_eq!(host.snapshot(), shifted_host.snapshot());
        assert_draws_since_default(&host, 3 * DRAWS_PER_SAMPLE);
    }
}

#[test]
fn full_ensemble_uses_the_source_extent_and_preserves_input_output_tails() {
    let host = GlibcRandomHost::default();
    let input = cells::<35>(0.0);
    for cell in &input[32..] {
        cell.set(f64::from_bits(CANARY));
    }
    let output = canaries::<2003>();
    // One full source loop suffices for extent/store coverage. Both explicit
    // roles are covered by the preceding draw/error/alias controls; neither
    // role is selected as a numerically approved original-C compiler profile.
    beefensemble_(
        &host,
        BeefNormrandDrawOrder::RadiusThenAngle,
        Some(&input),
        Some(&output),
    )
    .unwrap();
    assert_draws_since_default(&host, SOURCE_SAMPLES * DRAWS_PER_SAMPLE);
    assert!(
        output[..SOURCE_SAMPLES]
            .iter()
            .all(|cell| cell.get().to_bits() != CANARY)
    );
    assert!(
        output[SOURCE_SAMPLES..]
            .iter()
            .all(|cell| cell.get().to_bits() == CANARY)
    );
    assert!(input[..32].iter().all(|cell| cell.get().to_bits() == 0));
    assert!(
        input[32..]
            .iter()
            .all(|cell| cell.get().to_bits() == CANARY)
    );
}
