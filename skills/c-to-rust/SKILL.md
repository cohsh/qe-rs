---
name: c-to-rust
description: Translate or review C routines, headers and macro-generated functions in qe-rs. Use for C type conversions, pointer aliasing, storage lifetime and C calls from Fortran.
---

# Translate C to safe Rust

Follow [qe-rs-port](../qe-rs-port/SKILL.md) for source selection, attribution, naming, reuse and integration. Apply the [public source boundary](../qe-rs-plan/SKILL.md) to headers, build definitions, test inputs and expected results as well as the routine.

## Identify the compiled definition

For related files, start with [batch drafts](../../PORTING.md#plan-a-group-of-related-procedures). Trace pointer spans, typedefs and active macros for each case marked `manual_review`.

From the project root, list definitions and types in the pinned source. Narrow the JSON output to a single routine when tracing a caller.

```sh
python3 -B tools/translation.py --source "$QE_REFERENCE" XClib/pbecor.c
python3 -B tools/translation.py --source "$QE_REFERENCE" XClib/pbecor.c --routine corpbe
```

Check the definition against its prototype, callers and active headers. Resolve typedef chains, function pointers, aggregates and other complex declarators by hand. Record the target data model, compiler options, include order and macros selecting the branch. For a generated function, trace the C preprocessor’s `##` operator, argument expansion and repeated evaluations back to the defining macro. The [BEEF declaration checker](../../tools/beef_generated_names.py) handles a specific header. An empty lookup alone cannot rule out generated code.

## Translate the call contract

| C behavior | Rust decision |
| --- | --- |
| Integer expressions | Establish the widths and signedness of plain `char`, `int`, `long`, typedefs and size or difference types on the selected target. Apply promotions and the usual arithmetic conversions before the operation. Check signed bounds before converting an index to `usize`. Use wrapping operations only where the effective C type requires modular arithmetic. |
| Pointer access | For each branch identify the owner, live interval, accessible span, initialization, alignment, first read and last store. Check `restrict` and the actual overlap allowed by callers. Use exclusive borrows only for disjoint accesses. For permitted overlap, keep one owner with indexed views or shared cells. Model an optional pointer at its first reached use. |
| Arrays and Fortran | Distinguish a contiguous C matrix from a table of pointers. For C `a[i][j]` the last subscript varies fastest. Trace the actual offsets, strides, padding and leading dimension across the caller. Check `BIND(C)`, `VALUE`, kind widths and whether an array uses a descriptor. See the [BEEF interface](../../src/xc/beef_interface.rs) for shared state and contiguous spans. |
| Character data | Distinguish byte counts from element counts, fixed-width Fortran fields and NUL-terminated C strings. Preserve embedded zeros when a length governs the operation. Check room for any written terminator and retain untouched trailing bytes. Decode text only when the interface specifies an encoding. |
| Numerical expressions | Keep literal suffixes, intermediate precision, explicit casts, parentheses, short-circuit conditions and reduction order. Check contraction and math-library flags. In `corpbespin`, C `pow(zet, 3)` converts the exponent to double, so the translation uses `powf(3.0)`. |
| State and resources | Distinguish file-local linkage from persistent storage. Give each original instance one owner for mutable static state. Track allocation, ownership transfer and cleanup on every exit, including a failed resize. Preserve return codes, relevant `errno`, diagnostics and stores preceding failure. |

Distinguish implementation-defined choices from unspecified evaluation order and undefined behavior. Check which operand executes first if side effects can change the answer. Record the observed compiler profile when C leaves that order unspecified. For signed overflow, invalid shifts, expired objects or a reached null dereference, test the safe Rust boundary separately. Exclude undefined C results from numerical acceptance.

## Exercise the XClib pointer paths

[pbecor.rs](../../src/xc/pbecor.rs) uses `Option<&Cell<f64>>` so distinct output names can denote one live scalar. Follow the source loads and stores in sequence. Returning all outputs together would hide a later read of a value overwritten through an alias.

- In `corpbe`, `lgga == 0` returns after writing `ec` and `vc`. With nonzero `lgga`, `lpot == 0` returns after writing `h__`. Seed distinct unused cells with recognizable bits and check them after each call. Include a negative nonzero flag.
- In `corpbespin`, a missing `vcup` after a valid `ec` store gives a Rust `PbecorPointerError` on that store to `vcup`. Check that `ec` retains its new value. With valid aliased outputs, re-read `h__` and `vcdown` after storing `dvcup` wherever the source does so.

Run the [pointer regressions](../../tests/beef_pbecor_safety.rs) and build the [Rust probe](../../tools/beef_pbecor_probe.rs) separately.

```sh
cargo test --locked --offline --test beef_pbecor_safety
cargo build --locked --offline --features oracle-probe --bin beef-pbecor-probe
```

For numerical evidence, use [qe-rs-verify](../qe-rs-verify/SKILL.md) with the [independent C caller](../../VERIFY.md#phonon-and-xclib) and `--case pbecor`. Match the input bits, valid alias layout, build definitions and call sequence. Compare defined outputs and retained bytes separately. Report the exercised configurations, unsupported branches and Rust-only safety checks. Building a probe alone establishes no numerical agreement.
