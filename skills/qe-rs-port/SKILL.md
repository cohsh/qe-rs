---
name: qe-rs-port
description: Implement or connect a Quantum ESPRESSO 7.6 routine in qe-rs. Use for Fortran and C interfaces, storage, control flow and integration into the Rust library.
---

# Translate a routine

Use the [Port2Rust tool environment and shared guide](../../README.md#port2rust-development-dependency) with these project-specific checks.

Start from [the source identity checks](../../VERIFY.md#source-identity). Match the file to its blob in [the inventory](../../reference/inventory.json) and check its notices before using it. Include dependencies selected by preprocessing, interfaces and linked submodules.

- Check [same-name candidates](../../PORTING.md#plan-a-group-of-related-procedures) and search by physical role, units and output. Inspect caller-specific conversions and reductions before sharing a kernel. Reuse a shared implementation across callers. Keep upstream reference executables in the comparison environment.
- Use the original declaration spelling for modules, types, procedures, arguments, locals and constants. Preserve the declaration's capitalization even when Fortran callers vary it. Record any Rust-specific spelling or representation changes.
- Check each [batch draft](../../PORTING.md#plan-a-group-of-related-procedures) against the original declaration. Inspect `manual_review` entries with the [single-procedure report](../../PORTING.md#inspect-one-procedure). Use [Fortran to Rust](../fortran-to-rust/SKILL.md) for Fortran procedures and [C to Rust](../c-to-rust/SKILL.md) for C definitions and macros. Apply both at a mixed-language boundary.
- Exercise the real caller. Check how a second invocation initializes or reuses state, how a failed call leaves storage, and which branch consumes the result. Keep unsupported paths explicit.

Use [the batch registration preview](../../VERIFY.md#updating-progress) to check each new definition. Update only the affected entries in [the map](../../reference/port-map.json) and [the attribution record](../../NOTICE). Add a regression for the behavior, including a boundary case where relevant. Follow the [verification guide](../qe-rs-verify/SKILL.md) before claiming numerical agreement.

The [serial crystal command](../../src/bin/qe-pw.rs) shares the SCF loop and all operator implementations with the one-atom diagnostic. Extend the common source owner for new calculations. Check both interfaces when changing a shared operator. Use the [standalone session runner](../../tools/standalone.py) for commands that communicate through files and standard streams.

## Work through one call boundary

Use the [planning guide](../qe-rs-plan/SKILL.md) for source eligibility and the target input. For a submodule, match the gitlink first and resolve the file inside that repository. Inspect the file header, component terms and any separately licensed fixtures. Preserve the notices and record the modification and date in [CHANGES.md](../../CHANGES.md).

1. Identify each input, output and retained value on entry and exit. Trace the effective argument contract in the source language. Check initialization, units, storage, aliasing and evaluation order at each call.
2. Trace the Rust implementation by role as well as name. Inspect [shared constants](../../src/constants.rs), [diagnostics](../../src/diagnostics.rs), [math functions](../../src/math.rs) and existing numerical modules. Move common operations into one owner before adding callers. Preserve distinct rounding sequences and explicitly document language adaptations.
3. Translate the selected branch and connect it to its consumer. Preserve k-point weights, energy units, spin indexing and the order of reductions. A skipped spin or inactive slice can retain an earlier value. Test with distinguishable initial contents. Exercise both sides of strict cutoffs and verify that errors occur before or after the correct stores.
4. Keep the production path in Rust. Use separately built upstream code only in comparisons. Leave unsupported providers and configurations explicit. Never substitute a successful return, a zero array or a stored answer for missing behavior.

Review the declaration report against the source even when spelling passes. Check actual argument binding, names in nested scopes and changed storage lifetimes. Pass the translated names, remaining branches and test scope to [progress](../qe-rs-progress/SKILL.md).
