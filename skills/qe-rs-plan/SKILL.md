---
name: qe-rs-plan
description: Trace a QE 7.6 calculation across programs and pinned libraries. Choose a missing Rust path, a reference input and an acceptance test before translating code.
---

# Plan a porting step

Use the [Port2Rust tool environment and shared guide](../../README.md#port2rust-development-dependency) with these project-specific checks.

Use only this public distribution, the [pinned upstream sources](../../reference/upstream-lock.json) and material cleared for publication. Apply this boundary to searches, test cases, design choices and delegated work. Check [attribution](../../NOTICE) before reusing any material. Keep private work and machine details out of public artifacts.

## Locate the gap

Start with a program, a reproducible input and an observable with units. Read the [program table](../../README.md#porting-status) and [all source groups](../../TARGETS.md). The table is a selection. The scope includes every group, auxiliary program, numerical library and pinned submodule. Record optional providers and parallel or accelerator configurations separately.

From the project root, use the original spelling or a path to search existing mappings. Use the exact group name for files with no mapping.

```sh
python3 -IB tools/port_status.py --find init_run
python3 -IB tools/port_status.py --pending EPW
python3 -IB tools/port_status.py --pending external/wannier90
```

A search miss exits with 1. A valid group can return an empty JSON array while partially translated files still need work. Inspect the [declaration report](../../PORTING.md#inspect-one-procedure) and actual Rust callers. Identify which [milestone](../../PORTING.md#porting-goals) the change can demonstrate. For example, [init_run.rs](../../src/pw/init_run.rs) supplies `pre_init` while the enclosing procedure remains open.

Use [batch inspection](../../PORTING.md#plan-a-group-of-related-procedures) to check related files together. Include partially mapped sources. Use `--batch --drafts` for multiple candidate signatures, separating unresolved contracts from the work that can proceed independently. Choose a [group that shares a caller, input and measurable result](../../PORTING.md#complete-a-group-in-one-verification-run). Use the previous step timings to distinguish build, comparison and queue costs. Assign shared routines once before splitting independent changes.

For a change to the [serial occupation path](../../PORTING.md#follow-a-change-through-the-serial-occupations), use `tools/plan_occupations.py` with the affected paths. Keep confirmed edges and ownership in the QE adapter. Use Port2Rust for dependency selection and ordering. A focused plan cannot certify unrelated callers.

For input, crystal symmetry, mixing, forces or band paths, use the [crystal plan](../../PORTING.md#follow-a-change-through-a-crystal-calculation) through the direct comparison. For component work, use the [electronic calculation graph](../../PORTING.md#select-an-electronic-calculation). Confirm that the planned checks reach the downstream observable. Keep the fixed-field and self-consistent cases separate and include independent library callers when selecting shared dependencies.

## Trace the input

- For PWscf, follow input and pseudopotentials through cell and basis setup, FFTs, Hamiltonian application, diagonalization, occupations, charge update, convergence and energy output. Identify the first missing producer or consumer.
- For PHonon, trace the PW restart data, q point, perturbation and response through to the requested output. Record symmetry selection and weights before comparing reduced sets.
- For EPW, follow the PW and phonon data and the linked library at `external/wannier90`. Trace `PP/src/pw2wannier90.f90`, the library interface, the standalone program and postprocessing as separate entry points. Check units, band indices and file ordering at each interface.
- For other targets, start at the actual upstream build target. Follow the selected preprocessing branches, initialization, allocation, numerical calls, I/O and errors. Check the first use of each result.

Return the input origin, upstream paths and blobs, Rust owners, missing behavior, dependencies and the smallest connected change that advances that input. Specify an independent reference run and pass condition, including unsupported configurations. Route missing behavior to [port](../qe-rs-port/SKILL.md) and missing evidence to [verify](../qe-rs-verify/SKILL.md).
