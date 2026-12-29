---
name: qe-rs-plan
description: Choose the next qe-rs porting task by tracing a Quantum ESPRESSO input or target through the upstream call graph and current Rust mappings.
---

# Plan a porting step

Work from the project root. Identify one observable the user needs, the input that should produce it and the target executable. Check [the program table](../../README.md#porting-status) and the [pinned revision](../../reference/upstream-lock.json).

1. Locate the original entry point and follow the calls that the selected input actually makes. Include initialization, allocation, error handling and the first use of each result.
2. Search the map by original routine, module or file. For example, run `python3 -IB tools/port_status.py --find init_run`. An empty result means no matching entry was found. Also search the Rust definitions and shared helpers.
3. Compare the mapped routine list with the upstream declarations and the actual Rust callers. For example, [init_run.rs](../../src/pw/init_run.rs) supplies `pre_init`. Follow the enclosing initialization before counting a usable PW startup.
4. Choose the smallest change that brings the chosen observable closer to an end-to-end run. If a suitable implementation exists, connect it at the missing call site. When the barrier is missing evidence, design the comparison first.

For EPW, trace the calls into the pinned Wannier90 library as well as the PW and phonon dependencies. Check the QE interface in `PP/src/pw2wannier90.f90` separately from the historical examples under Wannier90. Use [all source groups](../../TARGETS.md) to locate components that have no mappings yet.

Return the pinned upstream path, relevant Rust paths, missing behavior, prerequisites, one independent reference case and a pass condition. Label unsupported configurations explicitly. Continue with the [translation guide](../qe-rs-port/SKILL.md) or [comparison guide](../qe-rs-verify/SKILL.md) as appropriate.
