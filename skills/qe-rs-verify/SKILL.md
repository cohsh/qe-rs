---
name: qe-rs-verify
description: Verify qe-rs declarations, numerical results, I/O or failures against an independent Quantum ESPRESSO reference. Use for numerical mismatches and regression checks.
---

# Verify a mapped routine

Use [VERIFY.md](../../VERIFY.md) for prerequisites and commands. Record the upstream revision, Rust revision, compiler versions, numerical libraries, precision, process and thread counts, and the identity of all input files. Keep reports outside the source trees.

1. Identify the actual Rust and reference callers with [the source map](../../reference/port-map.json). Run the source and declaration checks before comparing output. Check that the target branch executes in both programs.
2. Define the observable, units, convergence rule and absolute and relative tolerances before examining the results. Retain a stricter existing comparison where specified. For a matrix with degeneracies, compare the relevant subspaces when individual vectors are ambiguous.
3. Run the focused Rust regression and an independent comparison. Use `tools/validate_recips.py` for reciprocal cells, `tools/validate_upf.py` for supported pseudopotential reader paths, or the appropriate [comparison driver](../../VERIFY.md#independent-numerical-comparisons). Rust outputs cannot serve as independent expected values.
4. Check the number of cases, exit status, skipped fields and recorded differences. Separate undefined reference outputs from a failure on a defined value. When a mismatch appears, find the earliest different intermediate state using the same case and conditions. Keep the original acceptance criteria.

Report the exact scope that passed and any untested paths. A matching probe covers the routine exercised by that probe. Require independent execution through the integrated program before changing the executable status.
