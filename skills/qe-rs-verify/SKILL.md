---
name: qe-rs-verify
description: Verify qe-rs declarations, numerical results, I/O or failures against an independent Quantum ESPRESSO reference. Use for numerical mismatches and regression checks.
---

# Verify a mapped routine

Use the [Port2Rust tool environment and shared guide](../../README.md#port2rust-development-dependency) with these project-specific checks.

Use [VERIFY.md](../../VERIFY.md) for prerequisites and commands. Record the upstream revision, Rust revision, compiler versions, numerical libraries, precision, process and thread counts, and the identity of all input files. Keep reports outside the source trees.

1. Identify the actual Rust and reference callers with [the source map](../../reference/port-map.json). Run the source and declaration checks before comparing output. Check that the target branch executes in both programs. For an external scalar Fortran function, review the [generated caller](../../PORTING.md#inspect-one-procedure) against the actual declaration and record its digest with the comparison.
2. Define the observable, units, convergence rule and absolute and relative tolerances before examining the results. Retain a stricter existing comparison where specified. For a matrix with degeneracies, compare the relevant subspaces when individual vectors are ambiguous.
3. Run the focused Rust regression and [the checked suite](../../VERIFY.md#run-a-comparison-suite). Group related drivers in one run with repeated `--case` options. Where resources permit, [group the Cargo builds](../../VERIFY.md#build-and-run-related-probes) and use `--jobs` for independent drivers and `--workers-per-case` within drivers. Include build time when comparing strategies. Inspect the per-step timings and each result in `summary.json`. Include all drivers and `--rust-tests` when changing shared code. Use `tools/validate_recips.py` for reciprocal cells, `tools/validate_upf.py` for supported pseudopotential reader paths, or the appropriate [comparison driver](../../VERIFY.md#independent-numerical-comparisons). Rust outputs cannot serve as independent expected values.
4. Check the number of cases, exit status, skipped fields and recorded differences. Separate undefined reference outputs from a failure on a defined value. When a mismatch appears, find the earliest different intermediate state using the same case and conditions. Keep the original acceptance criteria.

Read `summary.json` alongside the individual reports. Use [compare_runs.py](../../VERIFY.md#compare-saved-results) to compare saved observations before rebuilding an earlier candidate. If both revisions need fresh results, [run both in one allocation](../../VERIFY.md#verify-two-revisions-in-one-allocation). A matching failure still fails. Check for changed tooling and incomparable inputs. Check that each selected driver ran and the candidate stayed unchanged. When adding a driver, use [the shared harness](../../tools/oracle.py) and register its count fields in [the runner](../../tools/verify.py). Exercise failure handling with [the runner tests](../../tools/test_verify.py).

Report the exact scope that passed and any untested paths. A matching probe covers the routine exercised by that probe. Require independent execution through the integrated program before changing the executable status.

For [electronic states](../../VERIFY.md#serial-electronic-states), compare the operator before diagonalization. Check the full occupied projector, residual, charge, density and stopping decision. Account for eigenvector phases and degeneracies in the observable. Keep discrete counts and padding checks exact.

Use the [shared call-site audit](../../VERIFY.md#check-lapack-call-sites) before compiling generated fixed-argument LAPACK batches. Resolve any missing actual argument in the generator. Keep the independent numerical comparison and check all scalar and array outputs.

For an SCF or bands input, include [the direct PW comparison](../../VERIFY.md#direct-pwscf-comparison). Preserve the exact input and UPF bytes across both programs. Check the convergence step, occupied and empty eigenvalues, reciprocal indices and coefficients, and every force component. Check the functional, k weights and energy units before interpreting a discrepancy. Keep the full reference builds outside the repository and reuse only builds with verified identities.

## Decide what the comparison establishes

Use the [planning guide](../qe-rs-plan/SKILL.md) for eligible reference inputs. Compare the same input in separate processes. Pin all submodule revisions even when a case needs only a subset. Keep build products, temporary files and reports outside both trees. Record the exact candidate and distinguish source changes from compiler or provider changes.

| Boundary | Inspect before accepting |
| --- | --- |
| Scalar or array | Argument order, active indices, shape, finite values, signed zeros and any specified NaN policy |
| Iteration | Initial state, first divergent step, convergence flag, iteration count, final residual and observable |
| File or restart | Units, precision, record order, retained state and continuation from the same saved data |
| Parallel or device | Actual ranks, threads, device, reductions and the corresponding serial reference |
| Failure | Trigger, routine, code, diagnostic and last defined output |

Treat missing output, empty comparisons and incomplete configurations as failures of the run. Preserve the original reports for discrepancies, including disagreements between reference builds. A skipped field, a diagnostic-only comparison and a check against undefined storage provide no positive evidence. Reuse a result only when the exercised sources, inputs, compiler settings and acceptance rule still match. Send the exact tested subset and open paths to [progress](../qe-rs-progress/SKILL.md).
