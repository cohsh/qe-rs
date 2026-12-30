---
name: qe-rs-progress
description: Maintain the qe-rs source map, update the README and chart, or explain which Quantum ESPRESSO programs and source scopes have evidence.
---

# Maintain the source map

Use the [Port2Rust tool environment and shared guide](../../README.md#port2rust-development-dependency) with these project-specific checks.

Use [the pinned inventory](../../reference/inventory.json) and [the source map](../../reference/port-map.json). Work from the project root. Look up the source first with `python3 -IB tools/port_status.py --find recips`, substituting the relevant original name or path.

Keep one entry per upstream path, including when multiple Rust modules implement parts of that file. Record the upstream blob, Rust paths and actual translated declarations. Preserve explicit pending module lists. For a new mapping, update the procedure count and the independently reviewed declaration counts in [upstream-names.json](../../reference/upstream-names.json).

| Recorded state | Evidence for the mapped scope |
| --- | --- |
| `implemented` | Code is present. Numerical agreement remains open. |
| `partially_validated` | Only part of the required behavior has been checked. |
| `partially_numerically_validated` | Numerical comparisons cover a subset. |
| `numerically_validated` | The mapped scope meets its defined numerical criteria. |

[Declaration reports and signature drafts](../../PORTING.md#inspect-one-procedure) do not qualify as mappings. A mapping can be partial in every state. When a source or configuration changes, retain only the checks that still apply. Update `supported_qe_executables` only after a complete Rust program has reproduced a reference workflow. Track a library such as `libwannier.a` in `supported_qe_libraries` after validating the public interface and its caller. Keep measurements and public claims consistent with that scope.

Follow [the update procedure](../../VERIFY.md#updating-progress) and inspect the generated diff. Count shared sources once, retain unmapped directories in the denominator and distinguish file coverage from program availability. The chart and program table are generated outputs.

Count a Fortran PROGRAM separately from subroutines and functions. Record its `translated_program`, the module containing its implementation and the binary entry point. For a local type inside a completely unported routine, record the type and exact owner in `unimplemented_local_types`. The declaration gate must confirm the scope in the pinned source. Include bounds of the tested program mode in the README.

## Check a change in coverage

Use the [planning guide](../qe-rs-plan/SKILL.md) to distinguish a new path from another routine in a mapped file. Use repeated `--add-routine SOURCE RUST NAME` options with [port_status.py](../../tools/port_status.py) for a single preview. Review the owners and counts before adding `--write`. Update module partitions and independent module, type or constant counts explicitly. Reassess the status of the combined scope when adding unchecked code. Preserve open branches even when every listed routine has a test.

- Compare the declaration report's actual and expected counts. Investigate missing names or duplicate matches before updating counts. A module containing only constants can add a file without adding procedures.
- Reconcile each [batch report](../../PORTING.md#plan-a-group-of-related-procedures) with the reviewed procedures. A shared Rust function can support multiple original procedures, each requiring its own evidence. Check the group totals, global totals and program table together. A new program claim requires a registered upstream entry in [port_status.py](../../tools/port_status.py), a mapping for that entry and independent evidence for the complete workflow. Verify the linked library and its consumers separately.
- Regenerate both files after changing the map. Review the README chart, program table and affected group rows against the same evidence. Report what now runs, which observables matched and what is still missing. File percentages measure mappings, including partial ones. A completion percentage requires separate whole-source evidence.

Use English for public changes. Keep comparison reports, local paths, machine identifiers and raw logs outside the distribution. Publish only reproducible facts with their source and scope.
