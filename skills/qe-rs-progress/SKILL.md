---
name: qe-rs-progress
description: Maintain the qe-rs source map, update the README and chart, or explain which Quantum ESPRESSO programs and source scopes have evidence.
---

# Maintain the source map

Use [the pinned inventory](../../reference/inventory.json) and [the source map](../../reference/port-map.json). Work from the project root. Look up the source first with `python3 -IB tools/port_status.py --find recips`, substituting the relevant original name or path.

Keep one entry per upstream path, including when multiple Rust modules implement parts of that file. Record the upstream blob, Rust paths and actual translated declarations. Preserve explicit pending module lists. For a new mapping, update the procedure count and the independently reviewed declaration counts in [upstream-names.json](../../reference/upstream-names.json).

| Recorded state | Evidence for the mapped scope |
| --- | --- |
| `implemented` | Code is present. Numerical agreement remains open. |
| `partially_validated` | Only part of the required behavior has been checked. |
| `partially_numerically_validated` | Numerical comparisons cover a subset. |
| `numerically_validated` | The mapped scope meets its defined numerical criteria. |

A mapping can be partial in every state. When a source or configuration changes, retain only the checks that still apply. Update `supported_qe_executables` only after a complete Rust program has reproduced a reference workflow. Track a library such as `libwannier.a` in `supported_qe_libraries` after validating the public interface and its caller. Keep measurements and public claims consistent with that scope.

Follow [the update procedure](../../VERIFY.md#updating-progress) and inspect the generated diff. Count shared sources once, retain unmapped directories in the denominator and distinguish file coverage from program availability. The chart and program table are generated outputs.
