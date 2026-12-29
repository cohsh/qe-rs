---
name: fortran-to-rust
description: Translate or review a Fortran procedure in qe-rs. Use for dummy arguments, array layout, saved state, numerical expressions, I/O and calls across language boundaries.
---

# Translate Fortran to Rust

Follow [qe-rs-port](../qe-rs-port/SKILL.md) for source eligibility, reuse, naming, integration and attribution. Use this guide for the language decisions at one call boundary.

## Read the effective interface

For related files, start with [batch drafts](../../PORTING.md#plan-a-group-of-related-procedures). Check array sections and each missing intent against the caller. Keep input overrides specific to one routine.

Inspect the pinned blob and all actual callers. Resolve preprocessing, host and use association, generic dispatch, explicit interfaces, implicit types, separate specification statements and compiler kind options. Compare the declaration report with the active definition. For example, run these commands from the project root.

```sh
python3 -B tools/translation.py --source "$QE_REFERENCE" PHonon/PH/find_mode_sym.f90 --routine is_linear
python3 -B tools/translation.py --source "$QE_REFERENCE" PHonon/PH/find_mode_sym.f90 --routine is_linear --emit rust
```

Trace each dummy from the first read to the final defined store on **every** exit. Match actual arguments by position and keyword, including omitted arguments. Keep result objects and returned status codes distinct. An `INTENT(OUT)` value can become undefined on entry. An untouched section of an `INTENT(INOUT)` array can remain defined. Use [FArray](../../src/fortran/array.rs) for tracked definedness. Never treat the backing fill as a result.

- Resolve `OPTIONAL` using the original `PRESENT` tests. An absent argument, a present zero-sized array and an unallocated allocatable can lead to different branches.
- Trace `SAVE`, initialization in declarations, `DATA`, module data and common storage. Preserve lifetime and reset order in one owner. Check allocation failure, pointer association, deallocation and repeated calls.
- With `BIND(C)`, check kind widths, `VALUE`, visible symbol, actual buffer and descriptor against the [C side](../c-to-rust/SKILL.md). Resolve storage association and permitted aliasing before choosing Rust borrows.

## Preserve storage and evaluation

| Fortran behavior | Translation and regression |
| --- | --- |
| Array indexing | Record lower bounds in the caller and callee, extents, leading dimension, actual strides and contiguous spans. The first subscript varies fastest. For a dummy `tau(3,nat)` the zero-based offset of `tau(i,na)` is `(i-1)+3*(na-1)`. Exercise unequal dimensions and nonunit bounds. |
| Array assignment | Identify overlapping sections, copy-in and copy-out, and temporary expressions. Compute required right-hand values before overwriting their inputs. Check zero extent and reverse sections. |
| Loops | Evaluate initial, terminal and step expressions at loop entry. Preserve the inclusive terminal test, negative steps, empty iteration spaces, named exits and any observed final index. |
| Arithmetic | Resolve literal kinds before conversion. Keep integer division, real exponents, integer powers, parentheses, reduction order and conjugation explicit. Check negative operands for `MOD`, `MODULO`, `INT` and `NINT`. Test ties, signed zeros and the immediate neighbours of each cutoff. |
| Characters and I/O | Reuse [FChar and the record readers](../../src/fortran/mod.rs). Follow blank padding, truncation, internal records, unit position, status and end conditions. Compare bytes when format is part of the result. |
| Parallel execution | Identify the communicator, data partition, collective order and synchronization. Treat each serial, MPI, threaded or device path as a separate claim. |

## Check an external scalar function

For `PHonon/PH/d2mxc.f90`, inspect the positive-density input and the sign and cutoff logic in `dvpsi_e2.f90` and `el_opt.f90`. The function only reads `rho` and declares no intent. After confirming that contract, use the [translation commands](../../PORTING.md#inspect-one-procedure) to request a signature and independent caller. Preserve the source's rounded coefficients, fractional power, branch at `rs >= 1` and final factor of two.

Compile the original function separately. Use [qe-rs-verify](../qe-rs-verify/SKILL.md) to check the full defined output, the input bits and branch coverage. An analytical check or a finite difference can supplement the original comparison. Record remaining consumers, configurations, representation changes and untested exits.
