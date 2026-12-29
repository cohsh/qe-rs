---
name: qe-rs-port
description: Implement or connect a Quantum ESPRESSO 7.6 routine in qe-rs. Use for Fortran and C interfaces, storage, control flow and integration into the Rust library.
---

# Translate a routine

Start from [the source identity checks](../../VERIFY.md#source-identity). Match the file to its blob in [the inventory](../../reference/inventory.json) and check its notices before using it. Include dependencies selected by preprocessing, interfaces and linked submodules.

- Search for the same operation by original symbol, physical role, units and output. Reuse a shared implementation across callers. Keep upstream reference executables in the comparison environment.
- Use the original declaration spelling for modules, types, procedures, arguments, locals and constants. Preserve the declaration's capitalization even when Fortran callers vary it. Record any Rust-specific spelling or representation changes.
- Inspect [the Fortran support module](../../src/fortran/mod.rs) before introducing array, string or I/O helpers. Trace lower bounds, column order, optional arguments, aliasing, defined outputs, saved state and ownership across calls. Preserve arithmetic order and error behavior.
- Exercise the real caller. Check how a second invocation initializes or reuses state, how a failed call leaves storage, and which branch consumes the result. Keep unsupported paths explicit.

Update only the affected entries in [the map](../../reference/port-map.json) and [the attribution record](../../NOTICE). Add a regression for the behavior, including a boundary case where relevant. Follow the [verification guide](../qe-rs-verify/SKILL.md) before claiming numerical agreement.
