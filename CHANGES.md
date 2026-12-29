# Changes from Quantum ESPRESSO

## 2026-12-29

This distribution translates selected components of Quantum ESPRESSO 7.6 and its pinned dependencies into Rust. The [source map](reference/port-map.json) records each covered source object, its Rust paths and the names of the translated routines. The [upstream lock](reference/upstream-lock.json) identifies the source revisions. [NOTICE](NOTICE) records component attribution and earlier translation dates.

- The Rust crate exposes routines through modules. Shared helpers implement Fortran array bounds, column-major indexing, character data and formatted I/O. Rust state objects hold information that the original code keeps in modules or saved variables.
- Rust errors and checked storage operations make some failure paths explicit. The tests distinguish these adaptations from results defined by the upstream program.
- Standalone probes and comparison drivers exercise limited source contracts. A reference program runs as a separate process during numerical comparisons.
- The distribution includes a source inventory, a declaration checker, a status chart and task guides. The published map omits machine-specific records. Probe input, arithmetic, rounding criteria and expected numerical results are preserved.
- The build, validation and reporting instructions use portable tool names and explicit reference paths. Comparison reports are local output.
- The combined port uses GPL version 3. The original terms and notices still apply to each component.
- The Rust occupation functions share a Hermite recurrence. The PW band-weight routine uses these functions at a supplied Fermi energy. Rust returns a structured error for unsupported derivative orders and saturates the unrepresentable absolute value of the minimum signed integer in the error code.
- The Wannier90 coordinate conversions and home-cell translation use vector-major Rust arrays. The forward transform shares the component calculation with QE lattice generation. The reciprocal vectors supplied to Wannier90 include the factor of two pi.
- EPW now uses the same finite-temperature occupation and smearing derivative as PW. The EPW branch at nonpositive temperature and the serial sum over bands and k points follow the original utilities module.
- Numerical comparisons share a source loader, build steps and report checks. The BLAS probes share the input frame, storage checks and output routines for their respective protocols.
