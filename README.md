# qe-rs

An independent Rust port of [Quantum ESPRESSO 7.6](https://gitlab.com/QEF/q-e/-/tree/qe-7.6). The library implements parts of the plane-wave startup sequence, lattice calculations, pseudopotential readers, exchange and correlation, the PHonon second density derivative of the exchange-correlation potential, occupations, the serial Fermi energy search and band weights, linear algebra, and selected EPW and Wannier90 routines.

**Early development.** The Rust library and its test probes are available. The port cannot yet run a complete density functional theory calculation or replace a Quantum ESPRESSO executable.

## Porting status

<!-- port-status:start -->

**261 / 9,988 source files (2.61%)** have Rust mappings covering 625 routines.

| Source group | Mapping coverage | Mapped / total | Share | Compared | Partial checks | Mapped only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PW` | `█···················` | 16 / 325 | 4.92% | 2 | 1 | 13 |
| `PHonon` | `▌···················` | 7 / 260 | 2.69% | 2 | 0 | 5 |
| `PP` | `····················` | 0 / 150 | 0.00% | 0 | 0 | 0 |
| `EPW` | `▏···················` | 1 / 142 | 0.70% | 0 | 1 | 0 |
| `external/wannier90` | `▏···················` | 1 / 129 | 0.78% | 0 | 1 | 0 |
| `CPV` | `····················` | 0 / 122 | 0.00% | 0 | 0 | 0 |
| `NEB` | `····················` | 0 / 38 | 0.00% | 0 | 0 | 0 |
| `Modules` | `█▎··················` | 13 / 205 | 6.34% | 8 | 1 | 4 |
| `FFTXlib` | `█▊··················` | 4 / 47 | 8.51% | 0 | 0 | 4 |
| `UtilXlib` | `▉···················` | 4 / 86 | 4.65% | 0 | 4 | 0 |
| `upflib` | `███████▎············` | 22 / 61 | 36.07% | 9 | 11 | 2 |
| `XClib` | `███████████▋········` | 18 / 31 | 58.06% | 8 | 6 | 4 |
| `external/lapack` | `▌···················` | 175 / 6,249 | 2.80% | 35 | 0 | 140 |
| `Other sources` | `····················` | 0 / 2,143 | 0.00% | 0 | 0 | 0 |

| Selected target | Upstream entry point | Entry mapped | Rust workflow available |
| --- | --- | --- | --- |
| `pw.x` | `PW/src/pwscf.f90` | No | No |
| `ph.x` | `PHonon/PH/phonon.f90` | No | No |
| `pp.x` | `PP/src/postproc.f90` | No | No |
| `pw2wannier90.x` | `PP/src/pw2wannier90.f90` | No | No |
| `epw.x` | `EPW/src/epw.f90` | No | No |
| `libwannier.a` | `external/wannier90/src/wannier_lib.F90` | No | No |
| `wannier90.x` | `external/wannier90/src/wannier_prog.F90` | No | No |
| `postw90.x` | `external/wannier90/src/postw90/postw90.F90` | No | No |
| `cp.x` | `CPV/src/cprstart.f90` | No | No |
| `neb.x` | `NEB/src/neb.f90` | No | No |

Of the mapped files, 64 have numerical comparisons for the mapped scope, 25 have partial checks and 172 have implementation records only.

<!-- port-status:end -->

A mapping means that at least part of a source file has a Rust counterpart. The denominator counts source files, headers and source templates in the [pinned inventory](reference/inventory.json), including the eight submodules. It excludes build scripts and data. Each path counts once. Shared libraries appear separately from program directories.

Each bar spans zero to 100%. A narrow sliver indicates a nonzero share below the chart resolution. The bars measure coverage of the [source map](reference/port-map.json). A mapped file can contain untranslated branches. Numerical checks cover particular routines, inputs and configurations. The table distinguishes a mapped entry point from a usable workflow. See [all source groups](TARGETS.md), including the pinned dependencies.

## PW band weights

Given band energies, k-point weights and an electron count, the serial [PW solver](src/pw/efermig.rs) finds the Fermi energy. The [weight routines](src/pw/gweights.rs) use either the solution or a mixture with a previous energy. The [occupation plan](PORTING.md#follow-a-change-through-the-serial-occupations) follows the shared dependencies into PW, PHonon and EPW. The [integer path](src/pw/iweights.rs) fills the selected spin columns and finds the highest occupied energy. The [mesh generator](src/pw/geometry.rs) reduces k points by supplied symmetries and time reversal and normalizes the weights. The self-consistent PW calculation and distributed k-point reductions remain open.

## Numerical libraries

[BLAS](src/blas.rs) covers single, double and mixed precision vectors, plane rotations and selected real and complex matrix operations. [LAPACK](src/lapack.rs) includes matrix setup, scaling, precision conversion, row swaps and norms for dense, band and packed storage. The [comparison guide](VERIFY.md#serial-geometry-bands-and-matrix-kernels) specifies which outputs each probe checks.

## EPW and Wannier90

The port includes [EPW](https://gitlab.com/QEF/q-e/-/tree/qe-7.6/EPW) and the [pinned Wannier90 source](https://github.com/wannier-developers/wannier90/tree/1d6b187374a2d50b509e5e79e2cab01a79ff7ce1) in its scope. The [EPW build](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/EPW/CMakeLists.txt) links the Wannier90 library. Track that interface separately from the standalone Wannier90 executables and the `pw2wannier90.x` converter in QE's PP directory.

[EPW utilities](src/epw/utilities.rs) implement the Fermi occupation and the serial density of states at a supplied Fermi energy. EPW also provides linear gap mixing and Padé continuation. [PHonon](src/ph.rs) shares the serial density-of-states sum. Its [geometry routines](src/ph/geometry.rs) rotate modes and transform dynamical matrices. The occupation is used in [EPW self-energies](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/EPW/src/selfen.f90). [Wannier90 coordinate routines](src/w90_utility.rs) compute the determinant, reciprocal lattice, cell volume and both metric tensors. They also convert Cartesian and fractional vectors and translate centres into the home unit cell. The [matrix utilities](src/w90_matrix.rs) compute adjugates, diagonals and traces. The self-energy calculation, Wannier localisation and program interfaces remain open.

## Build and test

Use Rust 1.85 or later with Cargo. Run these commands from the repository root.

```sh
cargo build --locked --offline --lib
cargo test --locked --offline --all-features
```

The crate has no external Cargo dependencies. The `oracle-probe` feature enables standalone test drivers. The [verification suite](VERIFY.md#run-a-comparison-suite) checks pinned sources and compares the probes with independently compiled upstream programs.

## Port2Rust development dependency

Use Python 3.10 or later in a dedicated tool environment for progress reporting and numerical verification. Read-only `--find` and `--pending` queries can run without it. Follow the [offline setup](https://github.com/cohsh/port2rust/blob/34b3e3bb0a07be10b4d8e8cbd72469d2fadf1df7/docs/dependency.md) using [Port2Rust 0.3.0](https://github.com/cohsh/port2rust/tree/34b3e3bb0a07be10b4d8e8cbd72469d2fadf1df7) and the archive SHA-256 in [the pin](tools/port2rust_pin.py). Activate the prepared environment before running the Python tools. A missing or mismatched archive stops the affected check. Ordinary Cargo builds and program execution do not need this dependency.

Use the [shared porting guide](https://github.com/cohsh/port2rust/blob/main/skills/port2rust/SKILL.md) with the project guides below. Follow the [feedback and release procedure](https://github.com/cohsh/port2rust/blob/main/docs/feedback.md) for reusable improvements. Check for updates at release checkpoints. Keep active runs on their verified pins.

## Find a routine

With Python 3.10 or later, look up a routine by its original name, upstream path or Rust path.

```sh
python3 -IB tools/port_status.py --find recips
python3 -IB tools/port_status.py --pending external/wannier90
python3 -IB tools/port_status.py --check
```

For example, [PW startup](src/pw/init_run.rs) implements `pre_init` from `PW/src/init_run.f90`. The enclosing `init_run` procedure is still pending. The [PW module](src/pw/mod.rs) shows how the routines are exposed.

For related files, [prepare signature drafts together](PORTING.md#plan-a-group-of-related-procedures) with `translation.py --batch --drafts`. Use [batch registration](VERIFY.md#updating-progress) for reviewed Rust routines. [Group builds and comparisons](VERIFY.md#build-and-run-related-probes) for the selected cases. [Compare saved results](VERIFY.md#compare-saved-results) when matching evidence is available, or [verify two revisions in one allocation](VERIFY.md#verify-two-revisions-in-one-allocation) when both need fresh results.

## Development guides

The [porting goals and translation commands](PORTING.md) describe the evidence required at each stage. Each guide can be read directly.

| Task | Guide |
| --- | --- |
| Trace a missing calculation to the next upstream routine | [Plan](skills/qe-rs-plan/SKILL.md) |
| Connect a translation to existing Rust callers | [Port](skills/qe-rs-port/SKILL.md) |
| Preserve Fortran array layout, state and arithmetic | [Fortran to Rust](skills/fortran-to-rust/SKILL.md) |
| Trace C types, macros, pointers and aliasing | [C to Rust](skills/c-to-rust/SKILL.md) |
| Check declarations and compare numerical results | [Verify](skills/qe-rs-verify/SKILL.md) |
| Update the source map, program table and chart | [Progress](skills/qe-rs-progress/SKILL.md) |

## License and attribution

The combined port is distributed under the [GNU General Public License, version 3](LICENSE) (`GPL-3.0-only`). The upstream code and separately licensed components retain their original notices and license options. See [NOTICE](NOTICE), [component licenses](licenses/) and [changes from upstream](CHANGES.md). This project is independent of the Quantum ESPRESSO Foundation.
