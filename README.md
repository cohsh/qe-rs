# qe-rs

An independent Rust port of [Quantum ESPRESSO 7.6](https://gitlab.com/QEF/q-e/-/tree/qe-7.6). The library implements parts of the plane-wave startup sequence, lattice calculations, pseudopotential readers, exchange and correlation, the PHonon second density derivative of the exchange-correlation potential, occupations, the serial Fermi energy search and band weights, linear algebra, and selected EPW and Wannier90 routines.

**Early development.** The library includes a restricted one-atom electronic calculation and a phonon free-energy utility. General PWscf input, restart files, parallel execution and the coupled QE workflows remain open.

## Porting status

<!-- port-status:start -->

**1,059 / 9,988 source files (10.60%)** have Rust mappings covering 1,603 routines.

| Source group | Mapping coverage | Mapped / total | Share | Compared | Partial checks | Mapped only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PW` | `███▎················` | 52 / 325 | 16.00% | 24 | 6 | 22 |
| `PHonon` | `█▊··················` | 22 / 260 | 8.46% | 21 | 0 | 1 |
| `PP` | `▎···················` | 2 / 150 | 1.33% | 1 | 0 | 1 |
| `EPW` | `█▍··················` | 10 / 142 | 7.04% | 3 | 4 | 3 |
| `external/wannier90` | `█▌··················` | 10 / 129 | 7.75% | 6 | 2 | 2 |
| `CPV` | `▉···················` | 5 / 122 | 4.10% | 0 | 0 | 5 |
| `NEB` | `████▎···············` | 8 / 38 | 21.05% | 0 | 0 | 8 |
| `Modules` | `██··················` | 21 / 205 | 10.24% | 12 | 2 | 7 |
| `FFTXlib` | `███·················` | 7 / 47 | 14.89% | 3 | 1 | 3 |
| `UtilXlib` | `█▏··················` | 5 / 86 | 5.81% | 1 | 4 | 0 |
| `upflib` | `████████▉···········` | 27 / 61 | 44.26% | 13 | 12 | 2 |
| `XClib` | `████████████▉·······` | 20 / 31 | 64.52% | 8 | 6 | 6 |
| `external/lapack` | `██▊·················` | 863 / 6,249 | 13.81% | 488 | 17 | 358 |
| `Other sources` | `▏···················` | 7 / 2,143 | 0.33% | 6 | 0 | 1 |

| Selected target | Upstream entry point | Entry mapped | Rust workflow available |
| --- | --- | --- | --- |
| `pw.x` | `PW/src/pwscf.f90` | No | No |
| `ph.x` | `PHonon/PH/phonon.f90` | No | No |
| `pwi2xsf.x` | `PW/tools/pwi2xsf.f90` | Yes | No |
| `ibrav2cell.x` | `PW/tools/ibrav2cell.f90` | Yes | No |
| `cell2ibrav.x` | `PW/tools/cell2ibrav.f90` | Yes | No |
| `lambda.x` | `PHonon/PH/lambda.f90` | Yes | No |
| `sumpdos.x` | `PP/src/sumpdos.f90` | Yes | No |
| `fqha.x` | `PHonon/PH/fqha.f90` | Yes | Yes |
| `pp.x` | `PP/src/postproc.f90` | No | No |
| `pw2wannier90.x` | `PP/src/pw2wannier90.f90` | No | No |
| `epw.x` | `EPW/src/epw.f90` | No | No |
| `libwannier.a` | `external/wannier90/src/wannier_lib.F90` | No | No |
| `wannier90.x` | `external/wannier90/src/wannier_prog.F90` | No | No |
| `postw90.x` | `external/wannier90/src/postw90/postw90.F90` | No | No |
| `cp.x` | `CPV/src/cprstart.f90` | No | No |
| `neb.x` | `NEB/src/neb.f90` | No | No |

Of the mapped files, 586 have numerical comparisons for the mapped scope, 54 have partial checks and 419 have implementation records only.

<!-- port-status:end -->

A mapping means that at least part of a source file has a Rust counterpart. The denominator counts source files, headers and source templates in the [pinned inventory](reference/inventory.json), including the eight submodules. It excludes build scripts and data. Each path counts once. Shared libraries appear separately from program directories.

Each bar spans zero to 100%. A narrow sliver indicates a nonzero share below the chart resolution. The bars measure coverage of the [source map](reference/port-map.json). A mapped file can contain untranslated branches. Numerical checks cover particular routines, inputs and configurations. The table distinguishes a mapped entry point from a usable workflow. See [all source groups](TARGETS.md), including the pinned dependencies.

## One-atom electronic calculation

The [serial solver](src/pw/electrons.rs) reads a numerical norm-conserving UPF, builds the basis and local and nonlocal operators, solves for occupied bands with Davidson iteration and computes the density on the FFT grid. Try the bundled argon input from the repository root.

```sh
cargo run --locked --offline --bin qe-nc -- fixed tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf --density
cargo run --locked --offline --bin qe-nc -- scf tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf
```

Both commands use a cubic cell of side 8 bohr, one complex k point (1/4, 1/8, 1/16), integer occupations, no magnetization or nonlinear core correction, and an 8 × 8 × 8 grid. The initial columns are deterministic trial vectors. The fixed Hamiltonian uses the ionic potential. The [SCF mode](src/pw/self_consistency.rs) starts from uniform valence density and applies Slater exchange and Perdew–Zunger correlation, explicitly overriding the generator functional in the PBE input. It uses a single previous residual for Broyden mixing. A failed diagonalization or iteration limit returns an error.

This small basis exercises the calculation path. It cannot establish cutoff or k-point convergence. The optional density is in electrons per cubic bohr, first grid index varying fastest. Energies are in Ry. See the [comparison conditions](VERIFY.md#serial-electronic-states). The `qe-nc` command has its own narrow interface and does not accept `pw.x` input.

In the serial diagnostic above the four occupied bands integrate to eight electrons. The SCF example reached the specified residual criterion after 19 steps with a total energy of approximately −32.814442046 Ry. These numbers describe this finite basis and choice of functional. The comparison suite uses independent trial vectors and translated atomic positions.

## PW local Hamiltonian

The [serial plane-wave operator](src/pw/hamiltonian.rs) takes a reduced k-point list, lattice, cutoffs and an unpadded FFT grid. It constructs the G vectors, selects the plane waves at each k point and applies the kinetic and local potential terms to complex bands. The potential is supplied in Ry on a real-space grid. [Wave transforms](src/pw/fft_wave.rs) use a native Rust radix-two FFT along each axis.

This component also accepts a supplied potential with zero projectors. The electronic solver adds the [separable nonlocal action](src/pw/nonlocal.rs) to this same operator. See the [component checks](VERIFY.md#pw-local-hamiltonian) for the supported grids and observables.

## PW band weights

Given band energies, k-point weights and an electron count, the serial [PW solver](src/pw/efermig.rs) finds the Fermi energy. The [weight routines](src/pw/gweights.rs) use either the solution or a mixture with a previous energy. The [occupation plan](PORTING.md#follow-a-change-through-the-serial-occupations) follows the shared dependencies into PW, PHonon and EPW. The [integer path](src/pw/iweights.rs) fills the selected spin columns and finds the highest occupied energy. The [mesh generator](src/pw/geometry.rs) reduces k points by supplied symmetries and time reversal and normalizes the weights. Distributed k-point reductions and multi-k self-consistency remain open.

## Numerical libraries

[BLAS](src/blas.rs) covers single, double and mixed precision vectors, plane rotations and selected real and complex matrix operations. [LAPACK](src/lapack.rs) includes matrix setup, scaling, precision conversion, row swaps and norms for dense, band and packed storage, plane rotations, elementary reflectors and small eigenproblems. It also implements rectangular full packed conversions, matrix equilibration, several triangular and tridiagonal solves and positive-definite factorizations. The [comparison guide](VERIFY.md#serial-geometry-bands-and-matrix-kernels) specifies which outputs each probe checks.

## EPW and Wannier90

The port includes [EPW](https://gitlab.com/QEF/q-e/-/tree/qe-7.6/EPW) and the [pinned Wannier90 source](https://github.com/wannier-developers/wannier90/tree/1d6b187374a2d50b509e5e79e2cab01a79ff7ce1) in its scope. The [EPW build](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/EPW/CMakeLists.txt) links the Wannier90 library. Track that interface separately from the standalone Wannier90 executables and the `pw2wannier90.x` converter in QE's PP directory.

[EPW utilities](src/epw/utilities.rs) implement the Fermi occupation and the serial density of states at a supplied Fermi energy. EPW also provides linear gap mixing and Padé continuation. [PHonon](src/ph/mod.rs) shares the serial density-of-states sum. Its [geometry routines](src/ph/geometry.rs) rotate modes and transform dynamical matrices. The occupation is used in [EPW self-energies](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/EPW/src/selfen.f90). [Wannier90 coordinate routines](src/w90_utility.rs) compute the determinant, reciprocal lattice, cell volume and both metric tensors. They also convert Cartesian and fractional vectors and translate centres into the home unit cell. The [matrix utilities](src/w90_matrix.rs) compute adjugates, diagonals and traces. [Wannier90 operations](src/w90_operations.rs) include weighted matrix products, rotations and occupations.

[EPW interpolation](src/epw/interpolation.rs) covers fine-grid indexing, degeneracy weights and selected Wannier-to-Bloch transformations without long-range corrections. [PHonon](src/ph/dynamics.rs) includes atom selection, nonanalytic corrections, projected phonon DOS and [acoustic sum rules](src/ph/ifconstants.rs). The [q-point symmetry routines](src/ph/symmetry.rs) handle stars, modes and effective charges. The [EPW projection functions](src/epw/pw2wan.rs) handle guiding orbitals and spinors. [Wannier interpolation](src/w90_postw90_common.rs) uses preloaded operators to obtain band derivatives, spin and distribution functions. The self-energy calculation, Wannier localization and program interfaces remain open.

The [phonon free-energy utility](src/ph/fqha.rs) reads a phonon DOS file with frequencies in inverse centimetres, an output filename and successive temperatures in K from standard input. Run `cargo run --locked --offline --bin fqha`. A blank output filename selects `fqha.out`. A negative temperature ends input. Use an evenly spaced DOS, since the original program integrates with the last spacing.

The [strict comparison notes](VERIFY.md#interpreting-a-strict-failure) describe unresolved differences in `rgen`, the full legacy UPF reader and the Wannier90 matrix rotation and vectorized Gaussian derivative. A separate UPF section check isolates the defined records without supplying missing values.

## Build and test

Use Rust 1.85 or later with Cargo. Run these commands from the repository root.

```sh
cargo build --locked --offline --lib
cargo test --locked --offline --all-features
```

The crate has no external Cargo dependencies. The `oracle-probe` feature enables standalone test drivers. The [verification suite](VERIFY.md#run-a-comparison-suite) checks pinned sources and compares the probes with independently compiled upstream programs.

## Port2Rust development dependency

Use Python 3.10 or later in a dedicated tool environment for progress reporting and numerical verification. Read-only `--find` and `--pending` queries can run without it. Follow the [offline setup](https://github.com/cohsh/port2rust/blob/08916396d15e19eb00b228175df34f944045b4d1/docs/dependency.md) using [Port2Rust 0.3.2](https://github.com/cohsh/port2rust/tree/08916396d15e19eb00b228175df34f944045b4d1) and the archive SHA-256 in [the pin](tools/port2rust_pin.py). Activate the prepared environment before running the Python tools. A missing or mismatched archive stops the affected check. Ordinary Cargo builds and program execution do not need this dependency.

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
