# Porting goals

The goal is a complete Rust implementation of Quantum ESPRESSO 7.6 and its pinned dependencies. The [inventory](TARGETS.md) defines the source scope. Follow each upstream build target through its callers and libraries. Include PWscf, PHonon, EPW, Wannier90, converters, postprocessing, numerical libraries and optional execution paths.

| Milestone | Evidence required |
| --- | --- |
| Prepare a translation | Select a pinned blob and a caller. Identify existing implementations by physical role. Review types, storage, side effects, numerical order and unresolved declarations. |
| Implement a routine | Connect the Rust implementation to its module, retain attribution and test the defined behavior and relevant failures. Map the source and mark any omissions. |
| Verify numerical behavior | Execute matching inputs in separate upstream and Rust programs. Check all defined outputs against criteria set in advance. Preserve discrepancies and report the configurations covered. |
| Support a program or library | Reproduce a complete upstream workflow through its public entry point, including input, output and restart behavior where applicable. Test each advertised execution mode. |
| Complete the port | Account for every source and target, close partial mappings and unsupported branches, and exercise the coupled workflows, including PW to PH, PW to Wannier90 and EPW with the linked Wannier90 library. |

Use the [program table](README.md#porting-status) and the [source group table](TARGETS.md) together. A translated function, a passing numerical case and a working program have different evidence requirements.

## Plan a group of related procedures

Start with a caller and a result that can be measured. Include its direct dependencies and likely shared implementations. Set `QE_REFERENCE` as described in [verification](VERIFY.md#run-a-comparison-suite). From the project root, inspect the group in a single invocation.

```sh
python3 -B tools/translation.py --source "$QE_REFERENCE" --batch \
  PW/src/gweights.f90 Modules/w0gauss.f90 EPW/src/utilities/utilities.f90 PHonon/PH/elphon.f90
```

The tool checks repository revisions and reads the source map once. Each distinct path is scanned once. In `files`, inspect the unmapped definitions even in partially translated files. Review `ambiguous`, `unresolved_mappings` and `mapped_warnings` against the effective declarations. The counts describe direct declarations found in the map. The [single-procedure report](#inspect-one-procedure) also checks Rust bindings.

Add `--drafts` to prepare the signatures of the unmapped, unambiguous definitions in the same scan.

```sh
python3 -B tools/translation.py --source "$QE_REFERENCE" --batch --drafts \
  PHonon/PH/find_mode_sym.f90 EPW/src/utilities/utilities.f90 external/wannier90/src/utility.F90
```

Each `unmapped` entry includes either a `rust_signature` or a `manual_review` reason. The generator uses the same rules as the [single-procedure command](#inspect-one-procedure). Review the original caller and actual definition before using any draft. Keep unresolved branches explicit. Confirm an unannotated input only for a specific procedure, using the individual command.

Use `same_name_candidates` to find declarations in the group and mapped owners elsewhere in the same language. Check for the same operation under other names and across languages. Two examples illustrate the distinction.

- UPF and XClib both declare `matches`. The callers differ in their treatment of trailing blanks. They share the byte search after choosing their own argument lengths.
- PHonon `dos_ef` and EPW `dos_ef_seq` have different names and the same local sum. The PHonon collective leaves that sum unchanged in a serial build. Multi-pool execution still requires a reduction.

Assign each shared implementation to one owner. Work on independent callers and comparison inputs together, then run the [affected comparisons](VERIFY.md#run-a-comparison-suite) against one fixed candidate. A batch report never updates the source map.

## Follow a change through the serial occupations

Use [the occupation planner](tools/plan_occupations.py) to see the confirmed dependencies between the QE smearing functions, PW electron sums and Fermi search, band weights, EPW occupations and PHonon density of states.

```sh
python3 -B tools/plan_occupations.py --changed PW/src/sumkg.f90
python3 -B tools/plan_occupations.py --changed src/smearing.rs --changed src/epw/utilities.rs
```

Omit `--changed` for all seven groups. The integer occupation calls share the spin filter and band grid in `sumkg.rs`. Selecting that owner also schedules the integer path, even when only its smearing code changed. The adapter checks declarations against the source map and supplies their pinned inputs, Rust owners and direct dependencies to Port2Rust. Read `waves` in order. Groups in one wave have no mutual dependencies in this graph. Use `suggested_cases` only for focused tests.

The scope covers the serial routines listed in the adapter. It excludes other uses of the same files, MPI reductions and full programs. A change to `src/ph/mod.rs`, for example, can affect both `dos_ef` and the unrelated `d2mxc`. Run the full suite when the impact extends beyond the graph. The plan grants no verification status.

## Follow changes through the local Hamiltonian

For an edit in the serial plane-wave path, the same Port2Rust plan can select the source batch, produce signature drafts and select comparison drivers. The FFT descriptor and reciprocal-vector builders form one group because they share index computation. A change in the FFT driver reaches the wave transforms and the local Hamiltonian.

```sh
python3 -B tools/plan_occupations.py --scope pw-action --changed src/pw/fft_wave.rs
python3 -B tools/translation.py --source "$QE_REFERENCE" --batch --drafts \
  --connected pw-action src/pw/fft_wave.rs PW/src/kpoint_grid.f90
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --pw-changed src/pw/fft_wave.rs --pw-changed PW/src/kpoint_grid.f90 --batch-build --jobs 2
```

The connected batch reads each selected source once. The plan groups direct dependencies and preserves common source identities. An unknown change is an error. This focused selection excludes callers outside the listed PW groups. Run the complete suite for shared numerical libraries and release checks.

## Select an electronic calculation

Use the electronic-state graph to follow a change from a radial table, the reduced eigenproblem or a wave transform into the density and SCF checks. Give every changed input or Rust owner. All three commands use the same Port2Rust plan.

```sh
python3 -B tools/plan_occupations.py --scope electrons --changed src/pw/beta_mod.rs
python3 -B tools/translation.py --source "$QE_REFERENCE" --batch --drafts \
  --connected electrons src/pw/beta_mod.rs
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --electrons-changed src/pw/beta_mod.rs --batch-build --jobs 3
```

This selection reaches the projector, fixed-field and SCF checks. A change to the shared reduced Hermitian solver also selects Wannier interpolation. The graph only covers listed callers. Include the full comparison suite for a shared numerical dependency, changes outside this graph and stable releases.

## Follow a change through a crystal calculation

The `crystal` scope extends the electronic graph with namelists and cards, symmetry, the starting density and orbitals, PBE gradients, the Broyden factorization, the band path and forces. The plan links the small LAPACK solve to the density residual and follows its effects through the force correction, stress, relaxation and saved-density DOS. The metal and collinear paths include the Fermi search and the two spin blocks. A change to the density file layout selects the file and DOS groups. A change to the force kernels reaches the ionic and stress calculations. Shared physical owners appear once in each batch.

```sh
python3 -B tools/plan_occupations.py --scope crystal --changed src/lapack/indefinite.rs
python3 -B tools/translation.py --source "$QE_REFERENCE" --batch --drafts \
  --connected crystal src/lapack/indefinite.rs PW/src/force_lc.f90
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --crystal-changed src/lapack/indefinite.rs --crystal-changed PW/src/force_lc.f90 \
  --batch-build --jobs 4
```

A change to the shared Hermitian eigensolver also selects the Wannier90 localization check.

The PAW group connects the one-center calculation, its shared state and symmetrization to mixing and the ground state. For example, `--scope crystal --changed src/pw/paw_onecenter.rs` selects `paw`, `scf` and `crystal`. A change to the common radial mesh also selects the atomic and pseudopotential comparisons. Shared runtime changes still require the full suite.

The factorization example selects `indefinite`, `structured_refine`, `ld1`, `scf` and `crystal`. Prepare both [PW builds](VERIFY.md#direct-pwscf-comparison) with [the atomic target](VERIFY.md#atomic-and-pseudopotential-programs) once when repeating checks. Do a complete run for changes to the common harness, uncovered callers and release candidates.

## Complete a group in one verification run

1. Trace the paths to a common result. For example, Wannier90 computes reciprocal vectors and then passes them with the direct lattice to the metric calculation. Exercise the two routines in order with one reference driver.
2. Use the [registration preview](VERIFY.md#updating-progress) for the reviewed Rust definitions. Resolve any ambiguous declarations before adding more mappings.
3. Keep the candidate fixed. [Group the builds and comparisons](VERIFY.md#build-and-run-related-probes) for the affected drivers, or use the full suite for a shared implementation. Review each observable and the actual execution mode.
4. [Compare saved reports](VERIFY.md#compare-saved-results) when diagnosing regressions. A change to the input corpus or required outputs needs its own comparison. Update the map only for the scope the evidence covers.

## Inspect one procedure

Use [the translation tool](tools/translation.py) from the project root. It reads pinned Git objects and checks the source map. Omitting `--routine` lists all direct definitions found in that file.

```sh
python3 -B tools/translation.py --source "$QE_REFERENCE" PHonon/PH/d2mxc.f90 --routine d2mxc
python3 -B tools/translation.py --source "$QE_REFERENCE" XClib/pbecor.c --routine gcor2
python3 -B tools/translation.py --source "$QE_REFERENCE" EPW/src/utilities/utilities.f90 --routine fermi_dirac
python3 -B tools/translation.py --source "$QE_REFERENCE" external/wannier90/src/utility.F90 --routine utility_frac_to_cart
```

Check the original physical lines, argument order, result, declarations, dimensions, warnings and Rust matches. Rust candidates come only from mapped paths. An absent local binding can reflect shared storage or a missed translation. A spelling match says nothing about evaluation order. The lexical scan skips macro expansion and cannot resolve every scope, include, typedef or separate Fortran attribute. Inspect generated C and conditional interfaces with the [declaration checks](VERIFY.md#source-identity).

For a simple interface, request a Rust signature for review. Fortran inputs without inline intent require a separate `--input NAME` for each argument confirmed as read-only. Check the callers and body first. The signature assumes binary64 DP, 32-bit default integers and C int, and Rust logical values. Array ranks use the project's column-major storage. Inspect bounds, strides and definedness independently. C pointers, unresolved declarations and unsupported signatures require a manual contract.

```sh
python3 -B tools/translation.py --source "$QE_REFERENCE" PHonon/PH/d2mxc.f90 --routine d2mxc --input rho --emit rust
python3 -B tools/translation.py --source "$QE_REFERENCE" PHonon/PH/d2mxc.f90 --routine d2mxc --input rho --emit driver
```

The driver mode targets a file containing one external Fortran binary64 function with required binary64 scalar inputs. It emits a caller that reads one record of hexadecimal words in argument order and writes one result word. Check the kind mapping, external linkage and absence of other observable effects before use. The [comparison harness](tools/oracle.py) compiles and runs the reference separately. The commands write to standard output and make no changes to source mappings or status.

Use the [Fortran](skills/fortran-to-rust/SKILL.md) and [C](skills/c-to-rust/SKILL.md) guides for the remaining language decisions. Implement the physics once and share it across callers. Keep generated drafts, comparison reports and build outputs outside the distribution.
