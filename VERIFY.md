# Verification

Use the [pinned Port2Rust environment](README.md#port2rust-development-dependency) for the Python porting and verification tools.

Run commands from the root of the Rust project. Keep the original source checkout and the results in separate directories. Use the same compiler, floating-point settings and input data when repeating a comparison.

## Source identity

[Quantum ESPRESSO 7.6](https://gitlab.com/QEF/q-e/-/tree/qe-7.6) resolves to `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`. Use a clean checkout with the eight dependencies at the revisions in [the lock](reference/upstream-lock.json). Review the submodule URLs before downloading. If a checkout is needed, run the following commands in a separate directory on a case-sensitive filesystem.

```sh
git clone --depth 1 --branch qe-7.6 https://gitlab.com/QEF/q-e.git q-e-7.6
git -C q-e-7.6 submodule update --init --depth 1
```

## Run a comparison suite

Set `QE_REFERENCE` to the absolute path of that checkout and `RESULTS` to a **new** private directory outside both source trees. Use Python 3.10 or later with assertions enabled, Git, GNU Fortran, a compatible C11 compiler and linker and the [Rust toolchain](README.md#build-and-test). The smearing comparison uses GNU linker section garbage collection to omit uncalled wrappers. Record the tested Rust revision, providers and hardware with the local results.

```sh
umask 077
: "${QE_REFERENCE:?set QE_REFERENCE}" "${RESULTS:?set RESULTS}"
python3 -IB -m unittest discover -s tools -p 'test_*.py'
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" --rust-tests
```

[The runner](tools/verify.py) checks generated progress, the complete inventory, declaration spelling and optionally all Rust tests before starting comparisons. Use repeated `--case` arguments to select drivers, for example `--case recips --case smearing`. Omit them to run the entire registered suite. Use `--help` to see the current list. Choose a fresh output directory for each run. The runner uses it for temporary files and, unless already configured, Cargo targets. Keep any configured target directory private and outside both trees.

To share the prerequisite checks, select all affected drivers in one command. For example, use a single allocation with enough capacity for three concurrent comparisons.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case smearing --case d2mxc --case w90_utility --jobs 3
```

`--jobs` defaults to one. A higher value runs independent drivers concurrently after the prerequisites. Each driver builds its reference in a separate directory and writes a separate report. Cargo uses the same target directory within the run. Compiler optimization levels, Rust profiles, numerical threading and acceptance criteria stay the same. Use the full suite with `--rust-tests` for shared changes.

`summary.json` records `elapsed_seconds` for the whole run and for each step, and `comparison_seconds` for the interval containing all selected drivers. Concurrent durations overlap. Compare runs with identical inputs, software, resources and Cargo build state. Keep queue time separate and check each comparison record, including failures.

A failed prerequisite stops the run. After that, independent drivers continue on failure. Inspect the exit status, `summary.json`, individual JSON files and logs. A pass requires the requested build pairs, nonempty comparisons, matching revisions, unchanged candidate files and each driver's acceptance criteria. Missing reports and truncated comparisons fail the run. Review skipped fields, undefined records and diagnostics separately. Results contain local information and stay outside the distribution.

To investigate a prerequisite independently, run its command below. The name checker requires a fresh output path. It checks all repository roots and revisions, compares mapped working files to pinned Git objects and reports candidates for local name review. Inspect those bindings in their actual scopes.

```sh
python3 -IB tools/reference_inventory.py --reference "$QE_REFERENCE" --check
python3 -IB tools/check_upstream_names.py --reference "$QE_REFERENCE" --output "$RESULTS/names"
python3 -IB tools/port_status.py --check
```

## Build and run related probes

For repeated development, start with the drivers that exercise the changed paths. Use all drivers for shared changes and integration checkpoints. Choose the following options according to available resources.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --jobs 8 --workers-per-case 4 --batch-build --rust-tests
```

- `--batch-build` groups the selected Rust executables into one offline, locked Cargo build per profile. Both UPF readers are included when UPF is selected. Cargo must return exactly the requested executable targets. The runner records their digests in the `probes` step and checks each artifact before use. A failed grouped build stops the run before numerical comparisons. The default builds probes within each driver.
- `--workers-per-case` defaults to one. It allows separate native compiler configurations and independent inputs to run concurrently within each driver. Each optimization level has its own module and object directory. Only the unoptimized UPF reader and schema writer share module objects. The serial physics routines retain their original arithmetic and thread settings.
- Allow capacity for up to `--jobs` times `--workers-per-case` independent calls as well as compiler and test overhead. For a small allocation, start with both values at one. Fatal exits and diagnostic checks retain independent processes. Records are assembled in input order.

Use total `elapsed_seconds` when comparing build strategies. With grouped builds, `comparison_seconds` excludes the separate `probes` step. Measure cold and warm target directories separately. A new run always rebuilds or checks its selected targets through Cargo and executes the requested reference and Rust programs.

## Rust tests

```sh
cargo test --locked --offline --all-features
cargo build --locked --offline --release --all-features --bins
```

The integration tests use the fixtures distributed with this project. Consult [the fixture inventory](reference/upf-fixtures.json) for their origin. Individual test filters are useful when investigating a failure. Report which tests ran and whether any were skipped.

## Independent numerical comparisons

Use the Rust and reference toolchains on the same platform. Select the reference compilers with `--fortran-compiler` and `--c-compiler` (defaults `gfortran` and `cc`). Set `TMPDIR` and `CARGO_TARGET_DIR` to private locations outside the checkout. The comparison drivers build the original Fortran or C separately. They record their input selection, compilation settings and comparison results.

```sh
python3 -B tools/validate_recips.py --source "$QE_REFERENCE" --nan-policy classification --report "$RESULTS/recips.json"
```

The reciprocal lattice check compares non-NaN results bit for bit, including signed zero. It records differences between NaN encodings separately. Each driver defines its own acceptance criteria. The suite compares both debug and release builds against both Fortran optimization levels. The UPF driver runs both readers in the suite. Its undefined runtime observations and explicit skips cannot establish agreement for those fields. The extra `rgen` compiler experiments are diagnostic only.

For a new comparison, register the driver in [verify.py](tools/verify.py) and use [oracle.py](tools/oracle.py) for source selection, compilation and reporting. The [smearing example](tools/validate_smearing.py) uses one batch per program. It compares occupations, the first and second derivatives and the integrated first moment, then checks `wg` and the energy correction `demet` in Ry at a supplied Fermi energy. On finite inputs it allows 64 binary64 epsilons times one plus the absolute reference value. Unselected spin columns must preserve the input bits. Fermi-Dirac scalars and the Gaussian occupation must agree on which results are zero, including the tails near their cutoffs. The [Fermi energy check](#pw-fermi-energy-search) exercises the solver and both weight wrappers. The complete PW workflow remains open.

The same batch compares EPW `fermi_dirac` at finite and zero temperature and `dos_ef_seq` in states per Ry per unit cell. Zero-temperature output must match bitwise. The reference driver takes the two complete, unedited functions from the pinned EPW utilities module. It records the source hash and line spans and compiles them in isolation with the serial dependencies. The same input also reaches the original PHonon `dos_ef` from `PHonon/PH/elphon.f90`. The reference compiles its complete definition with the serial `mp_pools` and `mp` modules. The 14th output records the PHonon result separately from EPW. Both use the same units and tolerance. A passing serial comparison leaves the MPI reduction and the calling electron-phonon workflows open.

The [Wannier90 comparison](tools/validate_w90_utility.py) compiles the pinned constants, I/O and utility modules. Each case requires bitwise agreement on 38 binary64 values. They comprise the fractional vector, its Cartesian image, the translated vector, the signed determinant, the positive volume, the three reciprocal vectors and both symmetric metrics. The reference passes the newly computed reciprocal vectors to the metric calculation. Inputs include left-handed skew cells, signed zero, the volume cutoff, scaled oblique cells and points on either side of a unit-cell boundary. Rust separately tests the error path below the volume cutoff. Reciprocal lattice vectors include the factor of two pi. The occupation and coordinate comparisons use GNU linker section collection to omit uncalled dependencies.

## PW Fermi energy search

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case smearing --case fermi --jobs 2 --batch-build
```

[The Fermi comparison](tools/validate_fermi.py) builds the original serial `sumkg.f90`, `efermig.f90` and `gweights.f90` with the QE smearing functions. Each input has three bands, two weighted k points and one spin selector. The two spectra include separated and degenerate levels. The driver covers Gaussian, Fermi–Dirac, cold and Methfessel–Paxton smearings through order ten.

Each result has 19 binary64 values. Compare the electron count and its first two derivatives at a trial energy, then the Fermi energy, energy correction and six band weights from each of the ordinary and mixed calls. Energies use Ry. Finite results must agree within 512 binary64 epsilons times one plus the magnitude of the reference value. Both calls must preserve the input bits of inactive columns. This comparison allowance is independent of QE's solver tolerances.

Widths below the spacing of representable energies exercise warning and fallback behavior. Compare the warning kind, spin and order separately for each call. The numerical check excludes formatted warning text and MPI termination. Rust tests separately exercise a bracket failure, iteration boundaries and invalid array accesses. The original solver declares `sq_num_electrons_minus_nelec` but uses its derivative functions directly. Its Rust unit test does not establish an independent comparison of that internal function. The solver file retains partial numerical status.

## PW local Hamiltonian

Run the [plane-wave comparison](tools/validate_pw_action.py) with a GNU Fortran driver capable of compiling C translation units. The reference uses the pinned QE internal FFT provider. The Rust binary uses no native FFT library.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case pw_geometry --case pw_action --batch-build --rust-tests --jobs 2 --workers-per-case 2
```

The 75 inputs combine five unpadded grids with dimensions of four or eight, five k-point selections and three full reciprocal shells. An identity rotation with time reversal exercises both fixed points and pairs. The complex k-point path also runs at the origin. The comparison uses one to three bands per block, extra leading rows and zero, constant or spatially varying real potentials in Ry.

The reference builds the original `ggen`, `gk_sort`, `n_plane_waves`, `g2_kin`, FFTXlib drivers, `fft_wave`, `vloc_psi_acc.f90` and `h_psi.f90`. The complete `kpoint_grid` and `init_igk` procedures are extracted from the pinned files. The caller supplies module data, disables timing and stops if an excluded operator is called. The serial configuration uses one complex band per FFT, no task groups, no real-space projectors, no nonlocal projectors and no external-field or orbital-dependent corrections.

Require exact bits for the k-point weight, reciprocal basis, one-based maps, kinetic diagonal and Hamiltonian padding. Compare every real and imaginary component of the inverse transform, the round trip, the projected local term and the final Hamiltonian action. The fixed bound is 256 binary64 epsilons times one plus the absolute reference component. The independent FFT implementation may factor a line differently. Validate all stages at all four build pairs. Neither self-consistent energies nor the special Gamma-only packing follow from these checks.

## Direct PWscf comparison

The [crystal driver](tools/validate_crystal.py) runs QE 7.6 `pw.x` and Rust `qe-pw` in separate fresh directories. Both receive the same input bytes and UPF. Ar uses the checked local fixture. Si uses `QEHeat/examples/pseudo/Si_ONCV_PBE-1.1.upf` from the pinned checkout. Neither program consumes the other program's intermediate results.

For repeated use, prepare the original executable once at each optimization level. Use GNU Fortran, GCC, Make, Git, tar and OpenBLAS on Linux with a dedicated private build directory and temporary storage. The helper exports pinned sources and the two submodules required by PW, then configures a serial CPU build without network updates. Use fresh output paths outside the source trees.

```sh
export QE_RS_PW_O0="$BUILD_ROOT/pw-O0"
export QE_RS_PW_O3="$BUILD_ROOT/pw-O3"
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O0" --optimization O0 --jobs 8
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O3" --optimization O3 --jobs 8
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" --case crystal --workers-per-case 2
```

Without the two variables the comparison builds the missing references in a temporary tree. With prepared builds it checks the recorded revisions, flags, make configuration and executable hashes. Use the same toolchain for preparation and verification. Every invocation runs both programs on the selected inputs. The executable hash covers linked code, so switching builds changes the identity of a saved comparison.

The [Ar cell](tests/pw/ar.in) uses two distinct nonzero k points and unequal weights. It exercises different plane-wave counts. An explicitly supplied primitive cell tests the equivalent lattice input. A body-centred two-atom case tests all 48 cubic operations and the reduced shifted grid. The [Si cell](tests/pw/si.in) uses the face-centred primitive vectors and eight shifted k points. For both species the suite also changes the functional from PZ to PBE. In both Si runs, the [band path](tests/pw/si-bands.in) follows the SCF calculation. QE reads its own saved density and Rust carries its density in memory.

Read the reference energies and forces from the final XML, convert Hartree units to Ry, and combine normalized occupations with the XML weights. Read the entire non-Gamma, one-spin density from little-endian GNU sequential records with four-byte markers. Require equal Miller sets, per-k plane-wave counts, FFT dimensions and stopping steps. Check all density components against the corresponding Miller triplet. Require both SCF residuals below 1e-12 Ry. Compare the printed energy and residual at every step with an absolute bound of 1e-7 Ry, allowing for output rounding.

| Observable | Absolute tolerance |
| --- | ---: |
| Final total energy | 2e-9 Ry |
| Ewald energy | 2e-11 Ry |
| Band sum, Hartree and exchange-correlation energy | 1e-5 Ry |
| Each eigenvalue, including the 72 values along the Si path | 3e-6 Ry |
| Complex density, each real and imaginary component | 5e-8 electrons/bohr³ |
| Electron count | 1e-10 electrons |
| k coordinate in reciprocal units | 1e-13 |
| k weights and fixed occupations | 1e-14 |
| Fractional occupations | 2e-9 |
| Fermi energy and smearing correction | 2e-9 Ry |
| Core force components | 2e-6 Ry/bohr |
| Stress, all nine components | 2e-7 Ry/bohr³ |
| Total force and local, nonlocal and residual contributions | 2e-6 Ry/bohr |
| Ionic force printed to eight decimal places | 5.1e-9 Ry/bohr |
| One-center PAW energy and each of its four parts | 1e-5 Ry |
| Total all-electron energy printed to six decimal places | 5.1e-7 Ry |

The total energy is stationary in the density. First-order observables can retain errors on the scale of the square root of the SCF threshold. The printed force components have fewer digits than the XML total. Unit regressions also check frozen-orbital and frozen-density forces by finite differences and the adjoint relation between the gradient and divergence. This comparison covers the stated serial branch. It does not establish general PWscf input or on-disk restart compatibility.

The expanded matrix includes displaced MgO, symmetry-reduced MgO, Si and Al, Si with a nonlinear core correction, and Al with Gaussian, Methfessel–Paxton, Marzari–Vanderbilt and Fermi–Dirac occupations. The pseudopotentials come from the pinned D3Q submodule and the KCW example. For metals the comparison includes every band, the Fermi energy, fractional occupations, smearing energy and the integrated electron count. Both programs must converge at exactly the same iteration.

The Al Gaussian case continues from each program's own density into a separate NSCF process. Compare 162 eigenvalues and weighted occupations, Fermi energy, k points and plane-wave counts. The 141-row spectrum and header must match the original `dos.x` file byte for byte. The Si path must also reproduce the in-memory result from the saved Rust density. The reference builder records hashes for both executables. Rebuild older PW-only caches before running this check.

With GNU Fortran 11.4.1 and Rust 1.98.0, all 15 inputs passed in all four build pairs. Maximum absolute differences were below 5.7e-14 Ry in final total energy, 1.3e-12 Ry in SCF eigenvalues and Fermi energies, 7.6e-14 Ry in NSCF eigenvalues, 1.8e-14 electrons per cubic bohr in reciprocal density components, 3.6e-14 Ry/bohr in forces and 1.3e-14 Ry/bohr³ in stress. The thresholds remain fixed across configurations.

The collinear PZ case adds eight Al k points for each of two spin channels. The suite checks the two magnetization measures within 2e-6 Bohr magnetons and the second density column within 5e-8 electrons per cubic bohr. The same energy, occupation, stress and force criteria apply. With four build pairs the suite now includes 64 SCF comparisons. Including LSDA, the largest absolute differences were below 6.1e-12 Ry for total energy and 5.8e-11 Bohr magnetons for the magnetization measures.

Further inputs serve the [phonon comparison](#phonon-comparison) under the same thresholds: the Si cell with time reversal between k and -k (`si-inv`), the displaced MgO cell with the PZ functional (`mgo-pz`), its cell with full symmetry (`mgo-pz-sym`) and a displaced Si pair that keeps four operations (`si-c2h`). With them the matrix has 20 inputs. All of them passed in all four build pairs.

Four more inputs extend the matrix to 24: Si with the nonlinear core correction and PBE (`si-nlcc-pbe`), and a [two-atom Al cell](tests/pw/al2.in) with Gaussian smearing, with Marzari–Vanderbilt smearing and with its eight symmetry operations (`al2-gaussian`, `al2-mv`, `al2-sym`). Its ten bands leave empty states above the smeared Fermi level. No criterion changed. All 24 inputs passed in all four build pairs. In the four new inputs the final total energies differ by at most 1.8e-14 Ry and the eigenvalues by at most 6.3e-15 Ry.

Three inputs start from atomic orbitals or list their k points (`si-atomic`, `mgo-default`, `si-list-sym`) and extend the matrix to 27.

Ten inputs with ultrasoft potentials or the gradient corrections for two spin densities extend the matrix to 37. Four use fixed occupations: displaced Si, MgO with an ultrasoft oxygen potential, a six-atom SiO₂ cell and a water molecule (`si-us`, `mgo-us`, `sio2`, `h2o`). Rh with Gaussian and Au with Marzari–Vanderbilt smearing add d electrons (`rh`, `au`). The collinear runs are Al with PBE, Ni with PZ and PBE and a displaced Ni pair with PBE (`al-lsda-pbe`, `ni-lsda`, `ni-lsda-pbe`, `ni2-lsda-pbe`). The potentials come from `XSpectra/examples/pseudo`, `pseudo` and `atomic/examples/pseudo-test` of the pinned checkout. Those of water are in the Vanderbilt format and that of Ni, which has a nonlinear core correction, in the RRKJ3 format. Every input with an ultrasoft potential sets `ecutrho` above four times `ecutwfc`. Both programs must then report the same two FFT grids, and no other input may have a second grid. No criterion changed.

The first versions of the Rh and Ni inputs used `mixing_beta=0.3`, and those of Ni a smearing width of 0.04 Ry. With them the O0 and O3 builds of the original did not reproduce each other within the limits. Their fractional occupations differed by 3.4e-8 in Rh and by 1.2e-5 in Ni with PZ, where the two builds also stopped after 26 and 27 iterations. At that time the Rust program had failed the comparison of the same inputs against at least one of the builds in the same quantities. Several settings were then compared between the two builds of the original alone, and the inputs now use `mixing_beta=0.7` and a width of 0.02 Ry for Ni. With `mixing_beta=0.3` and the new width, the residuals of the PBE run of Ni stay near 5e-11 Ry for five iterations. There the two builds of the original differ in the second digit and end at their common 29th iteration with 3.6e-13 and 1.0e-13 Ry, and the Rust program needs a 30th iteration. With `mixing_beta=0.7` the three programs stop at the 12th iteration with the same printed residual of 5.2e-13 Ry.

With GNU Fortran 10.3.0 and Rust 1.98.1, all 37 inputs passed against both builds of the original. In the ten new inputs the absolute differences were below 1.7e-10 Ry in the final total energy, 7.6e-11 Ry in the eigenvalues, 1.2e-11 Ry in the Fermi energy, 1.5e-10 in the fractional occupations, 3.3e-12 electrons per cubic bohr in the two density columns, 9.5e-11 Ry/bohr in the forces, 1.9e-11 Ry/bohr³ in the stress and 5.2e-10 Bohr magnetons in the magnetization measures.

Seven inputs with PAW data sets extend the matrix to 44. Four are GaAs in the zinc blende structure: with As displaced ([gaas.in](tests/pw/gaas.in), `gaas`), with all its symmetry operations (`gaas-sym`), displaced with the PZ functional (`gaas-pz`), and displaced with a norm-conserving potential for Ga next to the PAW data set of As (`gaas-nc`). The others are fcc Ga with Marzari–Vanderbilt smearing ([ga.in](tests/pw/ga.in), `ga`) and an As atom in a cubic cell with two spin channels, with PZ and with PBE ([as.in](tests/pw/as.in), `as-lsda`, `as-lsda-pbe`). The data sets come from `PP/simple_transport/examples/scf` and the norm-conserving potential from `EPW/examples/gan/pp` of the pinned checkout. Both data sets have a nonlinear core correction, and every input has two FFT grids. With `verbosity='high'` QE prints the one-center energy and its Hartree and exchange-correlation parts, each for the all-electron and for the pseudized partial waves. These five numbers are first-order quantities like the other components of the energy and share their limit. In the six inputs in which every atom is PAW, QE also prints the total all-electron energy to six decimal places. The two limits were fixed before the first run, and no other criterion changed.

The first version of `gaas-nc` started from random orbitals like the other GaAs inputs. Its first diagonalization then ends with four or five unconverged eigenvalues at each of the eight k points in both builds of the original, after 52.5 Davidson iterations on average. The O0 and O3 builds differ by 3.2e-7 Ry in the printed energy of the first step, above the limit of 1e-7 Ry. The Rust program differed from them by 8.2e-7 and 5.0e-7 Ry in that step, while the three programs took the same 25 steps and their final total energies agreed within 5.7e-14 Ry. Six changes of the input were then compared between the two builds of the original alone. Their order was fixed before the runs, and the first one with which the two builds agree within the limits at every step was to be adopted. With a threshold of 1e-11 Ry for the first diagonalization the two builds stopped after 27 and 23 steps. With the default start of QE, atomic orbitals with noise, their printed energies agree within 1e-8 Ry and their estimated accuracies within 7e-8 Ry at each of the 25 steps, and the input now uses this start. The remaining changes were atomic orbitals without noise (28 steps, 2e-8 Ry), `mixing_beta=0.7` (17 steps, 5.7e-7 Ry), cutoffs of 30 and 180 Ry (22 steps, 2e-8 Ry) and As at the symmetric site (23 and 30 steps). Every variant still leaves unconverged eigenvalues in the first diagonalization. No limit changed.

With GNU Fortran 10.3.0 and Rust 1.98.1, all 44 inputs passed against both builds of the original. In the seven new inputs the absolute differences were below 4.0e-13 Ry in the final total energy, 1.9e-12 Ry in the eigenvalues, 9.4e-13 Ry in the Fermi energy, 2.8e-14 in the fractional occupations, 6.4e-15 electrons per cubic bohr in the two density columns, 1.3e-12 Ry/bohr in the forces, 4.0e-14 Ry/bohr³ in the stress and 4.9e-14 Bohr magnetons in the magnetization measures. The one-center energies agree within 5e-9 Ry and the all-electron energies within 4.7e-7 Ry, the resolutions of their printed formats. At every SCF step the energies agree within 1.1e-8 Ry and the residuals within 2.6e-8 Ry.

An independent Si relaxation starts with one displaced site. Check every fixed-cell BFGS evaluation against the ordered XML step records. Require matching SCF counts, total energy within 2e-9 Ry, positions within 2e-6 bohr and forces within 2e-6 Ry/bohr. In the regression case the two programs use 12, 10, 10 and 9 electronic iterations. The displaced GaAs cell with PAW data sets relaxes under the same criteria, without the stress. There both programs use 15, 14, 15 and 12 electronic iterations, and the largest differences are 5.2e-13 Ry in the energies, 6.0e-14 bohr in the positions and 3.1e-14 Ry/bohr in the forces.

## Linked utilities

Build `kpoints.x` and `epa.x` with the original Makefiles. Use new directories for the prepared builds. The `--utilities` option links both programs with the same libraries as the serial QE build. Add `--phonon --atomic` to both build commands if the same trees will also serve the complete suite.

```sh
export QE_RS_PW_O0="$BUILD_ROOT/tools-O0"
export QE_RS_PW_O3="$BUILD_ROOT/tools-O3"
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O0" --optimization O0 --jobs 8 --utilities
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O3" --optimization O3 --jobs 8 --utilities
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case kpoints --case epa --batch-build --jobs 3 --workers-per-case 4
```

The [session runner](tools/standalone.py) uses a fresh directory for each program and input. Each build pair must agree on the expected exit status, both standard streams, the set of generated files and every byte of those files. The reports retain the executable hashes, build settings, input identities and per-session output digests.

| Driver | Input and output checks |
| --- | --- |
| [kpoints](tools/validate_kpoints.py) | Bravais settings, all eight shifts on an anisotropic mesh, folded and full meshes, the point limit and the diagnostic file. |
| [epa](tools/validate_epa.py) | Synthetic phonon records with one or two atoms, one or two spins and up to three q points. Check frequencies in cm⁻¹, squared couplings in eV², bin populations, histogram records and the invalid mode stop. |

The mesh comparison omits `ibrav=0,-12,-13` because the original program lacks required cell data. For EPA, record markers are four bytes, integers are signed 32-bit words and each complex element contains two binary64 components. In histogram mode the distribution includes transitions outside the histogram range. Rust rejects a store beyond `ngmax`.

With GNU Fortran 10.3.0 and Rust 1.98.1 all 35 `kpoints` sessions and all 16 `epa` sessions matched at both optimization levels and both Rust profiles. Together they produced 86 files per build pair. In separate checks, both Rust profiles stopped on the missing `celldm(5)` for `ibrav=-12,-13` and on an EPA distribution exceeding its capacity. These checks exercise Rust's response to undefined accesses and receive no numerical agreement credit.

## Phonon comparison

Six drivers run the original phonon programs and the Rust programs in separate fresh directories. Each driver states its inputs, its rules and their derivation at its head and repeats the limits in its report.

| Driver | Original programs | Inputs |
| --- | --- | --- |
| [phonon](tools/validate_phonon.py) | `pw.x`, `ph.x` | 32 calculations at one q point |
| [dispersion](tools/validate_dispersion.py) | `pw.x`, `ph.x` | Four grids and one list of q points |
| [dynmat](tools/validate_dynmat.py) | `dynmat.x` | 28 inputs on matrices of the public examples |
| [q2r](tools/validate_q2r.py) | `q2r.x` | 19 inputs on matrices of the public examples |
| [matdyn](tools/validate_matdyn.py) | `matdyn.x` | 38 inputs on force constants and matrices of the public examples |
| [interpolation](tools/validate_interpolation.py) | `pw.x`, `ph.x`, `q2r.x`, `matdyn.x` | Three crystals from the ground state to interpolated frequencies |

Prepare both references with `--phonon`. The helper then also builds the linear-response libraries, `ph.x` and the three programs after it and records the hash of each executable. The phonon drivers reject a prepared tree without these records, so rebuild older caches. The crystal driver accepts both kinds of tree and checks every recorded hash.

```sh
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O0" --optimization O0 --jobs 8 --phonon
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O3" --optimization O3 --jobs 8 --phonon
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" --case crystal --case phonon --case dispersion \
  --case dynmat --case q2r --case matdyn --case interpolation --workers-per-case 2
```

The rules of each driver and of each later addition were fixed before the first run with it, with four exceptions. No numerical limit changed.

- The first run with the names of the displacement patterns showed that QE 7.6 prints blanks in their place. The driver compares them with the labels of the modes instead.
- The first runs away from the zone center showed that the O0 and O3 builds of the original disagree about the iteration history in crystals with degenerate bands. The histories of the crystals with 48 operations are reported and not judged. Their inputs use `tr2_ph = 1e-18` instead of `1e-14`, so that truncation errors stay below the unchanged rule of the matrices.
- gfortran writes a list-directed number below 0.1 with an exponent and any other one without it. The comparison of the text now accepts the form that belongs to the value of each program.
- The interpolation driver compared two of its files only from the second run on.

### Response at one q point

The phonon driver gives both sides the same PW input, UPF and [phonon input](tests/ph/gamma.in) bytes. The original response starts from the files of its own `pw.x` run. The Rust program computes the ground state and the response in one process. The ground states reuse inputs of the [direct PWscf comparison](#direct-pwscf-comparison), whose driver checks the complete SCF observables.

These cases compute the zone center from the displacements alone.

| Phonon case | Cell | Operations | Representation dimensions |
| --- | --- | ---: | --- |
| `si` | Si without k-point reduction | 1 | 1 each |
| `si_inv` | Si with time reversal between k and -k | 1 | 1 each |
| `si_nlcc` | Displaced Si with a nonlinear core correction | 1 | 1 each |
| `mgo_pz` | Displaced MgO with the PZ functional | 1 | 1 each |
| `si_c2h` | Si pair displaced along [110] about its inversion center | 4 | 1 each |
| `si_sym` | Si with fractional translations | 48 | 3 and 3 |
| `mgo_pz_sym` | MgO with the PZ functional | 48 | 3 and 3 |
| `mgo` | Displaced MgO with PBE | 1 | 1 each |
| `si_nlcc_pbe` | Displaced Si with a nonlinear core correction and PBE | 1 | 1 each |
| `mgo_sym` | MgO with PBE | 48 | 3 and 3 |
| `al2` | Displaced Al pair with Gaussian smearing | 1 | 1 each |
| `al2_mv` | Displaced Al pair with Marzari–Vanderbilt smearing | 1 | 1 each |
| `al2_sym` | Displaced Al pair with its symmetry | 8 | 1, 1, 2 and 2 |

The original default `search_sym=.true.` classifies the patterns and the modes by the representations of the point group of the crystal. For `mgo_pz_sym` the driver adds `search_sym=.false.`, which keeps the plain grouping of the patterns in the comparison.

The other cases use a second set of bands, another q point or an electric field. The star counts the wave vectors whose matrices the file receives, including −q.

| Phonon case | q (2π/a) | Operations of the crystal and of q | Star | Purpose |
| --- | --- | ---: | ---: | --- |
| `si_sym_grid` | (0, 0, 0) | 48, 48 | 1 | New grid of k points |
| `si_q` | (0.1, 0.25, 0.45) | 1, 1 | 2 | General q point, PZ |
| `si_nlcc_pbe_q` | (0.25, 0.25, 0) | 1, 1 | 2 | Core correction and PBE |
| `al2_mv_q` | (0.25, 0.1, 0) | 1, 1 | 2 | Metal |
| `si_c2h_q` | (0.3, −0.1, 0.2) | 4, 1 | 4 | Star of a crystal with four operations |
| `si_list_delta` | (0, 0, 0.5) | 48, 8 | 6 | Explicit list of k points |
| `si_inv_l`, `si_c2h_l` | (0.5, 0.5, 0.5) | 1, 1 and 4, 4 | 1 | Zone boundary, time reversal in the small group |
| `si_sym_x` | (0, 0, 1) | 48, 16 | 3 | Zone boundary of a nonsymmorphic crystal |
| `mgo_sym_l` | (0.5, 0.5, 0.5) | 48, 12 | 4 | Threefold axis |
| `mgo_pz_sym_x` | (0, 0, 1) | 48, 16 | 3 | Zone boundary with a new shifted grid |
| `al2_sym_y` | (0, 0.5, 0) | 8, 4 | 2 | Metal with symmetry |
| `mgo_pz_field`, `si_c2h_field`, `mgo_sym_field` | (0, 0, 0) | 1, 4 and 48 | 1 | `epsil`: dielectric tensor and charges dP/du |
| `si_nlcc_pbe_field`, `si_c2h_charges` | (0, 0, 0) | 1 and 4 | 1 | `epsil` and `zue` with and without a core correction |
| `si_sym_grid_field` | (0, 0, 0) | 48, 48 | 1 | `epsil` without charges on a new grid of k points |
| `mgo_pz_zue` | (0, 0, 0) | 1, 1 | 1 | `zue`: charges dF/dE from the displacements |

Read every reference observable from what unmodified `ph.x` writes by itself.

| Source | Observable |
| --- | --- |
| `_ph0/crystal.phsave/patterns.1.xml` | Number of representations, perturbations of each and displacement patterns |
| `_ph0/crystal.phsave/dynmat.1.0.xml` | Matrix of the terms that do not depend on the density response, in the pattern basis |
| `_ph0/crystal.phsave/dynmat.1.<irr>.xml` | Contribution of representation `irr`, including its core-correction term |
| `_ph0/crystal.phsave/tensors.xml` | Dielectric tensor and effective charges |
| `_ph0/crystal.save/data-file-schema.xml` | Bands, occupations and Fermi energy at k and k+q |
| `dyn.xml` | Masses, star of q, Cartesian matrix of each member and frequencies |
| Standard output | Ewald parameter and, for every DFPT iteration, the solver threshold, mixing factor, squared residual, average solver iterations and, for a metal at the zone center, the Fermi energy shift of each perturbation. The point group and the label of every mode |

Without point symmetry both programs take one representation with one perturbation for each Cartesian displacement. Require six such representations and identity patterns in the reference file. With point symmetry the original diagonalizes a random matrix that has the symmetry of the crystal and groups its eigenvectors. Roundoff then selects the basis of a degenerate representation, so compare the space it spans through the projector `sum u u^+` of its patterns. Take every matrix of the pattern basis to the Cartesian displacements with the patterns of the program that wrote it, `u D u^+`, and compare the results element by element. Identity patterns leave the elements unchanged. A missing tag, an unfinished or unconverged representation and an unknown `ph_` record stop the driver.

Require the same q point, the same order of the small group with its time reversal, the same star in the same order, the same representations in the same order and the same SCF stopping iteration. The final total energy keeps its bound of 2e-9 Ry. For the electric field and for every representation of dimension one, require the same number of DFPT iterations and a mixing factor that agrees at its three printed decimals, and apply the limits of the iteration history below. The solver stops each equation separately, so its truncation errors below the threshold depend on the basis of a degenerate representation or of degenerate bands. The driver reports such a history without judging it. It requires that both programs find two occupied bands within 3e-6 Ry in each of the crystals for which it does not judge any history. The matrices are judged in every case.

With `search_sym` require the same name of the point group and the same range and label of every mode. QE 7.6 classifies the displacement patterns too, but it does not write their names to the file that carries the patterns, so its list of representations shows blanks. The patterns and the modes span the same displacements, and the decomposition of that space into irreducible representations is unique. Require therefore that each name of a pattern occurs, counted with the dimension of its representation, as often as among the labels of the original modes. The frequencies printed beside the labels are not judged. Every mode must appear in the list. The original omits a mode below 1e-3 cm⁻¹, and no cell has such a mode. Without `search_sym` neither program may report a name.

A displacement that keeps the symmetry of a metal changes its Fermi energy to first order. Compare the shift at every iteration of the representations of dimension one. The shift follows the rule of the residual norm, because it is another first-order quantity of the same iteration. Both programs must report a shift above 1e-4 Ry/bohr somewhere in each metal cell, so that the comparison cannot pass on zeros. An insulator must not report any shift.

| Observable | Tolerance |
| --- | ---: |
| Each real and imaginary element of the projector of a representation | 1e-9 |
| Each real and imaginary matrix element after `dynmat0`, after every representation and in the Cartesian matrices of the star | 3e-6 Ry/bohr² |
| Each element of the dielectric tensor and of the effective charges | 1e-5 |
| Squared frequency | 3e-6 × 3 nat / smallest mass, in Ry² |
| Member of the star, k point of the bands | 1e-13 × 2π/a |
| Band energy and Fermi energy at k and k+q | 3e-6 Ry |
| Weight of a k point and occupation of an insulator | 1e-14 |
| Occupation of a metal at k and k+q | 2.3e-4 |
| Ewald parameter | 5e-5 |
| Solver threshold | 1e-3 relative |
| Residual norm, the square root of the printed squared residual | 1e-6 + 1e-3 × reference |
| Fermi energy shift of a metal, each real and imaginary part | 1e-6 Ry/bohr + 1e-3 × reference |
| Average solver iterations | 0.05 |

The original separates two representations when the relative gap of their eigenvalues exceeds 1e-4, so binary64 roundoff moves a projector by about 1e-11. The dynamical matrix is a first-order observable of a ground state converged to 1e-12 Ry and follows the eigenvalue rule of the direct comparison. An eigenvalue of the mass-scaled Hermitian matrix moves by at most the norm of its perturbation. The squared-frequency bound takes that norm from the element tolerance, with the mass in Rydberg atomic units. The reference value is the signed square of the XML frequency, converted with the constants of the pinned module. The residual norm is a first-order quantity limited by the square root of the SCF threshold. The other allowances follow the printed resolution: four decimals for the Ewald parameter, four significant digits for the threshold and the squared residual and one decimal for the average iteration count. Printed decimals are judged in exact rational arithmetic.

The report lists the frequencies of both programs without judging them, because their error has no bound near zero. The displacements of the modes are compared in the written files. The comparison covers norm-conserving potentials and one spin channel.

### Written files

The phonon and dispersion drivers also compare every file that `ph.x` writes for the programs after it, as text or XML. The names of the files, their text and integers and the last column, the number of decimals and the form of each real number are exact. A printed value may differ by one unit of its last digit and, in addition, by the allowance of its kind before printing.

| Numbers in the files | Allowance before printing |
| --- | ---: |
| Crystal, masses and q points | 1e-13 × the larger of one and the value |
| Matrices, tensors and squared frequencies | the limits above |
| Displacements of the modes | 4 E / gap |

Degenerate modes have no unique basis. The driver therefore multiplies the displacements by the square roots of the masses, normalizes them and compares the projector on each group of modes. E is the limit of the squared frequencies, a group ends at a gap above 100 E, and the gap in the limit is the distance to the next group.

### Grids and lists of q points

The dispersion driver sets `ldisp=.true.`. Both programs reduce a uniform grid by the symmetry of the crystal or read a list with `qplot`. The list, the order of each small group and the size of each star must agree with each other and with the values that follow from the crystal. All rules above apply at every computed q point. At the zone center of an insulator `ldisp` implies the dielectric tensor and both kinds of effective charges.

| Case | q points |
| --- | --- |
| `si_sym`, `mgo_sym` | The three points of a 2×2×2 grid |
| `al2_sym` | The three points of a 1×2×2 grid of a metal |
| `si_c2h_part` | Two of the six points of a 2×2×2 grid, selected with `start_q` and `last_q` |
| `si_c2h_path` | Three points from the input with the zone center in the second place |

### Programs that read the written matrices

The drivers `dynmat`, `q2r` and `matdyn` give the same matrices or force constants of the public examples to both programs and compare the exit status, all output files and all messages as described above. The allowances are near the binary64 roundoff, because both programs start from the same decimal numbers.

| Driver | Numbers | Allowance before printing |
| --- | --- | ---: |
| `q2r` | Force constants, transformed linewidths and effective charges | 1e-14 |
| `q2r` | Sum of the imaginary parts | 2e-12 |
| `dynmat` | Squared frequencies | E = 1e-13 of the largest one |
| `dynmat` | Sums over a group of modes: projector, activities and mode charges | 4 E / gap |
| `matdyn` | Squared frequencies | E = 1e-13 of the largest one, 1e-11 with constants that each program wrote |
| `matdyn` | Projectors and linewidths of a group | 4 E / gap |
| `matdyn` | Energies of a density of states | the largest change s of a frequency that E allows |
| `matdyn` | Densities of states and Eliashberg functions | s times the largest slope within two rows |

The inputs include 22 errors that stop the original. The Rust program must stop with the same exit status and the same text. In a few situations rounding errors or unset variables decide the output of the original, for example the broadened density of states of a crystal with degenerate modes. The drivers list these situations at their head and leave them out.

### From the ground state to interpolated frequencies

In the interpolation driver each side runs its programs one after the other with the inputs [grid.in](tests/ph/grid.in), [q2r.in](tests/ph/q2r.in) and [matdyn.in](tests/ph/matdyn.in), and every program reads what the ones before it wrote on the same side. The limits follow from those of the matrices: √2 × 3e-6 Ry/bohr² for a force constant and, in an insulator, 1e-5 Ry/bohr² more for the long-range part that `q2r` subtracts. The norm of the matrix at any q point changes at most by 3 nat √N times this limit, where N counts the cells of the grid, which bounds the squared frequencies.

### Results

With GNU Fortran 10.3.0 and Rust 1.98.1, all inputs of the six drivers passed against both builds of the original. The complete verification with GNU Fortran 11.4.1 and Rust 1.98.0 passed them in all four build pairs. In the crystals without degenerate bands both programs take the same SCF and DFPT iterations at every q point. These are the largest differences there.

| Observable | Largest difference |
| --- | ---: |
| Matrix after `dynmat0` | 1.0e-13 Ry/bohr² |
| Contribution of one representation, MgO with PBE | 6.2e-10 Ry/bohr² |
| Contribution of one representation, other crystals | 2.0e-11 Ry/bohr² |
| Band energy at k and k+q | 6.0e-15 Ry |
| Occupation of a metal at k and k+q | 1.9e-14 |
| Dielectric tensor | 5.1e-12 |
| Effective charges | 1.5e-11 |
| Fermi energy shift, whose printed digits limit the comparison | 5.0e-8 Ry/bohr |

In the cubic crystals roundoff selects the basis of degenerate patterns and bands, and the truncation error of the solver follows that basis. The contribution of one representation differs by at most 2.1e-7 Ry/bohr² there, except at one q point of the MgO grid, where the difference is 1.6e-6 Ry/bohr². The O3 build of the original stops one of its DFPT cycles a step earlier at this point than the O0 build and the Rust program. The dielectric tensors differ by at most 1.2e-10 and the effective charges by at most 3.4e-9. An earlier diagnostic run at `tr2_ph = 1e-14` showed differences of up to 9.1e-7 Ry/bohr² between the two original builds for `mgo_pz_sym`.

The point group and the label of every mode agree in all cases that have them. The groups are C_1, C_i, C_2h, C_2v, C_4v, D_3d, D_4h and O_h. The character tables of the other groups have unit tests but no comparison with the original.

The messages and files of `q2r`, `dynmat` and `matdyn` agree within the printed digits. After whole calculations the force constants of MgO differ by at most 4.0e-7 Ry/bohr² and the interpolated squared frequencies by at most 0.80 cm⁻², where the limits are 1.4e-5 Ry/bohr² and 249 cm⁻². For Si and Al the squared frequencies differ by at most 7.3e-11 cm⁻².

## Serial electronic states

Use a pinned QE 7.6 checkout with the LAPACK dependency initialized. The reference uses the bundled FFT sources, GNU Fortran with preprocessing, and OpenBLAS for reduced LAPACK calls. The default linker flag is `-l:libopenblas.so.0`. Set `QE_RS_DAVIDSON_LAPACK=lapack` for `-llapack -lblas` before the run if using separate reference libraries. Rust uses its own kernels.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case pw_action --case projectors --case davidson --case electrons --case scf \
  --batch-build --jobs 5 --workers-per-case 2
```

- [Projectors](tools/validate_projectors.py) uses the pinned Ar ONCV input independently in both languages. The reference selects the NC channel initialization through the nonlocal coefficients. Later augmentation records are outside this branch. Test the radial tables, angular channel indices, translated phases, projection and dense nonlocal action, and the identity overlap. Require exact copies and padding.
- [Davidson](tools/validate_davidson.py) supplies independent dense Hermitian operators and exercises subspace restarts, the diagonal preconditioner, occupied and empty states and the two rotation settings. Test residuals, normalization and mutual orthogonality. Compare the projector onto the target subspace to remove arbitrary phases.
- [Fixed field](tools/validate_electrons.py) supplies the same UPF, k point, atom coordinates and four trial columns to each calculation. The two k points and two translations give four independent cells. The original QE routines generate the basis, radial projectors, local field, preconditioner, first Hamiltonian action, occupied eigenpairs, integer weights, band sum and both density representations. The comparison host supplies serial state and selects active branches. It bypasses input parsing and parallel setup. Trial columns have no prior subspace rotation. Require convergence of every band within six solver calls.
- [SCF](tools/validate_scf.py) uses a uniform initial density, explicit Slater/PZ LDA, one Broyden history vector and mixing coefficient 0.3. The reference connects original XClib, Hartree, Ewald, FFT, potential addition and diagonalization routines. It uses the scalar reductions from QE and a serial host for the iteration and the one-dimensional mixing system. Compare all eight energy and residual entries at every step, the stopping iteration, final potential and electronic state. Both calculations must cross the strict `dr2 < 1e-10` bound at exactly the reported step. Unused iteration storage must remain zero.

For the fixed calculation, require bitwise basis indices, coupling coefficients, overlap diagonal and occupations. Use the Port2Rust scaled bound with 2e-12 for the initial action and other continuous operator data, 5e-10 for eigenvalues and band energies and 1e-7 for density components. Check the charge against eight electrons and against its counterpart with 2e-10. Both electronic checks use 2e-10 for normalization and orthogonality, and 2e-6 for the occupied projector and residual norms. The SCF trajectory uses 1e-7 for continuous energy and density fields and 2e-6 for the potential. The comparison is for a small serial calculation with no point symmetry reduction, augmentation or core density. It does not qualify the general PWscf executable.

The SCF report retains the iteration number, energy and residual for each converged reference and candidate. Energy and residual words are hexadecimal binary64. A serial comparison with GNU Fortran 11.4.1 and Rust 1.98.0 covered both optimization levels and both Rust profiles. In the four fixed-field cells the maximum absolute differences were below 6.3e-15 Ry in the occupied eigenvalues and 1.9e-10 electrons per cubic bohr in real-space density. All SCF stopping iterations agreed. The largest absolute difference among the eight recorded energy and residual entries was below 5.2e-14 Ry. The independent LAPACK routines reached through the solver have partial numerical coverage unless directly tested by a separate comparison.

## Check LAPACK call sites

The [fixed-arity audit](tools/lapack_calls.py) reads each selected declaration from the staged LAPACK sources and examines the generated free-form Fortran caller before compilation. The shared matrix batch checks every required target, including calls in expressions and nested array sections. Port2Rust reports all resolved argument-count mismatches in one pass. An unknown direct subroutine call, missing required procedure, optional argument or unsupported statement stops this check. Matching argument counts establish neither correct order nor compatible types.

## Serial geometry, bands and matrix kernels

The following selection exercises the related kernels in a single Cargo build per profile. Use the full suite for changes in shared arithmetic or storage.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case rotations --case real_matrix --case aux_matrix --case complex_vector --case structured_blas --case norms --case storage_norms \
  --case pw_geometry --case iweights --case ph_geometry --case epw --case w90_matrix \
  --batch-build --jobs 8 --workers-per-case 4 --rust-tests
```

Each driver compares the two Rust profiles with both Fortran optimization levels. Binary32 observations are widened only for transport. A scaled tolerance of `t` means an absolute error at most `t * (1 + abs(reference))`. Epsilon refers to the spacing above one in the indicated precision.

| Driver | Observations and acceptance |
| --- | --- |
| [indefinite](tools/validate_indefinite.py), [positive_tridiagonal](tools/validate_positive_tridiagonal.py), [estimates](tools/validate_estimates.py) | Compare both triangles, factor storage, singular exits, reverse-communication state and estimates. Large blocked SYTRF and HETRF are outside this scope. |
| [lu_panel](tools/validate_lu_panel.py) and [inverse_panels](tools/validate_inverse_panels.py) | Check all four precisions, general band and dense layouts, workspace queries and blocked sizes. |
| [gt_refine](tools/validate_gt_refine.py), [structured_refine](tools/validate_structured_refine.py) and [general_refine](tools/validate_general_refine.py) | Compare expert solves, retained factors, corrections, error estimates, work arrays and INFO. |
| [unitary_panels](tools/validate_unitary_panels.py) | Cross the 128-reflector threshold at order 129 for QR, QL, LQ and RQ. Compare all four precisions including queries, workspace, guard rows and INFO. Check column norms, sampled orthogonality and the signed action on three basis vectors. |
| [reflector](tools/validate_reflector.py), [unitary](tools/validate_unitary.py), [reduction_q](tools/validate_reduction_q.py) and [auxiliary](tools/validate_auxiliary.py) | Exercise Householder factors, basis generation, multiplication from both sides, Hessenberg and bidiagonal reductions, shifts, scaling and secular equations. |
| [cubic_symmetry](tools/validate_cubic_symmetry.py) | Compare operation order, inverses, atom maps, k weights, complex shell averages and Cartesian forces. |
| [CPV](tools/validate_cp_dynamics.py) and [NEB](tools/validate_path_dynamics.py) | Check mass preconditioning, thermostat and wave motion, tangents, energy-weighted projection, reparameterization and supplied force updates. |
| [Wigner–Seitz cells](tools/validate_wigner_cells.py) and [EPW transport](tools/validate_epw_transport.py) | Compare nearest images, multiplicities, Fourier derivatives, phonon linewidths, screening and transport fields. |
| [Standalone programs](tools/standalone.py) | Compare exit status, complete standard streams, filenames and file contents for the selected programs. Refuse modified inputs or missing outputs. |
| [linear](tools/validate_linear.py) and [triangle_solve](tools/validate_triangle_solve.py) | Compare stored triangles across layouts, in-place permutations, solve results, status and unused storage. |
| [equilibration](tools/validate_equilibration.py) and [factor_ops](tools/validate_factor_ops.py) | Check scaling decisions, factors, inverses, reciprocal condition estimates and repeated solves. |
| [tridiagonal](tools/validate_tridiagonal.py) and [cholesky](tools/validate_cholesky.py) | Compare pivots, factor updates, right-hand sides and all padding for real and complex inputs. Require both dense and band blocked cases as well as small orders. |
| [ph_symmetry](tools/validate_ph_symmetry.py) | Compare stars, reciprocal shifts, mode transformations, acoustic corrections and effective charges. |
| [fqha](tools/validate_fqha.py) | Run both programs in separate directories. Compare exits, both standard streams, output names and complete file bytes. |
| [wannier_projection](tools/validate_wannier_projection.py) and [w90_interpolation](tools/validate_w90_interpolation.py) | Compare EPW guiding orbitals, PP symmetry stars, Wannier gauge overlaps, Hamiltonian derivatives, spin, DOS and transport distributions. |
| [rotations](tools/validate_rotations.py) | The two vectors, scalars, modified rotation parameters and result occupy 42 words. Check untouched positions bitwise. Complex rotation generators allow 64 epsilons of their own precision. Other arithmetic requires exact words or matching NaN classification. The report splits accepted bit differences into NaN encodings, zero signs and finite rounding. |
| [complex_vector](tools/validate_complex_vector.py) | Run 22 complex Level 1 operations on the same pair of finite, padded vectors and require all 406 output words to agree, including signed zeros. |
| [real_matrix](tools/validate_real_matrix.py) | Compare 44 real BLAS routines with unit and nonunit diagonals, full, band and packed matrices, products and solves. All 376 words must match bitwise. |
| [structured_blas](tools/validate_structured_blas.py) | Check the complete destination of 52 complex BLAS operations, including inactive triangles, leading padding and packed tails. Exercise both sides and triangles, conjugation and signed strides with finite inputs. |
| [aux_matrix](tools/validate_aux_matrix.py) | Compare the status, all destination storage including padding and single precision machine results bitwise. |
| [norms](tools/validate_norms.py) and [storage_norms](tools/validate_storage_norms.py) | Check the reduction results, scaled sums and initialized workspaces. All non-NaN words must match exactly. NaN classification must agree. Include dense, band, packed, triangular, symmetric, Hermitian and tridiagonal inputs. |
| [other_norms](tools/validate_other_norms.py) | Check 20 Hessenberg, packed and band norms and their workspaces. Require matching NaN classification and exact non-NaN words. |
| [division](tools/validate_division.py) | Check scaled complex division, both scalar helpers and the sign change of the first argument in each precision. |
| [orthogonal](tools/validate_orthogonal.py) | Check rotations, reflectors, two-by-two eigensystems and mixed products, including stride gaps and inactive entries. |
| [ph_dynamics](tools/validate_ph_dynamics.py) | Check partial mode selection, charge products, nonanalytic terms and atom-projected DOS on two-atom inputs. Compare the defined grid point written by `trasl`. |
| [ph_asr](tools/validate_ph_asr.py) | Compare updated force constants, effective charges, retained long-range data and the ordered active nearest images for the five acoustic sum rules. |
| [epw_interpolation](tools/validate_epw_interpolation.py) | Exercise k and q indexing, multiplicities and complex transforms on two-band, six-mode inputs. Preserve inactive stores outside the assigned interval. |
| [w90_operations](tools/validate_w90_operations.py) | Compare rectangular and square matrix products, rotations in both directions and scalar and vector occupations. |
| [pw_geometry](tools/validate_pw_geometry.py) | Compare k-point order, normalized weights, coordinate changes, atom conflicts and diagnostic order. Match non-NaN words exactly and require matching NaN classes. Fatal cases run in separate processes. The electric-field path is outside the comparison. |
| [iweights](tools/validate_iweights.py) | Compare both integer branches of the original weight drivers with the complete serial occupation routines. Check all 32 words bitwise. For two spin channels, save each selected column immediately after its call. Unselected columns of an original `INTENT(OUT)` array are undefined. |
| [ph_geometry](tools/validate_ph_geometry.py) | Check linearity, site classes and storage permutations exactly. The other fields use 128 binary64 epsilons for phase factors and complex products. A declaration supplies the unused `cell_base.bg` import of the isolated mode routine. |
| [epw](tools/validate_epw.py) | Require exact linear mixing and warning counts. Padé coefficients and values allow 4096 binary64 epsilons for successive divisions, matching NaN classes and exact signed infinities. The input module supplies the Coulomb selector. The Broyden branch is excluded. |
| [w90_matrix](tools/validate_w90_matrix.py) | Compare 35 words bitwise, including singular adjugates, signed vector flags, complex products and real and imaginary traces. |

## PHonon and XClib

Use the same [suite](#run-a-comparison-suite) to check the density response, the shared correlation parameters and the C pointer paths.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case d2mxc --case pz --case pbecor
```

- [d2mxc](tools/validate_d2mxc.py) generates an independent Fortran caller from the pinned declaration. It tests positive densities around the transition at unit radius, the callers' small-density cutoff and a logarithmic range of densities. The result must be positive, finite and within 64 binary64 epsilons of the reference in relative error. The finite-difference Rust test exercises the first derivative independently of that comparison.
- [pz](tools/validate_pz.py) checks both parameter choices, the fully polarized fit and the finite-size correction. It compares the energy and potential in Hartree units and checks retained arguments exactly. The allowance is 16 binary64 epsilons times one plus the reference magnitude, increased to 128 for the finite-size interpolation. Zeros must agree bitwise.
- [pbecor](tools/validate_pbecor.py) compiles a C11 caller that includes the unmodified C file to reach the static helper. It checks `gcor2`, `corpbe` and `corpbespin` with initialized cells, selected shared destinations, repeated calls, early returns and negative nonzero flags. Each untouched cell must keep its own input bits. Computed cells must be finite, agree bitwise for zero and stay within 128 binary64 epsilons times one plus the C reference magnitude. The Rust-only invalid-pointer tests remain separate.

## PAW one-center terms

The [one-center comparison](tools/validate_paw.py) builds one serial program around the unchanged `paw_init`, `paw_onecenter`, `paw_symmetry`, `d_matrix` and `add_paw_to_deeq` sources. It reads the PAW data sets of Ga and As from the pinned checkout and prepares them as `pw.x` does. The Rust probe reads the same two files.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" --case paw
```

The 18 records use PBE with one or two spin channels in two crystals on the sites of zinc blende: GaAs with 24 operations, and As on both sites, where half of the 48 operations exchange the atoms. Two records compare the setup. Ten compare the energies and coefficients of given occupations, their symmetrized forms and the coefficients added to the nonlocal potential, starting from the occupations of the atoms with and without noise. Six compare the linear response: the integrals of the change of the potential and the three symmetrizations of the changes of the occupations. Random numbers supply the changes of the occupations, the matrices and the translations.

| Output | Limit |
| --- | --- |
| Dimensions, symmetry operations and the coefficients added to the nonlocal potential | equal values |
| Radial and angular grids with the harmonics up to l = 14 | 512 epsilons |
| Slopes of the harmonics, which the original takes by centered differences with a relative step of 1e-6 | 512e6 epsilons |
| Rotation matrices of the harmonics | 4096 epsilons |
| Occupations, their symmetrized forms, symmetrized coefficients and the symmetrized changes of the occupations | 16384 epsilons |
| One-center coefficients | 1e-8 |
| Energies | 5e-9 Ry, absolute |
| Hartree energy of two densities | 1e-10 |
| Integrals of the change of the potential | 1e-7 |

Except for the energies, a value passes if it differs from the reference by at most the limit times `1 + abs(reference)`. The limits were fixed before the first run, and the tool records the reason for each. With GNU Fortran 10.3.0 and Rust 1.98.1, all 299,922 values passed in each of the four build pairs, and between 264,066 and 275,662 of them agreed bit for bit. The largest differences were 1.7e-13 Ry in the energies, 7.8e-14 in the one-center coefficients, 6.4e-13 in the integrals of the change of the potential, 1.1e-13 in the Hartree energy of two densities, 1.4e-9 in the slopes and below 3.3e-15 in the grids, matrices and occupations. The records have no operation that exchanges the two spin channels. Noncollinear magnetization, meta-GGA functionals and exact exchange are outside the comparison.

## Atomic and pseudopotential programs

For a prepared serial checkout, add `--atomic` to each invocation of `tools/pw_reference.py`. Keep `--phonon` for the full suite. Use new output directories for builds that lack either set of executables. The record for each build includes the digest of `ld1.x`. The converters build directly from the pinned upflib sources and do not require the PW build.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" \
  --case ld1 --case upfconv --workers-per-case 4 --jobs 2 --batch-build
```

The [atomic comparison](tools/validate_ld1.py) defines 71 inputs, including 19 expected stops. It compares the exit status, names and contents of files, occupations, iteration counts, levels and total energies. The driver specifies the tolerances for the printed values, including the separate tests for charge tails and logarithmic derivatives. For C6, the original reads an undefined derivative. The driver uses the published example tables for those observables and reports the affected cases separately. These tables do not establish a direct comparison to a fresh C6 run.

The [converter comparison](tools/validate_upfconv.py) defines 72 inputs for four programs and the CPMD and FHI probe. It checks both output streams, the files from each call and selected chains of conversions. A field of twelve asterisks in an F12.6 table is an overflow marker. Its position must match exactly. No numerical value can be inferred from it. The program dates use UTC in Rust and are excluded from numerical claims.

The schema omits the inner radii and polynomial coefficients for ultrasoft augmentation. For example, the oxygen Vanderbilt input has eight coefficients per polynomial and three inner radii. The schema keeps the counts but omits both arrays. Converting this file back to UPF v.2 with the original produced an empty `PP_QFCOEF` and different `PP_RINNER` values across runs. When the expansion is required, the Rust writer checks both arrays and every element before opening the destination.

The virtual crystal command rejects ultrasoft mixtures even when only the second potential is ultrasoft. When `nqf=0`, the original can compare undefined inner radii. Rust checks the radii in order. It reports a mismatch only between defined values and stops with status 2 if either radius is undefined. The original CASINO converter leaves `l_max_rho` undefined. Rust initializes the output with `reset_upf`.

### Rerun individual inputs

For quick checks during development, select inputs by name or use a previous driver report. Use a new output file for each run. Both options work with `validate_ld1.py` and `validate_upfconv.py`. See `--help` for the input names.

```sh
python3 -B tools/validate_ld1.py --source "$QE_REFERENCE" --input-case ar --input-case cu \
  --diagnose --report "$RESULTS/ar-cu.json"
python3 -B tools/validate_upfconv.py --source "$QE_REFERENCE" --failed-from "$RESULTS/upfconv.json" \
  --report "$RESULTS/converter-retry.json"
```

`--failed-from` selects the union of the failures in the ordinary build pairs. It excludes optional diagnostics. The driver runs the current inputs again on both sides, keeping all steps of each conversion chain. An empty selection is an error. For `ld1`, reuse the prepared atomic builds described above. The converter driver builds only the programs needed by the selection.

The `input_selection` field marks a focused report. Its verdict applies only to those inputs. The suite and saved-run comparison reject it as full evidence. Run the full affected drivers with `tools/verify.py` for acceptance.

### Results and open differences

With GNU Fortran 10.3.0, OpenBLAS and Rust 1.98.1, the two Rust profiles and the two Fortran optimization levels gave four build pairs. **Both drivers still fail the full comparison.** The counts below require agreement for the same input in all four pairs, including the expected status, files and counts of the specified measurements.

| Driver | Inputs in agreement | Differences |
| --- | ---: | --- |
| `ld1` | 52 of 71, including 18 expected stops | 13 cases with differences in iterations, levels or final residual, one with logarithmic derivatives and five with C6 observables |
| `upfconv` | 64 of 72, including 10 reader probes | One Vanderbilt round trip, one ultrasoft mixture, two CASINO headers and four Gaussian conversions |

For `ld1`, the Mg input by file and by standard input matched for the printed levels, energies and convergence, `ld1.wfc` and `vx.pot`. A separate hydrogen input with `write_coulomb` reproduced `H.UPF` apart from the date. The original example `h.in` with self-interaction correction still gives a different iteration count.

In a diagnostic, relinking the original atomic objects with the pinned LAPACK distribution's `BLAS/SRC/ddot.f` before OpenBLAS changed the iteration and level comparisons. Of eleven inputs (`ar`, `cu`, `f`, `fe`, `h`, `he`, `w`, `u`, `as_dirac`, `too_many_points`, `wrong_radius`), ten originally differed from the release build. With the reference dot product, three still differed at `-O0` and four at `-O3`. Adding the pinned tridiagonal solver did not change those sets. These observations do not replace the OpenBLAS comparisons.

The Mg conversion chain and the B–Mg mixture reproduced both streams and the output files under the stated date rule. In the four Gaussian cases, the original at `-O3` reported end of file while reading `rhoatom.dat`. At `-O0` these cases agreed. Neither `hgh2qe` nor `casino2upf` has a successful conversion verified across all four ordinary pairs.

### Separating arithmetic and reference effects

To collect additional comparisons in the same suite run, keep the prepared `--atomic` builds, including their object files, in place. Use the same GNU Fortran compiler and a new output directory.

```sh
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS/diagnostics" \
  --case ld1 --case upfconv --diagnose --batch-build --jobs 2 --workers-per-case 4
```

Both drivers also accept `--diagnose` individually. Each driver runs the ordinary comparison first. Its exit status and top-level `passed` still describe the original builds. The additional comparisons reuse the same Rust observations, inputs, iteration checks and numerical tolerances. Each has its own build directory and a separate entry under `reference_variants`. Check the flags, coverage and failures in each entry.

| Report | Entry | What changes |
| --- | --- | --- |
| `ld1.json` | `pinned` | Unchanged QE sources with pinned linear algebra and scalar compilation of `lschps`. The original `c6_tfvw.o` and published C6 data are retained. |
| `ld1.json` | `atomic` | The same arithmetic settings plus the modified C6 reference described below. |
| `upfconv.json` | `compiler` | Unchanged sources with `-fno-frontend-optimize` for `hgh2qe.f90` and `-finit-derived -finit-integer=0` for `casino2upf.f90`. |

The atomic diagnostics first relink the unchanged objects and require the recorded digest of `ld1.x`. The five C6 examples in QE 7.6 carry output from LD1 3.2cvs dated July 2007. The published frequency tables contain the TFvW response. Only the modified diagnostic compares both response tables from fresh calculations.

With GNU Fortran 10.3.0 and Rust 1.98.1 the following inputs agreed across all four build pairs in each diagnostic. The two ordinary comparisons above still fail.

| Diagnostic | Inputs in agreement | Remaining differences |
| --- | ---: | --- |
| `pinned` | 66 of 71 | The five C6 examples |
| `atomic` | 71 of 71 | None with the modified C6 reference |
| `compiler` | 70 of 72 | The oxygen Vanderbilt round trip and the ultrasoft mixture |

For example, the ordinary builds took 84 and 78 iterations for `cu_units` at `-O0` and `-O3` respectively. Both Rust profiles took 80. Both pinned builds also took 80. The iteration count is an exact check throughout.

Three changes isolate differences seen with GNU Fortran 10.3.0.

* The diagnostic links the pinned dot product and the dense solve used by the radial polynomial fit, including their BLAS and LAPACK dependencies, before OpenBLAS. With the pinned dot product alone, the first twenty mixing inputs and outputs matched for Ar and Cu. For H and He the first difference already occurred in the output potential before the first dot product. Including the dense solve removed that difference.
* The reference recompiles only `lschps.f90` with `-fno-tree-vectorize`. With the pinned linear algebra, replacing that object alone removed the remaining differences in the `-O3` checks of `f`, `cu_units` and `fe_default` against the release build.
* A **modified reference** imports the explicit `dmxc` interface in `dvxc_dn` and copies its computed derivative to `dvxc` before deallocation. It computes C6 directly. Each of the TFvW and DFT tables must have 231 frequency rows and 462 polarizability values. The original comparison continues to use the published example data.

For the separate `hgh2qe` investigation, the GNU Fortran front-end dump at `-O3` showed a transfer of an array section in place of the implied loop in `interpolate`, followed by the assignment `ir=j`. Adding `-fno-frontend-optimize` to this original program alone restored agreement for all seven inputs against both Rust profiles. Disabling tree vectorization alone left the four read failures unchanged. The default comparison keeps the original flags.

### Checks at the boundary of defined data

These additional checks use the ordinary builds. They do not increase the input counts in either table.

- For each of the five C6 inputs, both programs ran with `vdw=.false.`, `xmin=-7` and `dx=0.0125`. This keeps the radial grid used by the response calculation. All five ground states agreed in all four build pairs. In the response path, `dvxc_dn` in `atomic/src/c6_tfvw.f90` deallocates `dvxc_d` without assigning its contents to the result `dvxc`. The first use of the missing derivative in `dv_of_drho` affects subsequent iterations.
- Starting separately from `pseudo/O_US.van`, the `-u` and `-x` conversions agreed across all four pairs, including both output streams and the generated files. In the `-x` then `-u` chain, the intermediate XML matched byte for byte. Both Rust profiles stopped with status 2 on the missing coefficients and created no UPF v.2 file. The original returned 0 with an incomplete expansion.
- Mixing two copies of `pseudo/Au.pz-rrkjus_aewfc.UPF` with weight 0.5 produced the same messages through the nonlocal matrix step. At the first undefined radius, Rust returned 2 without writing `NewPseudo.UPF`. The original reported different radii and returned 1. No numerical result for the mixture follows from this comparison.

## Interpreting a strict failure

In `rgen`, check the original Fortran comparison between optimisation levels before attributing a bit difference to Rust. A compiler may dispatch matrix multiplication to its runtime at one level and inline it at another. The report includes digests of the complete output records and a separate diagnostic build. Neither changes the acceptance criterion. The `default_agreement` counts distinguish a Rust result that matches one original build from one that differs from both. Two additional `matmul_diagnostics` inputs exercise the centering and reconstruction steps separately.

The [Wannier90 operation comparison](tools/validate_w90_operations.py) checks all 127 output words bitwise. In a GNU Fortran 11.4.1 serial build, the two default optimization levels differ in the first two components of `utility_w0gauss_vec`. The Rust results match the unoptimized original. The `reference_vectorization` section repeats the original comparison at `-O3 -fno-tree-vectorize`. Disabling vectorization removed these differences in that configuration. The normal `-O3` discrepancy still fails the driver. In a GNU Fortran 10.3.0 build, the unoptimized original also differs from the optimized original in `utility_rotate`, which uses two nested `MATMUL` calls. The Rust matrix result matches the optimized original in that configuration. The combined utility mapping keeps partial numerical status.

For the legacy reader, the distributed `C.UPF` and `Rh.pbe-rrkjus_lb.UPF` have no cutoff radii in their projector records. The original READ of the radii fails there and the reader continues. The standard leaves the items of a failed READ undefined. The original relies on a processor that keeps the zeros assigned before: it tests them and then takes the radii from the PP_INFO section. The Rust reader keeps the items of a failed READ in the same way, so the comparison covers the complete state of both files. The report marks these inputs with the reference domain `undefined-runtime`.

The [section check](tools/validate_upf_sections.py) keeps the complete synthetic norm-conserving input and checks the sections of the two real inputs independently. Its reference observation of the projector records executes no failed READ. Require the expected array lengths and numerical counts, no skipped records, and in the Rust reader the zero radii and blank labels that precede the failed READ. The PP_INFO record is a separate state.

## Verify two revisions in one allocation

When the baseline has already been measured under matching conditions, [compare the saved records](#compare-saved-results). When fresh runs of both versions are needed, use a trusted earlier qe-rs checkout or export. The paired command executes the verifier and builds code from both trees. Stage the complete earlier revision in a fresh private directory. Some numerical drivers also check the identities of integration tests. Omitting the tests can prevent even a focused comparison from running.

```sh
git archive --format=tar "$BASE_COMMIT" | tar -xf - -C "$BASE_TREE"
```

Run the following command from the current project root. Both trees must support the selected drivers and shared compiler options. Use `--case` more than once for a focused comparison.

```sh
python3 -B tools/verify_pair.py --source "$QE_REFERENCE" --baseline "$BASE_TREE" \
  --output "$RESULTS" --jobs 8 --workers-per-case 4 --batch-build --rust-tests
```

The two checks use the same reference and run in sequence with separate Cargo targets, temporary directories, logs and results. Each tree uses its own verifier. The baseline receives the common options. Only the current tree receives the grouped build and within-driver worker options. Omit `--jobs` for a serial baseline that predates driver parallelism.

Inspect `base/summary.json`, `current/summary.json` and the combined `summary.json`. The current check runs even if the baseline fails. The paired command returns 0 only for matching, passing runs, 1 for changes or failures and 2 for incomplete or incomparable evidence. A missing driver cannot count as a match.

## Compare saved results

When reports for a previous revision are available, check them before scheduling another baseline run. Use separate result directories that contain `summary.json` and the selected reports. The following command compares two existing runs without building or executing any program under test.

```sh
python3 -B tools/compare_runs.py "$BASE_RESULTS" "$RESULTS" --case rgen --case upf
```

Omit the case options to compare the union of requested drivers. Inspect each status, the failed record counts and `tooling_changed`. Review changes to the comparison tools before drawing conclusions. The summary digests detect mismatched reports. They cannot establish that a baseline came from a particular checkout. Keep the revision and input provenance with the original run.

| Result | Meaning |
| --- | --- |
| `unchanged` | Recorded observations agree and the selected comparison passed in both runs. |
| `unchanged_failure` | Both runs failed with the same observations. The failure remains open. |
| `changed` | At least one observed result differs under matching recorded conditions. |
| `incomparable` | Evidence is missing, inconsistent or based on different conditions. Inspect the affected driver before repeating it. |

Exit code 0 means the selected records agree, including any unchanged failures. Code 1 flags changed observations. Code 2 takes precedence for incomparable evidence. The check leaves the source map and both runs untouched. Only the original verification reports establish the outcome of a numerical comparison.

## Updating progress

Update the [source map](reference/port-map.json) after reviewing the actual Rust code and the checks that exercised it. See the [progress guide](skills/qe-rs-progress/SKILL.md) for the definitions. For a new or explicitly partial mapping, preview a group of additions after writing the Rust bodies. Use the reviewed declarations as the source of the three arguments. Repeat the option for each distinct routine.

```sh
python3 -IB tools/port_status.py --add-routine "$UPSTREAM_PATH" "$RUST_PATH" "$ROUTINE"
python3 -IB tools/port_status.py --add-routine "$UPSTREAM_PATH" "$RUST_PATH" "$ROUTINE" --write
```

The tool resolves the pinned blob, checks for a unique Rust definition and updates the map, file and procedure counts, README and source table. A new entry starts as a partial implementation. Adding a routine to a numerically checked entry reduces its status to partial numerical coverage. A declaration scan cannot determine whether the implementation matches the original. Review the diff, preserve notices and check the original names against the pinned source. Handle module partitions, other declaration counts and full-source claims explicitly.

After reviewing comparison evidence or editing a mapping directly, refresh and check the generated tables.

```sh
python3 -IB tools/port_status.py --write
python3 -IB tools/port_status.py --check
```

## LAPACKE and spectral routines

The LAPACKE comparisons compile pinned C files with their original headers
and Fortran dependencies. The generated GNU interface supplies the hidden
lengths of scalar CHARACTER arguments. The two matrix orders share one Rust
implementation per operation and precision family. For the selected LP64
interfaces, compare integer status, stored entries, overwritten arguments
and padding bitwise after widening each native component to binary64.

- Run `lapacke_storage`, `lapacke_solve` and `lapacke_factor` together.
  The original packed unit-diagonal NaN scanner may inspect trailing
  padding. The tests supply that storage. A short Rust slice returns a
  storage error. The comparisons cover explicit NaN control settings.
- Run `growth`, `spectrum`, `amv` and `generalized_qr` for pivoting,
  error bounds, bisection, weighted products and constrained solvers.
  Run both `rz` and `rz_panels` to exercise small and blocked transforms,
  including 129 by 132 inputs. Workspace, inactive elements and status
  values remain in the observations.
- The diagnostic value histogram counts repeated guard words only after
  comparing the entire input and output records by raw word. A mismatch
  still goes through the indexed comparison, including NaN payloads,
  signed zeros and the original per-driver acceptance policy.

## Wannier90 localization and EPW transfer

The localization driver runs the pinned serial `wann_main` with supplied
two-band overlaps and a prescribed starting gauge. Compare termination,
spread decomposition, centers, rotated overlaps and the final gauge.
Both system BLAS and the additional pinned BLAS configuration must pass.
For diagnostics, add `--diagnose-providers` to
`tools/validate_w90_localisation.py` to link the pinned ZGEMM and ZDOTC
separately. The diagnostics reuse the four normal comparison pairs and
cannot replace either required provider.

The fixed and parabolic corpus contains 106 cases. With the tested system
BLAS, case 44 has a maximum absolute gauge difference of 1.93e-11 or less,
above the per-value bound of 16384 binary64 epsilons times one plus the
reference magnitude. The pinned BLAS comparisons pass. Linking only
the pinned ZGEMM also removes the discrepancy, while changing only ZDOTC
leaves it in place. The system result still fails the driver.

The independent `epw_bridge` driver runs two fixed localization steps,
writes and reloads the EPW rotation, remaps k+q and constructs real-space
Hamiltonian and dipole matrices for 105 inputs. Compare indices, masks and
transferred records exactly, with the same numerical rule for the remaining
fields. This checks the serial transfer from supplied overlaps and windows.
It does not certify a complete electron-phonon workflow.
