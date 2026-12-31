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

The total energy is stationary in the density. First-order observables can retain errors on the scale of the square root of the SCF threshold. The printed force components have fewer digits than the XML total. Unit regressions also check frozen-orbital and frozen-density forces by finite differences and the adjoint relation between the gradient and divergence. This comparison covers the stated serial branch. It does not establish general PWscf input or on-disk restart compatibility.

The expanded matrix includes displaced MgO, symmetry-reduced MgO, Si and Al, Si with a nonlinear core correction, and Al with Gaussian, Methfessel–Paxton, Marzari–Vanderbilt and Fermi–Dirac occupations. The pseudopotentials come from the pinned D3Q submodule and the KCW example. For metals the comparison includes every band, the Fermi energy, fractional occupations, smearing energy and the integrated electron count. Both programs must converge at exactly the same iteration.

The Al Gaussian case continues from each program's own density into a separate NSCF process. Compare 162 eigenvalues and weighted occupations, Fermi energy, k points and plane-wave counts. The 141-row spectrum and header must match the original `dos.x` file byte for byte. The Si path must also reproduce the in-memory result from the saved Rust density. The reference builder records hashes for both executables. Rebuild older PW-only caches before running this check.

With GNU Fortran 11.4.1 and Rust 1.98.0, all 15 inputs passed in all four build pairs. Maximum absolute differences were below 5.7e-14 Ry in final total energy, 1.3e-12 Ry in SCF eigenvalues and Fermi energies, 7.6e-14 Ry in NSCF eigenvalues, 1.8e-14 electrons per cubic bohr in reciprocal density components, 3.6e-14 Ry/bohr in forces and 1.3e-14 Ry/bohr³ in stress. The thresholds remain fixed across configurations.

The collinear PZ case adds eight Al k points for each of two spin channels. The suite checks the two magnetization measures within 2e-6 Bohr magnetons and the second density column within 5e-8 electrons per cubic bohr. The same energy, occupation, stress and force criteria apply. With four build pairs the suite now includes 64 SCF comparisons. Including LSDA, the largest absolute differences were below 6.1e-12 Ry for total energy and 5.8e-11 Bohr magnetons for the magnetization measures.

Further inputs serve the [phonon comparison](#gamma-point-phonon-comparison) under the same thresholds: the Si cell with time reversal between k and -k (`si-inv`), the displaced MgO cell with the PZ functional (`mgo-pz`), its cell with full symmetry (`mgo-pz-sym`) and a displaced Si pair that keeps four operations (`si-c2h`). With them the matrix has 20 inputs. All of them passed in all four build pairs.

Four more inputs extend the matrix to 24: Si with the nonlinear core correction and PBE (`si-nlcc-pbe`), and a [two-atom Al cell](tests/pw/al2.in) with Gaussian smearing, with Marzari–Vanderbilt smearing and with its eight symmetry operations (`al2-gaussian`, `al2-mv`, `al2-sym`). Its ten bands leave empty states above the smeared Fermi level. No criterion changed. All 24 inputs passed in all four build pairs. In the four new inputs the final total energies differ by at most 1.8e-14 Ry and the eigenvalues by at most 6.3e-15 Ry.

An independent Si relaxation starts with one displaced site. Check every fixed-cell BFGS evaluation against the ordered XML step records. Require matching SCF counts, total energy within 2e-9 Ry, positions within 2e-6 bohr and forces within 2e-6 Ry/bohr. In the regression case the two programs use 12, 10, 10 and 9 electronic iterations.

## Gamma-point phonon comparison

The inputs, observables and acceptance criteria below were fixed before the first run. The cells with point symmetry were added later, then the cells with the PBE functional and the metals, then the names of the representations. The rules of each addition were fixed before any run with it. The rule for the names of the displacement patterns is the exception: the first run with names showed that QE 7.6 prints blanks in their place.

The [phonon driver](tools/validate_phonon.py) runs QE 7.6 `pw.x` and then `ph.x`, and Rust `qe-pw` with `--ph`, in separate fresh directories. Both sides receive the same PW input, UPF and [phonon input](tests/ph/gamma.in) bytes. The original response starts from the files of its own `pw.x` run. The Rust program computes the ground state and the response in one process. Neither program consumes the other program's intermediate results.

The inputs reuse the [direct PWscf comparison](#direct-pwscf-comparison), whose driver checks the complete SCF observables of the same input bytes.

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

The phonon input selects the q point (0, 0, 0), `tr2_ph = 1e-14` and the XML dynamical matrix file `dyn.xml`. The original default `search_sym=.true.` classifies the patterns and the modes by the representations of the point group of the crystal. For `mgo_pz_sym` the driver adds `search_sym=.false.`, which keeps the plain grouping of the patterns in the comparison. The MgO cell with PBE has the same group and uses the default. The first translation of the response covered the local-density approximation, which is why the displaced MgO cell appears with both functionals.

Prepare both references with `--phonon`. The helper then also builds the linear-response libraries and `ph.x` and records the hash of that executable. The phonon driver rejects a prepared tree without this record, so rebuild older caches. The crystal driver accepts both kinds of tree and checks every recorded hash.

```sh
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O0" --optimization O0 --jobs 8 --phonon
python3 -IB tools/pw_reference.py --source "$QE_REFERENCE" --output "$QE_RS_PW_O3" --optimization O3 --jobs 8 --phonon
python3 -B tools/verify.py --source "$QE_REFERENCE" --output "$RESULTS" --case crystal --case phonon --workers-per-case 2
```

Read every reference observable from what unmodified `ph.x` writes by itself.

| Source | Observable |
| --- | --- |
| `_ph0/crystal.phsave/patterns.1.xml` | Number of representations, perturbations of each and displacement patterns |
| `_ph0/crystal.phsave/dynmat.1.0.xml` | Matrix of the terms that do not depend on the density response, in the pattern basis |
| `_ph0/crystal.phsave/dynmat.1.<irr>.xml` | Contribution of representation `irr`, including its core-correction term |
| `dyn.xml` | Masses, Cartesian matrix of the q point and frequencies |
| Standard output | Ewald parameter and, for every DFPT iteration, the solver threshold, mixing factor, squared residual, average solver iterations and, for a metal, the Fermi energy shift of each perturbation. The point group and the label of every mode |

Without point symmetry both programs take one representation with one perturbation for each Cartesian displacement. Require six such representations and identity patterns in the reference file. With point symmetry the original diagonalizes a random matrix that has the symmetry of the crystal and groups its eigenvectors. Roundoff then selects the basis of a degenerate representation, so compare the space it spans through the projector `sum u u^+` of its patterns. Take every matrix of the pattern basis to the Cartesian displacements with the patterns of the program that wrote it, `u D u^+`, and compare the results element by element. Identity patterns leave the elements unchanged. A missing tag, an unfinished or unconverged representation and an unknown `ph_` record stop the driver.

Require the same q point, the same order of the small group with its time reversal, the same representations in the same order and the same SCF stopping iteration. The final total energy keeps its bound of 2e-9 Ry. For every representation of dimension one, require the same number of DFPT iterations and a mixing factor that agrees at its three printed decimals, and apply the limits of the iteration history below. The solver stops each equation separately, so its truncation errors below the threshold depend on the basis of a degenerate representation. The driver reports the history of such a representation without judging it. The matrices of that representation are judged like all others.

With `search_sym` require the same name of the point group and the same range and label of every mode. QE 7.6 classifies the displacement patterns too, but it does not write their names to the file that carries the patterns, so its list of representations shows blanks. The patterns and the modes span the same displacements, and the decomposition of that space into irreducible representations is unique. Require therefore that each name of a pattern occurs, counted with the dimension of its representation, as often as among the labels of the original modes. The frequencies printed beside the labels are not judged. Every mode must appear in the list. The original omits a mode below 1e-3 cm⁻¹, and no cell has such a mode. Without `search_sym` neither program may report a name.

A displacement that keeps the symmetry of a metal changes its Fermi energy to first order. Compare the shift at every iteration of the representations of dimension one. The shift follows the rule of the residual norm, because it is another first-order quantity of the same iteration. Both programs must report a shift above 1e-4 Ry/bohr somewhere in each metal cell, so that the comparison cannot pass on zeros. An insulator must not report any shift.

| Observable | Tolerance |
| --- | ---: |
| Each real and imaginary element of the projector of a representation | 1e-9 |
| Each real and imaginary matrix element after `dynmat0`, after every representation and in the Cartesian matrix | 3e-6 Ry/bohr² |
| Squared frequency | 3e-6 × 3 nat / smallest mass, in Ry² |
| Ewald parameter | 5e-5 |
| Solver threshold | 1e-3 relative |
| Residual norm, the square root of the printed squared residual | 1e-6 + 1e-3 × reference |
| Fermi energy shift of a metal, each real and imaginary part | 1e-6 Ry/bohr + 1e-3 × reference |
| Average solver iterations | 0.05 |

The original separates two representations when the relative gap of their eigenvalues exceeds 1e-4, so binary64 roundoff moves a projector by about 1e-11. The dynamical matrix is a first-order observable of a ground state converged to 1e-12 Ry and follows the eigenvalue rule of the direct comparison. An eigenvalue of the mass-scaled Hermitian matrix moves by at most the norm of its perturbation. The squared-frequency bound takes that norm from the element tolerance, with the mass in Rydberg atomic units. The reference value is the signed square of the XML frequency, converted with the constants of the pinned module. The residual norm is a first-order quantity limited by the square root of the SCF threshold. The other allowances follow the printed resolution: four decimals for the Ewald parameter, four significant digits for the threshold and the squared residual and one decimal for the average iteration count. Printed decimals are judged in exact rational arithmetic.

The report lists the frequencies of both programs without judging them, because their error has no bound near zero. Eigenvectors are not compared, because degenerate modes have no unique basis. The comparison covers the dynamical matrix at the Gamma point for norm-conserving potentials and one spin channel. It does not cover other q points, the dielectric tensor or effective charges.

With GNU Fortran 11.4.1 and Rust 1.98.0, the four cells without point symmetry and with the local-density approximation passed in all four build pairs. Both programs stopped the SCF cycle at the same iteration (12, 12, 13 and 14) and took seven DFPT iterations for every representation. The largest absolute differences were 1.2e-13 Ry/bohr² after `dynmat0`, 1.9e-9 Ry/bohr² in the contribution of one representation, 9.3e-10 Ry/bohr² in the Cartesian matrix and 8.3e-15 Ry² in the squared frequencies. The three Si inputs stay below 5e-15 Ry/bohr² in every matrix. Against the printed history, the solver threshold differs by at most 3.9e-7, the residual norm by at most 9.4e-7 and the average solver iteration count by 0.05. Each of these lies within the printed resolution.

The three local-density cells with point symmetry also passed in all four build pairs. The programs agree in the SCF iterations (12, 11 and 15), the representations and their DFPT iterations (five or six for each). The projectors differ by at most 6.7e-16. In `si_c2h`, where every representation has dimension one, the matrices differ by at most 4.7e-15 Ry/bohr². In the two cells with threefold representations the largest differences are 1.6e-6 Ry/bohr² in the contribution of one representation, 1.2e-6 Ry/bohr² in the Cartesian matrix and 9.5e-11 Ry² in the squared frequencies. The basis of the degenerate patterns follows roundoff, and the truncation error of the solver follows that basis.

The cells with PBE and the metals passed in all four build pairs as well, with the same iteration counts and mixing factors. The largest differences in any matrix are 1.8e-12 Ry/bohr² for `si_nlcc_pbe`, 4.8e-10 Ry/bohr² for `mgo` and 8.5e-15 Ry/bohr² for the three Al cells. The Fermi energy shifts reach 3.8e-3 Ry/bohr and agree within 5.0e-8 Ry/bohr, the rounding of the printed values. The cell `mgo_sym` with threefold representations differs by at most 9.0e-7 Ry/bohr² in the contribution of one representation and 7.1e-7 Ry/bohr² in the Cartesian matrix.

A separate diagnostic run repeated the four cells with degenerate representations at `tr2_ph = 1e-18`. The Cartesian matrices then differ by at most 1.2e-9 Ry/bohr² for `si_sym`, 3.1e-9 Ry/bohr² for `mgo_pz_sym` and 2.3e-8 Ry/bohr² for `mgo_sym`. At `tr2_ph = 1e-14` the two original builds already differ from each other by up to 9.1e-7 Ry/bohr² for `mgo_pz_sym`. The larger differences of the cells with threefold representations are therefore truncation errors of the response iteration. The twofold representations of `al2_sym` agree within 3e-15 Ry/bohr² at both thresholds.

With `search_sym` the name of the point group and the label of every mode agree in the twelve cells that use it, in all four build pairs. The names of the displacement patterns occur as often as those of the modes. These cells belong to the groups C_1, C_2h, C_4v and O_h. The character tables of the other groups have unit tests but no comparison with the original.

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

## Interpreting a strict failure

In `rgen`, check the original Fortran comparison between optimisation levels before attributing a bit difference to Rust. A compiler may dispatch matrix multiplication to its runtime at one level and inline it at another. The report includes digests of the complete output records and a separate diagnostic build. Neither changes the acceptance criterion. The `default_agreement` counts distinguish a Rust result that matches one original build from one that differs from both. Two additional `matmul_diagnostics` inputs exercise the centering and reconstruction steps separately.

The [Wannier90 operation comparison](tools/validate_w90_operations.py) checks all 127 output words bitwise. In a GNU Fortran 11.4.1 serial build, the two default optimization levels differ in the first two components of `utility_w0gauss_vec`. The Rust results match the unoptimized original. The `reference_vectorization` section repeats the original comparison at `-O3 -fno-tree-vectorize`. Disabling vectorization removed these differences in that configuration. The normal `-O3` discrepancy still fails the driver. In a GNU Fortran 10.3.0 build, the unoptimized original also differs from the optimized original in `utility_rotate`, which uses two nested `MATMUL` calls. The Rust matrix result matches the optimized original in that configuration. The combined utility mapping keeps partial numerical status.

For the legacy reader, the distributed `C.UPF` and `Rh.pbe-rrkjus_lb.UPF` lack part of the projector record. An original read error leaves a cutoff undefined. The strict Rust reader can reject the undefined element before producing a dump. The missing dump fails the comparison. Inspect the defined and undefined subsets independently. The optional recovery routine is a separate API.

The [section check](tools/validate_upf_sections.py) keeps the complete synthetic norm-conserving input and checks defined sections of the two real inputs independently. Separate PP_INFO observations cannot supply the missing BETA radii. Require the expected array lengths and numerical counts, no skipped records and the original undefined mask in the Rust reader. The full legacy comparison remains separate.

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
