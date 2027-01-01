# qe-rs

An independent Rust port of [Quantum ESPRESSO 7.6](https://gitlab.com/QEF/q-e/-/tree/qe-7.6). The serial solver runs small periodic calculations with multiple atomic species and computes their phonons. The library includes numerical routines from PWscf, PHonon, EPW, Wannier90, NEB, CPV and their dependencies.

**Early development.** The `qe-pw` command accepts a documented subset of PWscf input. General `pw.x` compatibility, complete restart directories, parallel execution and coupled workflows remain open.

## Porting status

<!-- port-status:start -->

**1,777 / 9,988 source files (17.79%)** have Rust mappings covering 2,607 routines.

| Source group | Mapping coverage | Mapped / total | Share | Compared | Partial checks | Mapped only |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `PW` | `█████▋··············` | 91 / 325 | 28.00% | 49 | 40 | 2 |
| `PHonon` | `█████▊··············` | 74 / 260 | 28.46% | 22 | 52 | 0 |
| `PP` | `▌···················` | 4 / 150 | 2.67% | 4 | 0 | 0 |
| `EPW` | `██▋·················` | 19 / 142 | 13.38% | 17 | 2 | 0 |
| `external/wannier90` | `█▊··················` | 11 / 129 | 8.53% | 9 | 2 | 0 |
| `CPV` | `██··················` | 12 / 122 | 9.84% | 12 | 0 | 0 |
| `NEB` | `██████▍·············` | 12 / 38 | 31.58% | 12 | 0 | 0 |
| `Modules` | `████················` | 41 / 205 | 20.00% | 23 | 14 | 4 |
| `FFTXlib` | `███▉················` | 9 / 47 | 19.15% | 4 | 2 | 3 |
| `UtilXlib` | `█▏··················` | 5 / 86 | 5.81% | 1 | 4 | 0 |
| `upflib` | `███████████████▍····` | 47 / 61 | 77.05% | 16 | 25 | 6 |
| `atomic` | `████████▊···········` | 52 / 119 | 43.70% | 0 | 16 | 36 |
| `XClib` | `██████████████▉·····` | 23 / 31 | 74.19% | 8 | 11 | 4 |
| `external/lapack` | `████▎···············` | 1,334 / 6,249 | 21.35% | 1314 | 18 | 2 |
| `Other sources` | `▍···················` | 43 / 2,024 | 2.12% | 16 | 27 | 0 |

| Selected target | Upstream entry point | Entry mapped | Rust workflow available |
| --- | --- | --- | --- |
| `kpoints.x` | `PW/tools/kpoints.f90` | Yes | Yes |
| `epa.x` | `PHonon/PH/epa.f90` | Yes | Yes |
| `plotproj.x` | `PP/src/plotproj.f90` | Yes | Yes |
| `abcoeff_to_eps.x` | `GWW/util/abcoeff_to_eps.f90` | Yes | Yes |
| `memory_pw4gww.x` | `GWW/util/memory_pw4gww.f90` | Yes | Yes |
| `JDOS_Gaus.x` | `EPW/ZG/src/local/JDOS_Gaus.f90` | Yes | Yes |
| `rotate.x` | `EPW/ZG/src/local/rotate.f90` | Yes | Yes |
| `kpoints_band_str_unfold.x` | `EPW/ZG/src/local/kpoints_band_str_unfold.f90` | Yes | Yes |
| `create_qlist.x` | `EPW/ZG/src/local/create_qlist.f90` | Yes | Yes |
| `pw.x` | `PW/src/pwscf.f90` | No | No |
| `ph.x` | `PHonon/PH/phonon.f90` | No | No |
| `dynmat.x` | `PHonon/PH/dynmat.f90` | Yes | Yes |
| `q2r.x` | `PHonon/PH/q2r.f90` | Yes | Yes |
| `matdyn.x` | `PHonon/PH/matdyn.f90` | Yes | Yes |
| `upfconv.x` | `upflib/upfconv.f90` | Yes | Yes |
| `virtual_v2.x` | `upflib/virtual_v2.f90` | Yes | Yes |
| `casino2upf.x` | `upflib/casino2upf.f90` | Yes | No |
| `hgh2qe.x` | `upflib/hgh2qe.f90` | Yes | No |
| `ld1.x` | `atomic/src/ld1.f90` | Yes | Yes |
| `pwi2xsf.x` | `PW/tools/pwi2xsf.f90` | Yes | Yes |
| `ibrav2cell.x` | `PW/tools/ibrav2cell.f90` | Yes | Yes |
| `cell2ibrav.x` | `PW/tools/cell2ibrav.f90` | Yes | Yes |
| `lambda.x` | `PHonon/PH/lambda.f90` | Yes | Yes |
| `sumpdos.x` | `PP/src/sumpdos.f90` | Yes | Yes |
| `fqha.x` | `PHonon/PH/fqha.f90` | Yes | Yes |
| `pp.x` | `PP/src/postproc.f90` | No | No |
| `pw2wannier90.x` | `PP/src/pw2wannier90.f90` | No | No |
| `epw.x` | `EPW/src/epw.f90` | No | No |
| `libwannier.a` | `external/wannier90/src/wannier_lib.F90` | No | No |
| `wannier90.x` | `external/wannier90/src/wannier_prog.F90` | No | No |
| `postw90.x` | `external/wannier90/src/postw90/postw90.F90` | No | No |
| `cp.x` | `CPV/src/cprstart.f90` | No | No |
| `neb.x` | `NEB/src/neb.f90` | No | No |

Of the mapped files, 1507 have numerical comparisons for the mapped scope, 213 have partial checks and 57 have implementation records only.

<!-- port-status:end -->

A mapping means that at least part of a source file has a Rust counterpart. The denominator counts source files, headers and source templates in the [pinned inventory](reference/inventory.json), including the eight submodules. It excludes build scripts and data. Each path counts once. Shared libraries appear separately from program directories.

Each bar spans zero to 100%. A narrow sliver indicates a nonzero share below the chart resolution. The bars measure coverage of the [source map](reference/port-map.json). A mapped file can contain untranslated branches. Numerical checks cover particular routines, inputs and configurations. The table distinguishes a mapped entry point from a usable workflow. See [all source groups](TARGETS.md), including the pinned dependencies.

## Periodic electronic calculations

Run the [two-atom Ar input](tests/pw/ar.in) from the repository root. The working directory determines the meaning of `pseudo_dir`. This example uses the unchanged [bundled potential](tests/fixtures/upf/Ar_ONCV_PBE-1.0.upf).

```sh
cargo build --release --locked --offline --bin qe-pw
(cd tests/fixtures/upf && ../../../target/release/qe-pw -in ../../pw/ar.in)
```

For diamond Si, use the pinned QE source tree described in [Verification](VERIFY.md#source-identity). This keeps the Si potential in its original distribution. The second input requests eight bands at nine points along Γ–X–L. The Rust solver carries the converged density between the two calculations in memory.

```sh
project=$PWD
(cd "$QE_REFERENCE/QEHeat/examples/pseudo" && \
  "$project/target/release/qe-pw" -in "$project/tests/pw/si.in" --bands "$project/tests/pw/si-bands.in")
```

The scalar solver supports neutral systems, norm-conserving and ultrasoft potentials and PAW data sets with or without nonlinear core corrections, and Davidson diagonalization. Besides UPF it reads the older Vanderbilt, RRKJ3 and norm-conserving formats. Spin–orbit coupling and analytic GTH potentials are refused. When `ecutrho` exceeds four times `ecutwfc`, the orbitals use a coarser FFT grid than the density. The [input examples](tests/pw) explicitly select the functional, initial state, thresholds and mixing parameters. Both Ar and Si examples use PZ LDA with PBE-generated potentials. Select `input_dft='PBE'` in both inputs for PBE. The small cutoffs and meshes serve numerical regression. Check convergence separately for material predictions.

For a compound, [mgo.in](tests/pw/mgo.in) reads the two potentials from the pinned D3Q submodule. For a metal, [al.in](tests/pw/al.in) uses six bands and Gaussian smearing. Other supported values for `smearing` include `mp`, `mv` and `fd`. To reproduce the SCF, NSCF and DOS calculation in a fresh directory, use an absolute `QE_REFERENCE` path to the pinned checkout, including its submodules.

```sh
project=$PWD
solver="$project/target/release/qe-pw"
(cd "$QE_REFERENCE/external/d3q/Examples/MgO/UPF" && "$solver" -in "$project/tests/pw/mgo.in")
mkdir al-run && (
  cd al-run || exit 1
  cp "$QE_REFERENCE/external/d3q/Examples/Tutorial2016/DAY1-TOTAL_ENERGY/Al.pz-rrkj.UPF" . &&
  "$solver" -in "$project/tests/pw/al.in" --density charge-density.dat &&
  "$solver" -in "$project/tests/pw/al-nscf.in" --density charge-density.dat --dos "$project/tests/pw/al-dos.in"
)
```

The second process reads the saved density and solves on a shifted 3×3×3 grid. Its `al.dos` file contains energy in eV, DOS in states per eV and the integrated number of states. The density records use the serial little-endian unformatted layout with four-byte markers. Reuse them only for the same crystal, potentials, functional and ordered G basis. The file does not describe atom positions or potentials. Output files must be new.

For ultrasoft potentials, [h2o.in](tests/pw/h2o.in) places a water molecule in a cubic cell. It reads two potentials in the Vanderbilt format from the pinned checkout and sets the density cutoff to six times the orbital cutoff.

```sh
(cd "$QE_REFERENCE/pseudo" && "$solver" -in "$project/tests/pw/h2o.in")
```

For PAW data sets, [gaas.in](tests/pw/gaas.in) displaces the As atom of GaAs and reads both data sets from the pinned checkout. After convergence the line `paw` holds the one-center energy in Ry, followed by its Hartree and exchange-correlation parts, each for the all-electron and for the pseudized partial waves. When every species is PAW, the line `all_electron` adds the core energies of the data sets to the total energy. PAW data sets work with one or two collinear spin channels, with forces, stress and the fixed-cell relaxation, and next to species with other potentials. A saved density holds no occupations of the PAW projectors, so these calculations cannot continue from a density file.

```sh
(cd "$QE_REFERENCE/PP/simple_transport/examples/scf" && "$solver" -in "$project/tests/pw/gaas.in")
```

- Supply `ibrav` and indexed `celldm` values or `ibrav=0` with `CELL_PARAMETERS alat`. Use `ATOMIC_POSITIONS` in crystal, alat or bohr units and `K_POINTS` in crystal, tpiba or automatic form. The solver sizes the grid and plane-wave basis from the cutoff.
- With `nosym=.true.`, supply k points explicitly or use an automatic mesh with the requested time-reversal setting. Automatic grids can use species-preserving crystal symmetry, including compatible fractional translations. The tests cover face-centred cells, diamond Si and a body-centred basis.
- Output includes SCF iterations, energies in Ry, k-point weights, band energies, occupations, electron count and complex density coefficients by Miller triplet. With `tprnfor=.true.` it also reports Cartesian forces and their components in Ry/bohr. Use `tstress=.true.` to print the Cartesian stress in Ry/bohr³. It does not create QE save directories.

For a collinear spin calculation, add `nspin=2, starting_magnetization(1)=0.3,` to the SYSTEM section of [al.in](tests/pw/al.in). This branch uses smearing and a common Fermi energy with the PZ or PBE functional. It prints the total and absolute magnetization and the second density column. The example tests a spin-dependent initial state without imposing a final magnetic moment. The same addition to [ni.in](tests/pw/ni.in) gives ferromagnetic Ni with an ultrasoft potential in the RRKJ3 format and a nonlinear core correction.

For a fixed-cell relaxation, use the Si input with `calculation='relax'`, an `&IONS ion_dynamics='bfgs' /` group after ELECTRONS and a displaced second site (`Si 0.24 0.25 0.25` in alat units). Each evaluation prints the SCF iteration count, energy in Ry, positions in bohr and forces in Ry/bohr. This mode uses an unconstrained fixed lattice, one BFGS history and no ionic restart file. It prints no stress: remove `tstress=.true.` to relax an input such as the GaAs one, which is displaced already.

The [direct comparison](VERIFY.md#direct-pwscf-comparison) uses the unmodified QE executable, identical input bytes and the same potential for each side. The results below were obtained on the small regression grids. Both programs reached the same stopping iteration in each case.

| Cell | Functional | k points | SCF iterations | Total energy (Ry) |
| --- | --- | ---: | ---: | ---: |
| Ar, unequal weights | PZ | 2 | 14 | −70.4609619185 |
| Ar, unequal weights | PBE | 2 | 14 | −70.6174251308 |
| Ar, cubic symmetry | PZ | 4 reduced from 64 | 11 | −70.6474147319 |
| Si, diamond | PZ | 8 | 12 | −15.4385189492 |
| Si, diamond | PBE | 8 | 13 | −15.4549117258 |
| Si, displaced with core correction | PZ | 8 | 13 | −16.6771744183 |
| MgO, displaced | PBE | 8 | 13 | −121.6210155361 |
| MgO, rock salt | PBE | 2 reduced from 8 | 15 | −121.6215731741 |
| Al, Gaussian | PZ | 8 | 8 | −4.1658696470 |
| Al, Methfessel–Paxton | PZ | 8 | 8 | −4.1579105949 |
| Al, Marzari–Vanderbilt | PZ | 8 | 8 | −4.1577817378 |
| Al, Fermi–Dirac | PZ | 8 | 8 | −4.1887029559 |
| Si, displaced, ultrasoft | PBE | 8 | 19 | −15.6637158642 |
| MgO, displaced, ultrasoft O | PBE | 8 | 35 | −123.6391049845 |
| SiO₂, six atoms, ultrasoft | PBE | 2 | 20 | −137.1957689602 |
| H₂O in a cubic cell, ultrasoft | PZ | 3 expanded from 1 | 25 | −32.9961075949 |
| Rh, Gaussian, ultrasoft | PBE | 2 | 9 | −43.4577500003 |
| Au, Marzari–Vanderbilt, ultrasoft | PZ | 2 | 10 | −66.3663348318 |
| Al, collinear spin | PBE | 8 per spin | 18 | −4.1658054481 |
| Ni, collinear spin, ultrasoft | PZ | 2 per spin | 15 | −85.3866644999 |
| Ni, collinear spin, ultrasoft | PBE | 2 per spin | 12 | −85.9480611861 |
| Ni pair, displaced, collinear spin, ultrasoft | PBE | 2 per spin | 20 | −171.9669557796 |
| GaAs, displaced, PAW | PBE | 8 | 15 | −453.6357459247 |
| GaAs, zinc blende, PAW | PBE | 4 reduced from 8 | 16 | −453.6364350107 |
| GaAs, displaced, PAW | PZ | 8 | 16 | −441.9727859408 |
| GaAs, displaced, norm-conserving Ga and PAW As | PBE | 8 | 25 | −288.0078745182 |
| Ga, Marzari–Vanderbilt, PAW | PBE | 2 | 9 | −277.5670652380 |
| As atom, collinear spin, PAW | PZ | 1 per spin | 9 | −169.6318945283 |
| As atom, collinear spin, PAW | PBE | 1 per spin | 9 | −175.7732305386 |

The equivalent explicit-cell Ar input reproduces the first row. The three Ni cells end with total magnetizations of 0.494, 0.498 and 1.849 Bohr magnetons per cell. The As atom ends with 2.995 and 3.000 Bohr magnetons. The general `pw.x` entry remains marked unavailable in the program table. The `qe-pw` command implements only the modes described here.

## Phonons

With a `ph.x` input, `qe-pw` continues from the converged ground state into the linear response. It prints the dynamical matrix of each q point in Ry/bohr², the squared frequencies in Ry² and the frequencies in THz and cm⁻¹. It also writes the matrix files of `ph.x`, which `q2r`, `matdyn` and `dynmat` read.

This example computes the phonons of Si on a 2×2×2 grid of q points, transforms the matrices to force constants and interpolates the frequencies at five q points. Run it from the repository root.

```sh
cargo build --release --locked --offline --bin qe-pw --bin q2r --bin matdyn
programs=$PWD/target/release
inputs=$PWD/tests
mkdir si-phonons && (
  cd si-phonons || exit 1
  cp "$QE_REFERENCE/QEHeat/examples/pseudo/Si_ONCV_PBE-1.1.upf" . &&
  "$programs/qe-pw" -in "$inputs/pw/si.in" --ph "$inputs/ph/grid.in" &&
  "$programs/q2r" < "$inputs/ph/q2r.in" &&
  "$programs/matdyn" < "$inputs/ph/matdyn.in"
)
```

The frequencies in cm⁻¹ are in `matdyn.freq` and the modes in `matdyn.modes`. For the zone center alone, use [gamma.in](tests/ph/gamma.in) as the phonon input.

| Part of the phonon input | Supported entries |
| --- | --- |
| q points | One wave vector, a grid with `ldisp`, `nq1`, `nq2` and `nq3`, or a list or path with `ldisp` and `qplot`. `start_q` and `last_q` select a part of a grid. |
| k points | The points of the ground state or a new grid from `nk1`, `nk2`, `nk3`, `k1`, `k2` and `k3`. |
| Electric field | `epsil`, `zeu` and `zue` at the zone center of an insulator. |
| Convergence | `tr2_ph`, `alpha_mix`, `nmix_ph` and `niter_ph`. |
| Output | `fildyn`, as text or with the extension `.xml`. |

The response covers norm-conserving potentials with or without nonlinear core corrections, the PZ and PBE functionals, one spin channel and fixed or smeared occupations. The displacements follow the representations of the crystal symmetry that the ground state uses. With `nosym=.true.` every Cartesian displacement is its own representation. The entries `prefix` and `outdir` have no effect, because the ground state stays in memory. Spin polarization, ultrasoft and PAW data sets, Raman tensors, electron-phonon coupling and restart files remain open. The `ph.x` entry therefore stays unavailable in the program table.

The [phonon comparison](VERIFY.md#phonon-comparison) runs the unmodified `pw.x`, `ph.x`, `q2r.x`, `matdyn.x` and `dynmat.x` on the same input bytes. At the zone center both programs took the same SCF and DFPT iterations on the small regression grids below. The three highest frequencies agree with the reference at every digit shown.

| Cell | SCF iterations | DFPT iterations per representation | Highest frequencies (cm⁻¹) |
| --- | ---: | ---: | --- |
| Si, diamond | 12 | 7 | 420.5067, 538.7901, 538.7901 |
| Si, diamond with time reversal between k and −k | 12 | 7 | 420.5068, 538.7902, 538.7902 |
| Si, displaced with core correction | 13 | 7 | 433.6324, 484.6700, 551.5079 |
| MgO, displaced | 14 | 7 | 494.1182, 680.4384, 683.0371 |
| Si, pair displaced about its inversion center, four operations | 12 | 5 or 6 | 434.5399, 497.4725, 567.6774 |
| Si, displaced with core correction, PBE | 14 | 7 | 441.3035, 491.8903, 557.4726 |
| MgO, displaced, PBE | 13 | 7 or 8 | 524.3871, 702.7555, 705.7195 |
| Al pair, displaced, Gaussian smearing | 8 | 6 | 253.0145, 261.1381, 261.1381 |
| Al pair, displaced, Marzari–Vanderbilt smearing | 8 | 6 | 247.2361, 257.7555, 257.7555 |
| Al pair, displaced, Gaussian smearing, eight operations | 8 | 6 | 253.0145, 261.1385, 261.1385 |

The rows without a named functional use PZ LDA. The undisplaced Si and MgO cells with their 48 operations have threefold representations. Their frequencies agree within 0.001 cm⁻¹ with the response threshold `tr2_ph=1.0d-18`. The acoustic sum rule is not imposed, so the three lowest frequencies of these coarse grids differ from zero.

At other wave vectors the program first computes the bands at k and k+q with the converged potential. The table shows q in units of 2π/a.

| Cell | q | DFPT iterations per representation | Highest frequencies (cm⁻¹) |
| --- | --- | ---: | --- |
| Si, diamond | (0.1, 0.25, 0.45) | 11 | 390.7036, 464.3177, 621.1455 |
| Si, pair displaced about its inversion center, four operations | (0.5, 0.5, 0.5) | 6 or 7 | 441.2431, 482.6900, 486.7381 |
| Si, displaced with core correction, PBE | (0.25, 0.25, 0) | 10 or 11 | 395.8521, 458.0217, 579.4006 |
| Al pair, displaced, Marzari–Vanderbilt smearing | (0.25, 0.1, 0) | 10, 19 or 20 | 104.3165, 145.2979, 208.8783 |
| Al pair, displaced, Gaussian smearing, eight operations | (0, 0.5, 0) | 6, 7 or 9 | 175.9553, 178.6481, 178.7281 |

For MgO with its cubic symmetry and PBE both programs give the dielectric constant 5.27975 and the effective charges 4.10332 and −1.19716. These cells test the arithmetic. Check cutoff and k-point convergence separately for material predictions.

## Isolated atoms and pseudopotentials

The experimental `ld1` command reads a QE atomic input from a file or standard input. Use an empty working directory for each run because the program writes its results there. For example, with the pinned checkout described in [Verification](VERIFY.md#source-identity), run the magnesium calculation as follows.

```sh
cargo build --release --locked --offline --bin ld1
project=$PWD
mkdir magnesium && (cd magnesium && "$project/target/release/ld1" -in "$QE_REFERENCE/atomic/examples/all-electron/mg.in")
```

This path handles the all-electron mode (`iswitch=1`). Pseudopotential testing, generation and LDA-1/2 remain open. The atomic solver can export a bare Coulomb potential. The separate `qe-nc` diagnostic below uses a periodic cell.

The `upfconv` command reads a pseudopotential and can write UPF v.2 (`-u`), schema XML (`-x`), radial tables (`-e`) and other selected outputs. Run `cargo run --locked --offline --bin upfconv -- -h` for the command syntax. The other experimental converters are `virtual_v2` for mixtures of norm-conserving potentials, `casino2upf` for CASINO tables and `hgh2qe` for Gaussian potentials. The CPMD and FHI readers have a separate comparison probe. See [comparison scope and limitations](VERIFY.md#atomic-and-pseudopotential-programs) before using the output.

Across all four build pairs, 52 of 71 atomic inputs and 64 of 72 converter inputs agreed under the ordinary build settings. With [alternative arithmetic and compiler settings](VERIFY.md#separating-arithmetic-and-reference-effects) and unchanged QE 7.6 sources, the counts were 66 of 71 and 70 of 72. Both ordinary comparisons still fail.

The remaining seven inputs in the additional comparisons have the following limitations.

- The five C6 examples agree on the ground state with the response disabled. QE 7.6 leaves a derivative undefined in the response calculation. The published polarizabilities and C6 results remain unverified.
- For the oxygen Vanderbilt input, use `upfconv -u O_US.van` to produce UPF v.2 directly. A detour through schema XML loses the expansion coefficients and inner radii. Rust refuses to write the incomplete UPF v.2 file.
- The ultrasoft virtual crystal example leaves the inner radii undefined. Rust stops before using them and writes no mixed potential.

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

The [serial plane-wave operator](src/pw/hamiltonian.rs) takes a reduced k-point list, lattice, cutoffs and an unpadded FFT grid. It constructs the G vectors, selects the plane waves at each k point and applies the kinetic and local potential terms to complex bands. The potential is supplied in Ry on a real-space grid. [Wave transforms](src/pw/fft_wave.rs) use a native Rust mixed-radix FFT with factors 2, 3 and 5.

This component also accepts a supplied potential with zero projectors. The electronic solver adds the [separable nonlocal action](src/pw/nonlocal.rs) to this same operator. See the [component checks](VERIFY.md#pw-local-hamiltonian) for the supported grids and observables.

## PW band weights

Given band energies, k-point weights and an electron count, the serial [PW solver](src/pw/efermig.rs) finds the Fermi energy. The [weight routines](src/pw/gweights.rs) use either the solution or a mixture with a previous energy. The [occupation plan](PORTING.md#follow-a-change-through-the-serial-occupations) follows the shared dependencies into PW, PHonon and EPW. The [integer path](src/pw/iweights.rs) fills the selected spin columns and finds the highest occupied energy. The [mesh generator](src/pw/geometry.rs) reduces k points by supplied symmetries and time reversal and normalizes the weights. The crystal solver sums k-resolved densities and band energies in serial order. Distributed reductions remain open.

## Additional program interfaces

Build these commands with `cargo build --release --locked --offline --bins`. Each has a [separate-process comparison](VERIFY.md#serial-geometry-bands-and-matrix-kernels) against the original program. The [phonon comparison](VERIFY.md#phonon-comparison) covers `dynmat`, `q2r` and `matdyn`.

| Rust command | Tested input and observable |
| --- | --- |
| `kpoints` | Generate a shifted or unshifted Bravais mesh and report its weights and symmetry folding. |
| `epa` | Compute electron–phonon averages by band pair or energy bin, or write a histogram of squared couplings. |
| `create_qlist` | Generate a time-reversal q-point list for a uniform mesh. |
| `kpoints_band_str_unfold` | Map a band path into a supercell and optionally interpolate its points. |
| `rotate` | Rotate a structure-factor file through the selected angular sectors. |
| `jdos_gaus` | Integrate broadened transitions from a ZG eigenvalue file. |
| `memory_pw4gww` | Estimate PW4GWW memory from matrix dimensions and process counts. |
| `abcoeff_to_eps` | Evaluate dielectric spectra from Lanczos coefficients along three axes. |
| `plotproj` | Select scalar projected bands from orbital-index ranges. |
| `cell2ibrav` | Read lattice vectors and report the Bravais lattice and parameters. |
| `ibrav2cell` | Convert indexed SYSTEM lattice parameters and explicitly supplied rotation angles to cell vectors. |
| `pwi2xsf` | Convert preprocessed explicit-cell inputs and image sequences to XSF with `ibrav=0`. |
| `lambda` | Integrate weighted phonon linewidth files and write the coupling and spectral data. |
| `sumpdos` | Sum projected DOS files, including collinear spin and k-resolved examples. |
| `dynmat` | Read a dynamical matrix file, apply sum rules and the field of a longitudinal mode and write modes, activities and permittivities. |
| `q2r` | Transform the matrices of a grid of q points to force constants. |
| `matdyn` | Interpolate frequencies and modes along paths, densities of states and Eliashberg functions from force constants. |
| `ld1` | Solve the all-electron Mg example and write the levels, energies, wavefunctions and potential. |
| `upfconv` | Convert the Mg potential in the MgB2 example to schema XML and read it back into UPF v.2. |
| `virtual_v2` | Mix the norm-conserving B and Mg potentials from the same example with a B fraction of 0.25. |
| `fqha` | Calculate vibrational free energies from the phonon DOS. |

The program table marks a verified workflow for the stated input domain. Other branches, including the historical nonzero-`ibrav` call in the XSF converter, remain outside the claim.

### Meshes and electron–phonon averages

Build both utilities with `cargo build --release --locked --offline --bin kpoints --bin epa`. Run them in a fresh working directory. For example, generate the symmetry-reduced points of a shifted cubic mesh with

```sh
project=$PWD
mkdir mesh
(cd mesh && printf '1\n\n4 4 4\n1 1 1\nf\n' | "$project/target/release/kpoints")
```

`mesh_k` lists reciprocal coordinates in units of 2π/a and integer weights. The `info` file contains the cell, rotations and folding indices. Answer `y` to the last question to include every point. The original reads no cell vectors for `ibrav=0` and omits the required `celldm(5)` for the unique-b monoclinic settings. Use a supported Bravais index and positive mesh dimensions.

`epa` reads the serial, little-endian sequential binary records of the phonon calculation with `electron_phonon='epa'`. Supply the input and output names, the mode (`bpair`, `egrid` or `ghist`), the valence and conduction grids and the histogram settings. See the [comparison inputs](tools/validate_epa.py) and [verification scope](VERIFY.md#linked-utilities). The binary input must already exist. The comparison exercises its reader independently of the phonon calculation that produces it.

## Numerical libraries

[BLAS](src/blas.rs) covers single, double and mixed precision vectors, plane rotations and selected real and complex matrix operations. [LAPACK](src/lapack.rs) includes matrix setup, scaling, precision conversion, row swaps and norms for dense, band and packed storage, plane rotations, elementary reflectors and small eigenproblems. It also implements rectangular full packed conversions, matrix equilibration, several triangular and tridiagonal solves and positive-definite factorizations. New families include Householder reductions and applications, band and dense LU, symmetric and Hermitian indefinite solves, condition estimates, refinement and inversion. The [LAPACKE interfaces](src/lapack/lapacke.rs) include row- and column-major data transfer, NaN checks and calls into the same Rust solver kernels. The numerical library also includes generalized QR and RQ factorizations, RZ reflectors, constrained least squares, spectral separation and error bounds. Large blocked indefinite factorization remains open. The [comparison guide](VERIFY.md#serial-geometry-bands-and-matrix-kernels) specifies which outputs each probe checks.

## EPW and Wannier90

The port includes [EPW](https://gitlab.com/QEF/q-e/-/tree/qe-7.6/EPW) and the [pinned Wannier90 source](https://github.com/wannier-developers/wannier90/tree/1d6b187374a2d50b509e5e79e2cab01a79ff7ce1) in its scope. The [EPW build](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/EPW/CMakeLists.txt) links the Wannier90 library. Track that interface separately from the standalone Wannier90 executables and the `pw2wannier90.x` converter in QE's PP directory.

[EPW utilities](src/epw/utilities.rs) implement the Fermi occupation and the serial density of states at a supplied Fermi energy. EPW also provides linear gap mixing and Padé continuation. [PHonon](src/ph/mod.rs) shares the serial density-of-states sum. Its [geometry routines](src/ph/geometry.rs) rotate modes and transform dynamical matrices. The occupation is used in [EPW self-energies](https://gitlab.com/QEF/q-e/-/blob/qe-7.6/EPW/src/selfen.f90). [Wannier90 coordinate routines](src/w90_utility.rs) compute the determinant, reciprocal lattice, cell volume and both metric tensors. They also convert Cartesian and fractional vectors and translate centres into the home unit cell. The [matrix utilities](src/w90_matrix.rs) compute adjugates, diagonals and traces. [Wannier90 operations](src/w90_operations.rs) include weighted matrix products, rotations and occupations.

[EPW interpolation](src/epw/interpolation.rs) covers fine-grid indexing, degeneracy weights and selected Wannier-to-Bloch transformations without long-range corrections. [PHonon](src/ph/dynamics.rs) includes atom selection, nonanalytic corrections, projected phonon DOS and [acoustic sum rules](src/ph/ifconstants.rs). The [q-point symmetry routines](src/ph/symmetry.rs) handle stars, modes and effective charges. The [EPW projection functions](src/epw/pw2wan.rs) handle guiding orbitals and spinors. [Wannier interpolation](src/w90_postw90_common.rs) uses preloaded operators to obtain band derivatives, spin and distribution functions. [EPW self-energy routines](src/epw/selfen.rs) accept a fixed Fermi level, temperature and broadening. The [Wigner–Seitz distance routines](src/w90_ws_distance.rs) share lattice enumeration with EPW. The [isotropic EPW kernels](src/epw/supercond_iso.rs) evaluate frequency sums and analytic continuation on supplied data. Full program workflows remain open.

The experimental [Wannier90 minimizer](src/w90_wannierise.rs) starts from supplied isolated-band overlaps. It supports serial fixed and parabolic steps. The [EPW bridge](tools/validate_epw_bridge.py) passes the resulting gauge through rotation-file I/O, a k+q map and the real-space Hamiltonian and dipole transforms. The bridge passed 105 fixed-step cases. In the independent localization check, one of 106 cases exceeds the gauge tolerance with system BLAS. The [provider comparison](VERIFY.md#wannier90-localization-and-epw-transfer) keeps both results visible. Disentanglement, selective localization and complete executable workflows remain open.

The [linear response kernels](src/ph/response_operators.rs) evaluate serial preconditioners, perturbations and first and second wavefunction derivatives on supplied inputs. The [cell](src/cpv/cell_base.rs) and [ionic](src/cpv/ions_positions.rs) modules advance the cell and atomic coordinates, including thermostat steps. The [NEB kernels](src/neb/mod.rs) use supplied energies and forces for tangents, path gradients, interpolation and image updates. [CPV routines](src/cpv/mod.rs) cover electronic masses, thermostat updates, entropy, phases and orbital motion. These kernels do not run the full molecular dynamics or transition-path programs.

The [phonon free-energy utility](src/ph/fqha.rs) reads a phonon DOS file with frequencies in inverse centimetres, an output filename and successive temperatures in K from standard input. Run `cargo run --locked --offline --bin fqha`. A blank output filename selects `fqha.out`. A negative temperature ends input. Use an evenly spaced DOS, since the original program integrates with the last spacing.

The [strict comparison notes](VERIFY.md#interpreting-a-strict-failure) describe unresolved differences in `rgen` and in the Wannier90 matrix rotation and vectorized Gaussian derivative. They also explain how the legacy UPF reader treats projector records without cutoff radii.

## Build and test

Use Rust 1.85 or later with Cargo. Run these commands from the repository root.

```sh
cargo build --locked --offline --lib
cargo test --locked --offline --all-features
```

The crate has no external Cargo dependencies. The `oracle-probe` feature enables standalone test drivers. The [verification suite](VERIFY.md#run-a-comparison-suite) checks pinned sources and compares the probes with independently compiled upstream programs.

## Port2Rust development dependency

Use Python 3.10 or later in a dedicated tool environment for progress reporting and numerical verification. Read-only `--find` and `--pending` queries can run without it. Follow the [offline setup](https://github.com/cohsh/port2rust/blob/873f6f825f000aafffaa07ecefc39e42a19e3531/docs/dependency.md) using [Port2Rust 0.3.6](https://github.com/cohsh/port2rust/tree/873f6f825f000aafffaa07ecefc39e42a19e3531) and the archive SHA-256 in [the pin](tools/port2rust_pin.py). Activate the prepared environment before running the Python tools. A missing or mismatched archive stops the affected check. Ordinary Cargo builds and program execution do not need this dependency.

Use the [shared porting guide](https://github.com/cohsh/port2rust/blob/main/skills/port2rust/SKILL.md) with the project guides below. Follow the [feedback and release procedure](https://github.com/cohsh/port2rust/blob/main/docs/feedback.md) for reusable improvements. Check for updates at release checkpoints. Keep active runs on their verified pins.

For changes to the SCF input, eigensolver, density or forces, use the [crystal dependency graph](PORTING.md#follow-a-change-through-a-crystal-calculation) to select a connected translation and verification batch.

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
