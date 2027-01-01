# Changes from Quantum ESPRESSO

## 2027-01-01 — Special points and electron–phonon averages

Added the serial `kpoints` and `epa` programs. The mesh tool uses the
existing lattice rotations. Its output and the free-energy table in
`fqha` share the same handling of files opened with unknown status.

The EPA reader shares sequential record decoding with charge-density
restart input. The latter still requires exact record lengths. The
comparison tools support building both original executables with
the pinned QE libraries and reusing them after identity checks.

## 2026-12-30

- Added serial PW input, multiple ions and k points, automatic FFT sizing, cubic symmetry, random initial orbitals, atomic density superposition, PZ and PBE potentials, Broyden history, forces and a second band calculation. A shared numerical path serves the one-atom diagnostic and the crystal command.
- Added separate application comparisons for the PW cell tools, XSF conversion, electron-phonon coupling and projected DOS sums. Added NEB and CPV kernels, EPW linewidths and screening, Wannier interpolation and LAPACK factorization, reduction and refinement families.
- Added a pinned offline PWscf build and a direct XML and density comparison. Added a Port2Rust crystal plan for selecting related source and regression batches.

- The serial PW action connects the reduced k grid, reciprocal-vector generation, kinetic energies, sparse wave transforms, local potential and Hamiltonian. The Rust provider computes one-dimensional radix-two transforms. The QE axis order and forward normalization are retained.
- The matrix and complex vector probes cover both precisions in one input record. The kernels share scalar traversal and distinguish the source-specific component order of SCASUM and CSSCAL. Matrix norms include rectangular full packed storage.
- PHonon now constructs dynamical matrices, applies nonanalytic corrections and projects force constants and effective charges. EPW reuses the shared matrix rotations where the original multiplication order agrees. Wannier90 rotates matrices and uses its own error function coefficients in the shared occupation recurrence.
- The v1 UPF fixture previously embedded in a Rust test now supplies both the Rust tests and the independent comparison of defined sections. The full-reader policy remains unchanged. The lattice-vector comparison distinguishes disagreement between two original builds from a result differing from both.


- PW constructs a serial k-point mesh, reduces it with supplied symmetries, normalizes its weights and passes them to the existing k-point state. The coordinate routines use Fortran column order. Atom conflicts retain the original diagnostic. The integer occupation path shares the band grid, spin filter and checked rounding with the other PW kernels. The two-spin caller keeps each selected column before the next call.
- PHonon classifies equivalent sites and linear structures, rotates modes and dynamical matrices and converts between pattern and Cartesian storage. Complex matrix products call the Rust BLAS.
- EPW handles the negative-coefficient linear path of `mix_wrap` and the Padé coefficient and evaluation routines. The caller supplies the Coulomb selector. The Broyden branch returns an explicit error and has no history storage in this interface.
- Wannier90 computes small adjugates and determinants, compares vectors, takes unconjugated dot products and evaluates matrix diagonals, commutators and traces. The six-product determinant in `utility_inv3` retains its own order. The routine returns the adjugate without dividing by the determinant.
- Reference BLAS adds single and mixed precision vectors, plane rotations and modified Givens transformations. Real and complex precision variants share arithmetic, checked indexing and storage traversal. Hermitian and symmetric products differ in conjugation and diagonal treatment. The two Hermitian rank updates use the same column operations for packed and dense storage.
- LAPACK adds single precision machine parameters, matrix setup, copying, conversion, scaling, pivoting, conjugation and norms. Norms use the original storage order, scaled sums of squares and workspace updates. Rust rejects invalid dimensions and short slices. The public entries keep the original procedure names and share typed bodies across precisions.

- Port2Rust supplies binary64 conversion, finite comparisons, case coverage and progress counts. Drivers retain their domain restrictions, retained-value checks, numerical policies and reporting.

- PHonon `dos_ef` reuses the EPW band sum in the serial configuration. The comparison checks each result against its own original procedure.
- UPF, XML parsing and XClib now share byte search while preserving the original handling of trailing blanks.
- Batch inspection reports unmapped procedures, ambiguous names and reuse candidates. The comparison runner can schedule independent drivers concurrently and records elapsed time for each step.
- Wannier90 lattice utilities now compute the signed determinant, reciprocal lattice, cell volume and metrics. A nearly singular lattice returns a Rust error at the original volume check. The determinant uses the header spelling `A` for the argument declared as `a` in the body and returns the expansion directly. The QE and Wannier90 routines share cofactor operations and preserve their respective determinant expansions.
- The declaration checker reads pinned Git objects in batches and shares repeated analyses of identical Rust sources. UPF comparison reuses line counts for identical dumps within each reader run and checks each process independently.
- The progress tool can register several partial mappings together. The report comparison tool checks saved observations without rerunning the original programs.
- Batch inspection can produce Rust signature drafts and identify procedures that need further review. The paired verifier checks two trusted revisions against the same source and keeps their build directories and results separate.
- The comparison suite can build the selected Rust probes together and isolate native compiler configurations for concurrent execution. The UPF reader and schema writer share unoptimized module objects. Spherical harmonic comparisons classify identical binary64 words directly and still check the original bits of untouched storage.

- The serial PW band-weight wrappers now solve for the Fermi energy. `BandGrid` groups the shared array, extent and spin arguments. The sum routines share the band loop and retain the derivative scaling after the k-point sum. `FermiWarning` records the warning data and ordering. An undefined final bisection output produces a Rust error. Function results and the iteration status `info` are return values. The unused local declarations `sumkup`, `sumklw`, `sumkmid` and the outer `i` have no Rust storage.
- The serial occupation and PW action plans use Port2Rust 0.3.1 to select owners and dependents from original and Rust paths. Independent selected groups can start together even when their unchanged prerequisites occupy different levels in the full plan. The PHonon derivative comparison passes its dimensionless residual to the shared finite comparator after dividing by the positive reference.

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
- The PHonon port provides `d2mxc` for positive local densities. Its callers in the nonlinear response calculation remain open. The Rust routine keeps the source powers and rounded coefficients.
- XClib shares the Perdew–Zunger parameter sets across the correlation kernels and density derivatives, including the PHonon second derivative. The finite-size correction retains its own evaluation order.
- The declaration checker and translation guides share Fortran and C source analysis. Independent probes compare PHonon and XClib results with the pinned Fortran and C implementations.

## 2026-12-30 — EPW, GWW and PP command-line utilities

Translated seven serial programs and shared the namelist, formatted input
and output, input file selection and reciprocal-grid routines. Added
independent comparisons of standard streams, exit status and output files.

## 2026-12-30 — Compounds, metals and serial response

Extended the existing plane-wave path to multiple NC species, nonlinear
core corrections, smearing, stress, fractional translations and fixed-density
calculations. Added charge-density records, a smeared DOS grid and comparisons
with the original PW and DOS executables. Translated geometry, perturbation,
orbital derivative and preconditioning routines for serial linear response.

## 2026-12-30 — Spin and ionic motion

Extended the existing SCF state to collinear PZ spin channels. Connected
fixed-cell BFGS to successive electronic solves and charge extrapolation.
Added comparisons of ionic evaluations and magnetic densities. Ported
serial cell dynamics, small boxes, thermostat chains, Berry forces and
selected NEB image transfers.

## 2026-12-30 — Numerical interfaces and EPW kernels

Implemented LAPACKE matrix storage, NaN checks, row-major adaptation and
column-major calls through the existing Rust kernels. Added generalized QR
and RQ, RZ, constrained least squares, complete pivoting, reciprocal growth,
error bounds and spectral routines. Extended the serial EPW library with
isotropic frequency kernels, Coulomb and overlap operations. Extended
dependency planning and the verification of full matrix records.

## 2026-12-31 — Phonons at the zone center

Connected the converged PWscf state to a serial linear response at
q = (0, 0, 0) for norm-conserving potentials, the local-density
approximation, one spin channel and fixed occupations without point
symmetry. Translated the Sternheimer solver, the response self-consistency
with its mixing, the perturbation of the local, nonlocal and core terms, the
ionic and electronic parts of the dynamical matrix and its diagonalization.
The ground state stays in memory instead of a save directory, and the mixing
history stays in memory instead of a scratch file. Added a comparison with
the unmodified `pw.x` and `ph.x` that reads the restart records, the XML
matrix and the printed iteration history.

Translated the symmetry-adapted displacement patterns, their representation
matrices and the symmetrization of the response over the small group of q.
The phonon command groups the displacements by the crystal symmetry of the
ground state. The comparison transforms every matrix to the Cartesian basis
with the patterns of each program.

Translated the response of metals at the zone center: the occupied-band
count, the projector weights, the local density of states and the Fermi
energy shift. The comparison covers Al cells with Gaussian and
Marzari–Vanderbilt smearing, with and without point symmetry.

Translated the gradient correction of the response potential for one spin
channel: the numerical second derivatives of the PBE energy density, their
setup at the ground-state density and the linear variation of the potential.

Translated the classification of the normal modes: the point group of the
small group of q, its classes and character table, the order of the
displacement patterns by representation and the printed list of the modes.
The tables cover the 32 point groups without spin-orbit coupling.

## 2026-12-31 — Phonon dispersion and interpolation

Extended the response to any wave vector: the bands at k and k+q from a
second diagonalization, the small group and the star of q, uniform grids,
lists and paths of q points. Added the response of insulators to an electric
field, with the dielectric tensor and the effective charges from the field
and from the displacements. The phonon command now writes the matrix files
of `ph.x` as text or XML, the list of the q points and the frequencies along
a path.

Translated the programs `q2r`, `matdyn` and `dynmat`: the force constants of
a grid, the acoustic sum rules, the long-range part of polar crystals, the
interpolated frequencies and modes, the densities of states from broadening
and from tetrahedra, the phonon linewidths with the Eliashberg function, and
the infrared and Raman activities. A grid can have the prime factors 2, 3
and 5. Names of high-symmetry points in a path and noncollinear magnetic
crystals remain open.

Added comparisons of each program with the original on the matrices and force
constants of the public examples, and of whole calculations from the ground
state to the interpolated frequencies.

## 2027-01-01 — Ultrasoft potentials and spin-polarized gradient corrections

Extended the ground state to ultrasoft potentials: the augmentation charges
of the density, the overlap matrix in the eigenvalue problem, the screened
coefficients of the nonlocal potential and the augmentation terms of the
forces and of the stress. With a density cutoff above four times the orbital
cutoff, the orbitals and the local potential use a coarser FFT grid than the
density. The potentials can be UPF files or files in the older Vanderbilt and
RRKJ3 formats.

Translated the gradient corrections for two spin densities. Collinear spin
calculations now run with PBE as well as with PZ.

The legacy pseudopotential readers keep the items of a failed READ as the
compiled original does. Files whose projector records have no cutoff radii
are read by the translated routine alone, and the separate recovery reader
is gone. The comparison with the original covers the complete state of these
files.

Added ten inputs to the comparison of whole ground-state calculations with
`pw.x`: Si, MgO, SiO2, a water molecule, Rh, Au and Ni with ultrasoft
potentials, and Al and Ni with spin-polarized PBE.

## 2027-01-01 — PAW data sets

Extended the ground state to PAW data sets with one or two collinear spin
channels: the one-center Hartree and exchange-correlation energies and
potentials with their radial and angular integration, the occupations of the
projectors and their symmetrization with the rotation matrices of the real
spherical harmonics, the one-center coefficients in the screened nonlocal
potential, and the mixing of the occupations with the density. Forces,
stress and the fixed-cell relaxation work with these data sets, and a PAW
species can stand next to species with other potentials.

Translated the second derivatives of the gradient corrections for two spin
densities and the derivative of a radial function on the atomic mesh. The
changes of the one-center potential and the symmetrization of the changes
of the occupations in the linear response are translated as well. The phonon
program still refuses ultrasoft potentials and PAW data sets.

Noncollinear magnetization, meta-GGA functionals and exact exchange are not
included in the one-center terms. A PAW calculation cannot continue from a
saved density, which holds no occupations of the projectors.

Added a comparison of the one-center routines with the original ones, and
seven inputs with PAW data sets to the comparison of whole ground-state
calculations with `pw.x`: GaAs, Ga and an As atom.

## 2027-01-01 — Atomic calculations and pseudopotential conversion

Added the serial all-electron path of `ld1`, including nonrelativistic,
scalar-relativistic and Dirac equations, and the UPF output of a bare
nucleus. The atomic and PAW calculations borrow the same checked radial
arrays. The native functional selector uses the existing XClib state.

Translated the UPF writer, `upfconv`, `virtual_v2`, `casino2upf`, `hgh2qe`
and the CPMD and FHI readers. The converters share the grid generation,
channel selection and charge accumulation with the existing readers.
The original occupation predicates and order of accumulation are retained.
The comparison tools share the file and stream checks of the phonon programs.

The UPF v.2 writer checks the expansion coefficients and inner radii before
opening the output file. A missing array or an undefined element leaves an
existing file intact. The virtual crystal program now checks the radii in
the original order and stops at the first undefined element.

The comparison suite can also record [reference diagnostics](VERIFY.md#separating-arithmetic-and-reference-effects)
for the atomic and converter programs. Each diagnostic uses the same Rust
observations as the ordinary comparison and records its own build and result.

## 2026-12-30 — Experimental Wannier90 localization and EPW transfer

Added the serial isolated-band minimizer, EPW rotation-file reader and
writer, k+q mapping and two real-space transforms. Compare the full
localization trajectory outputs with both system and pinned BLAS. Retain
the provider-dependent gauge discrepancy as a failed comparison.
