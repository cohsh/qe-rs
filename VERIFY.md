# Verification

Run commands from the root of the Rust project. Keep the original source checkout and the results in separate directories. Use the same compiler, floating-point settings and input data when repeating a comparison.

## Source identity

[Quantum ESPRESSO 7.6](https://gitlab.com/QEF/q-e/-/tree/qe-7.6) resolves to `9f93ddec427d2b9a45bb72d828c6d324f62fcabd`. Use a clean reference checkout at that commit with all eight submodules at the revisions in [the lock](reference/upstream-lock.json). Set `QE_REFERENCE` to its absolute path and `RESULTS` to a fresh, private directory outside both source trees. Use Python 3.10 or later and Git.

```sh
umask 077
: "${QE_REFERENCE:?set QE_REFERENCE}" "${RESULTS:?set RESULTS}"
mkdir -p "$RESULTS"
python3 -IB tools/reference_inventory.py --reference "$QE_REFERENCE" --check
python3 -IB tools/check_upstream_names.py --reference "$QE_REFERENCE" --output "$RESULTS/names"
python3 -IB tools/port_status.py --check
```

The inventory checks Git objects across the upstream tree. The names check also reads working files, tests lexical spelling in the mapped subset and reports candidates for local name review. It requires an unused output directory. Run it without Python optimization. Name matches alone cannot establish numerical accuracy.

## Rust tests

```sh
cargo test --locked --offline --all-features
cargo build --locked --offline --release --all-features --bins
```

The integration tests use the fixtures distributed with this project. Consult [the fixture inventory](reference/upf-fixtures.json) for their origin. Individual test filters are useful when investigating a failure. Report which tests ran and whether any were skipped.

## Independent numerical comparisons

Use GNU Fortran, a compatible host compiler and a Rust toolchain on the same platform. Set `TMPDIR` and `CARGO_TARGET_DIR` to private locations outside the checkout. The comparison drivers build the original Fortran separately. They record their input selection, compilation settings and comparison results.

```sh
python3 -B tools/validate_recips.py --source "$QE_REFERENCE" --nan-policy classification --report "$RESULTS/recips.json"
```

The reciprocal lattice check compares non-NaN results bit for bit, including signed zero. It records differences between NaN encodings separately. Each driver defines its own acceptance criteria. To run the other comparisons, use the same source root and give each report a separate file.

```sh
for case in cell cell_wrappers sort quadrature ylmr2 rgen blas_vector upf
do
    python3 -B "tools/validate_${case}.py" --source "$QE_REFERENCE" --report "$RESULTS/${case}.json" || exit 1
done
```

For each run, inspect the exit code, comparison counts, exclusions, error paths and the pass condition in the report. A skipped value supplies no comparison. Record the source revision, compiler versions, libraries, hardware, process counts and thread settings. Keep raw output and paths local.

## Updating progress

Update the [source map](reference/port-map.json) after reviewing the actual Rust code and the checks that exercised it. See the [progress guide](skills/qe-rs-progress/SKILL.md) for the definitions. Regenerate the README, source group table and chart with the same command.

```sh
python3 -IB tools/port_status.py --write
python3 -IB tools/port_status.py --check
```
