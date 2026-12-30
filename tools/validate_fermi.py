"""Compare PW electron sums, Fermi energies, mixed energies and band weights."""
from collections import Counter
import math
import re
import sys

import oracle as harness
from port2rust_pin import core
from validate_smearing import BAND_RUST, BAND_SOURCES, ERROR_DRIVER, POOL_SOURCES, encode


SOURCES = (*BAND_SOURCES, *POOL_SOURCES, "Modules/io_global.f90", "PW/src/sumkg.f90", "PW/src/efermig.f90")
RUST_FILES = (*BAND_RUST, "src/pw/mod.rs", "src/pw/kinetic.rs", "tools/fermi_probe.rs")
# Allow roundoff in the Hermite recurrence, its derivatives, and the
# iterative refinement. Keep this distinct from the solver's stopping rules.
TOL = 512 * sys.float_info.epsilon
WIDTH = 19
NARROW = sys.float_info.epsilon / 4
DRIVER = """program fermi_oracle
  use kinds, only: DP, i8b
  use iso_fortran_env, only: iostat_end, input_unit, output_unit
  implicit none
  integer :: n, is, status
  integer, parameter :: isk(2) = [1,2]
  integer(i8b) :: words(19)
  real(DP) :: v(19), et(3,2), wk(2), wg(3,2), wg_mix(3,2), results(19)
  real(DP) :: ef, ef_mix, demet, demet_mix
  real(DP), external :: sumkg, sumkg1, sumkg2
  do
     read(input_unit, *, iostat=status) n, is
     if (status == iostat_end) exit
     if (status /= 0) error stop 'invalid header'
     read(input_unit, '(19(Z16,1X))') words
     v = transfer(words, v)
     wk = v(6:7)
     et = reshape(v(8:13), shape(et))
     wg = reshape(v(14:19), shape(wg))
     wg_mix = wg
     ef_mix = v(5)
     results(1) = sumkg(et,3,2,wk,v(2),n,v(3),is,isk)
     results(2) = sumkg1(et,3,2,wk,v(2),n,v(3),is,isk)
     results(3) = sumkg2(et,3,2,wk,v(2),n,v(3),is,isk)
     call gweights(2,wk,3,v(1),v(2),n,et,ef,demet,wg,is,isk)
     write(output_unit, '(A)') 'mix'
     call gweights_mix(2,wk,3,v(1),v(2),n,et,ef_mix,demet_mix,wg_mix,is,isk,v(4))
     results(4:19) = [ef, demet, wg, ef_mix, demet_mix, wg_mix]
     write(output_unit, '(19(Z16.16,1X))') transfer(results, words)
  end do
end program fermi_oracle
""" + ERROR_DRIVER


def corpus():
    wk = (0.25, 0.75)
    initial = (-0.0, 2.0, -3.0, 4.0, -5.0, 0.0)
    spectra = [
        (-0.25, 0.0, 0.25, -0.1875, 0.0625, 0.3125),
        (-0.125, -0.125, 0.25, -0.125, 0.25, 0.25),
    ]
    for n in (-99, -1, *range(11)):
        for spin, weight in enumerate((1.0, *wk)):
            for et in spectra:
                for filling, width, e, beta in ((0.5, 0.0625, 0.0, 0.0),
                                                (1.25, 0.07, -0.01, 0.3),
                                                (1.375, 0.125, 0.03125, 0.375),
                                                (2.5, 0.25, -0.125, 1.0)):
                    values = (weight * filling, width, e, beta, 0.125, *wk, *et, *initial)
                    yield n, spin, tuple(map(harness.float_bits, values))
    # The level spacing in binary64 exceeds the smearing width. Exercise
    # the iteration-limit warning followed by the final bisection.
    for spin, weight in enumerate((1.0, *wk)):
        values = (weight * 2.1, NARROW, 1.0, 0.5, 1.0, *wk, *((1.0,) * 6), *initial)
        yield 1, spin, tuple(map(harness.float_bits, values))


def parse_output(output, cases):
    """Retain warning kind, spin and order. Reject any unrecognized output."""
    records, warnings, lines = [], [], iter(output.splitlines())
    spin = 0
    first = None
    for raw in lines:
        line = raw.strip()
        if label := re.fullmatch(r"Spin Component #\s+([12])", line):
            if spin:
                raise RuntimeError("repeated spin label")
            spin = int(label[1])
            continue
        if warning := re.fullmatch(r"warning ([012]) ([123])", line):
            if spin:
                raise RuntimeError("mixed warning formats")
            warnings.append(tuple(map(int, warning.groups())))
        elif line.startswith("Warning: too many iterations in bisection") and "Ef (eV)" in line:
            warnings.append((spin, 1))
        elif line == "Warning: too many iterations in Newtons minimization":
            if not next(lines, "").strip().startswith("Ef (eV) ="):
                raise RuntimeError("missing Newton warning values")
            warnings.append((spin, 2))
        elif line == "Minimization algorithm failed to find Fermi energy: reverting to bisection":
            if next(lines, "").strip() != "Possible cause: smearing is larger than the electronic band-gap.":
                raise RuntimeError("missing fallback explanation")
            warnings.append((spin, 3))
        elif line == "mix":
            if spin or first is not None:
                raise RuntimeError("invalid mixed call boundary")
            first, warnings = tuple(warnings), []
        else:
            if spin or first is None:
                raise RuntimeError("missing warning or call boundary")
            record, = harness.parse_hex_records(line, (None,), width=WIDTH)
            records.append(((first, tuple(warnings)), record))
            first, warnings = None, []
        spin = 0
    if warnings or spin or first is not None or len(records) != len(cases):
        raise RuntimeError("incomplete Fermi comparison")
    return records


def compare(cases, expected, actual):
    maximum = 0.0
    failed = retained = equal = warnings = fallbacks = narrow = values = 0
    errors = []
    for index, ((n, spin, inputs), (messages, reference), (observed, result)) in enumerate(
            zip(cases, expected, actual, strict=True)):
        bad = messages != observed
        warnings += sum(map(len, messages))
        fallbacks += sum(kind == 3 for group in messages for _, kind in group)
        if inputs[1] == harness.float_bits(NARROW):
            # Both wrappers must reach the limit, then retry by bisection.
            required = ((spin, 1), (spin, 3))
            if messages == (required, required):
                narrow += 1
            else:
                bad = True
        if bad and len(errors) < 8:
            errors.append(dict(case=index, expected=messages, actual=observed))
        for i, (left, right) in enumerate(zip(reference, result, strict=True)):
            values += 1
            equal += left == right
            # Both calls receive the same original weight matrix.
            offset = (i - 5) % 8
            if i >= 5 and offset < 6 and spin and offset // 3 + 1 != spin:
                retained += 1
                ok = left == right == inputs[13 + offset]
            else:
                ok, error = harness.finite_match(left, right, TOL)
                if math.isfinite(error):
                    maximum = max(maximum, error)
            if not ok:
                bad = True
                if len(errors) < 8:
                    errors.append(dict(case=index, order=n, spin=spin, field=i, reference_bits=left, rust_bits=right))
        failed += bad
    return dict(cases=len(cases), failed_cases=failed, retained_values=retained,
                warnings=warnings, fallbacks=fallbacks, narrow_cases=narrow, output_values=values, exact_bit_matches=equal,
                maximum_finite_absolute_error=maximum, failure_examples=errors)


def coverage(report):
    counts = report["cases_by_spin"]
    size = report["cases"]
    return (isinstance(counts, dict) and core.case_coverage(("0", "1", "2"), counts)["complete"]
            and all(type(n) is int and n > 0 and 3 * n == size for n in counts.values())
            and all(row["retained_values"] == 4 * size and row["output_values"] == WIDTH * size
                    and row["narrow_cases"] == 3 and row["fallbacks"] >= 6
                    for row in report["comparisons"]))


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__), serial=True)
    cases = list(corpus())
    inputs = encode(cases)
    report = harness.metadata(compiler, env, __file__, RUST_FILES)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    report.update(cases=len(cases), comparisons=[], cases_by_spin=dict(Counter(str(spin) for _, spin, _ in cases)),
                  acceptance={"scaled": TOL, "inactive": "exact bits", "warnings": "spin, kind and order"},
                  corpus_sha256=harness.sha(inputs.encode()), oracle_driver_sha256=harness.sha(DRIVER.encode()),
                  scope="Serial PW, finite spectra, three bands and two weighted k points, energies in Ry")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=SOURCES, driver=DRIVER, cases=cases, inputs=inputs,
                            parse_output=parse_output, compare=compare,
                            flags=("-cpp", "-ffree-line-length-none", *harness.FP_FLAGS, *harness.SECTION_FLAGS))
    return harness.finish(args, report, values="output_values",
                          diagnostics=coverage(report))


if __name__ == "__main__":
    harness.cli(main, "PW Fermi energy")
