"""Compare PW integer occupations and Fermi energies in the serial insulator branches."""
from functools import partial
import math

import oracle as harness
from validate_smearing import ERROR_DRIVER, POOL_SOURCES, encode

SOURCES = ("Modules/kind.f90", "Modules/parameters.f90", "Modules/noncol.f90",
           *POOL_SOURCES, "PW/src/iweights.f90")
WEIGHTS = "PW/src/weights.f90"
RUST_FILES = ("src/pw/mod.rs", "src/pw/sumkg.rs", "src/pw/iweights.rs", "src/pw/kinetic.rs",
              "src/fortran/mod.rs", "src/fortran/array.rs", "tools/iweights_probe.rs")
WIDTH = harness.VECTOR_WIDTHS["iweights"]
HEADER = """program integer_occupations
  use kinds, only: DP, i8b
  use noncollin_module, only: noncolin
  use iso_fortran_env, only: iostat_end, input_unit, output_unit
  implicit none
  integer, parameter :: nks=4, nbnd=3, isk(nks)=[1,2,1,2]
  integer :: nc, split, status
  integer(i8b) :: words(23)
  logical :: two_fermi_energies
  real(DP) :: v(23), results(32), et(nbnd,nks), wk(nks), wg(nbnd,nks), saved(nbnd,nks)
  real(DP) :: nelec, nelup, neldw, ef, ef_up, ef_dw, demet
  do
    read(input_unit, *, iostat=status) nc, split
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid header'
    read(input_unit, '(23(Z16,1X))') words
    v = transfer(words, v)
    noncolin = nc == 1
    two_fermi_energies = split == 1
    nelec = v(1)
    nelup = v(2)
    neldw = v(3)
    wk = v(4:7)
    et = reshape(v(8:19), shape(et))
"""
FOOTER = """    write(output_unit, '(32(Z16.16,1X))') transfer(results, words, 32)
  end do
end program integer_occupations
""" + ERROR_DRIVER


def reference_driver(source, report):
    """Use both original integer branches with the full original iweights routines."""
    raw = harness.pinned_blob(source, WEIGHTS)
    report["source_sha256"][WEIGHTS] = harness.sha(raw)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    lines = raw.decode().splitlines(keepends=True)
    # Each span gives the demet initialization, start of the two-spin test,
    # first spin call and end of that conditional in the pinned file.
    spans = report["integer_branch_lines"] = {"weights": [42, 168, 170, 181],
                                               "weights_only": [228, 330, 332, 339]}
    driver = [HEADER]
    for offset, (reset, first, up, end) in zip((0, 16), spans.values(), strict=True):
        if lines[end - 1].strip().lower() != "endif" or "nelup" not in lines[up - 1]:
            raise ValueError("unexpected integer occupation branch")
        driver.append("    ef=v(20)\n    ef_up=v(21)\n    ef_dw=v(22)\n    demet=v(23)\n")
        driver.append(lines[reset - 1])
        driver.extend(lines[first - 1:up])
        # INTENT(OUT) on iweights_only leaves unselected columns undefined.
        # Observe each spin immediately, before the other spin's call.
        driver.append("           saved(:,1::2) = wg(:,1::2)\n")
        driver.append(lines[up])
        driver.append("           saved(:,2::2) = wg(:,2::2)\n")
        driver.extend(lines[up + 1:end])
        driver.append("    if (.not. two_fermi_energies) saved = wg\n")
        driver.append(f"    results({offset + 1}:{offset + 16}) = [ef, ef_up, ef_dw, demet, saved]\n")
    return "".join(driver) + FOOTER


def corpus():
    # Half-integer crossings distinguish NINT(nelec)/degspin from rounding
    # after division. The zero-weight k point carries the highest energy.
    counts = [-1.0, 0.0, 1.0, 3.0, 6.0, 9.0]
    for edge in (0.5, 1.5, 2.5, 3.5, 5.5):
        counts.extend((math.nextafter(edge, 0), edge, math.nextafter(edge, math.inf)))
    et = (-4.0, -1.0, 1.0, -6.0, -2.5, 2.0, 8.0, 9.0, 10.0, -5.0, -2.0, 1.5)
    for nc in (0, 1):
        for split in (0, 1):
            for wk in ((0.25, 0.5, -0.0, 0.25), (0.5, 0.0, 0.25, -0.25)):
                for nelec, neldw in zip(counts, reversed(counts), strict=True):
                    values = (nelec, nelec, neldw, *wk, *et, -0.0, 11.0, -13.0, 31.0)
                    yield nc, split, tuple(map(harness.float_bits, values))


def compare(cases, expected, actual):
    named = [(f"{i}-{nc}-{split}", split, bits) for i, (nc, split, bits) in enumerate(cases)]
    row = harness.compare_words(named, expected, actual, "bitwise")
    row.update(cases=len(cases), failed_cases=sum(a != b for a, b in zip(expected, actual, strict=True)))
    return row


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__), serial=True)
    report = harness.metadata(compiler, env, __file__, RUST_FILES)
    driver = reference_driver(source, report)
    cases = list(corpus())
    inputs = encode(cases)
    report.update(cases=len(cases), comparisons=[], oracle_driver_sha256=harness.sha(driver.encode()),
                  corpus_sha256=harness.sha(inputs.encode()), acceptance="Exact binary64 words including signed zeros",
                  scope="Serial insulator branches, four k points and three bands. Each selected column is observed "
                        "before the next INTENT(OUT) call. Communication and other branches are excluded.")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=SOURCES, driver=driver, cases=cases, inputs=inputs,
                            parse_output=partial(harness.parse_hex_records, width=WIDTH), compare=compare,
                            flags=("-cpp", *harness.FORTRAN_FLAGS, *harness.SECTION_FLAGS))
    return harness.finish(args, report, failures="failures", values="output_values")


if __name__ == "__main__":
    harness.cli(main, "PW integer occupations")
