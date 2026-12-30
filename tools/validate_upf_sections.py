#!/usr/bin/env python3
"""Compare complete UPF v1 sections with the pinned readers in a separate process."""

import oracle as harness
from validate_smearing import selected
from validate_upf import compare_dump, split_output


FIXTURE = "tests/fixtures/upf/synthetic-v1-nc.txt"
SOURCE = "upflib/read_upf_v1.f90"
SOURCES = tuple(f"upflib/{name}.f90" for name in ("upf_kinds", "upf_io", "pseudo_types", "upf_utils"))
FILES = ("src/upf/mod.rs", "src/upf/read_v1.rs", "src/upf/storage.rs", "src/upf/types.rs",
         "src/upf/utils.rs", "src/fortran/mod.rs", "src/fortran/array.rs", "src/fortran/chars.rs",
         "src/fortran/list_read.rs", "tools/upf_dump.rs", "tools/upf_sections_probe.rs")
SECTIONS = {"HEADER": "read_pseudo_header", "MESH": "read_pseudo_mesh", "LOCAL": "read_pseudo_local",
            "NONLOCAL": "read_pseudo_nl", "PSWFC": "read_pseudo_pswfc", "RHOATOM": "read_pseudo_rhoatom"}
ROUTINES = ("scan_begin", "scan_end", *SECTIONS.values())
REQUIRED = ("els", "lchi", "oc", "nchi", "epseu", "rcut_chi", "rcutus_chi", "r", "rab", "vloc",
            "kbeta", "lll", "beta", "dion", "rcut", "rcutus", "els_beta", "rinner", "qqq",
            "qfunc", "qfcoef", "chi", "rho_at")
# Twelve scalar words and 31 array elements for this one-projector fixture.
REAL_VALUES = 43


def driver_source(source, report):
    # Keep every selected procedure verbatim. The original file-wide scan
    # checks its character destination even after EOF. Here every scan has
    # an existing opening tag and the projector includes both cutoff radii.
    bodies = selected(source, report, SOURCE, "section_lines", *ROUTINES)
    dump = (harness.PROJECT / "tools/upf_dump.f90").read_text(encoding="utf-8")
    calls = []
    for tag, name in SECTIONS.items():
        calls.extend((f"  call scan_begin(iunps,'{tag}',.true.,ierr)",
                      f"  if (ierr /= 0) error stop 'opening {tag}'",
                      f"  call {name}(iunps,upf,ierr)",
                      f"  if (ierr /= 0) error stop 'reading {tag}'",
                      f"  call scan_end(iunps,'{tag}',ierr)",
                      f"  if (ierr /= 0) error stop 'closing {tag}'"))
    sections = "\n".join(calls)
    return f"""module section_readers
  use upf_kinds, only: DP
  use upf_io, only: stdout
  use pseudo_types, only: pseudo_upf
  use upf_utils, only: matches
  implicit none
contains
{bodies}
end module section_readers
{dump}
program upf_sections
  use iso_fortran_env, only: input_unit, output_unit
  use section_readers
  use upf_dump, only: seed_upf, dump_upf
  implicit none
  type(pseudo_upf) :: upf
  character(4096) :: filename
  integer :: iunps, ierr
  read(input_unit,'(A)') filename
  open(newunit=iunps,file=trim(filename),status='old',form='formatted',action='read')
  call seed_upf(upf)
{sections}
  close(iunps)
  write(output_unit,'(A)') '@@UPF_DUMP_BEGIN'
  call dump_upf(upf,ierr,.true.)
  write(output_unit,'(A)') '@@UPF_DUMP_END'
end program upf_sections
"""


def parse_output(output, cases):
    diagnostics, dump = split_output(output.encode("ascii"))
    if len(cases) != 1 or diagnostics or not dump or not dump.startswith(b"IERR 0\n"):
        raise RuntimeError("missing, unexpected or unsuccessful UPF section dump")
    if b"SKIP" in dump or b"UNDEFINED" in dump:
        raise RuntimeError("a complete UPF section must define every allocated field")
    allocated = [line[4:-2].decode("ascii") for line in dump.splitlines()
                 if line.startswith(b"upf.") and line.endswith(b" A")]
    if not harness.core.case_coverage(REQUIRED, allocated)["complete"]:
        raise RuntimeError("unexpected, missing or duplicated UPF section array")
    return dump


def compare(cases, expected, actual):
    row = compare_dump(expected, actual)
    if row.get("real_values") != REAL_VALUES:
        raise RuntimeError("incomplete UPF section numerical comparison")
    row.setdefault("explicit_skip_lines", 0)
    return dict(row, cases=len(cases), failed_cases=int(not row["passed"]))


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__), serial=True, c_locale=True)
    report = harness.metadata(compiler, env, __file__, FILES)
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/validate_upf.py", "tools/validate_smearing.py", "tools/upf_dump.f90")))
    driver = driver_source(source, report)
    fixture = harness.PROJECT / FIXTURE
    report.update(cases=1, comparisons=[], fixture=FIXTURE, routines=ROUTINES,
                  corpus_sha256=harness.sha(fixture.read_bytes()), oracle_driver_sha256=harness.sha(driver.encode()),
                  acceptance="Exact successful section statuses and complete state dump with no skipped fields",
                  scope="Synthetic v1 norm-conserving sections only. The file-wide reader remains a separate check.")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=SOURCES, driver=driver, cases=[FIXTURE], inputs=str(fixture) + "\n",
                            parse_output=parse_output, compare=compare,
                            flags=(*harness.FORTRAN_FLAGS, "-fcheck=bounds"))
    if harness.sha(fixture.read_bytes()) != report["corpus_sha256"]:
        raise RuntimeError("UPF section input changed during comparison")
    return harness.finish(args, report)


if __name__ == "__main__":
    harness.cli(main, "UPF v1 sections")
