#!/usr/bin/env python3
"""Compare defined UPF v1 sections with the pinned readers in a separate process."""

import json
import oracle as harness
from validate_smearing import selected
from validate_upf import FIXTURES, compare_dump, split_output


FIXTURE = "tests/fixtures/upf/synthetic-v1-nc.txt"
SOURCE = "upflib/read_upf_v1.f90"
SOURCES = tuple(f"upflib/{name}.f90" for name in ("upf_kinds", "upf_io", "pseudo_types", "upf_utils"))
FILES = ("src/upf/mod.rs", "src/upf/read_v1.rs", "src/upf/storage.rs", "src/upf/types.rs",
         "src/upf/utils.rs", "src/fortran/mod.rs", "src/fortran/array.rs", "src/fortran/chars.rs",
         "src/fortran/list_read.rs", "tools/upf_dump.rs", "tools/upf_sections_probe.rs")
SECTIONS = {"HEADER": "read_pseudo_header", "MESH": "read_pseudo_mesh", "LOCAL": "read_pseudo_local",
            "NONLOCAL": "read_pseudo_nl", "PSWFC": "read_pseudo_pswfc", "RHOATOM": "read_pseudo_rhoatom"}
ROUTINES = ("scan_begin", "scan_end", *SECTIONS.values(), "read_pseudo_ppinfo")
REQUIRED = ("els", "lchi", "oc", "nchi", "epseu", "rcut_chi", "rcutus_chi", "r", "rab", "vloc",
            "kbeta", "lll", "beta", "dion", "rcut", "rcutus", "els_beta", "rinner", "qqq",
            "qfunc", "qfcoef", "chi", "rho_at")
INFO = ("els_beta","rcut","rcutus")
NUMERIC = tuple(name for name in REQUIRED if name not in INFO)
# Each independent state dump includes twelve initialized scalar words.
# Separate the actual radial data and PP_INFO from the absent BETA tails.
OBSERVATIONS = {
    FIXTURE: (("complete", REQUIRED, 43),),
    "tests/fixtures/upf/C.UPF": (("numerical", NUMERIC, 5579), ("PP_INFO", INFO, 16)),
    "tests/fixtures/upf/Rh.pbe-rrkjus_lb.UPF": (("numerical", NUMERIC, 22409), ("PP_INFO", INFO, 18)),
}
REAL_VALUES = sum(count for outputs in OBSERVATIONS.values() for _, _, count in outputs)


def radial_sections(source, report):
    """Exercise only the independent numerical records of two older files.

    Use the pinned declarations, allocation and read loops. Neither a
    radius nor an orbital label occurs between the numerical BETA prefix
    and its closing tag. Verify that boundary before reading DIJ and QIJ.
    No failed radius READ, undefined file position or recovered value is
    involved in these reference observations.
    """
    lines = harness.pinned_blob(source, SOURCE).decode().splitlines(keepends=True)
    spans = report["numerical_nonlocal_lines"] = [(392,405),(424,427),(432,435),(440,446),(452,555)]
    if "upf%rcutus(nb)" not in lines[447] or "upf%els_beta(nb)" not in lines[448]:
        raise RuntimeError("unexpected v1 projector record layout")
    parts = ["".join(lines[first-1:last]) for first,last in spans]
    return ("subroutine numerical_nonlocal(iunps,upf,ierr)\n" + "".join(parts[:-1]) + """
     read(iunps,'(a)') dummy
     if(trim(adjustl(dummy))/='</PP_BETA>') error stop 'expected absent BETA tail'
""" + parts[-1] + "end subroutine numerical_nonlocal\n")


def driver_source(source, report):
    # The ordinary reader still runs separately on the original files.
    # Every section scan below has an existing opening tag.
    bodies = selected(source, report, SOURCE, "section_lines", *ROUTINES)
    dump = (harness.PROJECT / "tools/upf_dump.f90").read_text(encoding="utf-8")
    calls = []
    for tag, name in SECTIONS.items():
        invoke = f"  call {name}(iunps,upf,ierr)"
        if tag == "NONLOCAL":
            invoke = "  if (complete) then\n" + invoke + "\n  else\n    call numerical_nonlocal(iunps,upf,ierr)\n  end if"
        calls.extend((f"  call scan_begin(iunps,'{tag}',.true.,ierr)",
                      f"  if (ierr /= 0) error stop 'opening {tag}'",
                      invoke,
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
{radial_sections(source, report)}
end module section_readers
{dump}
program upf_sections
  use iso_fortran_env, only: input_unit, output_unit, iostat_end
  use section_readers
  use upf_dump, only: seed_upf, dump_upf
  implicit none
  character(4096) :: filename
  integer :: mode,status
  do
    read(input_unit,'(i1,1x,a)',iostat=status) mode,filename
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid section input'
    call observe(mode==0)
  end do
contains
subroutine observe(complete)
  logical, intent(in) :: complete
  type(pseudo_upf) :: upf,info
  integer :: iunps,ierr,n
  open(newunit=iunps,file=trim(filename),status='old',form='formatted',action='read')
  call seed_upf(upf)
{sections}
  call emit(upf)
  if (.not.complete) then
    call seed_upf(info)
    n=upf%nbeta
    info%nbeta=n
    allocate(info%rcut(n),info%rcutus(n),info%els_beta(n))
    call scan_begin(iunps,'INFO',.true.,ierr)
    if (ierr/=0) error stop 'opening PP_INFO'
    call read_pseudo_ppinfo(iunps,info,ierr)
    if (ierr/=0) error stop 'reading PP_INFO'
    call emit(info)
  end if
  close(iunps)
end subroutine
subroutine emit(state)
  type(pseudo_upf),intent(in) :: state
  write(output_unit,'(A)') '@@UPF_DUMP_BEGIN'
  call dump_upf(state,0,.true.)
  write(output_unit,'(A)') '@@UPF_DUMP_END'
  write(output_unit,'(A)') '@@SECTION_END'
end subroutine
end program upf_sections
"""


def parse_frame(output, required):
    diagnostics, dump = split_output(output.encode("ascii"))
    if diagnostics or not dump or not dump.startswith(b"IERR 0\n"):
        raise RuntimeError("missing, unexpected or unsuccessful UPF section dump")
    if b"SKIP" in dump or b"UNDEFINED" in dump:
        raise RuntimeError("a complete UPF section must define every allocated field")
    allocated = [line[4:-2].decode("ascii") for line in dump.splitlines()
                 if line.startswith(b"upf.") and line.endswith(b" A")]
    if not harness.core.case_coverage(required, allocated)["complete"]:
        raise RuntimeError("unexpected, missing or duplicated UPF section array")
    return dump


def parse_output(output, cases):
    frames = output.split("@@SECTION_END\n")
    if frames.pop():
        raise RuntimeError("trailing or incomplete UPF section output")
    required = [arrays for case in cases for _,arrays,_ in OBSERVATIONS[case]]
    return [parse_frame(frame, arrays) for frame,arrays in zip(frames,required,strict=True)]


def compare(cases, expected, actual):
    observations = {}
    failed = set()
    outputs = [(case,role,count) for case in cases for role,_,count in OBSERVATIONS[case]]
    for (case,role,count),ref,got in zip(outputs,expected,actual,strict=True):
        row = compare_dump(ref,got)
        if row.get("real_values") != count:
            raise RuntimeError(f"incomplete UPF section numerical comparison for {case} {role}")
        if not row["passed"]:
            failed.add(case)
        observations[case+"#"+role] = row
    totals = {key:sum(row.get(key,0) for row in observations.values())
              for key in ("lines","real_values","real_bit_matches","explicit_skip_lines")}
    return dict(cases=len(cases), failed_cases=len(failed), observations=observations, **totals)


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__), serial=True, c_locale=True)
    report = harness.metadata(compiler, env, __file__, FILES)
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/validate_upf.py", "tools/validate_smearing.py", "tools/upf_dump.f90")))
    driver = driver_source(source, report)
    cases = list(OBSERVATIONS)
    inputs = harness.source_hashes(cases)
    for name,path,blob,kind in FIXTURES:
        if kind.startswith("v1"):
            raw = harness.pinned_blob(source,path,expected=blob)
            digest = report["source_sha256"][path] = harness.sha(raw)
            if inputs["tests/fixtures/upf/"+name]!=digest:
                raise RuntimeError("legacy fixture does not match the pinned input")
    requests = "".join(f"{int(case!=FIXTURE)} {harness.PROJECT / case}\n" for case in cases)
    report.update(cases=len(cases), comparisons=[], fixtures=inputs, routines=ROUTINES,
                  corpus_sha256=harness.sha(json.dumps(inputs,sort_keys=True).encode()),
                  oracle_driver_sha256=harness.sha(driver.encode()),
                  acceptance="Exact complete dumps of the specified section states, including bounds and defined values",
                  scope="Synthetic v1 NC and the numerical records of C and Rh. PP_INFO is a separate state. "
                        "The comparison of the file-wide reader covers the READ that fails at the BETA tails.")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=SOURCES, driver=driver, cases=cases, inputs=requests,
                            parse_output=parse_output, compare=compare,
                            flags=(*harness.FORTRAN_FLAGS, "-fcheck=bounds"))
    if harness.source_hashes(cases) != inputs:
        raise RuntimeError("UPF section input changed during comparison")
    return harness.finish(args, report)


if __name__ == "__main__":
    harness.cli(main, "UPF v1 sections")
