#!/usr/bin/env python3
"""Validate latgen/remake_cell stdout, error timing and defined in/out values.

All five pinned Fortran files compile unchanged. Diagnostic shims only emit
@INFO markers or capture a fatal error and stop 86. Both harnesses use ordinary
stdout unit 6; exact stdout bytes and defined numerical outputs are compared.
The Rust probe maps its returned error to exit 86 solely for this test. MPI and
other output-unit routing are not integrated. Undefined Fortran outputs after
fatal errors, and new_alat for ibrav=0, are never read. Rust partial mutations are
recorded separately without treating them as successful reference outputs.
"""

from collections import Counter
from functools import partial
import math
from pathlib import Path
import random
import sys
import tempfile

import oracle as harness
from oracle import PROJECT as repo, bits_float, float_bits, is_nan_bits, run
from validate_cell import (
    BRAVAIS, IDENTITY, INVALID_BRAVAIS, SHAPE, SOURCE_FILES, VECTOR_SEED,
    compile_cell, protocol, record_cases,
)


RUST_FILES = (
    "src/cell/wrappers.rs", "src/cell/generation.rs", "src/cell/volume.rs",
    "src/cell/conversions.rs", "src/cell/bravais.rs", "src/cell/mod.rs",
    "src/constants.rs", "src/diagnostics.rs", "src/lib.rs", "Cargo.toml", "Cargo.lock",
    "tools/cell_wrapper_probe.rs", "tools/validate_cell_wrappers.py",
    "tools/validate_cell.py",
)
CAPTURE_SHIM = r"""module wrapper_capture
  use, intrinsic :: iso_fortran_env, only: output_unit, error_unit
  implicit none
contains
  function hex_text(text) result(encoded)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: encoded
    integer :: i
    allocate(character(len=2*len(text)) :: encoded)
    do i=1,len(text)
      write(encoded(2*i-1:2*i),'(Z2.2)') iachar(text(i:i))
    end do
  end function
end module

subroutine infomsg(routine,message)
  use wrapper_capture
  implicit none
  character(len=*), intent(in) :: routine,message
  write(output_unit,'(A)') '@INFO '//trim(routine)//':'//trim(message)
end subroutine

subroutine errore(routine,message,ierr)
  use wrapper_capture
  implicit none
  character(len=*), intent(in) :: routine,message
  integer, intent(in) :: ierr
  write(error_unit,'("@RESULT ERR ",I0,1X,A)') ierr,hex_text(trim(routine)//':'//trim(message))
  flush(output_unit)
  flush(error_unit)
  stop 86
end subroutine
"""

FORTRAN_DRIVER = r"""program wrapper_oracle
  use kinds, only: DP,i8b
  use wrapper_capture
  implicit none
  character(len=8192) :: line
  character(len=16) :: words(15),op
  character(len=256) :: errormsg
  integer(i8b) :: input_bits(15)
  real(DP) :: values(15),celldm(6),vectors(3,3),omega,new_alat
  integer :: status,ibrav,ninput,i,ierr
  if (storage_size(0.0_DP) /= 64 .or. digits(0.0_DP) /= 53 .or. &
      radix(0.0_DP) /= 2 .or. maxexponent(0.0_DP) /= 1024 .or. &
      minexponent(0.0_DP) /= -1021 .or. bit_size(0_i8b) /= 64) &
      error stop 'Oracle requires IEEE binary64 DP and 64-bit i8b'
  read(input_unit(),'(A)',iostat=status) line
  if (status /= 0) error stop 'Missing input'
  read(line,*,iostat=status) op,ibrav
  if (status /= 0) error stop 'Invalid operation/index'
  select case(trim(op))
  case('gen','latgen'); ninput=15
  case('remake'); ninput=10
  case default; error stop 'Unknown operation'
  end select
  read(line,*,iostat=status) op,ibrav,words(1:ninput)
  if (status /= 0) error stop 'Missing values'
  do i=1,ninput
    read(words(i),'(Z16)',iostat=status) input_bits(i)
    if (status /= 0) error stop 'Invalid hexadecimal value'
  end do
  values(1:ninput)=transfer(input_bits(1:ninput),[0.0_DP],ninput)
  select case(trim(op))
  case('gen')
    celldm=values(1:6)
    vectors=reshape(values(7:15),[3,3])
    call latgen_lib(ibrav,celldm,vectors(:,1),vectors(:,2),vectors(:,3),omega,ierr,errormsg)
    if (ierr /= 0) error stop 'Valid seed generation failed'
    call result('GEN',[celldm,reshape(vectors,[9]),omega])
  case('latgen')
    celldm=values(1:6)
    vectors=reshape(values(7:15),[3,3])
    call latgen(ibrav,celldm,vectors(:,1),vectors(:,2),vectors(:,3),omega)
    call result('LATGEN',[celldm,reshape(vectors,[9]),omega])
  case('remake')
    vectors=reshape(values(2:10),[3,3])
    call remake_cell(ibrav,values(1),vectors(:,1),vectors(:,2),vectors(:,3),new_alat)
    if (ibrav == 0) then
      ! INTENT(OUT) new_alat is undefined on this original early return.
      call result('NA',reshape(vectors,[9]))
    else
      call result('SET',[reshape(vectors,[9]),new_alat])
    end if
  end select
contains
  integer function input_unit()
    use, intrinsic :: iso_fortran_env, only: unit=>input_unit
    input_unit=unit
  end function
  subroutine result(tag,outputs)
    character(len=*),intent(in) :: tag
    real(DP),intent(in) :: outputs(:)
    integer(i8b) :: bits(size(outputs))
    integer :: j
    bits=transfer(outputs,bits)
    write(error_unit,'("@RESULT OK ",A,1X,I0)',advance='no') tag,size(outputs)
    do j=1,size(outputs)
      write(error_unit,'(1X,Z16.16)',advance='no') bits(j)
    end do
    write(error_unit,'(A)') ''
  end subroutine
end program
"""


def case(name, category, op, ibrav, values, *, raw=False):
    return {"name": name, "category": category, "op": op, "ibrav": ibrav,
            "bits": tuple(values) if raw else tuple(float_bits(x) for x in values)}


def execute(executable, item, cwd, env):
    process = run([executable], cwd, protocol(item).encode("ascii"), env, check=False, text=False)
    lines = process.stderr.decode("ascii").splitlines()
    records = [line for line in lines if line.startswith("@RESULT ")]
    if len(records) != 1 or process.returncode not in (0, 86):
        raise RuntimeError(f"Case {item['name']}: exit {process.returncode}, invalid result\n{process.stdout!r}\n{process.stderr!r}")
    words = records[0].split()
    if words[1] == "ERR" and len(words) == 4:
        record = {"kind": "ERR", "code": int(words[2]), "error": bytes.fromhex(words[3]).decode("ascii"), "tag": "", "bits": ()}
    elif words[1] == "OK" and len(words) >= 4 and len(words) == int(words[3]) + 4:
        record = {"kind": "OK", "code": 0, "error": "", "tag": words[2], "bits": tuple(int(word, 16) for word in words[4:])}
    else:
        raise RuntimeError(f"Case {item['name']}: malformed result {records[0]!r}")
    partial = [line for line in lines if line.startswith("@RUST_PARTIAL ")]
    return {"exit_code": process.returncode, "stdout": process.stdout, "record": record,
            "partial": partial, "other_stderr": [line for line in lines if not line.startswith(("@RESULT ", "@RUST_PARTIAL "))]}


def make_corpus(seed, random_cases, generated):
    cases = []
    for ibrav, physical in generated.items():
        cases.append(case(f"latgen-valid-{ibrav}", "valid-bravais", "latgen", ibrav, SHAPE + IDENTITY))
        for alat in (0.5, 1.0, 2.0, 3.0, 1.0e8):
            vectors = tuple(value / alat for value in physical)
            cases.append(case(f"remake-valid-{ibrav}-{alat}", "valid-bravais", "remake", ibrav, (alat,) + vectors))
        normalized = tuple(value / 2.0 for value in physical)
        flipped = tuple(-value if index < 3 else value for index, value in enumerate(normalized))
        cases.append(case(f"remake-left-handed-{ibrav}", "left-handed", "remake", ibrav, (2.0,) + flipped))
        deformed = list(normalized)
        deformed[0] = deformed[0] * 1.1 + 0.01
        deformed[4] *= 0.97
        cases.append(case(f"remake-deformed-{ibrav}", "deformed", "remake", ibrav, (2.0,) + tuple(deformed)))
        cases.append(case(f"remake-unnormalized-{ibrav}", "unnormalized", "remake", ibrav, (3.0,) + physical))
    for ibrav in INVALID_BRAVAIS:
        cases.append(case(f"latgen-invalid-{ibrav}", "invalid-bravais", "latgen", ibrav, SHAPE + IDENTITY))
        cases.append(case(f"remake-invalid-{ibrav}", "invalid-bravais", "remake", ibrav, (2.0,) + VECTOR_SEED))
    for ibrav in BRAVAIS:
        for scale in (-2.0, 0.0):
            cases.append(case(f"latgen-scale-{ibrav}-{scale}", "latgen-error-warning", "latgen", ibrav, (scale,) + SHAPE[1:] + IDENTITY))
        if ibrav != 0:
            cases.append(case(f"remake-zero-{ibrav}", "error-log-order", "remake", ibrav, (1.0,) + (0.0,) * 9))
    for index, vectors in enumerate((IDENTITY, (0.0,) * 9, (-0.0,) * 9, VECTOR_SEED)):
        for alat in (0.0, -0.0, -2.0, math.nan, math.inf, -math.inf):
            cases.append(case(f"remake-ieee-{index}-{alat}", "ieee-values", "remake", 1, (alat,) + vectors))
            cases.append(case(f"remake-free-{index}-{alat}", "free-undefined-new-alat", "remake", 0, (alat,) + vectors))
    values = (0.0, -0.0, 1.0 / 512.0, -1.0 / 512.0, -1.0 / 256.0,
              1.0e5, -1.0e5, 1.0e6, -1.0e6, 1.0e7, -1.0e7,
              1.0e10, 1.0e308, math.ulp(0.0), sys.float_info.min, math.nan, math.inf, -math.inf)
    for index, value in enumerate(values):
        vectors = (value,) + IDENTITY[1:]
        cases.append(case(f"format-first-{index}", "format-boundaries", "remake", 1, (1.0,) + vectors))
        scaled = tuple(value if i in (0, 4, 8) else -0.0 for i in range(9))
        cases.append(case(f"format-diagonal-{index}", "format-boundaries", "remake", 1, (1.0,) + scaled))
    for ibrav in (0, -13, 8, 14):
        for parameter in range(6):
            shape = list(SHAPE)
            shape[parameter] = 1.0 if parameter > 2 else 0.0
            cases.append(case(f"latgen-invalid-shape-{ibrav}-{parameter}", "latgen-error-warning", "latgen", ibrav, tuple(shape) + IDENTITY))
    rng = random.Random(seed)
    for index in range(random_cases):
        ibrav = rng.choice(BRAVAIS)
        alat = rng.uniform(0.1, 10.0)
        vectors = tuple(rng.uniform(-5.0, 5.0) for _ in range(9))
        cases.append(case(f"random-remake-{index}", "random-remake", "remake", ibrav, (alat,) + vectors))
    return cases


def compare(cases, expected, actual):
    counts = Counter()
    failures = []
    partial_records = []
    for item, wanted, got in zip(cases, expected, actual):
        issues = []
        counts["cases"] += 1
        counts["fatal_cases"] += int(wanted["record"]["kind"] == "ERR")
        if wanted["exit_code"] != got["exit_code"]:
            counts["exit_code_mismatches"] += 1
            issues.append({"field": "exit_code", "fortran": wanted["exit_code"], "rust": got["exit_code"]})
        counts["stdout_bytes"] += len(wanted["stdout"])
        if wanted["stdout"] != got["stdout"]:
            counts["stdout_mismatches"] += 1
            issues.append({"field": "stdout", "fortran": wanted["stdout"].decode("ascii"), "rust": got["stdout"].decode("ascii")})
        else:
            counts["stdout_exact_matches"] += 1
        for key in ("kind", "code", "error", "tag"):
            if wanted["record"][key] != got["record"][key]:
                counts["metadata_mismatches"] += 1
                issues.append({"field": key, "fortran": wanted["record"][key], "rust": got["record"][key]})
        left_bits, right_bits = wanted["record"]["bits"], got["record"]["bits"]
        if len(left_bits) != len(right_bits):
            counts["length_mismatches"] += 1
            issues.append({"field": "nfloat", "fortran": len(left_bits), "rust": len(right_bits)})
        for index, (left, right) in enumerate(zip(left_bits, right_bits)):
            counts["float_values"] += 1
            if left == right:
                counts["exact_bit_matches"] += 1
            elif is_nan_bits(left) and is_nan_bits(right):
                counts["differing_nan_bits"] += 1
                counts["differing_nan_signs"] += int((left >> 63) != (right >> 63))
                counts["differing_nan_payloads"] += int((left & 0x000FFFFFFFFFFFFF) != (right & 0x000FFFFFFFFFFFFF))
            else:
                counts["float_mismatches"] += 1
                issues.append({"field": f"float[{index}]", "fortran": f"{left:016x}", "rust": f"{right:016x}"})
        if got["partial"]:
            partial_records.append({"case": item["name"], "rust_partial_not_compared": got["partial"]})
        if issues:
            counts["failed_cases"] += 1
            if len(failures) < 16:
                failures.append({"case": item["name"], "op": item["op"], "ibrav": item["ibrav"], "input_bits": [f"{word:016x}" for word in item["bits"]], "issues": issues})
    for key in ("fatal_cases", "failed_cases", "stdout_mismatches", "exit_code_mismatches", "metadata_mismatches", "length_mismatches", "float_mismatches", "differing_nan_bits", "differing_nan_signs", "differing_nan_payloads"):
        counts.setdefault(key, 0)
    return {**counts, "failure_examples": failures, "rust_partial_records": partial_records}


def main():
    parser = harness.comparison_parser(__doc__, seed=0x57524150, random_cases=64, required_report=True)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    report = {
        **harness.metadata(compiler, env, __file__, RUST_FILES),
        "acceptance": "Exact stdout bytes at unit 6, exit/error identity, defined output non-NaN bitwise equality and NaN classification.",
        "seed": args.seed, "comparisons": [],
        "limits": [
            "Original latgen/remake_cell numerical routines and WRITE statements execute unchanged; capture shims replace diagnostic presentation and fatal termination only.",
            "Info messages use explicit @INFO markers; this does not validate the original infomsg renderer or MPI behavior.",
            "Both usual stdout routes use unit 6. Routing io_global::stdout to another unit is not covered.",
            "Rust APIs return errors; only the test probe converts them to exit 86 to compare the captured Fortran stop. QE/MPI runtime termination is unimplemented.",
            "No undefined Fortran output is read on fatal errors. Rust partial mutations are recorded as unverified, and ibrav=0 new_alat is NA on both sides.",
            "Discrepancy is checked through the original exact formatted WRITE; it is a Rust-only return field and not a Fortran output argument.",
            "Invalid i32::MIN ABS behavior is GNU Fortran implementation evidence, not a Fortran-standard guarantee.",
        ],
    }
    with tempfile.TemporaryDirectory(prefix="qe-rs-wrappers-") as temporary:
        temp = Path(temporary)
        files = harness.stage_sources(source, temp, SOURCE_FILES, report)
        oracles = compile_cell(compiler, temp, files, env, report, CAPTURE_SHIM, FORTRAN_DRIVER)
        generated = {}
        for ibrav in BRAVAIS:
            seed_case = case(f"seed-{ibrav}", "seed", "gen", ibrav, SHAPE + IDENTITY)
            seed_output = execute(oracles["-O0"][0], seed_case, temp, env)
            if seed_output["record"]["tag"] != "GEN":
                raise RuntimeError(f"Failed valid seed: {ibrav}")
            generated[ibrav] = tuple(bits_float(word) for word in seed_output["record"]["bits"][6:15])
        cases = make_corpus(args.seed, args.random_cases, generated)
        record_cases(report, cases)

        def evaluate(executable, cwd):
            return harness.map_cases(partial(execute, executable, cwd=cwd, env=env), cases, env)

        expected = {opt: evaluate(executable, temp) for opt, (executable, _) in oracles.items()}
        for profile in args.profiles:
            executable = harness.build_rust(repo, profile, harness.probe_name(__file__), env)
            actual = evaluate(executable, repo)
            harness.compare_profile(report, profile, oracles, cases, expected, actual, compare)
    return harness.finish(args, report)


if __name__ == "__main__":
    harness.cli(main, "cell wrapper")
