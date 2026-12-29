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

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile

from validate_cell import BRAVAIS, IDENTITY, INVALID_BRAVAIS, SHAPE, SOURCE_FILES, VECTOR_SEED
from validate_recips import REFERENCE_COMMIT, bits_float, float_bits, is_nan_bits, run


RUST_FILES = (
    "src/cell/wrappers.rs", "src/cell/generation.rs", "src/cell/volume.rs",
    "src/cell/conversions.rs", "src/cell/bravais.rs", "src/cell/mod.rs",
    "src/constants.rs", "src/diagnostics.rs", "src/lib.rs", "Cargo.toml", "Cargo.lock",
    "tools/cell_wrapper_probe.rs", "tools/validate_cell_wrappers.py",
    "tools/validate_cell.py", "tools/validate_recips.py",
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


def protocol(item):
    return (f"{item['op']} {item['ibrav']}" + "".join(f" {word:016x}" for word in item["bits"]) + "\n").encode("ascii")


def execute(executable, item, cwd, env):
    process = subprocess.run([str(executable)], cwd=cwd, env=env,
                             input=protocol(item), capture_output=True, check=False)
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


def rust_probe(repo, profile, env):
    command = ["cargo", "build", "--offline", "--locked", "--features", "oracle-probe", "--bin", "cell-wrapper-probe", "--message-format=json"]
    if profile == "release":
        command.append("--release")
    result = run(command, cwd=repo, env=env)
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "cell-wrapper-probe" and item.get("executable"):
            return Path(item["executable"])
    raise RuntimeError("Cargo did not report cell-wrapper-probe executable")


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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--profiles", choices=("both", "debug", "release"), default="both")
    parser.add_argument("--random-cases", type=int, default=64)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x57524150)
    parser.add_argument("--fortran-compiler", default="gfortran")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.random_cases < 0:
        parser.error("--random-cases must be nonnegative")
    repo = Path(__file__).resolve().parent.parent
    source = (args.source or repo.parent / "q-e-7.6").resolve()
    compiler = shutil.which(args.fortran_compiler)
    if not compiler:
        parser.error(f"Missing compiler: {args.fortran_compiler}")
    env = os.environ.copy()
    for key in ("RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        env.pop(key, None)
    env.update({"CARGO_ENCODED_RUSTFLAGS": "", "CARGO_BUILD_JOBS": "1", "CARGO_NET_OFFLINE": "true", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    profiles = ("debug", "release") if args.profiles == "both" else (args.profiles,)
    report = {
        "reference_commit": REFERENCE_COMMIT, "reference_repository": "pinned Git objects", "source_sha256": {},
        "rust_source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in RUST_FILES},
        "oracle_driver_sha256": hashlib.sha256(FORTRAN_DRIVER.encode("utf-8")).hexdigest(),
        "capture_shim_sha256": hashlib.sha256(CAPTURE_SHIM.encode("utf-8")).hexdigest(),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "rustc": run(["rustc", "--version"], cwd=repo).stdout.strip(),
        "cargo": run(["cargo", "--version"], cwd=repo).stdout.strip(), "python": platform.python_version(),
        "fortran_compiler": run([compiler, "--version"], cwd=repo).stdout.splitlines()[0],
        "rust_build_environment": {key: env.get(key) for key in ("CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_JOBS", "CARGO_NET_OFFLINE", "RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CARGO_BUILD_TARGET", "CARGO_TARGET_DIR")},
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
        for name in SOURCE_FILES:
            data = subprocess.run(["git", "-C", str(source), "show", f"{REFERENCE_COMMIT}:{name}"], capture_output=True, check=True, ).stdout
            (temp / Path(name).name).write_bytes(data)
            report["source_sha256"][name] = hashlib.sha256(data).hexdigest()
        (temp / "capture.f90").write_text(CAPTURE_SHIM, encoding="utf-8")
        (temp / "driver.f90").write_text(FORTRAN_DRIVER, encoding="utf-8")
        oracles = {}
        for optimization in ("-O0", "-O3"):
            flags = [optimization, "-std=f2008", "-ffree-line-length-none", "-ffp-contract=off", "-fno-fast-math"]
            executable = temp / ("oracle-" + optimization[1:])
            run([compiler, *flags, "kind.f90", "constants.f90", "io_global.f90", "capture.f90", "volume.f90", "latgen.f90", "driver.f90", "-o", executable], cwd=temp, env=env)
            oracles[optimization] = (executable, flags)
        generated = {}
        for ibrav in BRAVAIS:
            seed_case = case(f"seed-{ibrav}", "seed", "gen", ibrav, SHAPE + IDENTITY)
            seed_output = execute(oracles["-O0"][0], seed_case, temp, env)
            if seed_output["record"]["tag"] != "GEN":
                raise RuntimeError(f"Failed valid seed: {ibrav}")
            generated[ibrav] = tuple(bits_float(word) for word in seed_output["record"]["bits"][6:15])
        cases = make_corpus(args.seed, args.random_cases, generated)
        canonical = [{**item, "bits": [f"{word:016x}" for word in item["bits"]]} for item in cases]
        report["corpus_sha256"] = hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
        report["cases"] = len(cases)
        report["case_operations"] = dict(Counter(item["op"] for item in cases))
        report["case_categories"] = dict(Counter(item["category"] for item in cases))
        expected = {optimization: [execute(executable, item, temp, env) for item in cases] for optimization, (executable, _) in oracles.items()}
        for profile in profiles:
            executable = rust_probe(repo, profile, env)
            actual = [execute(executable, item, repo, env) for item in cases]
            for optimization, wanted in expected.items():
                entry = compare(cases, wanted, actual)
                entry.update({"rust_profile": profile, "fortran_flags": oracles[optimization][1]})
                report["comparisons"].append(entry)
    report["passed"] = all(row["failed_cases"] == 0 for row in report["comparisons"])
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.report.write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"cell wrapper validation failed: {error}", file=sys.stderr)
        sys.exit(2)
