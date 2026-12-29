#!/usr/bin/env python3
"""Differentially validate QE cell routines and all 56 scalar constants.

Unmodified, commit-pinned Fortran files perform all reference calculations in
separate processes. Only infomsg/errore presentation and termination are captured.
Non-NaN bits, including signed zero and infinity, must match exactly; NaN pairs
may differ in payload/sign. Status codes and diagnostic strings must match.
Fatal abc2celldm cases run individually: the oracle shim stops with code 86,
whereas the Rust Result API is printed as ERR by a normally exiting probe.
This validates error identity and early return, not QE MPI/global termination.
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
import re
import shutil
import subprocess
import sys
import tempfile

from validate_recips import REFERENCE_COMMIT, bits_float, float_bits, is_nan_bits, run


SOURCE_FILES = tuple("Modules/" + name + ".f90" for name in (
    "kind", "constants", "io_global", "volume", "latgen",
))
RUST_FILES = (
    "src/cell/generation.rs", "src/cell/volume.rs", "src/cell/conversions.rs",
    "src/cell/bravais.rs", "src/constants.rs", "src/diagnostics.rs",
    "tools/cell_probe.rs", "tools/validate_cell.py", "tools/validate_recips.py",
    "Cargo.toml", "Cargo.lock",
)
BRAVAIS = (0, 1, 2, 3, -3, 4, 5, -5, 6, 7, 8, 9, -9, 91, 10, 11, 12, -12, 13, -13, 14)
INVALID_BRAVAIS = (-91, -14, -4, 15, 99, 2147483647, -2147483648)
IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
SHAPE = (2.0, 1.5, 2.5, 0.2, -0.3, 0.4)
VECTOR_SEED = (2.0, 0.2, 0.3, 0.4, 3.0, 0.5, 0.6, 0.7, 4.0)

CAPTURE_SHIM = r"""module oracle_capture
  use, intrinsic :: iso_fortran_env, only: output_unit
  implicit none
  character(len=:), allocatable :: captured_info
contains
  function hex_text(text) result(encoded)
    character(len=*), intent(in) :: text
    character(len=:), allocatable :: encoded
    integer :: i
    if (len(text) == 0) then
      encoded = '-'
    else
      allocate(character(len=2*len(text)) :: encoded)
      do i=1,len(text)
        write(encoded(2*i-1:2*i),'(Z2.2)') iachar(text(i:i))
      end do
    end if
  end function
end module

subroutine infomsg(routine, message)
  use oracle_capture
  implicit none
  character(len=*), intent(in) :: routine, message
  if (len(captured_info) /= 0) captured_info = captured_info // new_line('a')
  captured_info = captured_info // trim(routine) // ':' // trim(message)
end subroutine

subroutine errore(routine, message, ierr)
  use oracle_capture
  implicit none
  character(len=*), intent(in) :: routine, message
  integer, intent(in) :: ierr
  write(output_unit,'("ERR ",I0,1X,A)') ierr, hex_text(trim(routine)//':'//trim(message))
  flush(output_unit)
  stop 86
end subroutine
"""

DRIVER_TEMPLATE = r"""program cell_oracle
  use kinds, only: DP, i8b
  use constants
  use oracle_capture
  use, intrinsic :: iso_fortran_env, only: input_unit, iostat_end
  implicit none
  character(len=8192) :: line
  character(len=16) :: words(64)
  character(len=16) :: op
  character(len=256) :: errormsg
  integer(i8b) :: input_bits(64), output_bits(64)
  real(DP) :: values(64), outputs(64), celldm(6), vectors(3,3), omega
  integer :: status, ibrav, code, ninput, noutput, i
  integer, external :: at2ibrav
  if (storage_size(0.0_DP) /= 64 .or. digits(0.0_DP) /= 53 .or. &
      radix(0.0_DP) /= 2 .or. maxexponent(0.0_DP) /= 1024 .or. &
      minexponent(0.0_DP) /= -1021 .or. bit_size(0_i8b) /= 64) &
      error stop 'Oracle requires IEEE binary64 DP and 64-bit i8b'
  do
    read(input_unit,'(A)',iostat=status) line
    if (status == iostat_end) exit
    if (status /= 0) error stop 'Invalid input line'
    read(line,*,iostat=status) op, ibrav
    if (status /= 0) error stop 'Invalid operation/index'
    select case(trim(op))
    case('gen'); ninput=15
    case('vol','at'); ninput=10
    case('identify'); ninput=9
    case('abc','toabc'); ninput=6
    case('constants'); ninput=0
    case default; error stop 'Unknown operation'
    end select
    if (ninput > 0) then
      read(line,*,iostat=status) op, ibrav, words(1:ninput)
      if (status /= 0) error stop 'Missing values'
      do i=1,ninput
        read(words(i),'(Z16)',iostat=status) input_bits(i)
        if (status /= 0) error stop 'Invalid hexadecimal word'
      end do
      values(1:ninput) = transfer(input_bits(1:ninput), [0.0_DP], ninput)
    end if
    captured_info=''
    errormsg=''
    code=0
    noutput=0
    select case(trim(op))
    case('gen')
      celldm=values(1:6)
      vectors=reshape(values(7:15),[3,3])
      call latgen_lib(ibrav,celldm,vectors(:,1),vectors(:,2),vectors(:,3),omega,code,errormsg)
      noutput=16
      outputs(1:6)=celldm
      outputs(7:15)=reshape(vectors,[9])
      outputs(16)=omega
    case('vol')
      vectors=reshape(values(2:10),[3,3])
      call volume(values(1),vectors(:,1),vectors(:,2),vectors(:,3),omega)
      noutput=1
      outputs(1)=omega
    case('at')
      vectors=reshape(values(2:10),[3,3])
      call at2celldm(ibrav,values(1),vectors(:,1),vectors(:,2),vectors(:,3),celldm)
      noutput=6
      outputs(1:6)=celldm
    case('identify')
      vectors=reshape(values(1:9),[3,3])
      code=at2ibrav(vectors(:,1),vectors(:,2),vectors(:,3))
    case('abc')
      call abc2celldm(ibrav,values(1),values(2),values(3),values(4),values(5),values(6),celldm)
      noutput=6
      outputs(1:6)=celldm
    case('toabc')
      call celldm2abc(ibrav,values(1:6),outputs(1),outputs(2),outputs(3),outputs(4),outputs(5),outputs(6))
      noutput=6
    case('constants')
      noutput=56
      outputs(1:56)=[@CONSTANTS@]
    end select
    write(output_unit,'("OK ",I0,1X,A,1X,A,1X,I0)',advance='no') &
        code, hex_text(trim(errormsg)), hex_text(captured_info), noutput
    if (noutput > 0) then
      output_bits(1:noutput)=transfer(outputs(1:noutput),output_bits(1:noutput))
      do i=1,noutput
        write(output_unit,'(1X,Z16.16)',advance='no') output_bits(i)
      end do
    end if
    write(output_unit,'(A)') ''
  end do
end program
"""


def add_case(cases, name, category, operation, ibrav, values, *, raw=False):
    words = tuple(values) if raw else tuple(float_bits(x) for x in values)
    fatal = operation == "abc" and (
        bits_float(words[0]) <= 0.0 or bits_float(words[1]) < 0.0
        or bits_float(words[2]) < 0.0
        or any(abs(bits_float(word)) > 1.0 for word in words[3:])
    )
    cases.append({"name": name, "category": category, "op": operation,
                  "ibrav": ibrav, "bits": words, "fatal": fatal})


def make_corpus(seed, random_cases):
    cases = []
    add_case(cases, "all-56-constants", "constants", "constants", 0, ())
    exceptional = (0.0, -0.0, -2.0, math.inf, -math.inf, math.nan,
                   sys.float_info.min, math.ulp(0.0), sys.float_info.max)
    for ibrav in BRAVAIS:
        add_case(cases, f"gen-valid-{ibrav}", "valid-bravais", "gen", ibrav, SHAPE + IDENTITY)
        add_case(cases, f"at-skew-{ibrav}", "valid-bravais", "at", ibrav, (2.0,) + VECTOR_SEED)
        add_case(cases, f"abc-valid-{ibrav}", "valid-bravais", "abc", ibrav, (2.0, 3.0, 4.0, 0.2, -0.3, 0.4))
        add_case(cases, f"toabc-valid-{ibrav}", "valid-bravais", "toabc", ibrav, SHAPE)
        for parameter in range(6):
            for index, invalid in enumerate(exceptional):
                values = list(SHAPE)
                values[parameter] = invalid
                add_case(cases, f"gen-param-{ibrav}-{parameter}-{index}", "parameter-errors-ieee", "gen", ibrav, tuple(values) + IDENTITY)
    for ibrav in INVALID_BRAVAIS:
        add_case(cases, f"gen-invalid-{ibrav}", "invalid-bravais", "gen", ibrav, SHAPE + VECTOR_SEED)
        add_case(cases, f"at-invalid-{ibrav}", "invalid-bravais", "at", ibrav, (2.0,) + VECTOR_SEED)
        add_case(cases, f"abc-invalid-{ibrav}", "invalid-bravais", "abc", ibrav, SHAPE)
        add_case(cases, f"toabc-invalid-{ibrav}", "invalid-bravais", "toabc", ibrav, SHAPE)
    for ibrav in (5, -5, 12, -12, 13, -13, 14):
        parameters = (3,) if ibrav in (5, -5, 12, 13) else (4,) if ibrav in (-12, -13) else (3, 4, 5)
        boundaries = (-0.5, 1.0) if abs(ibrav) == 5 else (-1.0, 1.0)
        for parameter in parameters:
            for boundary in boundaries:
                for direction in (-math.inf, 0.0, math.inf):
                    values = [2.0, 1.5, 2.5, 0.0, 0.0, 0.0]
                    values[parameter] = boundary if direction == 0.0 else math.nextafter(boundary, direction)
                    add_case(cases, f"gen-boundary-{ibrav}-{parameter}-{boundary}-{direction}", "nextafter-boundary", "gen", ibrav, tuple(values) + VECTOR_SEED)
    for cosines in ((0.9, 0.9, -0.9), (-0.5, -0.5, -0.5), (1.0, 1.0, 1.0)):
        add_case(cases, f"gram-{cosines}", "gram-errors", "gen", 14, (2.0, 1.5, 2.5) + cosines + VECTOR_SEED)
    for index in range(3):
        values = list(IDENTITY)
        values[3 * index:3 * index + 3] = [0.0] * 3
        add_case(cases, f"free-zero-{index}", "free-mutation", "gen", 0, SHAPE + tuple(values))
        values[3 * index] = sys.float_info.min
        add_case(cases, f"free-underflow-{index}", "free-mutation", "gen", 0, SHAPE + tuple(values))
    free_vectors = (
        IDENTITY, VECTOR_SEED, (-1.0,) + IDENTITY[1:], (0.0,) * 9,
        (1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0),
        (-0.0, 0.0, -0.0) + IDENTITY[3:],
    )
    for index, vectors in enumerate(free_vectors):
        for scale_index, scale in enumerate((0.0, 1.0, 0.5, -2.0) + exceptional):
            celldm = (scale,) + SHAPE[1:]
            add_case(cases, f"free-{index}-{scale_index}", "free-mutation", "gen", 0, celldm + vectors)
            add_case(cases, f"volume-{index}-{scale_index}", "volume-diagnostics", "vol", 0, (scale,) + vectors)
            add_case(cases, f"at-scale-{index}-{scale_index}", "conversion-scale", "at", 14, (scale,) + vectors)
        add_case(cases, f"identify-{index}", "identification", "identify", 0, vectors)
    for index, value in enumerate(exceptional):
        vectors = (value,) + VECTOR_SEED[1:]
        add_case(cases, f"identify-ieee-{index}", "identification", "identify", 0, vectors)
        add_case(cases, f"volume-ieee-{index}", "volume-diagnostics", "vol", 0, (1.0,) + vectors)
    for payload in (0x7FF8000000000001, 0xFFF8000000001234, 0x7FF0000000000001):
        for operation in ("gen", "vol", "at", "identify", "abc", "toabc"):
            values = SHAPE + IDENTITY if operation == "gen" else (1.0,) + VECTOR_SEED if operation in ("vol", "at") else VECTOR_SEED if operation == "identify" else SHAPE
            words = [float_bits(x) for x in values]
            words[0] = payload
            add_case(cases, f"payload-{operation}-{payload:x}", "nan-payload", operation, 14, words, raw=True)
    for boundary in (1.0 + 1.0e-5, 1.0 - 1.0e-5):
        for direction in (-math.inf, 0.0, math.inf):
            value = boundary if direction == 0.0 else math.nextafter(boundary, direction)
            vectors = (1.0, 0.0, 0.0, 0.0, value, 0.0, 0.0, 0.0, 2.0)
            add_case(cases, f"identify-tolerance-{boundary}-{direction}", "identification-boundary", "identify", 0, vectors)
    for parameter in range(6):
        for index, value in enumerate(exceptional + (-1.0, 1.0, math.nextafter(-1.0, -math.inf), math.nextafter(1.0, math.inf))):
            values = [2.0, 3.0, 4.0, 0.2, -0.3, 0.4]
            values[parameter] = value
            add_case(cases, f"abc-validation-{parameter}-{index}", "abc-validation", "abc", 14, values)
    add_case(cases, "abc-first-error", "abc-validation", "abc", 14, (-1.0,) * 6)

    rng = random.Random(seed)
    for index in range(random_cases):
        ibrav = rng.choice(BRAVAIS)
        shape = [rng.uniform(0.1, 20.0), rng.uniform(0.1, 3.0), rng.uniform(0.1, 3.0)] + [rng.uniform(-0.45, 0.45) for _ in range(3)]
        vectors = [math.ldexp(rng.uniform(-2.0, 2.0), rng.randint(-400, 400) if index % 2 else 0) for _ in range(9)]
        operation = ("gen", "vol", "at", "identify", "abc", "toabc")[index % 6]
        if operation == "gen":
            values = shape + vectors
        elif operation in ("vol", "at"):
            values = [rng.uniform(-2.0, 3.0)] + vectors
        elif operation == "identify":
            values = vectors
        elif operation == "abc":
            values = shape
        else:
            values = shape
        add_case(cases, f"random-{index}", "random-" + operation, operation, ibrav, values)
    return cases


def protocol(case):
    return f"{case['op']} {case['ibrav']}" + "".join(f" {word:016x}" for word in case["bits"]) + "\n"


def decode_hex(word):
    return "" if word == "-" else bytes.fromhex(word).decode("ascii")


def parse_record(line):
    words = line.split()
    if words and words[0] == "ERR" and len(words) == 3:
        return {"kind": "ERR", "code": int(words[1]), "error": decode_hex(words[2]), "info": "", "bits": ()}
    if len(words) >= 5 and words[0] == "OK":
        count = int(words[4])
        if len(words) != 5 + count or any(len(word) != 16 for word in words[5:]):
            raise RuntimeError(f"Invalid output value count: {line!r}")
        return {"kind": "OK", "code": int(words[1]), "error": decode_hex(words[2]),
                "info": decode_hex(words[3]), "bits": tuple(int(word, 16) for word in words[5:])}
    raise RuntimeError(f"Invalid cell probe output: {line!r}")


def execute_cases(executable, cases, cwd, env, *, oracle):
    normal_indices = [i for i, case in enumerate(cases) if not case["fatal"]]
    normal = [cases[i] for i in normal_indices]
    result = run([executable], cwd=cwd, input_text="".join(protocol(case) for case in normal), env=env)
    lines = result.stdout.splitlines()
    if len(lines) != len(normal):
        raise RuntimeError(f"Expected {len(normal)} normal records; got {len(lines)}")
    outputs = [None] * len(cases)
    for index, line in zip(normal_indices, lines):
        outputs[index] = parse_record(line)
    fatal_exit_codes = Counter()
    for index, case in enumerate(cases):
        if not case["fatal"]:
            continue
        result = subprocess.run([str(executable)], cwd=cwd, env=env, input=protocol(case),
                                text=True, capture_output=True, check=False)
        expected_exit = 86 if oracle else 0
        if result.returncode != expected_exit:
            raise RuntimeError(f"Fatal case {case['name']}: expected exit {expected_exit}, got {result.returncode}\n{result.stdout}\n{result.stderr}")
        lines = result.stdout.splitlines()
        if len(lines) != 1:
            raise RuntimeError(f"Fatal case {case['name']}: unexpected output {result.stdout!r}")
        outputs[index] = parse_record(lines[0])
        if outputs[index]["kind"] != "ERR":
            raise RuntimeError(f"Fatal case {case['name']}: expected ERR record")
        fatal_exit_codes[str(result.returncode)] += 1
    return outputs, dict(fatal_exit_codes)


def rust_probe(repo, profile, env):
    command = ["cargo", "build", "--offline", "--locked", "--features", "oracle-probe", "--bin", "cell-probe", "--message-format=json"]
    if profile == "release":
        command.append("--release")
    result = run(command, cwd=repo, env=env)
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "cell-probe" and item.get("executable"):
            return Path(item["executable"])
    raise RuntimeError("Cargo did not report cell-probe executable")


def comparison(cases, expected, actual):
    counts = Counter()
    by_operation = {}
    failures = []
    nan_examples = []
    for case, wanted, got in zip(cases, expected, actual):
        operation = case["op"]
        stats = by_operation.setdefault(operation, Counter())
        counts["cases"] += 1
        stats["cases"] += 1
        issues = []
        for field in ("kind", "code", "error", "info"):
            counts["metadata_fields"] += 1
            if wanted[field] != got[field]:
                counts["metadata_mismatches"] += 1
                stats["metadata_mismatches"] += 1
                issues.append({"field": field, "fortran": wanted[field], "rust": got[field]})
        if len(wanted["bits"]) != len(got["bits"]):
            counts["length_mismatches"] += 1
            issues.append({"field": "nfloat", "fortran": len(wanted["bits"]), "rust": len(got["bits"])})
        for index, (left, right) in enumerate(zip(wanted["bits"], got["bits"])):
            counts["float_values"] += 1
            stats["float_values"] += 1
            if left == right:
                counts["exact_bit_matches"] += 1
                continue
            if is_nan_bits(left) and is_nan_bits(right):
                counts["differing_nan_bits"] += 1
                counts["differing_nan_signs"] += int((left >> 63) != (right >> 63))
                counts["differing_nan_payloads"] += int((left & 0x000FFFFFFFFFFFFF) != (right & 0x000FFFFFFFFFFFFF))
                if len(nan_examples) < 8:
                    nan_examples.append({"case": case["name"], "index": index, "fortran": f"{left:016x}", "rust": f"{right:016x}"})
            else:
                counts["float_mismatches"] += 1
                stats["float_mismatches"] += 1
                issues.append({"field": f"float[{index}]", "fortran": f"{left:016x}", "rust": f"{right:016x}"})
        if issues:
            counts["failed_cases"] += 1
            if len(failures) < 16:
                failures.append({"case": case["name"], "op": operation, "ibrav": case["ibrav"],
                                 "input_bits": [f"{word:016x}" for word in case["bits"]], "issues": issues})
    for key in ("failed_cases", "metadata_mismatches", "length_mismatches", "float_mismatches", "differing_nan_bits", "differing_nan_signs", "differing_nan_payloads"):
        counts.setdefault(key, 0)
    return {**counts, "by_operation": {op: dict(stats) for op, stats in by_operation.items()},
            "failure_examples": failures, "nan_difference_examples": nan_examples}


def augment_generated(cases, outputs):
    extra = []
    for case, output in zip(cases, outputs):
        if case["category"] != "valid-bravais" or case["op"] != "gen":
            continue
        if output["kind"] != "OK" or output["code"] != 0:
            raise RuntimeError(f"Valid reference generation failed: {case['name']}")
        vectors = output["bits"][6:15]
        ibrav = case["ibrav"]
        for scale in (-2.0, 0.0, 0.5, 1.0, 3.0, math.inf, math.nan):
            add_case(extra, f"at-generated-{ibrav}-{scale}", "oracle-generated-input", "at", ibrav, (float_bits(scale),) + vectors, raw=True)
        add_case(extra, f"identify-generated-{ibrav}", "oracle-generated-input", "identify", 0, vectors, raw=True)
    cases.extend(extra)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--profiles", choices=("both", "debug", "release"), default="both")
    parser.add_argument("--random-cases", type=int, default=512)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x43454C4C)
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
    cases = make_corpus(args.seed, args.random_cases)
    report = {
        "reference_commit": REFERENCE_COMMIT, "reference_repository": "pinned Git objects",
        "source_sha256": {}, "rust_source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest() for name in RUST_FILES},
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "rustc": run(["rustc", "--version"], cwd=repo).stdout.strip(),
        "cargo": run(["cargo", "--version"], cwd=repo).stdout.strip(),
        "python": platform.python_version(),
        "fortran_compiler": run([compiler, "--version"], cwd=repo).stdout.splitlines()[0],
        "rust_build_environment": {key: env.get(key) for key in ("CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_JOBS", "CARGO_NET_OFFLINE", "RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CARGO_BUILD_TARGET", "CARGO_TARGET_DIR")},
        "acceptance": "Exact non-NaN bits (including zero sign/infinity), NaN classification, integer/status/diagnostic text identity. No numerical tolerances are loosened.",
        "seed": args.seed, "comparisons": [],
        "limits": [
            "Local tests of latgen_lib, volume, at2celldm, at2ibrav, abc2celldm, celldm2abc and 56 scalar constants only.",
            "All five original source files are compiled unchanged; all numerical work executes original routines. Shims only capture infomsg/errore text and stop.",
            "Fatal cases use separate processes: Fortran shim exit 86 and Rust Result/probe exit 0 are expected. MPI/global QE termination and normal presentation are not integrated or validated.",
            "latgen and remake_cell wrappers are linked from the full original file but are not called or validated.",
            "ABS(i32::MIN) is outside the Fortran representable result range; this invalid-index test records GNU Fortran behavior, not a Fortran-standard guarantee.",
            "NaN payload/sign and floating-point exception flags or trapping modes are not acceptance guarantees.",
        ],
    }
    with tempfile.TemporaryDirectory(prefix="qe-rs-cell-") as temporary:
        temp = Path(temporary)
        constants_source = ""
        for name in SOURCE_FILES:
            data = subprocess.run(["git", "-C", str(source), "show", f"{REFERENCE_COMMIT}:{name}"], capture_output=True, check=True, ).stdout
            (temp / Path(name).name).write_bytes(data)
            report["source_sha256"][name] = hashlib.sha256(data).hexdigest()
            if name == "Modules/constants.f90":
                constants_source = data.decode("utf-8")
        constants = re.findall(r"^\s*REAL\s*\(DP\)\s*,\s*PARAMETER\s*::\s*([A-Za-z_0-9]+)\s*=", constants_source, flags=re.MULTILINE | re.IGNORECASE)
        if len(constants) != 56:
            raise RuntimeError(f"Expected 56 scalar constants, found {len(constants)}")
        driver = DRIVER_TEMPLATE.replace("@CONSTANTS@", ",".join(constants))
        report["constants_in_order"] = constants
        report["oracle_driver_sha256"] = hashlib.sha256(driver.encode("utf-8")).hexdigest()
        report["capture_shim_sha256"] = hashlib.sha256(CAPTURE_SHIM.encode("utf-8")).hexdigest()
        (temp / "capture.f90").write_text(CAPTURE_SHIM, encoding="utf-8")
        (temp / "driver.f90").write_text(driver, encoding="utf-8")
        oracles = {}
        for optimization in ("-O0", "-O3"):
            flags = [optimization, "-std=f2008", "-ffree-line-length-none", "-ffp-contract=off", "-fno-fast-math"]
            executable = temp / ("oracle-" + optimization[1:])
            run([compiler, *flags, "kind.f90", "constants.f90", "io_global.f90", "capture.f90", "volume.f90", "latgen.f90", "driver.f90", "-o", executable], cwd=temp, env=env)
            oracles[optimization] = (executable, flags)
        # Build cross-routine inputs using only unmodified reference generation.
        preliminary, _ = execute_cases(oracles["-O0"][0], cases, temp, env, oracle=True)
        augment_generated(cases, preliminary)
        canonical_corpus = [{**case, "bits": [f"{word:016x}" for word in case["bits"]]} for case in cases]
        report["corpus_sha256"] = hashlib.sha256(json.dumps(canonical_corpus, sort_keys=True, separators=(",", ":")).encode("ascii")).hexdigest()
        report["cases"] = len(cases)
        report["case_categories"] = dict(Counter(case["category"] for case in cases))
        report["case_operations"] = dict(Counter(case["op"] for case in cases))
        report["fatal_cases"] = sum(case["fatal"] for case in cases)
        expected = {}
        for optimization, (executable, flags) in oracles.items():
            values, fatal_exits = execute_cases(executable, cases, temp, env, oracle=True)
            expected[optimization] = (values, fatal_exits, flags)
        for profile in profiles:
            executable = rust_probe(repo, profile, env)
            actual, fatal_exits = execute_cases(executable, cases, repo, env, oracle=False)
            for optimization, (wanted, oracle_fatal_exits, flags) in expected.items():
                entry = comparison(cases, wanted, actual)
                entry.update({"rust_profile": profile, "fortran_flags": flags, "oracle_fatal_exit_codes": oracle_fatal_exits, "rust_fatal_exit_codes": fatal_exits})
                report["comparisons"].append(entry)
    report["passed"] = all(row["failed_cases"] == 0 for row in report["comparisons"])
    report["all_bits_equal"] = all(row["exact_bit_matches"] == row["float_values"] for row in report["comparisons"])
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.report.write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"cell validation failed: {error}", file=sys.stderr)
        sys.exit(2)
