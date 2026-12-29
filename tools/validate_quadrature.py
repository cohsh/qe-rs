#!/usr/bin/env python3
"""Compare three Rust quadrature kernels against unmodified pinned QE processes.

Acceptance requires identical non-NaN bits and matching NaN classifications.
Unmodified function tails/suffixes must preserve every input bit, including NaNs.
Undefined Fortran array accesses are diagnosed separately with bounds checking;
the Rust rejection of those inputs is not claimed as upstream numerical behavior.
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
import struct
import subprocess
import sys
import tempfile


COMMIT = "9f93ddec427d2b9a45bb72d828c6d324f62fcabd"
SOURCE_FILES = ("upflib/upf_kinds.f90", "upflib/simpsn.f90")
FORTRAN_DRIVER = """program quadrature_oracle
  use upf_kinds, only: DP, i8b
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end
  implicit none
  character :: op
  integer :: mesh, n, status
  integer(i8b), allocatable :: words(:)
  real(DP), allocatable :: func(:), rab(:)
  real(DP) :: asum
  if (storage_size(0.0_DP) /= 64 .or. radix(0.0_DP) /= 2 .or. &
      digits(0.0_DP) /= 53 .or. bit_size(0_i8b) /= 64) &
      error stop 'Oracle requires IEEE binary64 and 64-bit integer'
  do
    read(input_unit, *, iostat=status) op, mesh, n
    if (status == iostat_end) exit
    if (status /= 0 .or. n < 1) error stop 'Invalid quadrature header'
    allocate(words(n), func(n), rab(n))
    read(input_unit, '(*(Z16,1X))', iostat=status) words
    if (status /= 0) error stop 'Invalid function bit patterns'
    func = transfer(words, func)
    read(input_unit, '(*(Z16,1X))', iostat=status) words
    if (status /= 0) error stop 'Invalid rab bit patterns'
    rab = transfer(words, rab)
    select case (op)
    case ('S')
      call simpson(mesh, func, rab, asum)
    case ('C')
      call simpson_cp90(mesh, func, rab, asum)
    case ('H')
      call herman_skillman_int(mesh, func, rab, asum)
    case default
      error stop 'Invalid quadrature operation'
    end select
    words = transfer(func, words)
    write(output_unit, '(A,1X,Z16.16,1X,I0,*(1X,Z16.16))') &
        'OK', transfer(asum, 0_i8b), n, words
    deallocate(words, func, rab)
  end do
end program quadrature_oracle
"""
ERROR_SHIM = """subroutine upf_error(routine, message, code)
  use, intrinsic :: iso_fortran_env, only: output_unit
  implicit none
  character(len=*), intent(in) :: routine, message
  integer, intent(in) :: code
  write(output_unit, '(A,1X,A,1X,I0,1X,A)') 'QE', trim(routine), code, trim(message)
  flush(output_unit)
  stop 8
end subroutine upf_error
"""


def execute(command, *, cwd, input_text=None, env=None, check=True):
    result = subprocess.run([str(x) for x in command], cwd=cwd, input=input_text,
                            text=True, capture_output=True, env=env, )
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command!r}\n{result.stdout}\n{result.stderr}")
    return result


def bits(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def is_nan(word):
    return word & 0x7FF0000000000000 == 0x7FF0000000000000 and bool(word & 0xFFFFFFFFFFFFF)


def case(name, category, operation, mesh, func, rab):
    return {"name": name, "category": category, "operation": operation,
            "mesh": mesh, "func": func, "rab": rab}


def encode(cases):
    return "".join(f"{c['operation']} {c['mesh']} {len(c['func'])}\n"
                   + " ".join(f"{x:016x}" for x in c["func"]) + "\n"
                   + " ".join(f"{x:016x}" for x in c["rab"]) + "\n" for c in cases)


def corpus(seed, random_cases):
    cases = []
    meshes = {"S": [1, 3, 4, 5, 6, 7, 8, 9, 39, 40, 41, 42, 79, 80, 81, 82, 119, 120, 121],
              "C": [8, 9, 10, 39, 40, 41, 79, 80, 81, 120, 121],
              "H": [1, 2, 3, 39, 41, 42, 79, 81, 82, 119, 121, 161, 199, 201]}
    suffix = [0x7FF8000000000055, bits(-0.0), bits(math.inf)]
    for operation, sizes in meshes.items():
        for mesh in sizes:
            for degree in (0, 1, 2, 3):
                func = [bits(float(i) ** degree) for i in range(mesh)] + suffix
                rab = [bits(1.0) for _ in range(mesh)] + suffix
                cases.append(case(f"{operation}-{mesh}-polynomial-{degree}", "mesh-boundary-polynomial", operation, mesh, func, rab))
    specials = [bits(0.0), bits(-0.0), bits(math.inf), bits(-math.inf), bits(sys.float_info.max),
                bits(sys.float_info.min), 1, 0x8000000000000001,
                0x7FF8000000000001, 0xFFF8000000001234, 0x7FF0000000000001]
    for operation, sizes in {"S": [1, 4, 9], "C": [8, 11], "H": [1, 39, 41, 81]}.items():
        for mesh in sizes:
            for special in specials:
                for target in ("func", "rab"):
                    for index in sorted({0, mesh // 2, mesh - 1}):
                        func = [bits(1.0)] * mesh + suffix
                        rab = [bits(0.5)] * mesh + suffix
                        (func if target == "func" else rab)[index] = special
                        cases.append(case(f"{operation}-{mesh}-{target}-{index}-{special:016x}", "ieee-extreme", operation, mesh, func, rab))
    rng = random.Random(seed)
    for index in range(random_cases):
        for operation in ("S", "C", "H"):
            mesh = rng.randrange(8 if operation == "C" else 1, 202)
            if operation == "S" and mesh == 2:
                mesh = 3
            if operation == "H" and mesh % 40 == 0:
                mesh += 1
            if index % 3 == 0:
                func = [rng.getrandbits(64) for _ in range(mesh)] + suffix
                rab = [rng.getrandbits(64) for _ in range(mesh)] + suffix
                category = "random-raw-bits"
            else:
                exponent = rng.randrange(-500, 501) if index % 3 == 1 else 0
                func = [bits(math.ldexp(rng.uniform(-1.0, 1.0), exponent)) for _ in range(mesh)] + suffix
                rab = [bits(math.ldexp(rng.uniform(-1.0, 1.0), exponent)) for _ in range(mesh)] + suffix
                category = "random-dynamic" if exponent else "random-uniform"
            cases.append(case(f"{operation}-random-{index}", category, operation, mesh, func, rab))
    return cases


def parse_output(output, cases):
    lines = output.splitlines()
    if len(lines) != len(cases):
        raise RuntimeError(f"Expected {len(cases)} result lines, got {len(lines)}")
    results = []
    for line, c in zip(lines, cases):
        words = line.split()
        n = len(c["func"])
        if len(words) != n + 3 or words[0] != "OK" or int(words[2]) != n:
            raise RuntimeError(f"Malformed quadrature result for {c['name']}: {line[:160]}")
        results.append([int(words[1], 16)] + [int(word, 16) for word in words[3:]])
    return results


def compare(cases, expected, actual):
    result = {"asum_values": len(cases), "func_values": sum(len(c["func"]) for c in cases),
              "non_nan_bitwise_mismatches": 0, "nan_classification_mismatches": 0,
              "differing_nan_bits": 0, "exact_bit_matches": 0,
              "immutable_input_bit_mismatches": 0, "failures": 0,
              "failure_examples": []}
    for c, wanted, got in zip(cases, expected, actual):
        untouched_from = 1 + 40 * (c["mesh"] // 40) if c["operation"] == "H" else 0
        for output, (left, right) in enumerate(zip(wanted, got)):
            if left == right:
                result["exact_bit_matches"] += 1
            elif is_nan(left) and is_nan(right):
                result["differing_nan_bits"] += 1
            else:
                result["failures"] += 1
                result["nan_classification_mismatches" if is_nan(left) or is_nan(right)
                       else "non_nan_bitwise_mismatches"] += 1
                if len(result["failure_examples"]) < 8:
                    result["failure_examples"].append({"case": c["name"], "output": output,
                                                       "fortran": f"{left:016x}", "rust": f"{right:016x}"})
            if output and output - 1 >= untouched_from:
                original = c["func"][output - 1]
                if left != original or right != original:
                    result["immutable_input_bit_mismatches"] += 1
                    result["failures"] += 1
    result["output_values"] = result["asum_values"] + result["func_values"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--random-cases", type=int, default=512)
    parser.add_argument("--seed", type=lambda x: int(x, 0), default=0x51554144)
    parser.add_argument("--profiles", choices=("both", "debug", "release"), default="both")
    parser.add_argument("--fortran-compiler", default="gfortran")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.random_cases < 0:
        parser.error("--random-cases must be nonnegative")
    repo = Path(__file__).resolve().parents[1]
    source = (args.source or repo.parent / "q-e-7.6").resolve()
    compiler = shutil.which(args.fortran_compiler)
    if compiler is None:
        parser.error("Fortran compiler is unavailable")
    rust_env = os.environ.copy()
    for name in ("RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        rust_env.pop(name, None)
    rust_env["CARGO_ENCODED_RUSTFLAGS"] = ""
    cases = corpus(args.seed, args.random_cases)
    input_text = encode(cases)
    fatal = [case(f"cp90-error-{mesh}", "upstream-fatal", "C", mesh,
                  [bits(1.0)] * max(1, mesh + 3), [bits(1.0)] * max(1, mesh + 3))
             for mesh in (-2, 0, 1, 2, 7)]
    undefined = [case(f"undefined-{op}-{mesh}", "upstream-bounds-error", op, mesh,
                      [bits(1.0)] * max(1, mesh + 3), [bits(1.0)] * max(1, mesh + 3))
                 for op, sizes in (("S", (-1, 0, 2)), ("H", (-1, 0, 40, 80, 120))) for mesh in sizes]
    report = {
        "reference_commit": COMMIT, "reference_repository": "pinned Git objects", "source_sha256": {},
        "rust_source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                               for name in ("src/upf/quadrature.rs", "tools/quadrature_probe.rs")},
        "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "oracle_driver_sha256": hashlib.sha256(FORTRAN_DRIVER.encode()).hexdigest(),
        "fatal_error_shim_sha256": hashlib.sha256(ERROR_SHIM.encode()).hexdigest(),
        "corpus_sha256": hashlib.sha256(input_text.encode()).hexdigest(),
        "error_corpus_sha256": hashlib.sha256(encode(fatal + undefined).encode()).hexdigest(),
        "seed": args.seed, "cases": len(cases), "case_categories": dict(Counter(c["category"] for c in cases)),
        "cases_by_routine": dict(Counter(c["operation"] for c in cases)),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "rustc": execute(["rustc", "--version"], cwd=repo).stdout.strip(),
        "cargo": execute(["cargo", "--version"], cwd=repo).stdout.strip(),
        "python": platform.python_version(),
        "fortran_compiler": execute([compiler, "--version"], cwd=repo).stdout.splitlines()[0],
        "rust_build_environment": {"CARGO_ENCODED_RUSTFLAGS": "", "RUSTFLAGS": None,
                                   "RUSTC": None, "RUSTC_WRAPPER": None, "RUSTC_WORKSPACE_WRAPPER": None},
        "nan_policy": "classification", "nan_policy_description": "Identical non-NaN bits; NaN classification; immutable function tails/suffixes retain all input bits",
        "comparisons": [], "fatal_diagnostics": [], "undefined_domains": [],
        "limits": "Three standalone sequential CPU kernels only. Fortran sources are unmodified; upf_error is replaced solely to record and terminate fatal calls. Rust rejects original out-of-bounds inputs. No UPF workflow, GPU/OpenACC, trapping or exception-flag validation.",
    }
    with tempfile.TemporaryDirectory(prefix="qe-rs-quadrature-") as temporary:
        temp = Path(temporary)
        for name in SOURCE_FILES:
            data = subprocess.run(["git", "-C", str(source), "show", f"{COMMIT}:{name}"],
                                  capture_output=True, check=True, ).stdout
            report["source_sha256"][name] = hashlib.sha256(data).hexdigest()
            (temp / Path(name).name).write_bytes(data)
        (temp / "driver.f90").write_text(FORTRAN_DRIVER)
        (temp / "error_shim.f90").write_text(ERROR_SHIM)
        expected = {}
        errors = {}
        flags_by_optimization = {}
        for optimization in ("-O0", "-O3"):
            executable = temp / f"oracle-{optimization[1:]}"
            flags = [optimization, "-std=f2008", "-ffree-line-length-none", "-ffp-contract=off", "-fno-fast-math", "-fcheck=bounds"]
            flags_by_optimization[optimization] = flags
            execute([compiler, *flags, "upf_kinds.f90", "simpsn.f90", "error_shim.f90", "driver.f90", "-o", executable], cwd=temp)
            expected[optimization] = parse_output(execute([executable], cwd=temp, input_text=input_text).stdout, cases)
            errors[optimization] = []
            for c in fatal:
                observed = execute([executable], cwd=temp, input_text=encode([c]), check=False)
                passed = observed.returncode == 8 and observed.stdout.strip() == "QE simpson_cp90 8 few mesh points"
                report["fatal_diagnostics"].append({"case": c["name"], "fortran_optimization": optimization,
                                                     "exit_code": observed.returncode, "diagnostic": observed.stdout.strip(), "passed": passed})
                errors[optimization].append(observed.stdout.strip())
            for c in undefined:
                observed = execute([executable], cwd=temp, input_text=encode([c]), check=False)
                report["undefined_domains"].append({"case": c["name"], "fortran_optimization": optimization,
                                                    "exit_code": observed.returncode, "bounds_error_observed": observed.returncode != 0 and "bound" in observed.stderr.lower()})
        profiles = ("debug", "release") if args.profiles == "both" else (args.profiles,)
        for profile in profiles:
            command = ["cargo", "build", "--offline", "--locked", "--features", "oracle-probe", "--bin", "quadrature-probe", "--message-format=json"]
            if profile == "release":
                command.append("--release")
            built = execute(command, cwd=repo, env=rust_env)
            executable = None
            for line in built.stdout.splitlines():
                item = json.loads(line)
                if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "quadrature-probe" and item.get("executable"):
                    executable = item["executable"]
            if executable is None:
                raise RuntimeError("Cargo did not report the quadrature probe executable")
            actual = parse_output(execute([executable], cwd=repo, env=rust_env, input_text=input_text).stdout, cases)
            fatal_actual = execute([executable], cwd=repo, env=rust_env, input_text=encode(fatal)).stdout.splitlines()
            bounds_actual = execute([executable], cwd=repo, env=rust_env, input_text=encode(undefined)).stdout.splitlines()
            if len(bounds_actual) != len(undefined) or not all(line.startswith("BOUNDS ") for line in bounds_actual):
                raise RuntimeError("Rust did not reject every undefined upstream mesh")
            for optimization in expected:
                comparison = compare(cases, expected[optimization], actual)
                comparison.update({"rust_profile": profile, "fortran_flags": flags_by_optimization[optimization],
                                   "fatal_diagnostics_match": fatal_actual == errors[optimization],
                                   "undefined_domains_rejected": len(bounds_actual)})
                if not comparison["fatal_diagnostics_match"]:
                    comparison["failures"] += 1
                report["comparisons"].append(comparison)
    report["passed"] = (all(c["failures"] == 0 for c in report["comparisons"])
                        and all(c["passed"] for c in report["fatal_diagnostics"])
                        and all(c["bounds_error_observed"] for c in report["undefined_domains"]))
    report["all_bits_equal"] = all(c["exact_bit_matches"] == c["output_values"] for c in report["comparisons"])
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(output)
    sys.stdout.write(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"quadrature validation failed: {error}", file=sys.stderr)
        sys.exit(2)
