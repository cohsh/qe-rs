#!/usr/bin/env python3
"""Compare the full serial CPU ylmr2 with unmodified pinned QE Fortran.

Predeclared acceptance for finite values: abs(error) <= 2e-13 + 2e-13*abs(oracle).
About 200 rounding steps through l<=20 and differing math libraries motivate
this conservative approximately 900-epsilon allowance; phase, normalization,
ordering and addition-theorem checks are separate Rust invariant tests.
NaN/Inf classifications must match (including infinity sign). Signed-zero and
NaN-bit differences are measured, but do not establish cross-platform IEEE
payload, exception-flag or trapping-mode compatibility. Tolerances are fixed,
not inferred from the observed result. CUDA, OpenMP and QE integration are
outside this local evidence and remain part of the full project's scope.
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


REFERENCE_COMMIT = "9f93ddec427d2b9a45bb72d828c6d324f62fcabd"
SOURCE_FILES = ("upflib/upf_kinds.f90", "upflib/upf_const.f90", "upflib/ylmr2.f90")
ABS_TOLERANCE = 2.0e-13
REL_TOLERANCE = 2.0e-13
FORTRAN_FLAGS = ("-cpp", "-std=f2008", "-ffree-line-length-none", "-ffp-contract=off", "-fno-fast-math")
FORTRAN_DRIVER = """program ylmr2_oracle
  use upf_kinds, only: DP, i8b
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end
  implicit none
  integer :: lmax2, ng, nv, nn, no, status, i
  integer(i8b), allocatable :: raw(:)
  real(DP), allocatable :: g(:,:), gg(:), ylm(:)
  if (storage_size(0.0_DP) /= 64 .or. radix(0.0_DP) /= 2 .or. &
      digits(0.0_DP) /= 53 .or. maxexponent(0.0_DP) /= 1024 .or. &
      minexponent(0.0_DP) /= -1021 .or. bit_size(0_i8b) /= 64 .or. &
      bit_size(0) /= 32) error stop 'Oracle requires binary64 and integer32'
  do
    read(input_unit, *, iostat=status) lmax2, ng, nv, nn, no
    if (status == iostat_end) exit
    if (status /= 0) error stop 'Invalid input header'
    allocate(g(3,nv), gg(nn), ylm(no), raw(3*nv))
    read(input_unit, '(*(Z16,1X))', iostat=status) raw
    if (status /= 0) error stop 'Invalid vectors'
    g = reshape(transfer(raw, [0.0_DP], 3*nv), [3,nv])
    deallocate(raw)
    allocate(raw(nn))
    read(input_unit, '(*(Z16,1X))', iostat=status) raw
    if (status /= 0) error stop 'Invalid squared norms'
    gg = transfer(raw, gg, nn)
    deallocate(raw)
    allocate(raw(no))
    read(input_unit, '(*(Z16,1X))', iostat=status) raw
    if (status /= 0) error stop 'Invalid output initializer'
    ylm = transfer(raw, ylm, no)
    call ylmr2(lmax2, ng, g, gg, ylm)
    write(output_unit, '(A)', advance='no') 'ok'
    do i = 1, no
      write(output_unit, '(1X,Z16.16)', advance='no') transfer(ylm(i), 0_i8b)
    enddo
    write(output_unit, '(A)') ''
    deallocate(g, gg, ylm, raw)
  enddo
end program ylmr2_oracle
"""
ERROR_SHIM = """subroutine upf_error(calling_routine, message, ierr)
  use, intrinsic :: iso_fortran_env, only: output_unit
  implicit none
  character(*), intent(in) :: calling_routine, message
  integer, intent(in) :: ierr
  write(output_unit, '(A,I0,A,A,A,A)') 'fatal|', ierr, '|', calling_routine, '|', message
  stop
end subroutine upf_error
"""


def run(command, *, cwd, input_text=None, env=None):
    result = subprocess.run([str(arg) for arg in command], cwd=cwd, input=input_text,
                            text=True, capture_output=True, env=env, check=False)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command!r}\n{result.stdout}\n{result.stderr}")
    return result


def float_bits(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def bits_float(value):
    return struct.unpack(">d", struct.pack(">Q", value))[0]


def norm(vector):
    return vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]


def corpus(seed, random_vectors):
    fixed = []

    def vector(name, values, squared_norm=None):
        fixed.append((name, tuple(values), norm(values) if squared_norm is None else squared_norm))

    for axis in range(3):
        for sign in (-1.0, 1.0):
            values = [0.0] * 3
            values[axis] = sign
            vector(f"axis-{axis}-{sign}", values)
    for sign in range(8):
        vector(f"zero-signs-{sign}", [-0.0 if sign & (1 << index) else 0.0 for index in range(3)])
    for values in ((1.0, 2.0, 3.0), (-1.0, 2.0, 3.0), (-1.0, -2.0, -3.0), (1.0, -2.0, -3.0)):
        vector(f"quadrant-{values}", values)
    eps = 1.0e-9
    for x in (math.nextafter(-eps, -math.inf), -eps, math.nextafter(-eps, 0.0),
              -0.0, 0.0, math.nextafter(eps, 0.0), eps, math.nextafter(eps, math.inf)):
        for y in (-1.0, -0.0, 0.0, 1.0):
            for z in (0.0, 1.0):
                vector(f"phi-threshold-{x.hex()}-{y.hex()}-{z}", (x, y, z))
    for gg in (-math.inf, -1.0, -0.0, 0.0, math.ulp(0.0),
               math.nextafter(eps * eps, 0.0), eps * eps,
               math.nextafter(eps * eps, math.inf), 1.0, 1.0e-300, 1.0e300, math.inf, math.nan):
        vector(f"supplied-norm-{gg.hex()}", (1.0, -2.0, 3.0), gg)
    for word in (0x7ff8000000000001, 0xfff8000000001234, 0x7ff0000000000001,
                 0x7ff0000000000000, 0xfff0000000000000):
        for position in range(3):
            values = [1.0, -0.0, 2.0]
            values[position] = bits_float(word)
            for gg in (1.0, math.inf):
                vector(f"nonfinite-{word:016x}-{position}-{gg}", values, gg)
    rng = random.Random(seed)
    randoms = []
    for index in range(random_vectors):
        scale = math.ldexp(1.0, rng.randint(-25, 25))
        values = tuple(rng.uniform(-2.0, 2.0) * scale for _ in range(3))
        randoms.append((f"seeded-{index}", values, norm(values)))
    initial = (float_bits(91.25), float_bits(-0.0), 0x7ff8000000000051)
    cases = []
    for l in range(21):
        for category, vectors in (("axes-thresholds-invalid-norms-ieee", fixed), ("seeded-random", randoms)):
            if not vectors:
                continue
            ng = len(vectors)
            output_len = ng * (l + 1) ** 2 + 3
            cases.append({"name": f"l-{l}-{category}", "category": category,
                          "lmax2": (l + 1) ** 2, "ng": ng,
                          "g": tuple(tuple(float_bits(x) for x in item[1]) for item in vectors),
                          "gg": tuple(float_bits(item[2]) for item in vectors),
                          "vector_names": tuple(item[0] for item in vectors),
                          "initial": tuple(initial[index % len(initial)] for index in range(output_len))})
    for lmax2, ng in ((2, 0), (4, -1), (i32_max := 2**31 - 1, -2**31), (0, 2), (-1, 2), (-2**31, i32_max)):
        cases.append({"name": f"noop-{lmax2}-{ng}", "category": "no-op-dimensions",
                      "lmax2": lmax2, "ng": ng, "g": (), "gg": (), "vector_names": (), "initial": initial})
    fatal_cases = []
    for lmax2 in (2, 3, 8, 440, 442, 484, 2**31 - 1):
        fatal_cases.append({"name": f"invalid-lmax2-{lmax2}", "category": "upf-error",
                            "lmax2": lmax2, "ng": 1, "g": ((0, 0, 0),), "gg": (0,),
                            "vector_names": (), "initial": initial})
    return cases, fatal_cases


def serialize(cases):
    records = []
    for case in cases:
        records.append(f"{case['lmax2']} {case['ng']} {len(case['g'])} {len(case['gg'])} {len(case['initial'])}\n")
        for values in (tuple(x for vector in case["g"] for x in vector), case["gg"], case["initial"]):
            records.append(" ".join(f"{word:016x}" for word in values) + "\n")
    return "".join(records)


def parse_output(output, cases):
    lines = output.splitlines()
    if len(lines) != len(cases):
        raise RuntimeError(f"Expected {len(cases)} outputs, got {len(lines)}")
    results = []
    for line, case in zip(lines, cases):
        if line.startswith("fatal|"):
            fields = line.split("|", 3)
            if len(fields) != 4:
                raise RuntimeError(f"Invalid diagnostic: {line!r}")
            results.append({"status": "fatal", "code": int(fields[1]), "routine": fields[2], "message": fields[3]})
        else:
            words = line.split()
            if len(words) != 1 + len(case["initial"]) or words[0] != "ok":
                raise RuntimeError(f"Invalid output for {case['name']}: {line[:100]!r}")
            results.append({"status": "ok", "values": tuple(int(word, 16) for word in words[1:])})
    return results


def rust_probe(repo, profile, env):
    command = ["cargo", "build", "--features", "oracle-probe", "--bin", "ylmr2-probe", "--message-format=json"]
    if profile == "release":
        command.append("--release")
    result = run(command, cwd=repo, env=env)
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "ylmr2-probe" and item.get("executable"):
            return Path(item["executable"])
    raise RuntimeError("Cargo did not report the ylmr2-probe executable")


def compare(cases, expected, actual):
    counts = Counter()
    classes = Counter()
    failures = []
    max_abs = 0.0
    max_rel = 0.0
    for case, wanted, got in zip(cases, expected, actual):
        counts["cases_compared"] += 1
        if wanted["status"] != got["status"] or wanted["status"] == "fatal":
            counts["fatal_diagnostics_compared"] += 1
            if wanted != got:
                counts["failures"] += 1
                if len(failures) < 8:
                    failures.append({"case": case["name"], "fortran": wanted, "rust": got})
            continue
        for index, (left, right) in enumerate(zip(wanted["values"], got["values"])):
            counts["output_values"] += 1
            counts["bitwise_equal_values"] += int(left == right)
            a, b = bits_float(left), bits_float(right)
            kind = "nan" if math.isnan(a) else "infinite" if math.isinf(a) else "zero" if a == 0.0 else "finite-nonzero"
            classes[kind] += 1
            if math.isnan(a) or math.isnan(b):
                passed = math.isnan(a) and math.isnan(b)
                counts["nonfinite_classification_mismatches"] += int(not passed)
                counts["differing_nan_bits"] += int(passed and left != right)
                counts["differing_nan_signs"] += int(passed and (left >> 63) != (right >> 63))
                counts["differing_nan_payloads"] += int(passed and (left & 0x000fffffffffffff) != (right & 0x000fffffffffffff))
            elif math.isinf(a) or math.isinf(b):
                passed = left == right
                counts["nonfinite_classification_mismatches"] += int(not passed)
            else:
                absolute = abs(a - b)
                relative = absolute / abs(a) if a != 0.0 else 0.0
                max_abs = max(max_abs, absolute)
                max_rel = max(max_rel, relative)
                passed = absolute <= ABS_TOLERANCE + REL_TOLERANCE * abs(a)
                counts["signed_zero_bit_differences"] += int(a == 0.0 and b == 0.0 and left != right)
                counts["finite_values_with_bit_differences"] += int(left != right)
            # The no-op buffers and suffixes must be preserved bit-for-bit,
            # even where ordinary numerical acceptance permits a NaN bit change.
            computed = max(case["ng"], 0) * max(case["lmax2"], 0) if case["ng"] > 0 and case["lmax2"] > 0 else 0
            if index >= computed:
                passed = left == right == case["initial"][index]
                counts["untouched_values_compared"] += 1
            if not passed:
                counts["failures"] += 1
                if len(failures) < 8:
                    ng = max(case["ng"], 1)
                    failures.append({"case": case["name"], "output_index": index,
                                     "vector": index % ng, "harmonic": index // ng,
                                     "fortran": f"{left:016x}", "rust": f"{right:016x}"})
    names = ("cases_compared", "fatal_diagnostics_compared", "output_values", "bitwise_equal_values",
             "finite_values_with_bit_differences", "signed_zero_bit_differences", "differing_nan_bits",
             "differing_nan_signs", "differing_nan_payloads",
             "nonfinite_classification_mismatches", "untouched_values_compared", "failures")
    return {**{name: counts[name] for name in names},
            "max_abs_error": max_abs if math.isfinite(max_abs) else "infinity",
            "max_relative_error_nonzero_oracle": max_rel if math.isfinite(max_rel) else "infinity",
            "oracle_output_classes": dict(classes), "failure_examples": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--profiles", choices=("both", "debug", "release"), default="both")
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x5145594c4d)
    parser.add_argument("--random-vectors", type=int, default=128)
    parser.add_argument("--fortran-compiler", default="gfortran")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.random_vectors < 0:
        parser.error("--random-vectors must be nonnegative")
    repo = Path(__file__).resolve().parents[1]
    source = (args.source or repo.parent / "q-e-7.6").resolve()
    compiler = shutil.which(args.fortran_compiler)
    if compiler is None:
        parser.error(f"Fortran compiler is unavailable: {args.fortran_compiler}")
    env = os.environ.copy()
    for name in ("RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        env.pop(name, None)
    env["CARGO_ENCODED_RUSTFLAGS"] = ""
    cases, fatal_cases = corpus(args.seed, args.random_vectors)
    all_cases = cases + fatal_cases
    inputs = serialize(cases)
    profiles = ("debug", "release") if args.profiles == "both" else (args.profiles,)
    report = {
        "reference_commit": REFERENCE_COMMIT, "reference_repository": "pinned Git objects", "source_sha256": {},
        "rust_source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                               for name in ("src/upf/spherical.rs", "tests/spherical.rs", "tools/ylmr2_probe.rs", "src/constants.rs")},
        "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "oracle_driver_sha256": hashlib.sha256(FORTRAN_DRIVER.encode()).hexdigest(),
        "error_capture_shim_sha256": hashlib.sha256(ERROR_SHIM.encode()).hexdigest(),
        "corpus_sha256": hashlib.sha256(serialize(all_cases).encode("ascii")).hexdigest(),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "rustc": run(["rustc", "--version"], cwd=repo, env=env).stdout.strip(),
        "cargo": run(["cargo", "--version"], cwd=repo, env=env).stdout.strip(),
        "python": platform.python_version(), "fortran_compiler": run([compiler, "--version"], cwd=repo).stdout.splitlines()[0],
        "rust_build_environment": {"CARGO_ENCODED_RUSTFLAGS": "", "RUSTFLAGS": None, "RUSTC": None,
                                   "RUSTC_WRAPPER": None, "RUSTC_WORKSPACE_WRAPPER": None},
        "seed": args.seed, "random_vectors_per_lmax": args.random_vectors, "cases": len(all_cases),
        "fixed_vectors_per_lmax": len(cases[0]["g"]),
        "vector_rows_evaluated": sum(case["ng"] for case in cases if case["ng"] > 0 and case["lmax2"] > 0),
        "computed_outputs_per_configuration": sum(case["ng"] * case["lmax2"] for case in cases if case["ng"] > 0 and case["lmax2"] > 0),
        "case_categories": dict(Counter(case["category"] for case in all_cases)), "lmax_covered": list(range(21)),
        "acceptance": {"absolute_tolerance": ABS_TOLERANCE, "relative_tolerance": REL_TOLERANCE,
                       "finite_formula": "abs(rust-oracle) <= abs_tol + rel_tol*abs(oracle)",
                       "rationale": "Predeclared approximately 900-epsilon allowance for roughly 200 rounding steps through l<=20 and math-library differences; invariant tests independently verify normalization and phase",
                       "nonfinite": "NaN/NaN and infinity/sign classification; signed-zero and NaN-bit differences are recorded",
                       "untouched_outputs": "Exact original bits required for no-op buffers and output suffixes"},
        "bounds_policy": "Rust slice bounds errors are tested separately; no-op dimensions return first and invalid lmax2 invokes the original diagnostic before arrays are accessed",
        "limits": "Serial CPU routine only; no CUDA/OpenMP/QE integration or floating-point exception/trapping guarantee",
        "comparisons": [],
    }
    with tempfile.TemporaryDirectory(prefix="qe-rs-ylmr2-") as temporary:
        temp = Path(temporary)
        for name in SOURCE_FILES:
            data = subprocess.run(["git", "-C", str(source), "show", f"{REFERENCE_COMMIT}:{name}"],
                                  capture_output=True, check=True, ).stdout
            report["source_sha256"][name] = hashlib.sha256(data).hexdigest()
            (temp / Path(name).name).write_bytes(data)
        (temp / "driver.f90").write_text(FORTRAN_DRIVER, encoding="utf-8")
        (temp / "upf_error.f90").write_text(ERROR_SHIM, encoding="utf-8")
        oracle = {}
        for optimization in ("-O0", "-O3"):
            executable = temp / f"oracle-{optimization[1:]}"
            run([compiler, optimization, *FORTRAN_FLAGS, "upf_kinds.f90", "upf_const.f90", "ylmr2.f90",
                 "upf_error.f90", "driver.f90", "-o", executable], cwd=temp)
            expected = parse_output(run([executable], cwd=temp, input_text=inputs).stdout, cases)
            for case in fatal_cases:
                expected.extend(parse_output(run([executable], cwd=temp, input_text=serialize([case])).stdout, [case]))
            oracle[optimization] = expected
        for profile in profiles:
            executable = rust_probe(repo, profile, env)
            actual = parse_output(run([executable], cwd=repo, input_text=serialize(all_cases), env=env).stdout, all_cases)
            for optimization, expected in oracle.items():
                comparison = compare(all_cases, expected, actual)
                comparison.update({"rust_profile": profile, "fortran_flags": [optimization, *FORTRAN_FLAGS]})
                report["comparisons"].append(comparison)
    report["passed"] = all(item["failures"] == 0 for item in report["comparisons"])
    output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.report:
        args.report.write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"ylmr2 validation failed: {error}", file=sys.stderr)
        sys.exit(2)
