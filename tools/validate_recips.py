#!/usr/bin/env python3
"""Compare Rust recips with unmodified, commit-pinned QE Fortran processes.

No third-party Python packages are required. Default acceptance compares every
f64 bit for non-NaNs, including signed zeros and infinities. NaN pairs may have
different signs/payloads; those differences are counted and reported. Optional
``--nan-policy bitwise`` requires identical NaN bits too, and may fail solely
because compiler optimization changes NaN propagation. Neither policy establishes
compatibility for other platforms, compilers, QE routines, or floating-point
exception flags/trapping modes.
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
SOURCE_FILES = ("Modules/kind.f90", "Modules/recips.f90")
FORTRAN_DRIVER = """program recips_oracle
  use kinds, only: DP, i8b
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end
  implicit none
  real(DP) :: a(3,3), b(3,3)
  integer(i8b) :: input_bits(9), output_bits(9)
  integer :: status
  if (storage_size(0.0_DP) /= 64 .or. radix(0.0_DP) /= 2 .or. &
      digits(0.0_DP) /= 53 .or. maxexponent(0.0_DP) /= 1024 .or. &
      minexponent(0.0_DP) /= -1021 .or. bit_size(0_i8b) /= 64) &
      error stop 'Oracle requires IEEE binary64 DP and 64-bit i8b'
  do
    read(input_unit, '(9(Z16,1X))', iostat=status) input_bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'Invalid input bit pattern record'
    a = reshape(transfer(input_bits, [0.0_DP], 9), [3,3])
    call recips(a(:,1), a(:,2), a(:,3), b(:,1), b(:,2), b(:,3))
    output_bits = transfer(b, output_bits)
    write(output_unit, '(9(Z16.16,1X))') output_bits
  end do
end program recips_oracle
"""


def run(command, *, cwd, input_text=None, env=None):
    """Run without a shell; all probes are independent child processes."""
    result = subprocess.run(
        [str(arg) for arg in command],
        cwd=cwd,
        input=input_text,
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}): {command!r}\n"
            f"{result.stdout}\n{result.stderr}"
        )
    return result


def float_bits(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def bits_float(value):
    return struct.unpack(">d", struct.pack(">Q", value))[0]


def is_nan_bits(value):
    return value & 0x7FF0000000000000 == 0x7FF0000000000000 and bool(
        value & 0x000FFFFFFFFFFFFF
    )


def corpus(seed, random_cases):
    """Generate vector-major binary64 inputs, including exceptional values."""
    cases = []

    def add(name, category, values):
        assert len(values) == 9
        cases.append((name, category, tuple(float_bits(x) for x in values)))

    def add_bits(name, values):
        assert len(values) == 9
        cases.append((name, "raw-bits", tuple(values)))

    identity = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    add("identity", "fixed", identity)
    add("skew", "fixed", (2.0, 1.0, -1.0, 0.0, 3.0, 2.0, 1.0, -2.0, 4.0))
    add("left-handed", "fixed", (-2.0, 0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 8.0))
    add("permuted-left-handed", "fixed", (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0))
    add("all-negative", "fixed", (-2.0, -1.0, -3.0, -4.0, -7.0, -2.0, -1.0, -9.0, -5.0))
    add("zero-cell", "singular", (0.0,) * 9)
    add("negative-zero-cell", "singular", (-0.0,) * 9)
    add("rank-one", "singular", (1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0))
    add("rank-two", "singular", (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0))
    add("duplicate-vectors", "singular", (2.0, -1.0, 3.0, 2.0, -1.0, 3.0, 1.0, 4.0, -7.0))
    add("signed-zero-diagonal", "fixed", (1.0, -0.0, -0.0, -0.0, 1.0, -0.0, -0.0, -0.0, 1.0))
    for index, value in enumerate((math.inf, -math.inf, sys.float_info.max, sys.float_info.min, math.ulp(0.0))):
        diagonal = tuple(value if i in (0, 4, 8) else 0.0 for i in range(9))
        add(f"ieee-diagonal-{index}", "ieee-extreme", diagonal)
        first = (value,) + identity[1:]
        add(f"ieee-first-{index}", "ieee-extreme", first)
    for payload in (0x7FF8000000000001, 0xFFF8000000001234, 0x7FF0000000000001):
        for index in (0, 1, 4, 8):
            values = [float_bits(x) for x in identity]
            values[index] = payload
            add_bits(f"nan-{payload:016x}-at-{index}", values)
    for exponent in (-1074, -1070, -1022, -800, -400, -340, -339, -170, -1, 0, 1, 170, 339, 340, 400, 800, 1000, 1020):
        for sign in (-1.0, 1.0):
            scale = sign * math.ldexp(1.0, exponent)
            add(f"scale-{exponent}-{sign}", "scaled", tuple(x * scale for x in identity))

    rng = random.Random(seed)
    for index in range(random_cases):
        mode = index % 5
        if mode == 0:
            add(f"uniform-{index}", "random-uniform", [rng.uniform(-8.0, 8.0) for _ in range(9)])
        elif mode == 1:
            values = [math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(-300, 300)) for _ in range(9)]
            add(f"dynamic-{index}", "random-dynamic", values)
        elif mode == 2:
            a1 = [float(rng.randint(-16, 16)) for _ in range(3)]
            a2 = [float(rng.randint(-16, 16)) for _ in range(3)]
            a3 = [x + y for x, y in zip(a1, a2)]
            if index % 2:
                position = rng.randrange(3)
                a3[position] = math.nextafter(a3[position], math.inf)
            add(f"near-singular-{index}", "random-near-singular", a1 + a2 + a3)
        elif mode == 3:
            exponent = rng.randint(-1070, 1020)
            values = [math.ldexp(rng.uniform(-1.0, 1.0), exponent) for _ in range(9)]
            add(f"scaled-{index}", "random-scaled", values)
        else:
            add_bits(f"raw-{index}", [rng.getrandbits(64) for _ in range(9)])
    return cases


def parse_output(output, expected_cases):
    records = []
    for line in output.splitlines():
        words = line.split()
        if len(words) != 9 or any(len(word) != 16 for word in words):
            raise RuntimeError(f"Unexpected probe output: {line!r}")
        records.append(tuple(int(word, 16) for word in words))
    if len(records) != expected_cases:
        raise RuntimeError(f"Expected {expected_cases} output records, got {len(records)}")
    return records


def rust_probe(repo, profile, env):
    command = ["cargo", "build", "--features", "oracle-probe", "--bin", "recips-probe", "--message-format=json"]
    if profile == "release":
        command.append("--release")
    result = run(command, cwd=repo, env=env)
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "recips-probe":
            executable = item.get("executable")
            if executable:
                return Path(executable)
    raise RuntimeError("Cargo did not report the recips-probe executable")


def compare(cases, expected, actual, nan_policy):
    exact = 0
    nan_differences = 0
    nan_sign_differences = 0
    nan_payload_differences = 0
    non_nan_mismatches = 0
    nan_classification_mismatches = 0
    failures = 0
    examples = []
    nan_examples = []
    classes = Counter()
    for (name, _, inputs), wanted, got in zip(cases, expected, actual):
        for index, (left, right) in enumerate(zip(wanted, got)):
            value = bits_float(left)
            classes["nan" if math.isnan(value) else "infinite" if math.isinf(value) else "zero" if value == 0.0 else "finite-nonzero"] += 1
            if left == right:
                exact += 1
                continue
            both_nan = is_nan_bits(left) and is_nan_bits(right)
            nan_differences += int(both_nan)
            if both_nan:
                nan_sign_differences += int((left >> 63) != (right >> 63))
                nan_payload_differences += int((left & 0x000FFFFFFFFFFFFF) != (right & 0x000FFFFFFFFFFFFF))
                if len(nan_examples) < 8:
                    nan_examples.append({"case": name, "output_index": index, "fortran": f"{left:016x}", "rust": f"{right:016x}"})
            elif is_nan_bits(left) or is_nan_bits(right):
                nan_classification_mismatches += 1
            else:
                non_nan_mismatches += 1
            if both_nan and nan_policy == "classification":
                continue
            failures += 1
            if len(examples) < 8:
                examples.append({
                    "case": name,
                    "output_vector": index // 3 + 1,
                    "output_component": index % 3 + 1,
                    "inputs": [f"{x:016x}" for x in inputs],
                    "fortran": f"{left:016x}",
                    "rust": f"{right:016x}",
                })
    return {
        "output_values": len(cases) * 9,
        "exact_bit_matches": exact,
        "differing_nan_bits": nan_differences,
        "differing_nan_signs": nan_sign_differences,
        "differing_nan_payloads": nan_payload_differences,
        "non_nan_bitwise_mismatches": non_nan_mismatches,
        "nan_classification_mismatches": nan_classification_mismatches,
        "failures": failures,
        "oracle_output_classes": dict(classes),
        "failure_examples": examples,
        "nan_difference_examples": nan_examples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="QE git repository (worktree content is never read)")
    parser.add_argument("--profiles", choices=("both", "debug", "release"), default="both")
    parser.add_argument("--random-cases", type=int, default=4096)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x51453736)
    parser.add_argument("--nan-policy", choices=("bitwise", "classification"), default="classification")
    parser.add_argument("--fortran-compiler", default="gfortran")
    parser.add_argument("--report", type=Path, help="Also save the JSON report to this path")
    args = parser.parse_args()
    if args.random_cases < 0:
        parser.error("--random-cases must be nonnegative")
    repo = Path(__file__).resolve().parent.parent
    source = (args.source or repo.parent / "q-e-7.6").resolve()
    compiler = shutil.which(args.fortran_compiler)
    if compiler is None:
        parser.error(f"Fortran compiler is unavailable: {args.fortran_compiler}")
    profiles = ("debug", "release") if args.profiles == "both" else (args.profiles,)
    rust_env = os.environ.copy()
    # Cargo gives this variable precedence over RUSTFLAGS and config rustflags.
    # Disable external compiler/wrapper substitutions for the measured builds.
    for name in ("RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        rust_env.pop(name, None)
    rust_env["CARGO_ENCODED_RUSTFLAGS"] = ""
    cases = corpus(args.seed, args.random_cases)
    input_text = "".join(" ".join(f"{word:016x}" for word in bits) + "\n" for _, _, bits in cases)
    report = {
        "reference_commit": REFERENCE_COMMIT,
        "reference_repository": "pinned Git objects",
        "source_sha256": {},
        "rust_source_sha256": {str(file): hashlib.sha256((repo / file).read_bytes()).hexdigest() for file in (Path("src/lattice.rs"), Path("tools/recips_probe.rs"))},
        "oracle_driver_sha256": hashlib.sha256(FORTRAN_DRIVER.encode("utf-8")).hexdigest(),
        "corpus_sha256": hashlib.sha256(input_text.encode("ascii")).hexdigest(),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "rustc": run(["rustc", "--version"], cwd=repo).stdout.strip(),
        "cargo": run(["cargo", "--version"], cwd=repo).stdout.strip(),
        "python": platform.python_version(),
        "rust_build_environment": {"CARGO_ENCODED_RUSTFLAGS": "", "RUSTFLAGS": None, "RUSTC": None, "RUSTC_WRAPPER": None, "RUSTC_WORKSPACE_WRAPPER": None},
        "fortran_compiler": run([compiler, "--version"], cwd=repo).stdout.splitlines()[0],
        "nan_policy": args.nan_policy,
        "nan_policy_description": "All 64 bits, including NaN sign and payload, must agree." if args.nan_policy == "bitwise" else "NaN pairs may differ in sign/payload; every other bit must agree.",
        "seed": args.seed,
        "cases": len(cases),
        "case_categories": dict(Counter(category for _, category, _ in cases)),
        "comparisons": [],
        "limits": "Local recips evidence only; no guarantee for other platforms, compiler flags, QE routines, exception flags, or trapping modes.",
    }
    with tempfile.TemporaryDirectory(prefix="qe-rs-recips-") as temporary:
        temp = Path(temporary)
        for file in SOURCE_FILES:
            # git show reads the pinned object; modified worktrees cannot affect the oracle.
            data = subprocess.run(
                ["git", "-C", str(source), "show", f"{REFERENCE_COMMIT}:{file}"],
                capture_output=True, check=True, ).stdout
            report["source_sha256"][file] = hashlib.sha256(data).hexdigest()
            (temp / Path(file).name).write_bytes(data)
        (temp / "driver.f90").write_text(FORTRAN_DRIVER, encoding="utf-8")
        oracle_results = {}
        for optimization in ("-O0", "-O3"):
            executable = temp / f"oracle-{optimization[1:]}"
            flags = [optimization, "-std=f2008", "-ffree-line-length-none", "-ffp-contract=off", "-fno-fast-math"]
            run([compiler, *flags, "kind.f90", "recips.f90", "driver.f90", "-o", executable], cwd=temp)
            oracle_results[optimization] = parse_output(run([executable], cwd=temp, input_text=input_text).stdout, len(cases))
        for profile in profiles:
            executable = rust_probe(repo, profile, rust_env)
            rust_results = parse_output(run([executable], cwd=repo, input_text=input_text, env=rust_env).stdout, len(cases))
            for optimization, expected in oracle_results.items():
                comparison = compare(cases, expected, rust_results, args.nan_policy)
                comparison.update({"rust_profile": profile, "fortran_flags": [optimization, "-std=f2008", "-ffree-line-length-none", "-ffp-contract=off", "-fno-fast-math"]})
                report["comparisons"].append(comparison)
    report["passed"] = all(item["failures"] == 0 for item in report["comparisons"])
    report["all_bits_equal"] = all(item["exact_bit_matches"] == item["output_values"] for item in report["comparisons"])
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"recips validation failed: {error}", file=sys.stderr)
        sys.exit(2)
