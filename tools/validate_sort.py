#!/usr/bin/env python3
"""Compare all QE sort.f90 routines with unmodified, pinned Fortran processes.

Acceptance is exact equality of every output value bit and every index,
including NaN payloads, signed zeros, untouched suffixes, and early returns.
These are permutation routines, so no floating-point result tolerance is needed.
Insufficient Rust slices are tested separately: such calls violate the original
Fortran calling preconditions and are never passed to the Fortran routines.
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
SOURCE_FILES = ("Modules/kind.f90", "Modules/sort.f90")
ROUTINES = ("hpsort_eps", "hpsort", "ihpsort")
FORTRAN_FLAGS = ("-std=f2008", "-ffree-line-length-none", "-ffp-contract=off", "-fno-fast-math")
FORTRAN_DRIVER = """program sort_oracle
  use kinds, only: DP, i8b
  use, intrinsic :: iso_fortran_env, only: input_unit, output_unit, iostat_end
  implicit none
  integer :: mode, n, nv, ni, status, i
  integer, allocatable :: ia(:), ind(:)
  integer(i8b), allocatable :: raw(:)
  integer(i8b) :: eps_bits
  character(16) :: eps_word
  real(DP), allocatable :: ra(:)
  real(DP) :: eps
  if (storage_size(0.0_DP) /= 64 .or. radix(0.0_DP) /= 2 .or. &
      digits(0.0_DP) /= 53 .or. maxexponent(0.0_DP) /= 1024 .or. &
      minexponent(0.0_DP) /= -1021 .or. bit_size(0_i8b) /= 64 .or. &
      bit_size(0) /= 32) error stop 'Oracle requires binary64 and default integer32'
  do
    read(input_unit, *, iostat=status) mode, n, nv, ni, eps_word
    if (status == iostat_end) exit
    if (status /= 0) error stop 'Invalid input header'
    if (nv < max(n,0) .or. ni < max(n,1)) error stop 'Invalid reference array bounds'
    read(eps_word, '(Z16)') eps_bits
    eps = transfer(eps_bits, eps)
    allocate(ra(nv), ia(nv), raw(nv), ind(ni))
    if (mode == 2) then
      read(input_unit, *, iostat=status) ia
    else
      read(input_unit, '(*(Z16,1X))', iostat=status) raw
      ra = transfer(raw, ra, nv)
    endif
    if (status /= 0) error stop 'Invalid input values'
    read(input_unit, *, iostat=status) ind
    if (status /= 0) error stop 'Invalid input indices'
    select case(mode)
    case(0)
      call hpsort_eps(n, ra, ind, eps)
    case(1)
      call hpsort(n, ra, ind)
    case(2)
      call ihpsort(n, ia, ind)
    case default
      error stop 'Invalid sort mode'
    end select
    write(output_unit, '(A)', advance='no') 'ok'
    do i = 1, nv
      if (mode == 2) then
        write(output_unit, '(1X,I0)', advance='no') ia(i)
      else
        write(output_unit, '(1X,Z16.16)', advance='no') transfer(ra(i), 0_i8b)
      endif
    enddo
    do i = 1, ni
      write(output_unit, '(1X,I0)', advance='no') ind(i)
    enddo
    write(output_unit, '(A)') ''
    deallocate(ra, ia, raw, ind)
  enddo
end program sort_oracle
"""


def run(command, *, cwd, input_text=None, env=None):
    result = subprocess.run(
        [str(arg) for arg in command], cwd=cwd, input=input_text,
        text=True, capture_output=True, env=env, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command!r}\n{result.stdout}\n{result.stderr}")
    return result


def float_bits(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def corpus(seed, random_cases):
    cases = []

    def add(name, category, mode, values, indices, n=None, eps=0.0):
        n = len(values) if n is None else n
        assert len(values) >= max(n, 0) and len(indices) >= max(n, 1)
        cases.append({"name": name, "category": category, "mode": mode, "n": n,
                      "values": tuple(values), "indices": tuple(indices), "eps": eps})

    def add_real(name, category, values, indices, epsilons=(0.0, 1.0), n=None):
        bits = [float_bits(value) for value in values]
        add(name + "-exact", category, 1, bits, indices, n)
        for index, eps in enumerate(epsilons):
            add(f"{name}-eps-{index}", category, 0, bits, indices, n, eps)

    epsilons = (-math.inf, -1.0, -0.0, 0.0, math.ulp(0.0), 1e-12, 1.0, math.inf, math.nan)
    for n in (-(2**31), -2, -1, 0, 1):
        for first in (0, -7, 13):
            values = [float_bits(-0.0)] if n == 1 else []
            add(f"early-real-{n}-{first}", "early-return", 1, values, [first], n)
            for index, eps in enumerate(epsilons):
                add(f"early-eps-{n}-{first}-{index}", "early-return", 0, values, [first], n, eps)
            add(f"early-int-{n}-{first}", "early-return", 2, [-(2**31)] if n == 1 else [], [first], n)
    for values in ([2.0, 1.0], [1.0, 1.0], [1.2, 0.6, 0.0], [1.0, 0.5, 0.0],
                   [3.0, -1.0, 3.0, -1.0], [-0.0, 0.0, -0.0, 0.0],
                   [math.inf, -math.inf, math.inf, 0.0],
                   [1.0, math.nextafter(1.0, math.inf), math.nextafter(1.0, -math.inf)]):
        for indices in ([0] * len(values), list(range(len(values), 0, -1)),
                        [7] * len(values), [-1] + [0] * (len(values) - 1)):
            add_real(f"fixed-{len(cases)}", "fixed-ieee-epsilon", values, indices, epsilons)
    for nan in (0x7ff8000000000001, 0xfff8000000001234, 0x7ff0000000000001):
        for position in range(4):
            bits = [float_bits(x) for x in (1.0, -0.0, math.inf, -1.0)]
            bits[position] = nan
            for mode in (0, 1):
                for index, eps in enumerate(epsilons if mode == 0 else (0.0,)):
                    add(f"nan-{nan:x}-{position}-{mode}-{index}", "nan-bits", mode, bits, [4, 1, 3, 2], eps=eps)
    for values in ([2, 1], [1, 1], [2**31 - 1, -(2**31), 0, -(2**31)], [3, -1, 3, -1]):
        add(f"integer-default-{len(cases)}", "integer-boundary", 2, values, [0] * len(values))
        add(f"integer-existing-{len(cases)}", "integer-boundary", 2, values, [2**31 - 1, -(2**31)] + [0] * (len(values) - 2))
    rng = random.Random(seed)
    for number in range(random_cases):
        n = rng.choice((2, 3, 4, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 257))
        nv, ni = n + rng.randrange(4), n + rng.randrange(4)
        indices = [rng.randint(-(2**31), 2**31 - 1) for _ in range(ni)]
        if number % 3 == 0:
            indices[0] = 0
        elif number % 3 == 1:
            indices = [7] * ni
        else:
            indices[0] = indices[0] or -1
        integers = [rng.randint(-(2**31), 2**31 - 1) if number % 2 else rng.randint(-8, 8) for _ in range(nv)]
        if number % 4 == 0:
            bits = [rng.getrandbits(64) for _ in range(nv)]
        elif number % 4 == 1:
            bits = [float_bits(float(rng.randint(-8, 8))) for _ in range(nv)]
        elif number % 4 == 2:
            bits = [float_bits(rng.uniform(-1.0, 1.0)) for _ in range(nv)]
        else:
            bits = [float_bits(math.ldexp(rng.uniform(-1.0, 1.0), rng.randint(-1070, 1020))) for _ in range(nv)]
        for mode in (0, 1, 2):
            add(f"random-{number}-{mode}", "seeded-random", mode,
                integers if mode == 2 else bits, indices, n, epsilons[number % len(epsilons)])
    for size in (1024, 4096):
        for mode in (0, 1, 2):
            for shape in ("ascending", "descending", "duplicates", "random"):
                values = (list(range(size)) if shape == "ascending" else
                          list(range(size, 0, -1)) if shape == "descending" else
                          [index % 13 for index in range(size)] if shape == "duplicates" else
                          [rng.randint(-10000, 10000) for _ in range(size)])
                values.extend((91919, -81818))
                indices = list(range(size, 0, -1)) + [-7, -8, -9]
                add(f"large-{size}-{mode}-{shape}", "large-array-with-suffix", mode,
                    values if mode == 2 else [float_bits(float(x)) for x in values], indices, size, 0.75)
    return cases


def serialize(cases):
    records = []
    for case in cases:
        values, indices = case["values"], case["indices"]
        records.append(f"{case['mode']} {case['n']} {len(values)} {len(indices)} {float_bits(case['eps']):016x}\n")
        records.append(" ".join(str(value) if case["mode"] == 2 else f"{value:016x}" for value in values) + "\n")
        records.append(" ".join(str(index) for index in indices) + "\n")
    return "".join(records)


def parse_output(output, cases):
    lines = output.splitlines()
    if len(lines) != len(cases):
        raise RuntimeError(f"Expected {len(cases)} output records, got {len(lines)}")
    records = []
    for line, case in zip(lines, cases):
        words = line.split()
        nv, ni = len(case["values"]), len(case["indices"])
        if len(words) != 1 + nv + ni or words[0] != "ok":
            raise RuntimeError(f"Unexpected output for {case['name']}: {line!r}")
        values = tuple(int(word, 10 if case["mode"] == 2 else 16) for word in words[1:1 + nv])
        indices = tuple(int(word) for word in words[1 + nv:])
        records.append((values, indices))
    return records


def rust_probe(repo, profile, env):
    command = ["cargo", "build", "--features", "oracle-probe", "--bin", "sort-probe", "--message-format=json"]
    if profile == "release":
        command.append("--release")
    result = run(command, cwd=repo, env=env)
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("target", {}).get("name") == "sort-probe" and item.get("executable"):
            return Path(item["executable"])
    raise RuntimeError("Cargo did not report the sort-probe executable")


def compare(cases, expected, actual):
    counts = Counter()
    by_routine = {routine: Counter() for routine in ROUTINES}
    examples = []
    for case, wanted, got in zip(cases, expected, actual):
        routine = by_routine[ROUTINES[case["mode"]]]
        routine["cases"] += 1
        case_failed = False
        for field, left, right in zip(("values", "indices"), wanted, got):
            counts[field + "_compared"] += len(left)
            routine[field + "_compared"] += len(left)
            for index, (a, b) in enumerate(zip(left, right)):
                if a != b:
                    counts[field + "_mismatches"] += 1
                    routine[field + "_mismatches"] += 1
                    case_failed = True
                    if len(examples) < 8:
                        examples.append({"case": case["name"], "routine": ROUTINES[case["mode"]],
                                         "field": field, "index": index, "fortran": a, "rust": b})
        counts["cases_compared"] += 1
        counts["failed_cases"] += case_failed
        routine["failed_cases"] += case_failed
    return {**{name: counts[name] for name in ("cases_compared", "values_compared", "indices_compared",
                                             "failed_cases", "values_mismatches", "indices_mismatches")},
            "by_routine": {key: dict(value) for key, value in by_routine.items()},
            "failure_examples": examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="Reference Git repository; worktree content is never read")
    parser.add_argument("--profiles", choices=("both", "debug", "release"), default="both")
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0x5145534f5254)
    parser.add_argument("--random-cases", type=int, default=768, help="Random arrays per routine")
    parser.add_argument("--fortran-compiler", default="gfortran")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.random_cases < 0:
        parser.error("--random-cases must be nonnegative")
    repo = Path(__file__).resolve().parents[1]
    source = (args.source or repo.parent / "q-e-7.6").resolve()
    compiler = shutil.which(args.fortran_compiler)
    if compiler is None:
        parser.error(f"Fortran compiler is unavailable: {args.fortran_compiler}")
    env = os.environ.copy()
    for name in ("RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER"):
        env.pop(name, None)
    env["CARGO_ENCODED_RUSTFLAGS"] = ""
    cases = corpus(args.seed, args.random_cases)
    input_text = serialize(cases)
    profiles = ("debug", "release") if args.profiles == "both" else (args.profiles,)
    report = {
        "reference_commit": REFERENCE_COMMIT, "reference_repository": "pinned Git objects", "source_sha256": {},
        "rust_source_sha256": {name: hashlib.sha256((repo / name).read_bytes()).hexdigest()
                               for name in ("src/sort.rs", "tools/sort_probe.rs", "tests/sort.rs")},
        "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "oracle_driver_sha256": hashlib.sha256(FORTRAN_DRIVER.encode()).hexdigest(),
        "corpus_sha256": hashlib.sha256(input_text.encode("ascii")).hexdigest(),
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "rustc": run(["rustc", "--version"], cwd=repo, env=env).stdout.strip(),
        "cargo": run(["cargo", "--version"], cwd=repo, env=env).stdout.strip(),
        "python": platform.python_version(), "fortran_compiler": run([compiler, "--version"], cwd=repo).stdout.splitlines()[0],
        "rust_build_environment": {"CARGO_ENCODED_RUSTFLAGS": "", "RUSTFLAGS": None, "RUSTC": None,
                                   "RUSTC_WRAPPER": None, "RUSTC_WORKSPACE_WRAPPER": None},
        "seed": args.seed, "random_arrays_per_routine": args.random_cases, "cases": len(cases),
        "case_categories": dict(Counter(case["category"] for case in cases)),
        "cases_by_routine": dict(Counter(ROUTINES[case["mode"]] for case in cases)),
        "acceptance": "Exact output value bits (including all NaNs and signed zeros), exact integer indices, and unchanged suffixes",
        "bounds_policy": "Rust checks values>=max(n,0), indices>=max(n,1) before mutation; invalid lengths are covered by Rust tests, never invoked in the Fortran oracle",
        "limits": "Standalone routines only; local compiler/hardware evidence, no QE integration or floating-point exception/trapping guarantee",
        "comparisons": [],
    }
    with tempfile.TemporaryDirectory(prefix="qe-rs-sort-") as temporary:
        temp = Path(temporary)
        for name in SOURCE_FILES:
            data = subprocess.run(["git", "-C", str(source), "show", f"{REFERENCE_COMMIT}:{name}"],
                                  capture_output=True, check=True, ).stdout
            report["source_sha256"][name] = hashlib.sha256(data).hexdigest()
            (temp / Path(name).name).write_bytes(data)
        (temp / "driver.f90").write_text(FORTRAN_DRIVER, encoding="utf-8")
        oracle = {}
        for optimization in ("-O0", "-O3"):
            executable = temp / f"oracle-{optimization[1:]}"
            flags = [optimization, *FORTRAN_FLAGS]
            run([compiler, *flags, "kind.f90", "sort.f90", "driver.f90", "-o", executable], cwd=temp)
            oracle[optimization] = parse_output(run([executable], cwd=temp, input_text=input_text).stdout, cases)
        for profile in profiles:
            executable = rust_probe(repo, profile, env)
            actual = parse_output(run([executable], cwd=repo, env=env, input_text=input_text).stdout, cases)
            for optimization, expected in oracle.items():
                comparison = compare(cases, expected, actual)
                comparison.update({"rust_profile": profile, "fortran_flags": [optimization, *FORTRAN_FLAGS]})
                report["comparisons"].append(comparison)
    report["passed"] = all(item["failed_cases"] == 0 for item in report["comparisons"])
    output = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"sort validation failed: {error}", file=sys.stderr)
        sys.exit(2)
