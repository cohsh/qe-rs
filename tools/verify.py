#!/usr/bin/env python3
"""Check a pinned QE checkout and run independent numerical comparisons."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys

from oracle import COMPILERS, add_compiler, PROJECT, pinned_commits, REFERENCE_COMMIT, THREAD_COUNTS, sha, source_hashes

DRIVERS = ("recips", "cell", "cell_wrappers", "sort", "quadrature", "ylmr2",
           "rgen", "blas_vector", "upf", "smearing", "w90_utility", "d2mxc", "pz", "pbecor")


def language(name):
    return "c" if name == "pbecor" else "fortran"


def report_counts(name, report, *, details=None):
    """Require one result per requested build pair, even for per-input runs."""
    if report["reference_commit"] != REFERENCE_COMMIT:
        raise ValueError("reference revision mismatch")
    dependency = {"blas_vector": "lapack", "rgen": "lapack", "w90_utility": "wannier90"}.get(name)
    if dependency and report[f"{dependency}_commit"] != pinned_commits()[f"external/{dependency}"]:
        raise ValueError("dependency revision mismatch")
    pairs = [(profile, flag) for profile in ("debug", "release") for flag in ("-O0", "-O3")]
    if name == "upf":
        rows = report["runs"]
        inputs = [(reader, case["name"]) for case in report["inputs"]
                  for reader in ("new", "v1") if reader == "new" or case["legacy"]]
        if not any(reader == "v1" for reader, _ in inputs):
            raise ValueError("missing legacy input")
        if len(set(inputs)) != len(inputs) or report["source_snapshot_unchanged"] is not True:
            raise ValueError("duplicate input or changed sources")
        numerical = set()
        failed_records = 0
        for row in rows:
            if row["passed"] is not True or row.get("lines", 0) <= 0:
                failed_records += 1
                continue
            if row["reference_domain"] == "defined" and row.get("real_values", 0) > 0:
                numerical.add((row["rust_profile"], row["fortran_flags"][0]))
        if numerical != set(pairs):
            raise ValueError("missing defined numerical reader comparisons")
        undefined = sum(row["reference_domain"] != "defined" for row in rows)
    else:
        rows = report["comparisons"]
        if name == "rgen" and any(row["configuration"] != "default-" + row["fortran_flags"][0][1:]
                                  or "-ffrontend-optimize" in row["fortran_flags"] for row in rows):
            raise ValueError("diagnostics cannot replace the default rgen comparison")
        if name == "smearing" and any(3 * row["retained_values"] != 4 * report["cases"] for row in rows):
            raise ValueError("incomplete inactive spin coverage")
        if name in ("pz", "pbecor"):
            counts = report["cases_by_routine"]
            if sum(counts.values()) != report["cases"] or len(counts) != 3 or min(counts.values()) <= 0:
                raise ValueError("incomplete correlation routines")
            if name == "pz" and any(row["output_values"] != 2 * report["cases"] for row in rows):
                raise ValueError("incomplete energy or potential")
            if name == "pbecor" and any(not 0 < row["retained_values"] < row["output_values"]
                                         for row in rows):
                raise ValueError("missing retained or computed PBE cells")
        inputs = [(None, None)]
        undefined = len(report.get("undefined_domains", []))
        count, scale, failed = {
            **dict.fromkeys(("recips", "w90_utility"), ("output_values", 9, "failures")),
            "quadrature": ("asum_values", 1, "failures"),
            "sort": ("cases_compared", 1, "failed_cases"),
            "ylmr2": ("cases_compared", 1, "failures"),
        }.get(name, ("cases", 1, "failed_cases"))
        if any(row.get(count) != scale * report["cases"] for row in rows):
            raise ValueError("incomplete numerical comparison")
        failed_records = sum(row.get(failed) != 0 for row in rows)
    flag_key = language(name) + "_flags"
    observed = Counter((row.get("reader"), row.get("case"), row["rust_profile"],
                        row[flag_key][0]) for row in rows)
    expected = Counter((*item, *pair) for item in inputs for pair in pairs)
    cases = len(report["inputs"]) if name == "upf" else report["cases"]
    if type(cases) is not int or cases < 1 or not rows or observed != expected:
        raise ValueError("empty, repeated or incomplete comparison matrix")
    counts = {"inputs": cases, "comparison_records": len(rows), "undefined_records": undefined,
              "failed_records": failed_records,
              "skipped_lines": sum(row.get("explicit_skip_lines", 0) for row in rows)}
    if details is not None:
        details.update(counts)
    if report["passed"] is not True or failed_records:
        raise ValueError("comparison failed")
    return counts


def candidate_hashes():
    paths = ["Cargo.toml", "Cargo.lock"]
    for directory in ("src", "tests", "tools", "reference"):
        paths.extend(str(path.relative_to(PROJECT)) for path in sorted((PROJECT / directory).rglob("*"))
                     if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts)
    return source_hashes(paths)


def verify(source, output, drivers, compiler, rust_tests, c_compiler=COMPILERS["c"]):
    drivers = tuple(dict.fromkeys(drivers))
    if not drivers or not set(drivers).issubset(DRIVERS):
        raise ValueError("select at least one registered comparison")
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    env = dict(os.environ, TMPDIR=str(output), TEMP=str(output), TMP=str(output),
               **dict.fromkeys(THREAD_COUNTS, "1"))
    env.setdefault("CARGO_TARGET_DIR", str(output / "target"))
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    summary = {"reference_commit": REFERENCE_COMMIT, "candidate_sha256": candidate_hashes(),
               "requested": list(drivers), "steps": {}, "passed": False}
    python = [sys.executable, "-IB"]

    def save():
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def step(name, command, report=None):
        entry = summary["steps"][name] = {"passed": False}
        save()
        try:
            with (output / f"{name}.log").open("xb") as log:
                result = subprocess.run(command, cwd=PROJECT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, check=False)
            entry["exit"] = result.returncode
            if report is not None:
                raw = report.read_bytes()
                entry["sha256"] = sha(raw)
                data = json.loads(raw)
                if name == "names":
                    if data["passed"] is not True:
                        raise ValueError("declaration check failed")
                    entry["coverage"] = data["coverage"]["actual"]
                else:
                    report_counts(name, data, details=entry)
            entry["passed"] = result.returncode == 0
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            entry["error"] = str(error)
        save()
        print(name, json.dumps(entry), flush=True)
        return entry["passed"]

    if not (step("status", [*python, "tools/port_status.py", "--check"])
            and step("inventory", [*python, "tools/reference_inventory.py", "--reference", source, "--check"])
            and step("names", [*python, "tools/check_upstream_names.py", "--reference", source,
                               "--output", output / "names"], output / "names/report.json")):
        return False
    if rust_tests and not step("rust", ["cargo", "test", "--locked", "--offline", "--all-features"]):
        return False
    for name in drivers:
        path = output / f"{name}.json"
        lang = language(name)
        command = [sys.executable, "-B", f"tools/validate_{name}.py", "--source", source,
                   f"--{lang}-compiler", c_compiler if lang == "c" else compiler, "--report", path]
        if name == "upf":
            command.extend(["--reader", "both"])
        step(name, command, path)
    summary["unchanged"] = candidate_hashes() == summary["candidate_sha256"]
    summary["passed"] = summary["unchanged"] and all(item["passed"] for item in summary["steps"].values())
    save()
    return summary["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory outside both source trees")
    for lang in COMPILERS:
        add_compiler(parser, lang)
    parser.add_argument("--rust-tests", action="store_true", help="run all Rust tests before comparisons")
    parser.add_argument("--case", choices=DRIVERS, action="append", help="repeat to select drivers, default all")
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(root) for root in (PROJECT, source)):
        parser.error("choose an unused output directory outside both source trees")
    if not __debug__:
        parser.error("enable Python assertions")
    os.umask(0o077)
    return int(not verify(source, output, args.case or DRIVERS,
                          args.fortran_compiler, args.rust_tests, args.c_compiler))


if __name__ == "__main__":
    raise SystemExit(main())
