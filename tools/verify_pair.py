"""Run two trusted qe-rs trees against one pinned reference and compare their evidence."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import compare_runs
import verify


def run_tree(tree, root, requested, options, required_steps):
    """Run the tree's own verifier. Keep failures available for strict comparisons."""
    missing = [p for p in ("Cargo.toml", "Cargo.lock", "README.md", "TARGETS.md", "tools/verify.py")
               if not (tree / p).is_file()]
    missing.extend(p for p in ("tests", "src", "reference") if not (tree / p).is_dir())
    selected = [name for name in requested if (tree / f"tools/validate_{name}.py").is_file()]
    entry = dict(exit=None, passed=False, unavailable=[n for n in requested if n not in selected])
    if missing or not selected:
        entry.update(error="incomplete tree or no available comparisons", missing=missing)
        return entry, None

    command = [sys.executable, "-B", "tools/verify.py", "--output", root, *options]
    for name in selected:
        command.extend(["--case", name])
    scratch = root.with_name(root.name + "-tmp")
    env = dict(os.environ, PYTHONNOUSERSITE="1", CARGO_TARGET_DIR=str(root / "target"),
               TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
    for key in ("PYTHONPATH", verify.BUILT_PROBES, verify.WORKERS):
        env.pop(key, None)
    try:
        scratch.mkdir(mode=0o700)
        with root.with_suffix(".log").open("xb") as log:
            entry["exit"] = subprocess.run(command, cwd=tree, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, check=False).returncode
        summary = compare_runs.load_summary(root)
        if (summary["requested"] != selected or not required_steps.issubset(summary["steps"])
                or type(summary["passed"]) is not bool or entry["exit"] != int(not summary["passed"])):
            raise ValueError("verification did not complete as requested")
    except compare_runs.DATA_ERRORS:
        entry["error"] = "verification unavailable, failed prerequisite or invalid summary"
        return entry, None
    entry.update(passed=summary["passed"], elapsed_seconds=summary.get("elapsed_seconds"),
                 comparison_seconds=summary.get("comparison_seconds"))
    return entry, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    verify.add_arguments(parser)
    parser.add_argument("--baseline", type=Path, required=True, help="trusted older qe-rs source tree")
    args = parser.parse_args(argv)
    baseline = args.baseline.resolve()
    source, output = verify.validate_paths(parser, args, baseline)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    requested = list(dict.fromkeys(args.case or verify.DRIVERS))
    common = ["--source", source]
    if args.jobs != verify.DEFAULT_JOBS:
        common.extend(["--jobs", str(args.jobs)])
    for lang in verify.COMPILERS:
        common.extend([f"--{lang}-compiler", getattr(args, lang + "_compiler")])
    required = set()
    if args.rust_tests:
        common.append("--rust-tests")
        required.add("rust")
    current = [*common, "--workers-per-case", str(args.workers_per_case)]
    if args.batch_build:
        current.append("--batch-build")

    roots = (output / "base", output / "current")
    old, before = run_tree(baseline, roots[0], requested, common, required)
    new, after = run_tree(verify.PROJECT, roots[1], requested, current,
                          required | ({"probes"} if args.batch_build else set()))
    result = dict(requested=requested, base=old, current=new)
    code = 2
    if before is None or after is None:
        result.update(status="incomparable", reason="one or both runs lack valid prerequisites")
    else:
        result.update(compare_runs.compare(roots, (before, after), requested))
        if not result["counts"]["incomparable"]:
            # Matching failures are still failures of both strict runs.
            code = int(not old["passed"] or not new["passed"] or
                       result["counts"]["unchanged"] != len(requested))
    result.update(passed=code == 0, exit=code)
    text = json.dumps(result, indent=2)
    (output / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    os.umask(0o077)
    raise SystemExit(main())
