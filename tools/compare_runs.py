"""Compare existing verification records without running probes or granting numerical acceptance."""

import argparse
from collections import Counter
import json
from pathlib import Path

import oracle
import verify
from port2rust_pin import core


OBSERVATIONS = ("reference_variants", "reference_vectorization", "passed", "all_bits_equal", "comparisons", "runs", "summary", "undefined_domains",
                "fatal_diagnostics", "explicit_frontend_comparisons", "explicit_frontend_passed",
                "original_fortran_O0_vs_O3", "fortran_matmul_lowering")
RGEN_DETAILS = ("default_agreement", "matmul_diagnostics")
DATA_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError)


def diagnostic_fields(name):
    return RGEN_DETAILS if name == "rgen" else ("call_arity",)


def load_summary(directory):
    summary = json.loads((directory / "summary.json").read_bytes())
    names = summary["requested"]
    if (summary["unchanged"] is not True or summary["reference_commit"] != oracle.REFERENCE_COMMIT
            or not isinstance(names, list) or not names or len(set(names)) != len(names)
            or not set(names).issubset(verify.DRIVERS)):
        raise ValueError("invalid run summary")
    steps = summary["steps"]
    for name in ("status", "inventory", "names", *(key for key in ("rust", "probes") if key in steps)):
        if steps[name]["passed"] is not True or steps[name]["exit"] != 0:
            raise ValueError("failed prerequisite")
    return summary


def check_diagnostics(name, report):
    if name == "rgen":
        default = report["comparisons"]
        extra = report["explicit_frontend_comparisons"]
        flags = "fortran_flags"
        expected = (verify.build_pair(row, flags) for row in default)
        observed = (verify.build_pair(row, flags) for row in extra)
        if (not core.case_coverage(expected, observed)["complete"]
                or any(r["cases"] != report["cases"] or "-ffrontend-optimize" not in r[flags]
                       or r["configuration"] != "frontend-" + r[flags][0][1:] for r in extra)
                or report["original_fortran_O0_vs_O3"]["cases"] != report["cases"]
                or set(report["fortran_matmul_lowering"]) != {r["configuration"] for r in default + extra}
                or report["explicit_frontend_passed"] is not all(r["failed_cases"] == 0 for r in extra)):
            raise ValueError("incomplete rgen diagnostics")
    if name == "quadrature" and not (report["fatal_diagnostics"] and report["undefined_domains"]):
        raise ValueError("missing quadrature diagnostics")


def evidence(directory, summary, name):
    """Validate one run's integrity, then separate comparison conditions from observed results."""
    if name not in summary["requested"]:
        raise ValueError("missing requested case")
    step = summary["steps"][name]
    raw = (directory / f"{name}.json").read_bytes()
    if oracle.sha(raw) != step["sha256"]:
        raise ValueError("report digest mismatch")
    report = json.loads(raw)
    counts = verify.report_counts(name, report, require_pass=False)
    passed = report["passed"]
    if (type(passed) is not bool or step["passed"] is not passed or step["exit"] != int(not passed)
            or (passed and counts["failed_records"]) or any(step[k] != v for k, v in counts.items())):
        raise ValueError("summary does not match report")
    check_diagnostics(name, report)
    language = verify.language(name)
    required = ("corpus_sha256", "rustc", "cargo", "platform", language + "_compiler",
                "sources" if name == "upf" else "source_sha256",
                "schema_writer_driver_sha256" if name == "upf" else "oracle_driver_sha256",
                "nan_policy" if name in ("quadrature", "recips") else "acceptance")
    if not all(report[k] for k in required):
        raise ValueError("incomplete comparison conditions")
    env = report["environment" if name in ("rgen", "upf") else "rust_build_environment"]
    env.pop("CARGO_TARGET_DIR", None)
    tools = (report.pop("validator_sha256"), report.pop("comparison_tools_sha256"))
    if name == "upf":
        # The old Rust source manifest also holds the two original-language callers.
        sources = report.pop("rust_sources")
        if sources != report.pop("rust_sources_after"):
            raise ValueError("changed UPF source manifest")
        report["reader_sources"] = {key: sources[key] for key in
                                    ("tools/upf_dump.f90", "tools/upf_reader_driver.f90")}
    else:
        report.pop("rust_source_sha256")
    records = {key: report.pop(key) for key in OBSERVATIONS if key in report}
    for key in diagnostic_fields(name):
        if key in report:
            records[key] = report.pop(key)
    for key in ("comparisons", "runs", "explicit_frontend_comparisons"):
        if key in records:
            report[key + "_flags"] = [row[language + "_flags"] for row in records[key]]
    return report, records, tools, counts["failed_records"]


def compare_case(roots, summaries, name):
    if any(name not in summary["requested"] for summary in summaries):
        return dict(status="incomparable", reason="case not requested in both runs")
    pair = []
    for label, root, summary in zip(("base", "current"), roots, summaries):
        try:
            pair.append(evidence(root, summary, name))
        except DATA_ERRORS:
            return dict(status="incomparable", reason=f"invalid or incomplete {label} evidence")
    (before, left, tools, failed), (after, right, current_tools, current_failed) = pair
    result = dict(tooling_changed=tools != current_tools, base_failed_records=failed,
                  current_failed_records=current_failed)
    # Additional diagnostics have their own input records. Report new ones
    # separately when reading a baseline recorded before their introduction.
    details = diagnostic_fields(name)
    added = [key for key in details if key in right and key not in left]
    if added:
        result["added_diagnostics"] = added
        for key in added:
            del right[key]
    if before != after:
        result.update(status="incomparable", reason="comparison conditions differ")
    elif left != right:
        result.update(status="changed", sections=[k for k in (*OBSERVATIONS, *details) if left.get(k) != right.get(k)])
    else:
        result["status"] = "unchanged" if left["passed"] else "unchanged_failure"
    return result


def compare(roots, summaries, selection):
    """Compare each requested driver once using validated run summaries."""
    cases = {name: compare_case(roots, summaries, name) for name in dict.fromkeys(selection)}
    return dict(counts=Counter(row["status"] for row in cases.values()), cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("current", type=Path)
    parser.add_argument("--case", choices=verify.DRIVERS, action="append")
    args = parser.parse_args(argv)
    roots = (args.base, args.current)
    try:
        summaries = [load_summary(root) for root in roots]
    except DATA_ERRORS:
        print(json.dumps(dict(status="incomparable", reason="invalid or incomplete run summary")))
        return 2
    selection = args.case or summaries[0]["requested"] + summaries[1]["requested"]
    result = compare(roots, summaries, selection)
    print(json.dumps(result, indent=2))
    counts = result["counts"]
    return 2 if counts["incomparable"] else int(bool(counts["changed"]))


if __name__ == "__main__":
    raise SystemExit(main())
