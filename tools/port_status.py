#!/usr/bin/env python3
"""Check the QE source map, list unmapped sources or refresh the README."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BEGIN = "<!-- port-status:start -->"
END = "<!-- port-status:end -->"
STATES = {
    "numerically_validated": "Compared",
    "partially_numerically_validated": "Partial checks",
    "partially_validated": "Partial checks",
    "implemented": "Mapped only",
}
COLUMNS = tuple(dict.fromkeys(STATES.values()))
TARGETS = {
    "pw.x": "PW/src/pwscf.f90",
    "ph.x": "PHonon/PH/phonon.f90",
    "pp.x": "PP/src/postproc.f90",
    "pw2wannier90.x": "PP/src/pw2wannier90.f90",
    "epw.x": "EPW/src/epw.f90",
    "libwannier.a": "external/wannier90/src/wannier_lib.F90",
    "wannier90.x": "external/wannier90/src/wannier_prog.F90",
    "postw90.x": "external/wannier90/src/postw90/postw90.F90",
    "cp.x": "CPV/src/cprstart.f90",
    "neb.x": "NEB/src/neb.f90",
}
GROUPS = ("PW", "PHonon", "PP", "EPW", "external/wannier90", "CPV", "NEB",
          "Modules", "FFTXlib", "UtilXlib", "upflib", "XClib", "external/lapack")
SOURCE = {"source", "source_header", "source_template"}


def supported_targets(port, mapped):
    supported = set(port["supported_qe_executables"]) | set(port.get("supported_qe_libraries", []))
    for name in sorted(supported):
        if name not in TARGETS:
            raise ValueError(f"unknown entry point for supported target {name}")
        if TARGETS[name] not in mapped:
            raise ValueError(f"unmapped entry point for supported target {name}: {TARGETS[name]}")
    return supported


def read_map(root):
    directory = root / "reference"
    index = json.loads((directory / "inventory.json").read_bytes())
    lock = (directory / "upstream-lock.json").read_bytes()
    port = json.loads((directory / "port-map.json").read_bytes())
    if (hashlib.sha256(lock).hexdigest() != index["upstream_lock_sha256"]
            or json.loads(lock)["commit"] != index["upstream_commit"]
            or port["upstream_commit"] != index["upstream_commit"]):
        raise ValueError("inconsistent upstream revision or lock")
    files = {}
    for item in index["artifacts"]:
        name = item["path"]
        if name in files:
            raise ValueError(f"duplicate source inventory entry {name}")
        if item["category"] in SOURCE:
            files[name] = item["oid"]
    if not files:
        raise ValueError("no upstream source entries")
    mapped = {}
    for item in port["entries"]:
        name = item["source_path"]
        if name in mapped or name not in files or files[name] != item["source_blob"]:
            raise ValueError(f"duplicate or mismatched mapping for {name}")
        if item["status"] not in STATES or not item["rust_paths"]:
            raise ValueError(f"incomplete mapping for {name}")
        for rel in item["rust_paths"]:
            path = root / rel
            if (not rel.startswith("src/") or path.suffix != ".rs"
                    or path.resolve() != path or not path.is_file()):
                raise ValueError(f"invalid Rust target for {name}")
        functions = item["translated_routines"]
        if len(set(functions)) != len(functions):
            raise ValueError(f"duplicate procedure for {name}")
        mapped[name] = item
    count = sum(len(entry["translated_routines"]) for entry in mapped.values())
    if count != port["standalone_translated_routine_count"]:
        raise ValueError("stale translated routine count")
    if not set(TARGETS.values()) <= files.keys():
        raise ValueError(f"missing upstream entry points {set(TARGETS.values()) - files.keys()}")
    return files, mapped, count, supported_targets(port, mapped)


def source_group(path):
    return "/".join(path.split("/")[:2]) if path.startswith("external/") else path.split("/", 1)[0]


def groups(files, mapped):
    totals = {}
    for path in files:
        group = source_group(path)
        totals.setdefault(group, Counter())
        totals[group]["total"] += 1
        if path in mapped:
            totals[group][STATES[mapped[path]["status"]]] += 1
    return totals


def mapped_count(counts):
    return sum(counts[s] for s in COLUMNS)


def row(counts):
    n = mapped_count(counts)
    total = counts["total"]
    return f"{n:,} / {total:,}", f"{n / total:.2%}" if total else "n/a"


def bar(counts, width=20):
    """Round to eighths of a block, retaining small nonzero mappings."""
    mapped = mapped_count(counts)
    total = counts["total"]
    steps = round(width * 8 * mapped / total) if total else 0
    if 0 < mapped < total:
        steps = max(1, min(steps, width * 8 - 1))
    full, fraction = divmod(steps, 8)
    partial = " ▏▎▍▌▋▊▉"[fraction] if fraction else ""
    return "█" * full + partial + "·" * (width - full - len(partial))


def table(totals, *, chart=False):
    lines = ["| Source group | " + ("Mapping coverage | " if chart else "") +
             "Mapped / total | Share | Compared | Partial checks | Mapped only |",
             "| --- | " + ("--- | " if chart else "") + "---: | ---: | ---: | ---: | ---: |"]
    for group, counts in totals.items():
        n, rate = row(counts)
        columns = " | ".join(str(counts[state]) for state in COLUMNS)
        graphic = f"`{bar(counts)}` | " if chart else ""
        lines.append(f"| `{group}` | {graphic}{n} | {rate} | {columns} |")
    return lines


def section(totals, count, supported, mapped):
    combined = sum(totals.values(), Counter())
    n, rate = row(combined)
    bars = {g: totals[g] for g in GROUPS}
    bars["Other sources"] = sum((v for k, v in totals.items() if k not in GROUPS), Counter())
    lines = [BEGIN, "", f"**{n} source files ({rate})** have Rust mappings covering {count:,} routines.",
             "", *table(bars, chart=True), "",
             "| Selected target | Upstream entry point | Entry mapped | Rust workflow available |",
             "| --- | --- | --- | --- |"]
    for name, entry in TARGETS.items():
        lines.append(f"| `{name}` | `{entry}` | {'Yes' if entry in mapped else 'No'} | "
                     f"{'Yes' if name in supported else 'No'} |")
    lines += ["", f"Of the mapped files, {combined['Compared']} have numerical comparisons for the mapped scope, "
              f"{combined['Partial checks']} have partial checks and {combined['Mapped only']} have implementation records only.",
              "", END]
    return "\n".join(lines)


def outputs(root, data):
    files, mapped, count, supported = data
    totals = groups(files, mapped)
    path = root / "README.md"
    text = path.read_text(encoding="utf-8")
    if text.count(BEGIN) != 1 or text.count(END) != 1 or text.index(BEGIN) >= text.index(END):
        raise ValueError("missing or ambiguous README status block")
    body = text[:text.index(BEGIN)] + section(totals, count, supported, mapped) + text[text.index(END)+len(END):]
    rows = ["# Source inventory by component", "",
            "The totals cover upstream source files, headers and templates, including examples and tests.",
            "Each path is counted once under its top-level directory or pinned external dependency.",
            "The [README](README.md#porting-status) tracks executable and library support separately.", "",
            *table(dict(sorted(totals.items())))]
    return {path: body, root / "TARGETS.md": "\n".join(rows) + "\n"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="fail on stale output")
    action.add_argument("--write", action="store_true", help="refresh generated files")
    action.add_argument("--find", metavar="TEXT", help="find an upstream path, Rust path or routine")
    action.add_argument("--pending", metavar="GROUP", help="list unmapped sources in an exact TARGETS.md group")
    args = parser.parse_args(argv)
    data = read_map(ROOT)
    if args.pending is not None:
        files, mapped, _, _ = data
        selected = {path for path in files if source_group(path) == args.pending}
        if not selected:
            parser.error("unknown source group, use the exact group name from TARGETS.md")
        result = [{"source_path": path, "source_blob": files[path]}
                  for path in sorted(selected.difference(mapped))]
        print(json.dumps(result, indent=2))
        return 0
    if args.find is not None:
        key = args.find.casefold()
        result = [v for k, v in sorted(data[1].items())
                  if any(key in s.casefold() for s in (k, *v["rust_paths"], *v["translated_routines"]))]
        print(json.dumps(result, indent=2))
        return 0 if result else 1
    changed = []
    for path, contents in outputs(ROOT, data).items():
        if path.is_symlink():
            raise ValueError(f"refusing symbolic link {path.name}")
        raw = contents.encode()
        if not path.is_file() or path.read_bytes() != raw:
            changed.append(path.name)
            if args.write:
                path.write_bytes(raw)
    if changed:
        print("Updated" if args.write else "Stale", ", ".join(changed))
    return int(bool(changed) and args.check)


if __name__ == "__main__":
    raise SystemExit(main())
