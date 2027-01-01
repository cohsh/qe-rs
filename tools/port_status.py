#!/usr/bin/env python3
"""Check the QE source map, list unmapped sources or refresh the README."""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(ROOT / "tools"))

BEGIN = "<!-- port-status:start -->"
END = "<!-- port-status:end -->"
STATES = {
    "numerically_validated": "Compared",
    "partially_numerically_validated": "Partial checks",
    "partially_validated": "Partial checks",
    "implemented": "Mapped only",
}
COLUMNS = tuple(dict.fromkeys(STATES.values()))
LINKED_UTILITIES = {
    "kpoints.x": "PW/tools/kpoints.f90",
    "epa.x": "PHonon/PH/epa.f90",
}
TARGETS = {
    **LINKED_UTILITIES,
    "plotproj.x": "PP/src/plotproj.f90",
    "abcoeff_to_eps.x": "GWW/util/abcoeff_to_eps.f90",
    "memory_pw4gww.x": "GWW/util/memory_pw4gww.f90",
    "JDOS_Gaus.x": "EPW/ZG/src/local/JDOS_Gaus.f90",
    "rotate.x": "EPW/ZG/src/local/rotate.f90",
    "kpoints_band_str_unfold.x": "EPW/ZG/src/local/kpoints_band_str_unfold.f90",
    "create_qlist.x": "EPW/ZG/src/local/create_qlist.f90",
    "pw.x": "PW/src/pwscf.f90",
    "ph.x": "PHonon/PH/phonon.f90",
    "dynmat.x": "PHonon/PH/dynmat.f90",
    "q2r.x": "PHonon/PH/q2r.f90",
    "matdyn.x": "PHonon/PH/matdyn.f90",
    "upfconv.x": "upflib/upfconv.f90",
    "virtual_v2.x": "upflib/virtual_v2.f90",
    "casino2upf.x": "upflib/casino2upf.f90",
    "hgh2qe.x": "upflib/hgh2qe.f90",
    "ld1.x": "atomic/src/ld1.f90",
    "pwi2xsf.x": "PW/tools/pwi2xsf.f90",
    "ibrav2cell.x": "PW/tools/ibrav2cell.f90",
    "cell2ibrav.x": "PW/tools/cell2ibrav.f90",
    "lambda.x": "PHonon/PH/lambda.f90",
    "sumpdos.x": "PP/src/sumpdos.f90",
    "fqha.x": "PHonon/PH/fqha.f90",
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
          "Modules", "FFTXlib", "UtilXlib", "upflib", "atomic", "XClib", "external/lapack")
SOURCE = {"source", "source_header", "source_template"}


def supported_targets(port, mapped):
    supported = set(port["supported_qe_executables"]) | set(port.get("supported_qe_libraries", []))
    for name in sorted(supported):
        if name not in TARGETS:
            raise ValueError(f"unknown entry point for supported target {name}")
        if TARGETS[name] not in mapped:
            raise ValueError(f"unmapped entry point for supported target {name}: {TARGETS[name]}")
    return supported


def map_documents(root):
    directory = root / "reference"
    return (json.loads((directory / "inventory.json").read_bytes()),
            json.loads((directory / "port-map.json").read_bytes()))


def read_map(root, documents=None):
    index, port = documents or map_documents(root)
    lock = (root / "reference/upstream-lock.json").read_bytes()
    if (hashlib.sha256(lock).hexdigest() != index["upstream_lock_sha256"]
            or json.loads(lock)["commit"] != index["upstream_commit"]
            or port["upstream_commit"] != index["upstream_commit"]):
        raise ValueError("inconsistent upstream revision or lock")
    files = {}
    seen = set()
    for item in index["artifacts"]:
        name = item["path"]
        if name in seen:
            raise ValueError(f"duplicate source inventory entry {name}")
        seen.add(name)
        if item["category"] in SOURCE:
            files[name] = item["oid"]
    if not files:
        raise ValueError("no upstream source entries")
    mapped = {}
    for item in port["entries"]:
        name = item["source_path"]
        if name in mapped or name not in files or files[name] != item["source_blob"]:
            raise ValueError(f"duplicate or mismatched mapping for {name}")
        paths = item["rust_paths"]
        if item["status"] not in STATES or not paths or len(paths) != len(set(paths)):
            raise ValueError(f"incomplete mapping for {name}")
        for rel in paths:
            path = root / rel
            if (not rel.startswith("src/") or str(Path(rel)) != rel or path.suffix != ".rs"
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


def add_routines(root, additions):
    """Prepare the whole batch in memory. Numerical and workflow claims need independent review."""
    from name_lexer import rust_functions, symbol_key

    index, port = map_documents(root)
    files, mapped, count, _ = read_map(root, (index, port))
    directory = root / "reference"
    naming_path = directory / "upstream-names.json"
    naming = json.loads(naming_path.read_bytes())
    counts = naming["expected_implemented_subset_counts"]
    if (naming["upstream_commit"] != port["upstream_commit"]
            or counts["artifacts"] != len(mapped) or counts["procedures"] != count):
        raise ValueError("stale upstream name counts or revision")

    inventory = {item["path"]: item for item in index["artifacts"]}
    touched = {}
    for source, rel, routine in additions:
        item = inventory.get(source)
        if (source not in files or item["object_type"] != "blob" or not re.fullmatch("[0-9a-f]{40}", files[source])
                or item["language"] not in ("Fortran", "C", "C/C++ header")):
            raise ValueError(f"expected a pinned Fortran or C source for {source}")
        if source not in mapped:
            mapped[source] = dict(rust_paths=[], source_blob=files[source], source_path=source,
                                  status="implemented", translated_routines=[], whole_source_implemented=False)
            port["entries"].append(mapped[source])
        entry = mapped[source]
        if (entry.get("whole_source_implemented") is not False
                or any(k in entry for k in ("translated_modules", "unimplemented_modules", "source_full_body_implemented"))):
            raise ValueError(f"review the full source or module mapping for {source} manually")
        if rel not in entry["rust_paths"]:
            entry["rust_paths"].append(rel)
        entry["translated_routines"].append(routine)
        if entry["status"] == "numerically_validated":
            entry["status"] = "partially_numerically_validated"
        touched[source] = entry

    counts["artifacts"] = len(mapped)
    counts["procedures"] += len(additions)
    port["standalone_translated_routine_count"] = counts["procedures"]
    # Recheck all paths and counts before opening any newly selected Rust file.
    data = read_map(root, (index, port))

    @cache
    def definitions(rel):
        return Counter(row["name"] for row in rust_functions((root / rel).read_bytes()))

    for source, entry in touched.items():
        fortran = inventory[source]["language"] == "Fortran"
        routines = entry["translated_routines"]
        if len({symbol_key(name, fortran) for name in routines}) != len(routines):
            raise ValueError(f"duplicate source declaration in {source}")
        owners = sum((definitions(rel) for rel in entry["rust_paths"]), Counter())
        for name in routines:
            if owners[name] != 1:
                raise ValueError(f"expected one Rust definition of {name} for {source}")
    for source, rel, routine in additions:
        if not definitions(rel)[routine]:
            raise ValueError(f"missing Rust definition of {routine} in {rel}")
    updates = {directory / "port-map.json": json.dumps(port, indent=2) + "\n",
               naming_path: json.dumps(naming, indent=2) + "\n"}
    return data, updates, dict(entries=list(touched.values()), counts=counts)


def source_group(path):
    return "/".join(path.split("/")[:2]) if path.startswith("external/") else path.split("/", 1)[0]


def groups(files, mapped):
    from port2rust_pin import core

    def rows():
        # Count one source path per denominator and at most one status per path.
        for path in files:
            group = source_group(path)
            yield (group, "total"), 0
            if path in mapped:
                yield (group, STATES[mapped[path]["status"]]), 0

    totals = {}
    for (group, column), (count, _) in core.tally(rows()).items():
        totals.setdefault(group, Counter())[column] = count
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
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="fail on stale output")
    action.add_argument("--write", action="store_true", help="refresh generated files")
    action.add_argument("--find", metavar="TEXT", help="find an upstream path, Rust path or routine")
    action.add_argument("--pending", metavar="GROUP", help="list unmapped sources in an exact TARGETS.md group")
    parser.add_argument("--add-routine", nargs=3, action="append", metavar=("SOURCE", "RUST", "NAME"),
                        help="preview a partial mapping, repeat for more routines, apply with --write")
    args = parser.parse_args(argv)
    updates = {}
    if args.add_routine:
        if args.check or args.find is not None or args.pending is not None:
            parser.error("--add-routine can only be combined with --write")
        data, updates, preview = add_routines(ROOT, args.add_routine)
        if not args.write:
            print(json.dumps(preview, indent=2))
            return 0
    else:
        if not (args.check or args.write or args.find is not None or args.pending is not None):
            parser.error("select a query, a progress action or --add-routine")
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
    changed = {}
    updates.update(outputs(ROOT, data))
    for path, contents in updates.items():
        if path.resolve() != path or (path.exists() and not path.is_file()):
            raise ValueError(f"refusing symbolic link {path.name}")
        raw = contents.encode()
        if not path.is_file() or path.read_bytes() != raw:
            changed[path] = raw
    if args.write:
        for path, raw in changed.items():
            path.write_bytes(raw)
    if changed:
        print("Updated" if args.write else "Stale", ", ".join(path.name for path in changed))
    return int(bool(changed) and args.check)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(str(error))
