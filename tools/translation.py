"""Inspect a pinned Fortran or C definition before translating it to Rust."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess

from c_declarations import c_declarations
import name_lexer as lexer
from port_status import read_map
import reference_inventory as ref


HELPERS = ("tools/translation.py", "tools/name_lexer.py", "tools/c_declarations.py", "tools/port_status.py")
C_LANGUAGES = ("C", "C/C++ header")


def select(definitions, name, *, fortran):
    matches = lexer.definitions_named(definitions, name, fortran=fortran)
    if len(matches) != 1:
        raise ValueError(f"expected one direct definition of {name}, found {len(matches)}")
    return matches[0]


def procedure_span(row):
    if not row["end_line"]:
        raise ValueError(f"incomplete definition of {row['name']}")
    return row["line"], row["end_line"]


def procedure_lines(raw, row):
    """Keep original physical lines, including comments and continuations."""
    first, last = procedure_span(row)
    return raw.decode().splitlines(keepends=True)[first - 1:last]


def describe(raw, path, language, name=None, rust=None):
    fortran = language == "Fortran"
    if fortran:
        modules, rows = lexer.fortran_declarations(raw, path)
    elif language in C_LANGUAGES:
        modules, rows = [], c_declarations(raw)
    else:
        raise ValueError(f"unsupported source language {language}")
    definition_count = len(rows)
    if name is not None:
        rows = [select(rows, name, fortran=fortran)]
    candidates = [dict(item, path=file) for file, data in (rust or {}).items()
                  for item in lexer.rust_functions(data)]
    for row in rows:
        warnings = row.setdefault("warnings", [])
        row["rust_matches"] = [
            dict(path=item["path"], line=item["line"], arguments=item["arguments"],
                 missing_bindings=lexer.missing_bindings(row, item))
            for item in candidates if item["name"] == row["name"]]
        if not row["end_line"]:
            warnings.append("no matching end of definition")
        if row["kind"].lower() == "function" and not row["result_type"]:
            warnings.append("unresolved function result")
        for arg in row["arguments"]:
            found = lexer.definitions_named(row["declarations"], arg, fortran=fortran)
            if len(found) != 1:
                warnings.append(f"{arg} needs a unique declaration")
            elif fortran and not found[0]["intent"]:
                warnings.append(f"{arg} has no inline INTENT")
            elif not fortran and (found[0]["pointer_depth"] or found[0]["dimensions"]):
                warnings.append(f"{arg} needs pointer, extent and overlap review")
    return dict(path=path, language=language, modules=modules, routines=rows, definition_count=definition_count,
                scope="Lexical declarations only. Check preprocessing, separate attributes, "
                      "typedefs, nested scopes and callers against the original source.")


def batch_summary(sources, mapped, inventory, *, drafts=False):
    """Compare direct definitions with mapping records, without inferring coverage."""
    files = []
    candidates = defaultdict(list)
    for raw, report in sources:
        context = None
        path, language = report["path"], report["language"]
        fortran = language == "Fortran"
        entry = mapped.get(path, {})
        names = entry.get("translated_routines", [])
        keys = [lexer.symbol_key(name, fortran) for name in names]
        known = Counter(keys)
        rows = report["routines"]
        counts = Counter(lexer.symbol_key(row["name"], fortran) for row in rows)
        item = {k: report[k] for k in ("path", "language", "repository", "commit", "blob", "definition_count")}
        item.update(rust_paths=entry.get("rust_paths", []), mapped_count=0, mapped_warnings=[],
                    unmapped=[], ambiguous=[],
                    unresolved_mappings=[name for name, key in zip(names, keys)
                                         if counts[key] != 1 or known[key] != 1])
        for row in rows:
            key = lexer.symbol_key(row["name"], fortran)
            ambiguous = counts[key] > 1 or known[key] > 1
            location = dict(path=path, name=row["name"], line=row["line"])
            if known[key] and not ambiguous:
                item["mapped_count"] += 1
                location["rust_paths"] = item["rust_paths"]
                target = item["mapped_warnings"] if row["warnings"] else None
            else:
                target = item["ambiguous"] if ambiguous else item["unmapped"]
            if target is not None:
                detail = {k: row[k] for k in ("name", "line", "end_line", "warnings")}
                if drafts and target is item["unmapped"]:
                    if context is None:
                        context = DraftSource(raw, report)
                    try:
                        detail["rust_signature"] = emit(raw, report | {"routines": [row]}, "rust", context=context)
                    except ValueError as error:
                        detail["manual_review"] = str(error)
                target.append(detail)
            candidates[fortran, key].append(location)
        files.append(item)

    # Include owners outside the selected files and declarations generated by macros.
    for path, entry in mapped.items():
        language = inventory[path]["language"]
        if language != "Fortran" and language not in C_LANGUAGES:
            continue
        fortran = language == "Fortran"
        for name in entry["translated_routines"]:
            group = candidates.get((fortran, lexer.symbol_key(name, fortran)))
            if group and all(row["path"] != path for row in group):
                group.append(dict(path=path, name=name, rust_paths=entry["rust_paths"]))
    return dict(files=files, same_name_candidates=[group for group in candidates.values() if len(group) > 1],
                scope="Direct definitions and same-language name matches only. Review preprocessing, "
                      "scopes, callers and physical roles before sharing code. No coverage is inferred.")


def rust_type(spelling, fortran):
    if fortran:
        key = "".join((spelling or "").lower().split())
        table = {"integer": "i32", "logical": "bool", "doubleprecision": "f64",
                 "real(dp)": "f64", "real(kind=dp)": "f64"}
    else:
        key = spelling.removeprefix("const ")
        table = {"int": "i32", "unsigned int": "u32", "double": "f64", "float": "f32", "void": "()"}
    if key not in table:
        raise ValueError(f"review unsupported type {spelling}")
    return table[key]


class DraftSource:
    """Share file-wide generation checks and logical statement boundaries across drafts."""

    def __init__(self, raw, report):
        self.problem = None
        self.statements = []
        if re.search(rb"(?m)^\s*#", raw):
            self.problem = "review preprocessing before generation"
            return
        try:
            text = raw.decode()
        except UnicodeDecodeError:
            self.problem = "review source encoding before generation"
            return
        if report["language"] == "Fortran":
            self.statements = lexer.fortran_lines(text, lexer.fixed_form(report["path"]))

    def body(self, row):
        first, last = procedure_span(row)
        if self.problem:
            raise ValueError(self.problem)
        # Compare only physical line numbers, keeping all statements joined by semicolons.
        start = bisect_left(self.statements, (first,))
        end = bisect_left(self.statements, (last + 1,), lo=start)
        return self.statements[start:end]


def contract(raw, report, inputs=(), *, context=None):
    """Restrict drafts to explicit declarations under the serial QE type profile."""
    row, = report["routines"]
    fortran = report["language"] == "Fortran"
    names = [lexer.symbol_key(name, fortran) for name in row["arguments"]]
    if len(names) != len(set(names)):
        raise ValueError("duplicate argument names")
    body = (context or DraftSource(raw, report)).body(row)
    if fortran:
        for _, statement in body:
            statement = lexer.unlabeled(lexer.fortran_code(statement)[0])
            if re.match(r"(?:\w+\s*:\s*)?block\b", statement, re.I):
                raise ValueError("review block-local declarations")
            if re.match(r"(dimension|intent|optional|allocatable|pointer|target|value|external|"
                        r"procedure|include|entry|common|equivalence|codimension)\b", statement, re.I):
                raise ValueError("review separate specification statements before generation")
            if re.search(r"\bbind\s*\(|\[|[(,]\s*\*(?=\s*[,)])", statement, re.I):
                raise ValueError("review interoperability, assumed size or alternate returns")
        if row["result_name"]:
            results = lexer.definitions_named(row["declarations"], row["result_name"], fortran=True)
            if len(results) > 1 or any(d["dimensions"] or d["attributes"] for d in results):
                raise ValueError("review non-scalar or attributed result")
    elif row["warnings"]:
        raise ValueError("review unresolved C declarations before generation")
    elif any(d["pointer_depth"] or d["dimensions"] for d in row["declarations"]
             if d["name"] in row["arguments"]):
        raise ValueError("review pointer or array arguments")
    unresolved = set(inputs)
    arguments = []
    for name in row["arguments"]:
        d = select(row["declarations"], name, fortran=fortran)
        if fortran and d["parameter"]:
            raise ValueError(f"constant {name} cannot be a dummy argument")
        ty = rust_type(d["type"], fortran)
        if fortran:
            if any(a.lower().split("(")[0].strip() not in {"dimension", "intent", "optional"}
                   for a in d["attributes"]):
                raise ValueError(f"review attributes of {name}")
            intent = d["intent"]
            if not intent and name in unresolved:
                unresolved.remove(name)
                intent = "in"
            if intent is None:
                raise ValueError(f"check reads and writes of {name} before using --input {name}")
            if any(dim.endswith("*") or dim == ".." for dim in d["dimensions"]):
                raise ValueError(f"review assumed size or rank of {name}")
            if d["dimensions"]:
                ty = f"crate::fortran::FArray<{ty}, {len(d['dimensions'])}>"
            if intent != "in":
                ty = "&mut " + ty
            elif d["dimensions"]:
                ty = "&" + ty
            if d["optional"]:
                ty = f"Option<{ty}>"
        arguments.append((name, ty))
    if unresolved:
        raise ValueError("--input must name a Fortran argument without inline INTENT")
    result = "()" if row["kind"].lower() == "subroutine" else rust_type(row["result_type"], fortran)
    return row["name"], arguments, result


def emit(raw, report, mode, inputs=(), *, context=None):
    context = context or DraftSource(raw, report)
    name, args, result = contract(raw, report, inputs, context=context)
    if mode == "rust":
        signature = ", ".join(f"{arg}: {ty}" for arg, ty in args)
        suffix = "" if result == "()" else f" -> {result}"
        return f"fn {name}({signature}){suffix};\n"
    if (report["language"] != "Fortran" or report["modules"] or result != "f64"
            or not args or any(ty != "f64" for _, ty in args)
            or report["definition_count"] != 1):
        raise ValueError("driver requires a single external binary64 function with scalar inputs")
    statements = context.statements
    first, last = statements[0][1], statements[-1][1]
    if (not lexer.routine_header(lexer.unlabeled(first), statements[0][0])
            or re.search(r"\b(?:elemental|module)\b", first, re.I)
            or not re.fullmatch(r"end(?:\s*function(?:\s+\w+)?)?", lexer.unlabeled(last), re.I)):
        raise ValueError("driver requires a standalone external function")
    if name.lower() in {"scalar_probe", "real64", "int64", "input_unit", "output_unit",
                         "iostat_end", "bits", "v", "answer", "status", "transfer"}:
        raise ValueError("name collision with the scalar driver")
    n = len(args)
    values = ", ".join(f"v({i})" for i in range(1, n + 1))
    return f"""program scalar_probe
  use iso_fortran_env, only: real64, int64, input_unit, output_unit, iostat_end
  implicit none
  real(real64), external :: {name}
  integer(int64) :: bits({n})
  real(real64) :: v({n}), answer
  integer :: status
  do
    read(input_unit, '({n}(Z16,1X))', iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid record'
    v = transfer(bits, v)
    answer = {name}({values})
    write(output_unit, '(Z16.16)') transfer(answer, bits(1))
  end do
end program scalar_probe
"""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("path", nargs="+", help="path relative to the pinned QE tree")
    parser.add_argument("--batch", action="store_true", help="summarize gaps and same-name candidates across files")
    parser.add_argument("--connected", choices=("occupations", "pw-action"),
                        help="expand changed paths using the selected Port2Rust graph before batch inspection")
    parser.add_argument("--drafts", action="store_true", help="include signature drafts or review reasons for unmapped definitions")
    parser.add_argument("--routine", help="one direct definition")
    parser.add_argument("--emit", choices=("json", "rust", "driver"), default="json")
    parser.add_argument("--input", action="append", default=[],
                        help="confirm a reviewed Fortran input without inline INTENT")
    args = parser.parse_args(argv)
    if args.connected and not args.batch:
        parser.error("--connected requires --batch")
    if args.drafts and not args.batch:
        parser.error("--drafts requires --batch")
    if args.batch and (args.routine is not None or args.emit != "json" or args.input):
        parser.error("--batch requires whole-file JSON inspection")
    if not args.batch and len(args.path) != 1:
        parser.error("multiple paths require --batch")
    if args.emit != "json" and not args.routine:
        parser.error("generation requires --routine")
    if args.emit == "json" and args.input:
        parser.error("--input applies only to generation")
    try:
        source = args.source.resolve()
        repositories = ref.pinned_repositories(source)
        inventory = ref.inventory()
        mapped = read_map(ref.PROJECT)[1]

        def load(path):
            raw = read(path)
            item = inventory[path]
            paths = [] if args.batch else mapped.get(path, {}).get("rust_paths", [])
            rust = {p: (ref.PROJECT / p).read_bytes() for p in paths}
            report = describe(raw, path, item["language"], args.routine, rust)
            report.update(blob=item["oid"], repository=item["repository"],
                          commit=ref.pinned_commits()[item["repository"]])
            return raw, report

        with ref.pinned_blobs(source, repositories=repositories) as read:
            if args.batch:
                paths = dict.fromkeys(args.path)
                if args.connected:
                    from plan_occupations import plan
                    selection = plan(paths, scope=args.connected, mapped=mapped)
                    paths = selection["source_paths"]
                sources = (load(path) for path in paths)
                report = batch_summary(sources, mapped, inventory, drafts=args.drafts)
                if args.connected:
                    report["plan"] = selection
            else:
                raw, report = load(args.path[0])
        if args.emit == "json":
            print(json.dumps(report, indent=2))
        else:
            print(emit(raw, report, args.emit, args.input), end="")
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
