#!/usr/bin/env python3
"""Check original declaration spelling in the finite implemented source subset.

This is a lexical gate for procedures, modules, original derived types and
constant-only modules. Argument/local mappings are retained as review candidates:
OUT results, grouped storage and Rust safety helpers require semantic review.
No compilation or scientific calculation is performed.
"""

import argparse
from functools import cache
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = ROOT.parent / "q-e-7.6"
INVENTORY = ROOT / "tools/reference_inventory.py"
INVENTORY_SHA = "ef09cc81f136839435c7e2eb14ec276ee2802772e8c716e7f0f6b3e88c517c5d"
LEXER = ROOT / "tools/name_lexer.py"
LEXER_SHA = "816c7d9769a530ea2b86c1799bd3992b8211b8ec7a0ddc41ffcf48fde6d5c539"
C_HELPER = ROOT / "tools/c_declarations.py"
C_HELPER_SHA = "daf55b2ff4880cb7f7538a9d58d8fd9d0257c249ef002de49a02c80df4644149"
BEEF_GENERATED_HELPER = ROOT / "tools/beef_generated_names.py"
BEEF_GENERATED_HELPER_SHA = "1ed51b11f92b38622919c06757d0d5457db2801c49bf185a939d5c45f1cccb5a"
BEEF_GENERATED_SOURCE = "XClib/beefleg.h"
BEEF_RNG_MACROS = {"unirandinc0": 632, "unirandex0": 635, "normrand": 638}
BEEF_HEADER_SHA = "bf58033b3e2cb352e56099466227feebad596e21af6684fccb1e79177b4a3548"
BEEF_INTERFACE_HELPER = ROOT / "tools/beef_interface_names.py"
BEEF_INTERFACE_HELPER_SHA = "d5e4048500665267b4e4b3239e65d08a65cbc5eb5864562d8a11498793fae8d2"
BEEF_INTERFACE_SOURCE = "XClib/xc_beef_interface.f90"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load_helper(path, expected):
    """Import the checked bytes and keep the module available to dataclasses."""
    raw = path.read_bytes()
    if sha(raw) != expected:
        raise ValueError(f"Changed declaration helper {path.name}")
    name = "qe_fixed_" + path.stem
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path.name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(raw, str(path), "exec"), module.__dict__)
    return module, raw


def beef_rng_macro_declarations(original_bytes, helper):
    """Name the three original callable macros; do not evaluate their bodies."""
    assert sha(original_bytes) == BEEF_HEADER_SHA, "RNG macro source changed"
    lines = {}
    for lexeme in helper.lex(original_bytes):
        lines.setdefault(lexeme.logical_line, []).append(lexeme)
    declarations = []
    for tokens in lines.values():
        words = helper.words(tokens)
        if len(words) < 3 or words[:2] != ["#", "define"] or words[2] not in BEEF_RNG_MACROS:
            continue
        name = words[2]
        assert words[:5] == ["#", "define", name, "(", ")"]
        assert tokens[2].end == tokens[3].start, "object-like macro is not callable"
        assert tokens[0].source_line == BEEF_RNG_MACROS[name]
        body = words[5:]
        assert body, "empty RNG macro body"
        declarations.append({
            "name": name, "source": BEEF_GENERATED_SOURCE,
            "source_kind": "function_like_macro", "original_parameters": [],
            "source_linkage": "macro_expansion", "source_sha256": sha(original_bytes),
            "definition_line": tokens[0].source_line,
            "definition_end_line": tokens[-1].source_line,
            "body_tokens": body,
            "body_token_sha256": sha(json.dumps(body, separators=(",", ":")).encode()),
        })
    assert [row["name"] for row in declarations] == list(BEEF_RNG_MACROS)
    return declarations


def c_original_declaration(declared, translated, generated=(), callable_macros=()):
    """Require exactly one definition or verified macro with the C spelling."""
    expanded = [row for row in (*generated, *callable_macros) if row["name"] == translated]
    assert len(declared) + len(expanded) == 1, (translated, declared, expanded)
    if expanded:
        return expanded[0]["name"], expanded[0]
    return declared[0]["name"], None


def mapped_sources(inventory, reference, entries, repositories):
    """Read only mapped objects, retaining the order of the source map."""
    with inventory.pinned_blobs(reference, repositories=repositories) as read:
        for entry in entries:
            yield entry, read(entry["source_path"], expected=entry["source_blob"])


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    reference = args.reference.resolve()
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    sys.dont_write_bytecode = True
    inventory, _ = load_helper(INVENTORY, INVENTORY_SHA)
    lexer, lexer_bytes = load_helper(LEXER, LEXER_SHA)
    c_helper, c_bytes = load_helper(C_HELPER, C_HELPER_SHA)
    beef_generated, beef_helper_bytes = load_helper(BEEF_GENERATED_HELPER, BEEF_GENERATED_HELPER_SHA)
    beef_interface, interface_helper_bytes = load_helper(BEEF_INTERFACE_HELPER, BEEF_INTERFACE_HELPER_SHA)
    port_bytes = (ROOT / "reference/port-map.json").read_bytes()
    port = json.loads(port_bytes)
    naming_bytes = (ROOT / "reference/upstream-names.json").read_bytes()
    expected_counts = json.loads(naming_bytes)["expected_implemented_subset_counts"]
    repositories = inventory.pinned_repositories(reference)
    assert port["upstream_commit"] == inventory.COMMIT
    entries = port["entries"]
    rows, module_rows, type_rows, constant_rows, candidates, source_hashes = [], [], [], [], [], {}
    program_rows = []
    omitted_types = []
    module_parent_hashes, module_reads_consistent = {}, True
    generated_reports = {}
    interface_reports = {}
    # Re-read each path as before. Only reuse a parse for identical content
    # within this check, keeping the per-mapping paths and digests separate.
    parse_rust = cache(lexer.rust_functions)

    @cache
    def module_files(raw):
        text = raw.decode()
        code = lexer.mask_rust(text)
        files = {}
        pattern = r'(?:#\[path\s*=\s*"([^\"]+)"\]\s*)?\b(?:pub\s+)?mod\s+(\w+)\s*;'
        for declaration in re.finditer(pattern, text):
            name = declaration[2]
            active = code[declaration.start():declaration.end()]
            if re.search(r"\bmod\s+" + re.escape(name) + r"\s*;", active):
                attribute = declaration[1] if active.startswith("#[path") else None
                files.setdefault(name, []).append(attribute or (name + ".rs"))
        return files

    for entry, original_bytes in mapped_sources(inventory, reference, entries, repositories):
        source_path = entry["source_path"]
        source = reference / source_path
        assert source.resolve() == source and source.read_bytes() == original_bytes, source_path
        original = original_bytes.decode("utf-8", errors="replace")
        rust_paths = entry.get("rust_paths", [])
        rust = {p: (ROOT / p).read_bytes() for p in rust_paths}
        source_hashes[source_path] = {"sha256": sha(original_bytes), "rust": {p: sha(b) for p, b in rust.items()}}
        rust_functions = [dict(r, path=p) for p, b in rust.items() for r in parse_rust(b)]
        is_fortran = source.suffix.lower() in {".f", ".f90"}
        if "translated_program" in entry:
            assert is_fortran, source_path
            name = entry["translated_program"]
            statements = lexer.fortran_lines(original, lexer.fixed_form(source_path))
            declarations = [match[1] for _, line in statements
                            if (match := re.fullmatch(r"PROGRAM\s+(\w+)", lexer.unlabeled(line), re.I))]
            owners = [r["path"] for r in rust_functions if r["name"] == name]
            bins = [r["path"] for r in rust_functions if r["name"] == "main" and r["path"].startswith("src/bin/")]
            program_rows.append(dict(source=source_path, declared_name=name, definitions=owners, binaries=bins,
                                     passed=declarations == [name] and len(owners) == len(bins) == 1))
        if source_path == BEEF_INTERFACE_SOURCE:
            assert is_fortran and rust_paths == ["src/xc/beef_interface.rs"]
            report = beef_interface.inspect_source(original_bytes, source_path, lexer, lexer_bytes)
            assert report["pinned_QE_commit"] == port["upstream_commit"]
            assert report["source_git_blob_computed_from_bytes"] == entry["source_blob"]
            assert entry["translated_routines"] == [row["name"] for row in report["declarations"]]
            report["Rust_original_binding_checks"] = beef_interface.check_rust_bindings(
                report, rust[rust_paths[0]], lexer)
            modules, definitions = report["modules"], report["declarations"]
            interface_reports[source_path] = report
        elif is_fortran:
            modules, definitions = lexer.fortran_declarations(original_bytes, source_path)
        else:
            modules, definitions = [], c_helper.c_declarations(original_bytes, lexer=beef_generated)
        generated, callable_macros = [], []
        if source_path == BEEF_GENERATED_SOURCE:
            report = beef_generated.inspect_header(original_bytes, source_path)
            assert report["fixed_source_verified"] is True
            assert report["pinned_QE_commit"] == port["upstream_commit"]
            assert report["source_git_blob_computed_from_bytes"] == entry["source_blob"]
            assert report["source_sha256"] == sha(original_bytes)
            generated = report["generated_declarations"]
            assert report["generated_count"] == len(generated) == 56
            callable_macros = beef_rng_macro_declarations(original_bytes, beef_generated)
            report["callable_RNG_macro_declarations"] = callable_macros
            translated = entry.get("translated_routines", [])
            assert len(translated) == len(set(translated)) == 66
            assert {row["name"] for row in generated} <= set(translated)
            assert set(BEEF_RNG_MACROS) <= set(translated)
            generated_reports[source_path] = report
        for translated in entry.get("translated_routines", []):
            declared = lexer.definitions_named(definitions, translated, fortran=is_fortran)
            generated_provenance = None
            if is_fortran:
                assert len(declared) == 1, (source_path, translated)
                name = declared[0]["name"]
            else:
                name, generated_provenance = c_original_declaration(declared, translated, generated, callable_macros)
            matches = [r for r in rust_functions if r["name"] == name]
            row = {"source": source_path, "declared_name": name, "exact_definition_count": len(matches), "passed": bool(matches)}
            if generated_provenance is not None:
                if generated_provenance.get("source_kind") == "function_like_macro":
                    row["function_like_C_macro"] = generated_provenance
                else:
                    row["generated_C_declaration"] = generated_provenance
            if source_path == BEEF_INTERFACE_SOURCE:
                row["Fortran_CPP_declaration_provenance"] = declared[0]
                row["passed"] = len(matches) == 1
            rows.append(row)
            if declared:
                for match in matches:
                    missing = lexer.missing_bindings(declared[0], match)
                    candidates.append({"source": source_path, "routine": name, "rust_path": match["path"], "source_names_without_exact_lexical_binding": missing})
        # A file such as pwcom.f90 contains independently ported modules.
        # Require an exhaustive partition and keep every omitted name visible.
        if "translated_modules" in entry:
            chosen = entry["translated_modules"]
            pending = entry["unimplemented_modules"]
            assert chosen and pending and entry["whole_source_implemented"] is False
            assert len(set(chosen + pending)) == len(chosen) + len(pending)
            assert sorted(chosen + pending) == sorted(m["name"] for m in modules), source_path
            for procedure in definitions:
                if procedure["name"] in entry["translated_routines"]:
                    owner = max((m for m in modules if m["line"] < procedure["line"]),
                                key=lambda m: m["line"])
                    assert owner["name"] in chosen, (source_path, procedure["name"])
            modules = [m for m in modules if m["name"] in chosen]
        for module in modules:
            expected = module["name"]
            found = []
            for path in rust_paths:
                p = ROOT / path
                parents = [p.parent / "mod.rs", ROOT / "src/lib.rs"]
                for parent in parents:
                    if not parent.exists():
                        continue
                    parent_bytes = parent.read_bytes()
                    parent_key = str(parent.relative_to(ROOT))
                    observed_hash = sha(parent_bytes)
                    module_reads_consistent &= module_parent_hashes.setdefault(parent_key, observed_hash) == observed_hash
                    for file in module_files(parent_bytes).get(expected, ()):
                        if (parent.parent / file).resolve() == p.resolve():
                            found.append(parent_key)
            module_rows.append({"source": source_path, "declared_name": expected, "declaration_files": sorted(set(found)), "passed": bool(found)})
        if is_fortran:
            local = entry.get("unimplemented_local_types", {})
            assert not local or entry["whole_source_implemented"] is False
            pending = dict(local)
            types = []
            for match in re.finditer(r"(?im)^\s*TYPE(?:(?:\s*,\s*(?:PUBLIC|PRIVATE))?\s*::\s*|\s+)([A-Za-z_]\w*)\s*(?:!.*)?$", original):
                declared = match[1]
                if declared not in pending:
                    types.append(declared)
                    continue
                owner = pending.pop(declared)
                line = original.count("\n", 0, match.start(1)) + 1
                procedures = [r for r in definitions if r["name"] == owner and r["end_line"]
                              and r["line"] < line < r["end_line"]]
                assert len(procedures) == 1 and owner not in entry["translated_routines"], (source_path, owner)
                omitted_types.append(dict(source=source_path, procedure=owner, name=declared))
            assert not pending, (source_path, pending)
            kind = "enum"
        elif source_path == "UtilXlib/md5.h":
            types = ["md5_byte_t", "md5_word_t", "md5_state_s", "md5_state_t"]
            kind = "type"
        else:
            types = []
        for name in types:
            pattern = re.compile(r"\b(?:struct|" + kind + r")\s+" + re.escape(name) + r"\b")
            found = [p for p, b in rust.items() if pattern.search(lexer.mask_rust(b.decode()))]
            type_rows.append({"source": source_path, "declared_name": name, "definitions": found, "passed": bool(found)})
        if source_path in {"upflib/upf_params.f90", "atomic/src/parameters.f90"}:
            # Both modules declare several constants in one continued statement.
            names = [item["name"] for _, line in lexer.fortran_lines(original, False)
                     for item in lexer.declaration_names(line) if item["parameter"]]
        elif source_path == "Modules/parameters.f90":
            names = re.findall(r"(?im)^\s*INTEGER\s*,\s*PARAMETER\s*::\s*(\w+)", original)
        elif source_path in {"Modules/constants.f90", "XClib/qe_constants.f90", "upflib/upf_const.f90"}:
            names = re.findall(r"(?im)^\s*REAL\(DP\),\s*PARAMETER\s*::\s*(\w+)", original)
        else:
            names = []
        for name in names:
            found = [p for p, b in rust.items() if re.search(r"\bconst\s+" + re.escape(name) + r"\s*:", lexer.mask_rust(b.decode()))]
            constant_rows.append({"source": source_path, "declared_name": name, "passed": bool(found)})
    result = {
        "schema": 1,
        "recorded_ns": time.time_ns(),
        "checker_sha256": sha(Path(__file__).read_bytes()),
        "inventory_helper_sha256": INVENTORY_SHA,
        "checked_revisions": inventory.pinned_commits(),
        "lexer_sha256": LEXER_SHA,
        "c_declarations_sha256": C_HELPER_SHA,
        "port_map_sha256": sha(port_bytes),
        "naming_policy_sha256": sha(naming_bytes),
        "scope": "Finite implemented source subset; exact procedure/module/type/constant declaration spelling. Local omissions are review candidates, not a completeness proof.",
        "procedures": rows,
        "programs": program_rows,
        "modules": module_rows,
        "derived_types": type_rows,
        "unimplemented_local_types": omitted_types,
        "constants": constant_rows,
        "local_name_review_candidates": candidates,
        "source_hashes": source_hashes,
        "module_parent_hashes": module_parent_hashes,
        "generated_C_declaration_helper": {
            "path": str(BEEF_GENERATED_HELPER.relative_to(ROOT)),
            "bytes": len(beef_helper_bytes), "sha256": BEEF_GENERATED_HELPER_SHA,
            "executed_pinned_bytes": True, "CLI_or_C_preprocessor_executed": False,
        },
        "generated_C_sources": generated_reports,
        "Fortran_interface_declaration_helper": {
            "path": str(BEEF_INTERFACE_HELPER.relative_to(ROOT)),
            "bytes": len(interface_helper_bytes), "sha256": BEEF_INTERFACE_HELPER_SHA,
            "executed_pinned_bytes": True, "CLI_preprocessor_or_native_executed": False,
        },
        "Fortran_CPP_interface_sources": interface_reports,
        "scientific_execution": False,
        "whole_project_complete": False,
    }
    actual_counts = {"artifacts": len(entries), "procedures": len(rows), "modules": len(module_rows), "derived_types": len(type_rows), "constants": len(constant_rows)}
    if program_rows:
        actual_counts["programs"] = len(program_rows)
    result["coverage"] = {"expected": expected_counts, "actual": actual_counts, "passed": actual_counts == expected_counts and all(n > 0 for n in actual_counts.values()) and len(rows) == port["standalone_translated_routine_count"]}
    result["source_identity_retained"] = module_reads_consistent and all(sha((ROOT / p).read_bytes()) == digest for p, digest in module_parent_hashes.items()) and all(sha((ROOT / p).read_bytes()) == digest for row in source_hashes.values() for p, digest in row["rust"].items()) and (ROOT / "reference/port-map.json").read_bytes() == port_bytes and (ROOT / "reference/upstream-names.json").read_bytes() == naming_bytes and BEEF_GENERATED_HELPER.read_bytes() == beef_helper_bytes and all(sha((reference / p).read_bytes()) == report["source_sha256"] for p, report in generated_reports.items()) and BEEF_INTERFACE_HELPER.read_bytes() == interface_helper_bytes and sha(LEXER.read_bytes()) == LEXER_SHA and all(sha((reference / p).read_bytes()) == report["source_sha256"] for p, report in interface_reports.items())
    result["source_identity_retained"] &= sha(INVENTORY.read_bytes()) == INVENTORY_SHA
    result["source_identity_retained"] &= C_HELPER.read_bytes() == c_bytes
    result["passed"] = result["coverage"]["passed"] and result["source_identity_retained"] and all(r["passed"] for group in [rows, module_rows, type_rows, constant_rows, program_rows] for r in group)
    (args.output / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "procedures": len(rows), "modules": len(module_rows), "derived_types": len(type_rows), "constants": len(constant_rows)}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
