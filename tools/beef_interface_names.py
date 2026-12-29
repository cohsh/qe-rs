#!/usr/bin/env python3
"""Pure declaration provenance for the one fixed QE beef_interface source.

This is not a general CPP/Fortran parser. Only the pinned file's five known
__NOBEEF directives are projected, retaining every byte/physical-line offset.
The pinned declaration lexer parses both declaration views. No CLI,
preprocessor, compiler, native program, floating-point or RNG code runs here.
"""

import hashlib
import re


SOURCE_PATH = "XClib/xc_beef_interface.f90"
SOURCE_BYTES = 5633
SOURCE_SHA256 = "101db3e4091f2a2888998c07b80221a95dd5b63c9f34bb98ad120b2f43ff9da6"
SOURCE_BLOB = "b139f56b484b70d9bfafcc8c0f4ae32538e90007"
SOURCE_LINES = 165
QE_COMMIT = "9f93ddec427d2b9a45bb72d828c6d324f62fcabd"
LEXER_SHA256 = "b591c68ad5ea12239b12440f3b2cb8da384edd63d7278eed92946bc82b91c9b5"
DIRECTIVES = [(21, "#if !defined(__NOBEEF)"), (72, "#endif"),
              (77, "#if !defined(__NOBEEF)"), (98, "#else"), (162, "#endif")]
PUBLIC = ["beefx", "beeflocalcorr", "beeflocalcorrspin", "beefsetmode",
          "beefrandinit", "beefrandinitdef", "beefensemble", "beef_set_type"]
# Fixed syntax/shape contracts; actual declarations and names come from lexer.
SIGNATURES = {
    "beefx": (24, 104, ["r", "g", "e", "dr", "dg", "addlda"], "beefx_"),
    "beeflocalcorr": (31, 113, ["r", "g", "e", "dr", "dg", "addlda"], "beeflocalcorr_"),
    "beeflocalcorrspin": (38, 122, ["r", "z", "g", "e", "drup", "drdown", "dg", "addlda"], "beeflocalcorrspin_"),
    "beefsetmode": (45, 130, ["mode"], "beefsetmode_"),
    "beefrandinit": (50, 140, ["seed"], "beefrandinit_"),
    "beefrandinitdef": (55, 145, [], "beefrandinitdef_"),
    "beefensemble": (58, 149, ["beefxc", "ensemble"], "beefensemble_"),
    "beef_set_type_interface": (63, None, ["tbeef", "ionode"], "beef_set_type_"),
    "beef_set_type": (78, 155, ["tbeef", "ionode"], None),
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def blank(line):
    require(line.endswith(b"\n"), "fixed source must have LF physical lines")
    return b" " * (len(line) - 1) + b"\n"


def source_view(lines, enabled, declaration_view):
    out = []
    for number, line in enumerate(lines, 1):
        active = True
        if 22 <= number <= 71 or 78 <= number <= 97:
            active = enabled
        elif 99 <= number <= 161:
            active = not enabled
        if number in {row[0] for row in DIRECTIVES}:
            active = False
        if enabled and declaration_view and number in {22, 70}:
            active = False
        out.append(line if active else blank(line))
    view = b"".join(out)
    require(len(view) == sum(map(len, lines)), "source byte offsets moved")
    require(len(view.splitlines()) == SOURCE_LINES, "physical line offsets moved")
    return view


def inspect_source(raw, source_path, lexer, lexer_bytes):
    """Return nine unique identifiers with all17 original CPP declarations."""
    require(source_path == SOURCE_PATH, "only fixed beef_interface source is supported")
    require(type(raw) is bytes and len(raw) == SOURCE_BYTES, "source byte shape changed")
    require(sha(raw) == SOURCE_SHA256, "fixed whole source hash changed")
    require(hashlib.sha1(b"blob 5633\0" + raw).hexdigest() == SOURCE_BLOB,
            "fixed Git blob changed")
    require(sha(lexer_bytes) == LEXER_SHA256, "pinned inventory lexer changed")
    require(b"\r" not in raw and b"\0" not in raw, "unexpected line/NUL encoding")
    lines = raw.splitlines(keepends=True)
    require(len(lines) == SOURCE_LINES and all(line.endswith(b"\n") for line in lines),
            "fixed physical lines changed")
    topology = [(n, line.decode("ascii").strip()) for n, line in enumerate(lines, 1)
                if line.lstrip().startswith(b"#")]
    require(topology == DIRECTIVES, "unknown CPP directive/topology")
    require(lines[21] == b"    INTERFACE\n" and lines[69] == b"    END INTERFACE\n",
            "enabled interface marker changed")
    logical = dict(lexer.fortran_lines(raw.decode("ascii"), False))
    require(logical[9] == "MODULE beef_interface" and logical[15] == "PRIVATE",
            "original module/default PRIVATE changed")
    public = [word.strip() for word in logical[18].split("::", 1)[1].split(",")]
    require(public == PUBLIC, "original eight PUBLIC names changed")
    projections, parsed = {}, {}
    for configuration, enabled in [("enabled", True), ("__NOBEEF", False)]:
        view = source_view(lines, enabled, True)
        modules, declarations = lexer.fortran_declarations(view, SOURCE_PATH)
        require(modules == [{"name": "beef_interface", "line": 9}], "module projection changed")
        expected_names = list(SIGNATURES) if enabled else PUBLIC
        require([row["name"] for row in declarations] == expected_names,
                "unexpected CPP declaration names/order")
        require(len(declarations) == (9 if enabled else 8), "empty/duplicate CPP declaration set")
        parsed[configuration] = declarations
        projections[configuration] = {
            "bytes": len(view), "sha256": sha(view), "physical_lines": SOURCE_LINES,
            "declaration_count": len(declarations), "modules": modules,
            "view_saved_as_source_copy": False,
            "interface_markers_blanked_at_lines": [22, 70] if enabled else [],
        }
    variants = {}
    for configuration, declarations in parsed.items():
        enabled = configuration == "enabled"
        for row in declarations:
            name = row["name"]
            enabled_line, disabled_line, arguments, binding = SIGNATURES[name]
            require(row["line"] == (enabled_line if enabled else disabled_line),
                    "declaration physical source line changed")
            require(row["arguments"] == arguments, "original argument spelling/order changed")
            require(row["kind"] == ("FUNCTION" if name.startswith("beef_set_type") else "SUBROUTINE"),
                    "original procedure kind changed")
            expected_declarations = list(arguments)
            if enabled and name == "beef_set_type_interface":
                expected_declarations.append("r")
            elif enabled and name == "beef_set_type":
                expected_declarations.extend(["r", "ionode_", "r_"])
            require([d["name"] for d in row["declarations"]] == expected_declarations,
                    "argument/result/local declarations changed")
            statement = logical[row["line"]]
            bindings = re.findall(r"\bBIND\s*\(\s*C\s*,\s*NAME\s*=\s*[\"']([^\"']+)[\"']\s*\)",
                                  statement, re.I)
            require(bindings == ([binding] if enabled and binding else []),
                    "original BIND(C,NAME) changed")
            kind = ("Fortran_BIND_C_interface" if enabled and binding else
                    "Fortran_wrapper_body" if enabled else
                    "Fortran_disabled_fatal_function" if name == "beef_set_type" else
                    "Fortran_disabled_empty_subroutine")
            variant = dict(row, configuration=configuration, source_kind=kind,
                           C_binding_name=binding if enabled else None,
                           source_visibility="PUBLIC" if name in PUBLIC else "PRIVATE",
                           source_statement=statement)
            if row["kind"] == "FUNCTION":
                result = re.findall(r"\bRESULT\s*\(\s*(\w+)\s*\)", statement, re.I)
                require(result == (["r"] if enabled else []), "function result spelling changed")
                variant["result_name"] = "r" if enabled else name
                variant["result_form"] = "explicit_RESULT" if enabled else "implicit_function_name_unassigned"
            variants.setdefault(name, []).append(variant)
    declarations = []
    for row in parsed["enabled"]:
        name = row["name"]
        require(len(variants[name]) == (1 if name == "beef_set_type_interface" else 2),
                "unexpected CPP variant multiplicity")
        declarations.append(dict(row, source=SOURCE_PATH,
                                 source_kind="Fortran_CPP_interface_or_body_identifier",
                                 source_visibility="PUBLIC" if name in PUBLIC else "PRIVATE",
                                 CPP_variants=variants[name]))
    require(sum(len(row["arguments"]) for row in declarations) == 28,
            "canonical dummy occurrence count changed")
    return {
        "fixed_source_verified": True, "source": SOURCE_PATH,
        "source_sha256": sha(raw), "source_bytes": len(raw), "source_lines": SOURCE_LINES,
        "source_git_blob_computed_from_bytes": SOURCE_BLOB, "pinned_QE_commit": QE_COMMIT,
        "lexer_sha256": LEXER_SHA256, "original_module": "beef_interface",
        "default_visibility": "PRIVATE", "public_original_identifiers": public,
        "CPP_topology": [{"line": n, "directive": s} for n, s in topology],
        "CPP_projections": projections, "modules": [{"name": "beef_interface", "line": 9}],
        "unique_original_identifier_count": len(declarations),
        "enabled_BIND_C_declaration_count": 8, "enabled_actual_wrapper_body_count": 1,
        "disabled_empty_subroutine_count": 7, "disabled_fatal_function_count": 1,
        "raw_CPP_declaration_occurrences": 17, "canonical_dummy_occurrences": 28,
        "enabled_result_declaration_occurrences": 2, "enabled_local_declaration_occurrences": 2,
        "unique_non_dummy_spellings": ["ionode_", "r_", "r"],
        "declarations": declarations, "extra_C_numeric_body_credit": 0,
        "CPP_variants_counted_as_extra_identifiers": 0,
        "native_or_scientific_execution": False, "numerical_acceptance": False,
    }


def check_rust_bindings(report, raw, lexer):
    """Hard-gate only this new source's exact names, dummies and visibility."""
    code = lexer.mask_rust(raw.decode("utf-8"))
    functions = lexer.rust_functions(raw)
    checked = []
    for source in report["declarations"]:
        name = source["name"]
        matches = [row for row in functions if row["name"] == name]
        require(len(matches) == 1, "original identifier must have exactly one Rust definition")
        row = matches[0]
        prefix = ["state"] if name == "beef_set_type_interface" else ["context"]
        suffix = ["stdout"] if name.startswith("beef_set_type") else []
        require(row["arguments"] == prefix + source["arguments"] + suffix,
                "Rust original arguments/order or explicit context adaptation changed")
        # The pinned lexer records initialized let bindings, but not `let r;`.
        # Supplement only this actual function's exact late RESULT declaration;
        # a comment/string or same-spelled binding in another scope cannot help.
        locations = list(re.finditer(r"\bfn\s+" + re.escape(name) + r"\b", code))
        require(len(locations) == 1, "original function scope ambiguous")
        begin = code.find("{", locations[0].end())
        end = lexer.balanced(code, begin, "{", "}") if begin >= 0 else None
        require(end is not None, "original function body missing")
        body = code[begin + 1:end]
        late = re.findall(r"\blet\s+([A-Za-z_]\w*)\s*;", body)
        require(late == (["r"] if name == "beef_set_type" else []),
                "unexpected late-initialized result declaration")
        missing = [d["name"] for d in source["declarations"]
                   if d["name"] not in row["bindings"] and d["name"] not in late]
        require(not missing, "original result/local lexical binding missing")
        definitions = re.findall(r"(?m)^\s*(pub\s+)?fn\s+" + re.escape(name) + r"\b", code)
        require(len(definitions) == 1, "Rust function visibility declaration ambiguous")
        require(bool(definitions[0]) == (source["source_visibility"] == "PUBLIC"),
                "original PUBLIC/default PRIVATE not preserved")
        checked.append({"name": name, "line": row["line"], "arguments": row["arguments"],
                        "source_visibility": source["source_visibility"],
                        "late_result_bindings_supplemented_for_fixed_source": late,
                        "original_argument_count": len(source["arguments"]),
                        "original_result_and_local_bindings": [d["name"] for d in source["declarations"]
                                                               if d["name"] not in source["arguments"]],
                        "passed": True})
    require(len(checked) == 9 and sum(row["original_argument_count"] for row in checked) == 28,
            "empty/reduced Rust binding coverage")
    return checked
