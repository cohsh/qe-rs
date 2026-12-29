#!/usr/bin/env python3
"""Bounded lexical declaration provenance for QE 7.6 beefleg.h generators.

This candidate does not run a C preprocessor, compile code or evaluate any
polynomial. Public entry points require the fixed complete original header.
Only its two declaration-generating macros and actual invocation syntax are
supported. Unrecognized directives, macro syntax, conditionals or tokens fail
closed; this is not a general C preprocessing or C semantics implementation.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re


SOURCE_PATH = "XClib/beefleg.h"
SOURCE_SHA256 = "bf58033b3e2cb352e56099466227feebad596e21af6684fccb1e79177b4a3548"
SOURCE_BYTES = 32307
SOURCE_LINES = 663
QE_COMMIT = "9f93ddec427d2b9a45bb72d828c6d324f62fcabd"

# These are bounded source-syntax contracts, not generated-name goldens. The
# actual declaration prefix, formal, arguments and ## operands are read below.
TEMPLATE_BODIES = {
    "defL": """static double L ## n (double x) {
        double L[n+1]; L[0] = 1.; L[1] = x;
        calcNleg(n,x); return L[n]; }""",
    "defLdL": """PRAGMA_ACC_ROUTINE
        static void LdL ## n (double x, double *y, double *z) {
        double L[n+1]; double dL[n+1]; L[0] = 1.; L[1] = x;
        dL[0] = 0.; dL[1] = 1.; calcNlegdleg(n,x);
        *y = L[n]; *z = dL[n]; }""",
}
MACRO_NAMES = {
    "beefleg_h", "PACKAGE", "VERSION", "nsamples", "nmax", "random",
    "beefldacfrac", "beefpbecfrac", "calcleg", "calclegdleg", "calcNleg",
    "calcNlegdleg", "defL", "PRAGMA_ACC_ROUTINE", "defLdL", "pix", "r2e",
    "defaultseed", "unirandinc0", "unirandex0", "normrand", "output_spacing",
    "output_marker",
}
IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
NUMBER = re.compile(r"(?:[0-9]|\.[0-9])(?:[eEpP][+-]|[A-Za-z_0-9.])*")
PUNCTUATORS = ("##", "<<=", ">>=", "...", "->", "++", "--", "<<", ">>",
               "<=", ">=", "==", "!=", "&&", "||", "*=", "/=", "%=", "+=",
               "-=", "&=", "^=", "|=")


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class Token:
    text: str
    kind: str
    start: int
    end: int
    logical_line: int
    source_line: int


def lex(raw):
    """Splice before comment removal, retaining original physical line origin."""
    require(type(raw) is bytes and b"\r" not in raw and b"\0" not in raw,
            "only exact LF, non-NUL source bytes are supported")
    text = raw.decode("ascii")
    chars, origins = [], []
    i, source_line = 0, 1
    while i < len(text):
        if text[i:i + 2] == "\\\n":
            source_line += 1
            i += 2
            continue
        chars.append(text[i])
        origins.append(source_line)
        source_line += text[i] == "\n"
        i += 1
    text = "".join(chars)
    tokens, i, line = [], 0, 1
    while i < len(text):
        char = text[i]
        if char.isspace():
            line += char == "\n"
            i += 1
            continue
        if text.startswith("//", i):
            end = text.find("\n", i + 2)
            i = len(text) if end == -1 else end
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            require(end != -1, "unterminated C block comment")
            line += text[i:end + 2].count("\n")
            i = end + 2
            continue
        start = i
        if char in "\"'":
            quote = char
            i += 1
            while i < len(text) and text[i] != quote:
                require(text[i] != "\n", "newline in C literal")
                if text[i] == "\\":
                    i += 1
                    require(i < len(text) and text[i] != "\n", "bad C escape")
                i += 1
            require(i < len(text), "unterminated C string/character literal")
            i += 1
            kind = "literal"
        else:
            match = IDENTIFIER.match(text, i)
            if match:
                i = match.end()
                kind = "identifier"
            else:
                match = NUMBER.match(text, i)
                if match:
                    i = match.end()
                    kind = "number"
                else:
                    punct = next((p for p in PUNCTUATORS if text.startswith(p, i)), char)
                    require(all(c in "[](){}.,;:#?~!%^&*+-/|=<>" for c in punct),
                            "unsupported C token")
                    i += len(punct)
                    kind = "punctuator"
        tokens.append(Token(text[start:i], kind, start, i, line, origins[start]))
    return tokens


def words(tokens):
    return [t.text for t in tokens]


def _parse(raw, source_path):
    """Unpinned parser used only by fixed public wrappers and synthetic controls."""
    tokens = lex(raw)
    lines = defaultdict(list)
    for token in tokens:
        lines[token.logical_line].append(token)
    stack, macros, templates, calls, code = [], {}, {}, [], []
    delimiters = []
    for line in lines.values():
        w = words(line)
        if w[0] == "#":
            require(len(line) >= 2, "empty directive")
            directive = w[1]
            if directive == "ifndef":
                require(w == ["#", "ifndef", "beefleg_h"] and not stack and not macros,
                        "only the original outer include guard is supported")
                stack.append("beefleg_h")
            elif directive == "ifdef":
                require(w == ["#", "ifdef", "_WIN32"] and stack == ["beefleg_h"],
                        "unknown conditional or nested generator environment")
                stack.append("_WIN32")
            elif directive == "endif":
                require(w == ["#", "endif"] and stack, "unmatched endif")
                stack.pop()
            elif directive == "pragma":
                allowed = (["#", "pragma", "acc", "routine", "seq"],
                           ["#", "pragma", "acc", "routine", "(", "dgemv_", ")", "seq"])
                require(stack == ["beefleg_h"] and
                        (w in allowed or w in [["#", "pragma", "acc", "declare", "copyin", "(", n, ")"]
                                               for n in ("mi", "beeforder", "beeftype")]),
                        "unsupported pragma")
            elif directive == "define":
                require(len(w) >= 3 and line[2].kind == "identifier", "bad define")
                name = w[2]
                require(name in MACRO_NAMES and name not in macros, "unknown or duplicate macro")
                require(stack == (["beefleg_h", "_WIN32"] if name == "random" else ["beefleg_h"]),
                        "macro under unexpected conditional")
                macros[name] = line
                if name in TEMPLATE_BODIES:
                    require(w[3:6] == ["(", "n", ")"] and line[2].end == line[3].start,
                            "generator must be a function-like macro with original formal n")
                    body = line[6:]
                    require(words(body) == words(lex(TEMPLATE_BODIES[name].encode())),
                            "declaration template, call argument or body differs")
                    offset = 1 if name == "defLdL" else 0
                    declaration = body[offset:]
                    require(words(declaration[:6]) == ["static", "double" if name == "defL" else "void",
                                                        "L" if name == "defL" else "LdL", "##", "n", "("],
                            "invalid static declaration/token-paste")
                    close = next(i for i, t in enumerate(declaration[6:], 6) if t.text == ")")
                    formals = words(declaration[6:close])
                    require(formals == (["double", "x"] if name == "defL" else
                                        ["double", "x", ",", "double", "*", "y", ",", "double", "*", "z"]),
                            "original generated argument declarations differ")
                    templates[name] = {
                        "macro": name, "parameter": w[4], "definition_line": line[0].source_line,
                        "definition_end_line": line[-1].source_line,
                        "declaration_line": declaration[0].source_line,
                        "linkage": declaration[0].text, "return_type": declaration[1].text,
                        "paste_prefix": declaration[2].text,
                        "paste_tokens": words(declaration[2:5]),
                        "argument_declaration_tokens": formals,
                        "body_tokens": words(body),
                        "body_token_sha256": sha(json.dumps(words(body), separators=(",", ":")).encode()),
                    }
            else:
                raise ValueError("unsupported preprocessing directive: " + directive)
            continue
        require(stack == ["beefleg_h"] and "#" not in w and "##" not in w,
                "code outside include guard or unexpanded preprocessing operator")
        matches = [t for t in line if t.kind == "identifier" and t.text.lower() in ("defl", "defldl")]
        if matches:
            require(not delimiters and len(matches) == 1 and w[0] in TEMPLATE_BODIES and
                    len(w) == 4 and w[1] == "(" and w[3] == ")" and
                    line[2].kind == "number" and re.fullmatch(r"[1-9][0-9]*", w[2]) is not None,
                    "generator invocation is not a whole top-level canonical decimal call")
            require(w[0] in templates, "invocation before definition")
            n = int(w[2])
            require(2 <= n <= 29, "generator actual is outside original 2..29")
            template = templates[w[0]]
            calls.append({"name": template["paste_prefix"] + w[2], "source": source_path,
                          "source_sha256": sha(raw), "macro": w[0], "parameter": template["parameter"],
                          "actual_argument": w[2], "actual_value": n,
                          "invocation_line": line[0].source_line,
                          "definition_line": template["definition_line"],
                          "definition_end_line": template["definition_end_line"],
                          "declaration_line": template["declaration_line"],
                          "expanded_C_linkage": template["linkage"],
                          "return_type": template["return_type"],
                          "argument_declaration_tokens": template["argument_declaration_tokens"],
                          "paste_tokens": template["paste_tokens"],
                          "template_body_token_sha256": template["body_token_sha256"]})
            continue
        code.extend(line)
        for token in line:
            if token.kind == "literal":
                continue
            if token.text in ("(", "[", "{"):
                delimiters.append(token.text)
            elif token.text in (")", "]", "}"):
                require(delimiters and delimiters.pop() == {")": "(", "]": "[", "}": "{"}[token.text],
                        "unbalanced source delimiters")
    require(not stack and not delimiters and set(macros) == MACRO_NAMES and
            set(templates) == set(TEMPLATE_BODIES), "incomplete header/directive/template closure")
    require(words(macros["nmax"])[3:] == ["30"], "changed generator range constant")
    require(words(macros["PRAGMA_ACC_ROUTINE"])[3:] == ["_Pragma", "(", '"acc routine seq"', ")"],
            "pragma wrapper could alter generated declarations")
    for macro in TEMPLATE_BODIES:
        require([c["actual_value"] for c in calls if c["macro"] == macro] == list(range(2, 30)),
                "missing, duplicate, reordered or wrong-actual generator invocation")
    names = {c["name"] for c in calls}
    require(len(calls) == len(names) == 56, "nonunique generated declaration spelling")
    # Direct function definitions cannot silently duplicate a generated symbol.
    for i, token in enumerate(code[:-1]):
        if token.kind == "identifier" and token.text in names and code[i + 1].text == "(":
            depth = 0
            for j in range(i + 1, len(code)):
                depth += code[j].text == "("
                depth -= code[j].text == ")"
                if depth == 0:
                    require(j + 1 == len(code) or code[j + 1].text != "{",
                            "direct declaration duplicates generated symbol")
                    break
    return {"source": source_path, "source_sha256": sha(raw), "source_bytes": len(raw),
            "source_lines": len(raw.splitlines()), "templates": templates,
            "generated_declarations": calls, "generated_count": len(calls),
            "scope": "Only fixed QE declaration-generating macro syntax, not general C preprocessing",
            "native_or_scientific_execution": False}


def inspect_header(original_bytes, source_path=SOURCE_PATH):
    """Fixed-source report; integrate only after an independent review."""
    require(source_path == SOURCE_PATH and type(original_bytes) is bytes and
            len(original_bytes) == SOURCE_BYTES and len(original_bytes.splitlines()) == SOURCE_LINES and
            sha(original_bytes) == SOURCE_SHA256, "not the complete pinned QE beefleg.h")
    report = _parse(original_bytes, source_path)
    report["pinned_QE_commit"] = QE_COMMIT
    report["fixed_source_verified"] = True
    report["source_git_blob_computed_from_bytes"] = hashlib.sha1(
        b"blob " + str(len(original_bytes)).encode() + b"\0" + original_bytes).hexdigest()
    report["Git_commands_executed"] = False
    return report


def generated_declarations(original_bytes, source_path=SOURCE_PATH):
    """Return 56 exact-case names with per-declaration source provenance."""
    return inspect_header(original_bytes, source_path)["generated_declarations"]


def self_test(raw):
    """Small source-token controls only; no C execution or FP calculation."""
    report = inspect_header(raw)
    rejected = []
    mutations = {
        "comment_hides_real_call": raw.replace(b"defL(2)\n", b"// defL(2)\n", 1),
        "string_cannot_supply_missing_call": raw.replace(b"defL(2)\n", b'char *fake = "defL(2)";\n', 1),
        "duplicate_call": raw.replace(b"defL(2)\n", b"defL(2)\ndefL(2)\n", 1),
        "outside_actual": raw.replace(b"defL(2)\n", b"defL(30)\n", 1),
        "different_actual": raw.replace(b"defL(2)\n", b"defL(3)\n", 1),
        "octal_actual": raw.replace(b"defL(2)\n", b"defL(02)\n", 1),
        "expression_actual": raw.replace(b"defL(2)\n", b"defL(1+1)\n", 1),
        "case_changed": raw.replace(b"defL(2)\n", b"defl(2)\n", 1),
        "wrong_recurrence_actual": raw.replace(b"calcNleg(n,x);", b"calcNleg(3,x);", 1),
        "wrong_derivative_formal": raw.replace(b"#define defLdL(n)", b"#define defLdL(m)", 1),
        "wrong_paste": raw.replace(b"L ## n", b"L ## m", 1),
        "nonstatic_template": raw.replace(b"static double L ## n", b"double L ## n", 1),
        "object_like_fake_macro": raw.replace(b"#define defL(n)", b"#define defL (n)", 1),
        "conditional_call": raw.replace(b"defL(2)\n", b"#if 0\ndefL(2)\n#endif\n", 1),
        "macro_redefinition": raw.replace(b"defL(2)\n", b"#define defL(n) fake\ndefL(2)\n", 1),
        "direct_collision": raw.replace(b"defL(2)\n", b"static double L2(double x) {return x;}\ndefL(2)\n", 1),
        "spliced_comment_hides_call": raw.replace(b"defL(2)\n", b"// comment \\\ndefL(2)\n", 1),
    }
    for label, changed in mutations.items():
        require(changed != raw, "synthetic mutation did not bind actual source: " + label)
        try:
            _parse(changed, "SYNTHETIC")
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError("synthetic semantic negative accepted: " + label)
    ignored = _parse(b'// defL(99) static double Fake() {}\n' + raw, "SYNTHETIC")
    require([c["name"] for c in ignored["generated_declarations"]] ==
            [c["name"] for c in report["generated_declarations"]], "comment pseudo-declarations are not ignored")
    try:
        inspect_header(raw + b"\n")
    except ValueError:
        rejected.append("public_fixed_source_pin")
    else:
        raise ValueError("public fixed-source pin accepted changed source")
    require(words(lex(b"2.789e-01")) == ["2.789e-01"], "pp-number token split at exponent sign")
    return {"SYNTHETIC": True, "generated_count": report["generated_count"],
            "negative_controls_rejected": rejected, "comment_false_positive_control_passed": True,
            "native_or_scientific_execution": False, "fixture_files_created": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    report = self_test(raw) if args.self_test else inspect_header(raw)
    require(args.source.read_bytes() == raw, "original header changed during read-only inspection")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
