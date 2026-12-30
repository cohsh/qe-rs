"""Check direct LAPACK calls in the generated serial Fortran drivers."""

import re

import name_lexer as lexer
from port2rust_pin import core
import translation


HELPERS = ("tools/lapack_calls.py", *translation.HELPERS)
REFERENCE = re.compile(r"\bcall\s+(?P<sub>[a-z]\w*)\b|\b(?P<func>[a-z]\w*)\b(?=\s*\()", re.I)


def _key(name):
    return lexer.symbol_key(name, fortran=True)


def _declarations(routines, read):
    """Index the primary routine and any external helpers in the same file."""
    declarations = {}
    for name in routines:
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
            raise ValueError(f"expected a LAPACK routine stem: {name!r}")
        path = f"external/lapack/SRC/{name}.f"
        raw = read(path)
        modules, rows = lexer.fortran_declarations(raw, path)
        if modules:
            raise ValueError(f"expected external procedures in {path}")
        translation.select(rows, name, fortran=True)
        source = translation.DraftSource(raw, dict(language="Fortran", path=path))
        for row in rows:
            key = _key(row["name"])
            if key in declarations:
                raise ValueError(f"ambiguous LAPACK declaration: {key}")
            body = source.body(row)
            args = row["arguments"]
            if (not body or re.search(r"\b(?:subroutine|function)\s+\w+\s*\([^)]*\*", body[0][1], re.I)
                    or len(set(map(_key, args))) != len(args)
                    or any(d["optional"] for d in row["declarations"])
                    or any(re.match(r"(?:optional|entry|include|contains)\b", lexer.unlabeled(line), re.I)
                           for _, line in body)):
                raise ValueError(f"expected a fixed external signature: {key}")
            declarations[key] = row
    return declarations


def _count(statement, code, offset, site, subroutine):
    """Keep character arguments intact when separating the top-level list."""
    start = len(code) - len(code[offset:].lstrip())
    if start == len(code) and subroutine:
        return 0
    if start == len(code) or code[start] != "(":
        raise ValueError(f"invalid argument list at {site}")
    end = lexer.balanced(code, start, "(", ")")
    if end is None or (subroutine and code[end + 1:].strip()):
        raise ValueError(f"invalid argument list at {site}")
    text = statement[start + 1:end]
    if not text.strip():
        return 0
    args = lexer.split_commas(text, fortran=True)
    for arg in args:
        if not arg or re.match(r"(?:\w+\s*=(?!=)|\*\s*\d+)", lexer.fortran_code(arg)[0]):
            raise ValueError(f"expected positional arguments at {site}")
    return len(args)


def _sites(driver, declarations):
    # The wrappers use local subroutines to separate the native precisions.
    statements = lexer.fortran_lines(driver, fixed=False)
    local = set()
    body = []
    for line, statement in statements:
        text = lexer.unlabeled(statement)
        if header := lexer.routine_header(text, line):
            local.add(_key(header["name"]))
            continue
        body.append((line, text))
    if local.intersection(declarations):
        raise ValueError("driver shadows a LAPACK procedure")
    for line, statement in body:
        code, quote = lexer.fortran_code(statement)
        if quote:
            raise ValueError(f"unterminated literal at driver.f90:{line}")
        for match in REFERENCE.finditer(code):
            subroutine = match["sub"] is not None
            key = _key(match["sub"] or match["func"])
            if key not in declarations:
                if subroutine and key not in local:
                    raise ValueError(f"unknown direct call at driver.f90:{line}: {key}")
                continue
            if subroutine != (_key(declarations[key]["kind"]) == "subroutine"):
                raise ValueError(f"wrong procedure kind at driver.f90:{line}: {key}")
            if code[:match.start()].rstrip().endswith("%"):
                raise ValueError(f"unsupported type-bound call at driver.f90:{line}")
            yield line, key, _count(statement, code, match.end(), f"driver.f90:{line}", subroutine)


def check_driver(driver, routines, read):
    """Audit selected fixed-arity positional calls before compiling either reference.

    Pass generated free-form Fortran, the selected lowercase LAPACK source
    stems, and a reader of pinned source bytes keyed by project-relative path.
    Only this controlled wrapper syntax is in scope. Count checks cannot prove
    argument types, argument order, linkage or numerical agreement.
    """
    if re.search(r"(?m)^\s*#", driver):
        raise ValueError("preprocess the driver before resolving LAPACK calls")
    required = tuple(routines)
    declarations = _declarations(required, read)
    calls = [dict(id=f"driver.f90:{line}#{index}", declaration=key, arity=size)
             for index, (line, key, size) in enumerate(_sites(driver, declarations), 1)]
    signatures = [dict(id=key, arity=len(row["arguments"])) for key, row in declarations.items()]
    result = core.check_call_arity(signatures, calls)
    if result["mismatches"]:
        problems = [f"{item['id']} {item['declaration']} expected {item['expected']}, got {item['actual']}"
                    for item in result["mismatches"]]
        raise ValueError("LAPACK argument counts differ: " + ", ".join(problems))
    seen = {call["declaration"] for call in calls}
    coverage = core.case_coverage(required, seen.intersection(required))
    if not coverage["complete"]:
        raise ValueError("missing LAPACK driver calls: " + ", ".join(sorted(coverage["missing"])))
    return result
