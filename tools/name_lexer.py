"""Parse names from the Fortran declarations and the corresponding Rust code."""
from collections import Counter
from pathlib import Path
import re


def split_commas(text):
    pieces, begin, depth = [], 0, 0
    for i, char in enumerate(text):
        if char in '([{': depth += 1
        elif char in ')]}': depth -= 1
        elif char == ',' and depth == 0:
            pieces.append(text[begin:i].strip()); begin = i + 1
    pieces.append(text[begin:].strip())
    return pieces


def fortran_lines(text, fixed):
    result, pending, first = [], '', None
    for number, raw in enumerate(text.splitlines(), 1):
        if fixed:
            if raw[:1] in 'cC*!' or not raw.strip(): continue
            continuation = len(raw) > 5 and raw[5] not in ' 0'
            raw = raw[6:72]
        else:
            continuation = False
        if raw.lstrip().startswith('#'): continue
        # Strip ! comments while respecting doubled Fortran quotes.
        clean, quote, cursor = '', None, 0
        while cursor < len(raw):
            char = raw[cursor]
            if quote:
                clean += char
                if char == quote:
                    if cursor + 1 < len(raw) and raw[cursor + 1] == quote:
                        clean += raw[cursor + 1]; cursor += 1
                    else: quote = None
            elif char in "'\"": quote = char; clean += char
            elif char == '!': break
            else: clean += char
            cursor += 1
        clean = clean.strip()
        if not clean: continue
        if fixed and not continuation and pending:
            result.append((first, pending)); pending, first = '', None
        if first is None: first = number
        pending += ' ' + clean.lstrip('&').rstrip('&').strip()
        if not fixed and not clean.endswith('&'):
            result.append((first, pending.strip())); pending, first = '', None
    if pending: result.append((first, pending.strip()))
    return result


def mask_rust(text):
    """Mask comments/strings without moving byte/line offsets."""
    out, cursor = list(text), 0
    while cursor < len(text):
        end = None
        if text.startswith('//', cursor):
            end = text.find('\n', cursor)
            if end < 0: end = len(text)
        elif text.startswith('/*', cursor):
            level, end = 1, cursor + 2
            while end < len(text) and level:
                if text.startswith('/*', end): level += 1; end += 2
                elif text.startswith('*/', end): level -= 1; end += 2
                else: end += 1
        else:
            raw = re.match(r'(?:br|r)(#+)?"', text[cursor:])
            if raw:
                delimiter = '"' + (raw.group(1) or '')
                found = text.find(delimiter, cursor + raw.end()); end = len(text) if found < 0 else found + len(delimiter)
            elif text[cursor] == '"':
                end = cursor + 1
                while end < len(text):
                    if text[end] == '\\': end += 2
                    elif text[end] == '"': end += 1; break
                    else: end += 1
            elif text[cursor] == "'":
                char = re.match(r"'(?:\\(?:u\{[0-9A-Fa-f]+\}|x[0-9A-Fa-f]{2}|.)|[^'\\])'", text[cursor:])
                if char: end = cursor + char.end()
        if end is None: cursor += 1; continue
        for i in range(cursor, min(end, len(out))):
            if out[i] != '\n': out[i] = ' '
        cursor = end
    return ''.join(out)


def balanced(text, position, opening, closing):
    depth = 0
    for i in range(position, len(text)):
        if text[i] == opening: depth += 1
        elif text[i] == closing:
            depth -= 1
            if depth == 0: return i
    return None


def rust_functions(raw):
    source = raw.decode(); text = mask_rust(source)
    test_module = re.search(r'#\s*\[\s*cfg\s*\(\s*test\s*\)\s*\]\s*mod\s+tests\b', text)
    if test_module: text = text[:test_module.start()]
    functions = []
    for match in re.finditer(r'\bfn\s+(r#)?([A-Za-z_]\w*)', text):
        begin = text.find('(', match.end())
        if begin < 0: continue
        end = balanced(text, begin, '(', ')')
        if end is None: continue
        brace = text.find('{', end)
        semi = text.find(';', end)
        if brace < 0: continue
        # An array return type contains semicolons without being a declaration.
        signature_tail = text[end + 1:brace]
        square = 0
        declaration_only = False
        for char in signature_tail:
            if char == '[': square += 1
            elif char == ']': square -= 1
            elif char == ';' and square == 0: declaration_only = True
        if declaration_only: continue
        finish = balanced(text, brace, '{', '}')
        if finish is None: continue
        args = []
        for arg in split_commas(text[begin + 1:end]):
            pattern = arg.split(':', 1)[0]
            names = re.findall(r'(?:r#)?\b[A-Za-z_]\w*', pattern)
            args.extend(name.removeprefix('r#') for name in names if name not in ('mut', 'ref'))
        body = text[brace + 1:finish]
        bindings = set(args)
        for declaration in re.finditer(r'\b(?:let|for)\s+([^;=]+?)(?:=|\bin\b)', body):
            pattern = declaration.group(1).split(':', 1)[0]
            bindings.update(name for name in re.findall(r'\b[A-Za-z_]\w*', pattern)
                            if name not in ('mut', 'ref'))
        consts = re.findall(r'\bconst\s+([A-Za-z_]\w*)\s*:', body)
        bindings.update(consts)
        functions.append({'name': match.group(2), 'line': text[:match.start()].count('\n') + 1,
                          'arguments': args, 'bindings': sorted(bindings), 'constants': consts})
    return functions


def declaration_names(statement):
    typed = re.match(r'^\s*(?:DOUBLE\s+PRECISION|INTEGER|REAL|COMPLEX|LOGICAL|CHARACTER|TYPE|CLASS)\b', statement, re.I)
    if not typed: return []
    if '::' in statement:
        left, right = statement.split('::', 1)
        if re.match(r'^\s*TYPE\s*(?:,|::)', statement, re.I): return []
    else:
        left = statement[:typed.end()]; right = statement[typed.end():].strip()
        if right.startswith('('):
            end = balanced(right, 0, '(', ')')
            if end is None: return []
            right = right[end + 1:].strip()
        right = re.sub(r'^\*\s*(?:\d+|\([^)]*\))\s*', '', right)
    names = []
    for value in split_commas(right):
        match = re.match(r'([A-Za-z_]\w*)', value)
        if match: names.append({'name': match.group(1), 'parameter': bool(re.search(r'\bPARAMETER\b', left, re.I))})
    return names


def fortran_declarations(raw, path):
    logical = fortran_lines(raw.decode(), Path(path).suffix.lower() == '.f')
    modules, bodies = [], []
    interface = 0
    for index, (line, statement) in enumerate(logical):
        module = re.match(r'^\s*MODULE\s+(?!PROCEDURE\b|FUNCTION\b|SUBROUTINE\b)(\w+)', statement, re.I)
        if module: modules.append({'name': module.group(1), 'line': line})
        if re.match(r'^\s*(?:ABSTRACT\s+)?INTERFACE\b', statement, re.I): interface += 1
        if re.match(r'^\s*END\s*INTERFACE\b', statement, re.I): interface -= 1
        if interface or re.match(r'^\s*END\b', statement, re.I): continue
        match = re.search(r'\b(SUBROUTINE|FUNCTION)\s+([A-Za-z_]\w*)\s*(\([^)]*\))?', statement, re.I)
        if not match or re.match(r'^\s*(?:CALL|EXTERNAL|PROCEDURE)\b', statement, re.I): continue
        args = re.findall(r'[A-Za-z_]\w*', (match.group(3) or '')[1:-1])
        declarations = []
        for local_line, local in logical[index + 1:]:
            if re.match(r'^\s*(?:CONTAINS|END\s*(?:SUBROUTINE|FUNCTION)?\b)', local, re.I): break
            for item in declaration_names(local): declarations.append(dict(item, line=local_line))
        bodies.append({'name': match.group(2), 'kind': match.group(1), 'line': line,
                       'arguments': args, 'declarations': declarations})
    return modules, bodies


def match_name(name, candidates):
    choices = [row for row in candidates if row['name'] == name]
    kind = 'exact'
    if not choices:
        choices = [row for row in candidates if row['name'].lower() == name.lower()]; kind = 'case_difference'
    if not choices:
        normal = lambda value: value.lower().replace('_', '')
        choices = [row for row in candidates if normal(row['name']) == normal(name)]; kind = 'underscore_or_case_difference'
    return choices, kind if choices else 'unresolved'
