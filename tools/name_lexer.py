"""Parse names from the Fortran declarations and the corresponding Rust code."""
from pathlib import Path
import re


def split_commas(text, *, fortran=False):
    pieces, begin, depth = [], 0, 0
    code = fortran_code(text)[0] if fortran else text
    for i, char in enumerate(code):
        if char in '([{': depth += 1
        elif char in ')]}': depth -= 1
        elif char == ',' and depth == 0:
            pieces.append(text[begin:i].strip()); begin = i + 1
    pieces.append(text[begin:].strip())
    return pieces


def fortran_code(text, quote=None):
    """Hide literal contents at their original offsets and omit trailing comments."""
    code = list(text)
    for i, char in enumerate(text):
        if quote:
            code[i] = ' '
            if char == quote:
                quote = None
        elif char in "'\"":
            # In a doubled quote the second character reopens the same literal.
            quote = char
            code[i] = ' '
        elif char == '!':
            return ''.join(code[:i]), None
    return ''.join(code), quote


def fortran_statements(text, fixed):
    """Yield first and last physical lines and the original logical statement."""
    pending, quote, first, last = '', None, None, None
    for number, raw in enumerate(text.splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith(('#', '!')):
            continue
        if fixed:
            if raw[0] in 'cC*':
                continue
            if pending and (len(raw) < 6 or raw[5] in ' 0'):
                yield first, last, pending.strip()
                pending, quote = '', None
            raw = raw[6:72]
        elif pending:
            raw = raw.lstrip().removeprefix('&')
        code, quote = fortran_code(raw, quote)
        raw = raw[:len(code)].rstrip()
        if not raw:
            continue
        if not pending:
            first = number
        elif fixed and not quote and pending[-1].isalnum() and raw[0].isalnum():
            pending += ' '
        last = number
        start = 0
        for separator in re.finditer(';', code):
            statement = (pending + raw[start:separator.start()]).strip()
            if statement:
                yield first, number, statement
            pending, first, start = '', number, separator.end()
        continued = not fixed and raw.endswith('&')
        pending += raw[start:-1] if continued else raw[start:]
        if not fixed and not continued:
            if pending.strip():
                yield first, last, pending.strip()
            pending = ''
    if pending.strip():
        yield first, last, pending.strip()


def fortran_lines(text, fixed):
    return [(first, statement) for first, _, statement in fortran_statements(text, fixed)]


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
            # A qualified struct pattern can bind fields after the path.
            pattern = re.split(r'(?<!:):(?!:)', declaration.group(1), maxsplit=1)[0]
            bindings.update(name for name in re.findall(r'\b[A-Za-z_]\w*', pattern)
                            if name not in ('mut', 'ref'))
        consts = re.findall(r'\bconst\s+([A-Za-z_]\w*)\s*:', body)
        bindings.update(consts)
        functions.append({'name': match.group(2), 'line': text[:match.start()].count('\n') + 1,
                          'arguments': args, 'bindings': sorted(bindings), 'constants': consts})
    return functions


def type_prefix(statement):
    """Separate the original type spelling, including kind or character length."""
    match = re.match(r'(DOUBLE\s*(?:PRECISION|COMPLEX)|INTEGER|REAL|COMPLEX|LOGICAL|CHARACTER|TYPE|CLASS)\b',
                     statement, re.I)
    if not match:
        return None, statement
    tail = statement[match.end():].lstrip()
    if tail.startswith('('):
        end = balanced(fortran_code(tail)[0], 0, '(', ')')
        if end is None:
            return None, statement
        tail = tail[end + 1:]
    elif match[1].lower() in ('type', 'class'):
        return None, statement
    elif tail.startswith('*'):
        size = re.match(r'\*\s*(?:\d+|\([^)]*\))', tail)
        if not size:
            return None, statement
        tail = tail[size.end():]
    return statement[:len(statement) - len(tail)].rstrip(), tail.lstrip()


def dimensions(tail):
    if not tail.startswith('('):
        return []
    end = balanced(fortran_code(tail)[0], 0, '(', ')')
    if end is None:
        return []
    return split_commas(tail[1:end], fortran=True)


def declaration_names(statement):
    statement = statement[:len(fortran_code(statement)[0])].strip()
    typespec, right = type_prefix(statement)
    if not typespec:
        return []
    attributes = []
    if right.startswith(','):
        separator = fortran_code(right)[0].find('::')
        if separator < 0:
            return []
        attributes = split_commas(right[1:separator], fortran=True)
        right = right[separator + 2:]
    else:
        right = right.removeprefix('::')
    intent, shape = None, []
    for attribute in attributes:
        if match := re.fullmatch(r'INTENT\s*\(\s*(IN\s*OUT|IN|OUT)\s*\)', attribute, re.I):
            intent = ''.join(match[1].lower().split())
        if match := re.match(r'DIMENSION\s*', attribute, re.I):
            shape = dimensions(attribute[match.end():])
    keywords = {attr.lower() for attr in attributes}
    names = []
    for value in split_commas(right, fortran=True):
        match = re.match(r'([A-Za-z_]\w*)\s*', value)
        if match:
            names.append({'name': match[1], 'parameter': 'parameter' in keywords,
                          'type': typespec, 'attributes': attributes.copy(),
                          'dimensions': dimensions(value[match.end():]) or shape.copy(),
                          'intent': intent, 'optional': 'optional' in keywords})
    return names


def routine_header(statement, line):
    prefix = None
    while statement:
        qualifier = re.match(r'(?:MODULE|PURE|IMPURE|ELEMENTAL|RECURSIVE|NON_RECURSIVE)\s+', statement, re.I)
        if qualifier:
            statement = statement[qualifier.end():]
            continue
        if not prefix:
            prefix, statement = type_prefix(statement)
            if prefix:
                continue
        break
    code = fortran_code(statement)[0]
    match = re.match(r'(SUBROUTINE|FUNCTION)\s+([A-Za-z_]\w*)\s*(\([^)]*\))?'
                     r'(?=\s*(?:BIND\b|RESULT\b|$))', code, re.I)
    if not match:
        return None
    kind, name, args = match.groups()
    result = None
    if kind.lower() == 'function':
        if not args:
            return None
        explicit = re.search(r'\bRESULT\s*\(\s*(\w+)\s*\)', code[match.end():], re.I)
        result = explicit[1] if explicit else name
    return {'name': name, 'kind': kind, 'line': line, 'end_line': None,
            'arguments': re.findall(r'[A-Za-z_]\w*', args or ''), 'declarations': [],
            'result_type': prefix, 'result_name': result}


def unlabeled(statement):
    return re.sub(r'^\d+\s+', '', statement)


def fixed_form(path):
    return Path(path).suffix.lower() in {'.f', '.for', '.ftn', '.f77'}


def fortran_declarations(raw, path):
    """Collect explicit declarations without inferring implicit types or expanding CPP.

    This lexical subset handles type declarations with inline attributes.
    Separate specification statements, macros and build conditions need source review.
    """
    fixed = fixed_form(path)
    modules, bodies, scopes = [], [], []
    interface = 0
    derived_type = False
    for line, last, statement in fortran_statements(raw.decode(errors='replace'), fixed):
        code = unlabeled(statement)
        if re.match(r'(?:ABSTRACT\s+)?INTERFACE\b', code, re.I):
            interface += 1
        if re.match(r'END\s*INTERFACE\b', code, re.I):
            interface = max(0, interface - 1)
            continue
        if interface:
            continue
        if derived_type:
            if re.match(r'END\s*TYPE\b', code, re.I):
                derived_type = False
            continue
        if re.match(r'TYPE\s*(?:,|::|\s+(?!IS\b)\w+)', code, re.I):
            derived_type = True
            continue
        module = re.fullmatch(r'MODULE\s+(\w+)', code, re.I)
        if module:
            modules.append({'name': module[1], 'line': line})
            continue
        end = re.fullmatch(r'END(?:\s*(SUBROUTINE|FUNCTION)(?:\s+(\w+))?)?', code, re.I)
        if end and scopes:
            routine, _ = scopes.pop()
            if ((not end[1] or end[1].lower() == routine['kind'].lower())
                    and (not end[2] or end[2].lower() == routine['name'].lower())):
                routine['end_line'] = last
            continue
        if scopes and code.lower() == 'contains':
            scopes[-1] = (scopes[-1][0], True)
            continue
        if routine := routine_header(code, line):
            if scopes and not scopes[-1][1]:
                scopes.pop()  # A missing END must not consume a later routine.
            scopes.append((routine, False))
            bodies.append(routine)
        elif scopes and not scopes[-1][1]:
            routine = scopes[-1][0]
            if constants := re.fullmatch(r'parameter\s*\((.*)\)', code, re.I):
                names = {entry.partition('=')[0].strip().lower()
                         for entry in split_commas(constants[1], fortran=True)}
                for item in routine['declarations']:
                    if item['name'].lower() in names:
                        item['parameter'] = True
            for item in declaration_names(code):
                routine['declarations'].append(dict(item, line=line))
                if (not routine['result_type'] and routine['result_name']
                        and item['name'].lower() == routine['result_name'].lower()):
                    routine['result_type'] = item['type']
    return modules, bodies


def symbol_key(name, fortran):
    """Match source symbols using the case rules of their language."""
    return name.lower() if fortran else name


def definitions_named(definitions, name, *, fortran):
    key = symbol_key(name, fortran)
    return [row for row in definitions if symbol_key(row["name"], fortran) == key]


def missing_bindings(definition, rust):
    """Keep original argument and local spellings in the review list."""
    names = dict.fromkeys(definition["arguments"] + [d["name"] for d in definition["declarations"]])
    return [name for name in names if name not in rust["bindings"]]
