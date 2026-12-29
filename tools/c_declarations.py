"""Lexical inventory of direct C definitions, parameters and outer-block locals.

No macro expansion, typedef resolution, ABI inference or expression evaluation.
Types retain qualifiers and literal pointer stars. The const field describes
the base type. A const pointer instead retains its qualifier after the star.
Array bounds stay separate, without adjusting a parameter array to a pointer.
"""

_TYPES = set("void char short int long float double signed unsigned _Bool _Complex".split())
_TAGS = {"struct", "union", "enum"}
_QUALIFIERS = {"const", "restrict", "volatile", "_Atomic"}
_STORAGE = {"auto", "extern", "inline", "register", "static", "_Noreturn", "_Thread_local"}
_ATTRIBUTES = _QUALIFIERS | _STORAGE
_POINTER = _QUALIFIERS | {"*"}
_SPECIFIERS = _TYPES | _TAGS | _ATTRIBUTES
_STATEMENTS = set("break case continue default do else for goto if return sizeof switch while".split())


def _code(tokens):
    """Discard whole logical directives and remember function-like macro names."""
    code, macros, conditional = [], set(), set()
    depth = i = 0
    while i < len(tokens):
        current = tokens[i]
        if current.text != "#":
            if depth:
                conditional.add(len(code))
            code.append(current)
            i += 1
            continue
        end = i + 1
        while end < len(tokens) and tokens[end].logical_line == current.logical_line:
            end += 1
        directive = tokens[i + 1:end]
        if directive:
            op = directive[0].text
            if op in ("if", "ifdef", "ifndef"):
                depth += 1
            elif op == "endif":
                depth -= 1
                if depth < 0:
                    raise ValueError("unmatched C #endif")
            elif (op == "define" and len(directive) >= 3 and directive[2].text == "("
                  and directive[1].end == directive[2].start):
                macros.add(directive[1].text)
        i = end
    if depth:
        raise ValueError("unterminated C conditional")
    return code, macros, conditional


class _Source:
    def __init__(self, tokens, lexer):
        self.tokens, self.macros, self.conditional = _code(tokens)
        self.text = lexer.words(self.tokens)
        self.end = {}
        pairs, stack = {")": "(", "]": "[", "}": "{"}, []
        for i, word in enumerate(self.text):
            if word in pairs.values():
                stack.append(i)
            elif word in pairs:
                if not stack or self.text[stack[-1]] != pairs[word]:
                    raise ValueError(f"line {self.line(i)} unmatched C delimiter")
                self.end[stack.pop()] = i
        if stack:
            raise ValueError(f"line {self.line(stack[-1])} unclosed C delimiter")

    def line(self, i):
        return self.tokens[i].source_line

    def top(self, start, stop):
        """Visit a balanced expression or block once, at its opening token."""
        while start < stop:
            yield start
            start = self.end.get(start, start) + 1

    def parts(self, start, stop):
        for i in self.top(start, stop):
            if self.text[i] == ",":
                yield start, i
                start = i + 1
        yield start, stop

    def warn(self, i, reason):
        self.warnings.append(f"line {self.line(i)} {reason}")

    def base(self, i, stop):
        """Read the common specifiers of one declaration, before any stars."""
        start = i
        has_type = False
        while i < stop:
            word = self.text[i]
            if word in _TAGS and i + 1 < stop and self.tokens[i + 1].kind == "identifier":
                has_type = True
                i += 2
            elif word in _TYPES or word in _ATTRIBUTES:
                has_type |= word in _TYPES
                i += 1
            elif not has_type and self.tokens[i].kind == "identifier":
                self.warn(i, f"unresolved C type or macro {word}")
                has_type = True
                i += 1
            else:
                break
        if not has_type:
            self.warn(start, "missing explicit C type")
        return self.text[start:i], i

    def object(self, base, start, stop, parameter):
        """Keep unsupported declarators out of the typed declaration list."""
        i = start
        while i < stop and self.text[i] in _POINTER:
            i += 1
        if i < stop and self.text[i] == "(":
            self.warn(i, "unsupported parenthesized or function pointer declarator")
            if (parameter and self.end[i] == i + 3 and self.text[i + 1] == "*"
                    and self.tokens[i + 2].kind == "identifier"):
                self.arguments.append(self.text[i + 2])
            return
        if i == stop or self.tokens[i].kind != "identifier" or self.text[i] in _SPECIFIERS:
            self.warn(start, "unnamed or unsupported C declarator")
            return
        name, j = self.text[i], i + 1
        dimensions = []
        while j < stop and self.text[j] == "[":
            dimensions.append(" ".join(self.text[j + 1:self.end[j]]))
            j = self.end[j] + 1
        if j < stop and (parameter or self.text[j] != "="):
            self.warn(i, f"unsupported declarator for {name}")
            return
        if parameter:
            self.arguments.append(name)
        spec = base + self.text[start:i]
        self.declarations.append({
            "name": name, "type": " ".join(w for w in spec if w not in _STORAGE),
            "line": self.line(i), "attributes": [w for w in spec if w in _ATTRIBUTES],
            "dimensions": dimensions, "pointer_depth": spec.count("*"), "const": "const" in base,
        })

    def locals(self, start, stop):
        initialized = False
        for i in self.top(start, stop):
            word = self.text[i]
            if word == "=":
                initialized = True
            if word == "{" and not initialized:
                start = self.end[i] + 1
            elif word == ";":
                if start < i and self.text[start] in _SPECIFIERS:
                    base, first = self.base(start, i)
                    for left, right in self.parts(first, i):
                        self.object(base, left, right, False)
                elif (start + 1 < i and self.text[start] not in _STATEMENTS
                      and self.tokens[start].kind == "identifier"
                      and (self.tokens[start + 1].kind == "identifier" or self.text[start + 1] == "*")):
                    self.warn(start, f"unresolved local type or macro {self.text[start]}")
                initialized = False
                start = i + 1

    def routine(self, start, opening, body):
        self.warnings, self.arguments, self.declarations = [], [], []
        name = opening - 1
        if name in self.conditional:
            self.warn(name, "conditional definition, preprocessing not evaluated")
        base, first = self.base(start, name)
        result = [w for w in base if w not in _STORAGE]
        if any(w not in _POINTER for w in self.text[first:name]):
            self.warn(start, "unresolved result type or declaration modifier")
        result.extend(self.text[first:name])
        stop = self.end[opening]
        if opening + 1 == stop:
            self.warn(opening, "empty parameter list without explicit void")
        elif self.text[opening + 1:stop] != ["void"]:
            for left, right in self.parts(opening + 1, stop):
                if self.text[left] == "...":
                    self.warn(left, "variadic arguments")
                    continue
                base, first = self.base(left, right)
                self.object(base, first, right, True)
        self.locals(body + 1, self.end[body])
        return {"name": self.text[name], "kind": "function", "arguments": self.arguments,
                "line": self.line(start), "end_line": self.line(self.end[body]),
                "declarations": self.declarations, "result_type": " ".join(result),
                "warnings": self.warnings}

    def functions(self):
        start = 0
        previous = None
        for i in self.top(0, len(self.tokens)):
            word = self.text[i]
            if word == ";" or (word == "(" and i == start + 1 and self.text[start] in self.macros):
                start = self.end.get(i, i) + 1
            elif word == "{":
                # Only a bare identifier and a parameter list immediately
                # before a file-scope body can introduce a direct definition.
                if (previous is not None and previous >= start + 2 and self.text[previous] == "("
                        and self.tokens[previous - 1].kind == "identifier"
                        and self.text[previous - 1] not in self.macros | _STATEMENTS | _SPECIFIERS
                        and all(t.kind == "identifier" or t.text == "*"
                                for t in self.tokens[start:previous - 1])):
                    yield self.routine(start, previous, i)
                start = self.end[i] + 1
            previous = i


def c_declarations(raw: bytes, *, lexer=None) -> list[dict]:
    """Report direct definitions in source order with physical source lines."""
    if lexer is None:
        import beef_generated_names as lexer
    # The existing lexer accepts ASCII bytes. Preserve offsets inside comments
    # and literals. The lexer rejects the replacement byte outside them.
    if not raw.isascii():
        raw = raw.translate(bytes(range(128)) + b"@" * 128)
    return list(_Source(lexer.lex(raw), lexer).functions())
