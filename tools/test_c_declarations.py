"""Synthetic direct C declaration controls with no compiler or reference tree."""
import unittest

import beef_generated_names
from c_declarations import c_declarations


class DirectCDeclarations(unittest.TestCase):
    def test_spelling_physical_lines_and_separate_pointer_declarators(self):
        source = b"""static inline unsigned long *
Measure(const double * restrict values,
        int n, double work[][3])
{
    static const double a = pair(1, 2), *b, **c;
    int rows[2] = {1, 2}, index;
    if (n) { int nested; }
    return 0;
}
"""
        row, = c_declarations(source)
        self.assertEqual((row["name"], row["kind"], row["line"], row["end_line"]),
                         ("Measure", "function", 1, 9))
        self.assertEqual(row["result_type"], "unsigned long *")
        self.assertEqual(row["arguments"], ["values", "n", "work"])
        self.assertEqual(row["warnings"], [])
        declarations = row["declarations"]
        self.assertEqual([d["name"] for d in declarations],
                         ["values", "n", "work", "a", "b", "c", "rows", "index"])
        self.assertEqual(declarations[0], {
            "name": "values", "type": "const double * restrict", "line": 2,
            "attributes": ["const", "restrict"], "dimensions": [],
            "pointer_depth": 1, "const": True,
        })
        self.assertEqual(declarations[2]["dimensions"], ["", "3"])
        self.assertEqual([d["pointer_depth"] for d in declarations[3:6]], [0, 1, 2])
        self.assertEqual(declarations[4]["attributes"], ["static", "const"])
        self.assertEqual(declarations[6]["dimensions"], ["2"])

    def test_only_direct_definitions_survive_lexical_noise(self):
        source = (
            b"#define GENERATE(n) \\\n  static int f ## n(void) { return n; }\n"
            b"GENERATE(2)\nGENERATE(3)\n"
            b"/* \xc2\xb5 int Hidden(void) {} */ int Prototype(void);\n"
            b'const char *fake = "int Pretend(void) { }";\n'
            b"int (*callback)(int);\n"
            b"// continued \\\n int AlsoHidden(void) {}\n"
            b"void Actual(void) { char close = '}'; Prototype(); if (1) { callback(2); } }\n"
            b"int Second(void) { return 1; }\n"
        )
        rows = c_declarations(source, lexer=beef_generated_names)
        self.assertEqual([(r["name"], r["line"]) for r in rows], [("Actual", 10), ("Second", 11)])
        self.assertEqual(rows[0]["arguments"], [])
        self.assertEqual([d["name"] for d in rows[0]["declarations"]], ["close"])

    def test_opaque_types_and_callbacks_are_not_silently_resolved(self):
        row, = c_declarations(
            b"Unknown run(Scalar *p, int (*apply)(int, int), char *const out, ...) "
            b"{ Opaque *local; return 0; }"
        )
        self.assertEqual(row["arguments"], ["p", "apply", "out"])
        self.assertEqual([d["name"] for d in row["declarations"]], ["p", "out"])
        self.assertEqual(row["declarations"][0]["type"], "Scalar *")
        self.assertFalse(row["declarations"][1]["const"])
        self.assertEqual(row["declarations"][1]["attributes"], ["const"])
        for text in ("Unknown", "Scalar", "function pointer", "variadic", "Opaque"):
            self.assertTrue(any(text in w for w in row["warnings"]), text)

    def test_conditional_definitions_are_candidates_only(self):
        rows = c_declarations(b"#if FLAG\nint Which(void) {}\n#else\nint Other(void) {}\n#endif\n")
        self.assertEqual([r["name"] for r in rows], ["Which", "Other"])
        self.assertTrue(all("conditional" in r["warnings"][0] for r in rows))

    def test_malformed_source_is_not_partial_success(self):
        for bad in (b"int F(void) {", b"int F(int x]) {}", b"int F(void) {} /*",
                    b"#if USE\nint F(void) {}", b"int \xc2\xb5(void) {}"):
            with self.subTest(source=bad), self.assertRaises(ValueError):
                c_declarations(b"void Valid(void) {}\n" + bad)
