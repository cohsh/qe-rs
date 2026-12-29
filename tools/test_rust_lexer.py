"""Synthetic controls for the Rust declaration scan."""
import unittest

from name_lexer import mask_rust, rust_functions


class RustLexer(unittest.TestCase):
    def test_mask_preserves_offsets_and_resumes_at_the_closing_delimiter(self):
        for hidden in (
            '/* outer\n/* nested */ " */',
            r'"quoted \" // still a string"',
            'br##"one"#\n// two"##',
            'r"/* raw */"',
            r"'\u{1F642}'",
            r"'\x22'",
            r"'\''",
            "'π'",
        ):
            with self.subTest(hidden=hidden):
                blank = ''.join('\n' if c == '\n' else ' ' for c in hidden)
                self.assertEqual(mask_rust('x = ' + hidden + '; y'), 'x = ' + blank + '; y')

    def test_lifetimes_labels_and_unclosed_regions(self):
        visible = "fn f<'a>(s: &'a str) { 'outer: loop { break 'outer; } }"
        for tail in ('// comment', '/* unclosed', 'r#"unclosed"', '"trailing\\'):
            with self.subTest(tail=tail):
                self.assertEqual(mask_rust(visible + tail), visible + ' ' * len(tail))

    def test_declarations_keep_physical_lines_and_binding_order(self):
        source = b'''// fn hidden() {}
trait T { fn prototype(); }
fn r#type(mut x: f64, r#match: i32) -> [f64; 2] {
    const N: usize = 2;
    for j in 0..N { let tmp = x; }
    [x, x]
}
/* fn ignored()
   {} */ fn second() {} fn third() {}
#[cfg(test)] mod tests { fn excluded() {} }
'''
        self.assertEqual(rust_functions(source), [
            dict(name='type', line=3, arguments=['x', 'match'],
                 bindings=['N', 'j', 'match', 'tmp', 'x'], constants=['N']),
            dict(name='second', line=9, arguments=[], bindings=[], constants=[]),
            dict(name='third', line=9, arguments=[], bindings=[], constants=[]),
        ])
