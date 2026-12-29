"""Exercise the boundary between lexical reports and generated drafts."""

import unittest

from translation import describe, emit, procedure_lines


def inspect(source, name=None):
    return describe(source, "case.f90", "Fortran", name)


class Translation(unittest.TestCase):
    def test_declaration_spelling_optional_array_and_original_span(self):
        raw = b"""! outside
subroutine Add(n, x, y)
 integer, intent(in) :: N
 real(dp), optional, intent(in) :: x(0:n,3)
 real(dp), intent(inout) :: y
end subroutine
! outside
"""
        report = inspect(raw, "add")
        row, = report["routines"]
        self.assertEqual(row["warnings"], [])
        self.assertEqual(procedure_lines(raw, row), raw.decode().splitlines(True)[1:-1])
        self.assertEqual(emit(raw, report, "rust"),
                         "fn Add(n: i32, x: Option<&crate::fortran::FArray<f64, 2>>, y: &mut f64);\n")
        with self.assertRaises(ValueError):
            emit(raw, report, "driver")

    def test_unannotated_input_and_driver_order(self):
        raw = b"real(dp) function Energy(b,a)\nreal(dp) :: a,b\nend\n"
        report = inspect(raw)
        self.assertEqual(len(report["routines"][0]["warnings"]), 2)
        with self.assertRaisesRegex(ValueError, "input b"):
            emit(raw, report, "rust")
        with self.assertRaises(ValueError):
            emit(raw, report, "driver", ["a", "b", "c"])
        self.assertEqual(emit(raw, report, "rust", ["a", "b"]), "fn Energy(b: f64, a: f64) -> f64;\n")
        driver = emit(raw, report, "driver", ["a", "b"])
        self.assertIn("answer = Energy(v(1), v(2))", driver)
        self.assertIn("Z16.16", driver)

    def test_require_unique_resolved_definition(self):
        raw = b"real(dp) function F(x)\nreal(dp), intent(in) :: x\nend\n"
        with self.assertRaisesRegex(ValueError, "found 2"):
            inspect(raw + raw.lower(), "F")
        for source in (raw[:-4], raw.replace(b"real(dp)", b"real(unknown)"),
                       raw.replace(b"end", b"dimension x(2)\nend"),
                       raw.replace(b"end", b"real(dp) :: f(2)\nend"),
                       raw.replace(b"intent(in)", b"intent(out)"),
                       raw.replace(b"intent(in)", b"intent(in), pointer"),
                       raw.replace(b"end", b"10 VALUE :: x\nend"),
                       b"#define x x(2)\n" + raw,
                       raw.replace(b"end", b"local: block\nend block local\nend"),
                       b"elemental " + raw, b"program main\ncontains\n" + raw + b"end program\n",
                       b"module m\ncontains\n" + raw + b"end module\n"):
            with self.subTest(source=source), self.assertRaises(ValueError):
                emit(source, inspect(source, "F"), "driver")

    def test_reject_alternate_returns_and_unsupported_dimensions(self):
        raw = b"subroutine run(x)\nreal(dp), intent(in) :: x\nend\n"
        for source in [raw.replace(b"(x)", b"(x,*)")] + [
                raw.replace(b":: x", b":: x" + tail) for tail in (b"(n,*)", b"(0:*)", b"(..)", b"[2,*]")]:
            with self.subTest(source=source), self.assertRaises(ValueError):
                emit(source, inspect(source), "rust")

    def test_c_case_and_rust_bindings(self):
        raw = b"double Energy(int n, double x) { double tmp = n * x; return tmp; }"
        rust = {"src/energy.rs": b"fn Energy(n: i32, y: f64) -> f64 { let tmp = y; tmp }"}
        report = describe(raw, "sample.c", "C", "Energy", rust)
        self.assertEqual(emit(raw, report, "rust"), "fn Energy(n: i32, x: f64) -> f64;\n")
        match, = report["routines"][0]["rust_matches"]
        self.assertEqual(match["missing_bindings"], ["x"])
        with self.assertRaisesRegex(ValueError, "found 0"):
            describe(raw, "sample.c", "C", "energy")

    def test_qualified_rust_pattern_binds_original_coefficients(self):
        raw = b"function f()\nreal(dp) :: a, b\nend\n"
        rust = {"src/example.rs": b"fn f() { let params::Coefficients { a, b } = data; }"}
        report = describe(raw, "sample.f90", "Fortran", "f", rust)
        match, = report["routines"][0]["rust_matches"]
        self.assertEqual(match["missing_bindings"], [])

    def test_preprocessing_outside_the_definition(self):
        raw = b"#define arg *p\nvoid set(double arg) {}"
        with self.assertRaisesRegex(ValueError, "preprocessing"):
            emit(raw, describe(raw, "sample.c", "C"), "rust")

    def test_c_pointer_and_unresolved_callable_are_review_only(self):
        for arg in (b"double *a", b"int a[3]", b"void (*callback)(int)", b"Scalar a"):
            raw = b"void set(" + arg + b") {}"
            report = describe(raw, "sample.c", "C")
            self.assertTrue(report["routines"][0]["warnings"])
            with self.subTest(arg=arg), self.assertRaises(ValueError):
                emit(raw, report, "rust")
