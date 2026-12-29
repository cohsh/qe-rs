"""Exercise the boundary between lexical reports and generated drafts."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
import json
import unittest
from unittest.mock import Mock, patch

import translation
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


class BatchInspection(unittest.TestCase):
    def setUp(self):
        self.sources = {
            "first.f90": (b"subroutine Done(n)\nend\nsubroutine Next(x)\nreal(dp) :: x\nend\n"
                          b"subroutine F\nend\nsubroutine f\nend\n"),
            "second.f90": b"subroutine NEXT\nend\n",
            "c.c": b"void Next(void) {} void next(void) {}",
        }
        self.inventory = {
            path: dict(language="Fortran" if path.endswith("f90") else "C", repository=".", oid=path)
            for path in (*self.sources, "other.c")
        }
        self.mapped = {
            "first.f90": dict(translated_routines=["done", "F", "Generated"], rust_paths=["src/first.rs"]),
            "other.c": dict(translated_routines=["Next"], rust_paths=["src/other.rs"]),
        }

    def run_cli(self, *args):
        output = io.StringIO()
        read = Mock(side_effect=self.sources.__getitem__)
        with (patch.object(translation.ref, "pinned_repositories", return_value={}) as repos,
              patch.object(translation.ref, "inventory", return_value=self.inventory),
              patch.object(translation.ref, "pinned_commits", return_value={".": "revision"}),
              patch.object(translation.ref, "pinned_blobs", return_value=nullcontext(read)) as opened,
              patch.object(translation, "read_map", return_value=({}, self.mapped)) as mappings,
              patch.object(translation, "describe", wraps=describe) as parse,
              redirect_stdout(output)):
            translation.main(["--source", ".", *args])
            repos.assert_called_once()
            mappings.assert_called_once()
            opened.assert_called_once()
            self.assertEqual(read.call_count, parse.call_count)
            return output.getvalue(), [c.args[0] for c in read.call_args_list]

    def test_single_scan_and_partial_mapping(self):
        text, paths = self.run_cli("--batch", *self.sources, "first.f90")
        self.assertEqual(paths, list(self.sources))
        report = json.loads(text)
        self.assertEqual([item["path"] for item in report["files"]], paths)
        first = report["files"][0]
        self.assertEqual(first["mapped_count"], 1)
        self.assertEqual(first["mapped_warnings"][0]["name"], "Done")
        self.assertEqual(first["unresolved_mappings"], ["F", "Generated"])
        self.assertEqual([d["name"] for d in first["ambiguous"]], ["F", "f"])
        row, = first["unmapped"]
        self.assertEqual((row["name"], row["line"], row["end_line"]), ("Next", 3, 5))
        self.assertTrue(row["warnings"])
        self.assertNotIn("declarations", row)
        self.assertNotIn("manual_review", row)
        self.assertNotIn("rust_signature", report["files"][1]["unmapped"][0])
        groups = report["same_name_candidates"]
        self.assertEqual([[d["name"] for d in group] for group in groups],
                         [["Next", "NEXT"], ["F", "f"], ["Next", "Next"]])
        self.assertEqual(groups[-1][1]["rust_paths"], ["src/other.rs"])

    def test_one_path_summary_and_original_cli(self):
        text, _ = self.run_cli("--batch", "c.c")
        self.assertEqual(json.loads(text)["files"][0]["definition_count"], 2)
        text, _ = self.run_cli("c.c", "--routine", "Next")
        self.assertEqual(json.loads(text)["routines"][0]["declarations"], [])
        text, _ = self.run_cli("c.c", "--routine", "next", "--emit", "rust")
        self.assertEqual(text, "fn next();\n")

    def test_mixed_drafts_match_single_routine_signatures(self):
        self.sources["second.f90"] = (
            b"subroutine Review(x)\nreal(dp), intent(in) :: x\ndimension x(2)\nend\n"
            b"real(dp) function Area(w, &\n &h)\nreal(dp), intent(in) :: w, h\nend\n"
        )
        self.sources["c.c"] = b"void Fill(double *out) {} double Value(double x) {return x;}"
        with patch.object(translation, "DraftSource", wraps=translation.DraftSource) as prepared:
            text, paths = self.run_cli("--batch", "--drafts", *self.sources)
        self.assertEqual(prepared.call_count, len(paths))
        first, second, c = json.loads(text)["files"]
        for row in first["mapped_warnings"] + first["ambiguous"]:
            self.assertNotIn("rust_signature", row)
            self.assertNotIn("manual_review", row)
        self.assertIn("--input x", first["unmapped"][0]["manual_review"])
        self.assertIn("separate specification", second["unmapped"][0]["manual_review"])
        self.assertTrue(c["unmapped"][0]["manual_review"])
        for file in (second, c):
            blocked, draft = file["unmapped"]
            self.assertNotIn("rust_signature", blocked)
            self.assertNotIn("manual_review", draft)
            single, _ = self.run_cli(file["path"], "--routine", draft["name"], "--emit", "rust")
            self.assertEqual(draft["rust_signature"], single)

    def test_preprocessing_blocks_every_draft_in_that_file_only(self):
        self.sources["c.c"] = b"#define MAX 1\n" + self.sources["c.c"]
        text, _ = self.run_cli("--batch", "--drafts", "c.c", "second.f90")
        c, fortran = json.loads(text)["files"]
        self.assertEqual(len(c["unmapped"]), 2)
        for row in c["unmapped"]:
            self.assertIn("preprocessing", row["manual_review"])
            self.assertNotIn("rust_signature", row)
        self.assertEqual(fortran["unmapped"][0]["rust_signature"], "fn NEXT();\n")

    def test_reject_mixed_modes_before_loading_sources(self):
        for args in (("a.c", "b.c"), ("--batch", "a.c", "--routine", "run"),
                     ("--drafts", "a.c"), ("--batch", "--drafts", "a.c", "--input", "x"),
                     ("--batch", "a.c", "--input", "x"), ("--batch", "a.c", "--emit", "driver")):
            with (self.subTest(args=args), patch.object(translation.ref, "pinned_repositories") as repos,
                  redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                translation.main(["--source", ".", *args])
            repos.assert_not_called()

    def test_later_failure_produces_no_partial_report(self):
        self.sources["c.c"] = b"void Broken(void) {"
        with (patch.object(translation, "print", create=True) as output,
              redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
            self.run_cli("--batch", "first.f90", "c.c")
        output.assert_not_called()
