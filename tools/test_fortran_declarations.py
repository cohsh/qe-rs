"""Synthetic Fortran declaration controls with no compiler or reference tree."""
import json
import unittest

from name_lexer import declaration_names, fortran_declarations, fortran_lines


class FortranDeclarations(unittest.TestCase):
    def test_prefixed_and_declared_results(self):
        source = b"""PURE REAL(DP) FUNCTION wgauss(x, n)
  REAL(DP) :: x
  INTEGER :: n
  IF (n == 0) THEN
  END IF
END FUNCTION wgauss
function dos_ef_seq(ngauss, degauss, ef, et, wk, nks, nbnd)
  real(dp) :: DOS_EF_SEQ
end function
"""
        modules, (first, second) = fortran_declarations(source, "example.f90")
        self.assertEqual(modules, [])
        self.assertEqual((first["name"], first["kind"], first["line"], first["end_line"]),
                         ("wgauss", "FUNCTION", 1, 6))
        self.assertEqual((first["result_type"], first["result_name"]), ("REAL(DP)", "wgauss"))
        self.assertEqual((second["result_type"], second["result_name"]), ("real(dp)", "dos_ef_seq"))
        self.assertEqual(second["arguments"], ["ngauss", "degauss", "ef", "et", "wk", "nks", "nbnd"])
        self.assertEqual(second["end_line"], 9)

    def test_continuations_and_shapes(self):
        source = b"""SUBROUTINE gweights_only(nks, wk, & ! more arguments
  ! a comment between continued lines
  & et, wg)
  INTEGER, INTENT(IN) :: nks
  REAL(DP), DIMENSION(0:nks, size(et, 1)), &
    INTENT(IN), OPTIONAL :: wk
  real(kind=DP), intent(in out) :: et(:, :), wg(nks)
END SUBROUTINE &
  &gweights_only
"""
        _, (row,) = fortran_declarations(source, "example.F90")
        self.assertEqual(json.loads(json.dumps(row)), row)
        self.assertEqual(row["arguments"], ["nks", "wk", "et", "wg"])
        self.assertEqual((row["result_name"], row["result_type"], row["end_line"]), (None, None, 9))
        nks, wk, et, wg = row["declarations"]
        self.assertEqual(nks["dimensions"], [])
        self.assertFalse(nks["optional"])
        self.assertEqual(wk, {
            "line": 5, "name": "wk", "type": "REAL(DP)", "intent": "in",
            "parameter": False, "optional": True, "dimensions": ["0:nks", "size(et, 1)"],
            "attributes": ["DIMENSION(0:nks, size(et, 1))", "INTENT(IN)", "OPTIONAL"],
        })
        self.assertEqual((et["type"], et["intent"], et["dimensions"]), ("real(kind=DP)", "inout", [":", ":"]))
        self.assertEqual(wg["dimensions"], ["nks"])

    def test_fixed_form_and_old_declarators(self):
        source = b"""C     SUBROUTINE ignored
      SUBROUTINE recips(A1,A2,
     $                  B1)
      DOUBLE PRECISION A1(3), A2(3), B1(*)
      REAL*8 volume
      CHARACTER*(*) label
  100 END
"""
        _, (row,) = fortran_declarations(source, "example.f")
        self.assertEqual((row["line"], row["end_line"]), (2, 7))
        self.assertEqual(row["arguments"], ["A1", "A2", "B1"])
        a1, a2, b1, volume, label = row["declarations"]
        self.assertEqual((a1["type"], a2["dimensions"], b1["dimensions"]), ("DOUBLE PRECISION", ["3"], ["*"]))
        self.assertEqual((volume["type"], label["type"]), ("REAL*8", "CHARACTER*(*)"))
        self.assertIsNone(volume["intent"])
        self.assertEqual(volume["attributes"], [])

    def test_literals_and_binding_do_not_create_declarations(self):
        source = b"""MODULE example
CONTAINS
FUNCTION f(v) BIND(C, NAME="RESULT(fake)!;FUNCTION ghost()") RESULT(r)
  CHARACTER(*), PARAMETER :: label = 'it''s ! , ; &
    &still a string'; LOGICAL(C_BOOL) :: r
  INTEGER, INTENT(OUT) :: v
END FUNCTION f; END MODULE example
"""
        logical = dict(fortran_lines(source.decode(), False))
        self.assertIn('NAME="RESULT(fake)!;FUNCTION ghost()"', logical[3])
        modules, (row,) = fortran_declarations(source, "example.f90")
        self.assertEqual(modules, [{"name": "example", "line": 1}])
        self.assertEqual((row["name"], row["result_type"], row["result_name"]), ("f", "LOGICAL(C_BOOL)", "r"))
        label, result, arg = row["declarations"]
        self.assertTrue(label["parameter"])
        self.assertEqual((label["line"], result["line"], arg["intent"]), (4, 5, "out"))
        a, b = declaration_names("INTEGER, PARAMETER :: a(2) = [1, 2], b = max(1, 2) ! , bad")
        self.assertEqual([a["name"], b["name"]], ["a", "b"])

    def test_internal_scopes_and_incomplete_procedures(self):
        source = b"""subroutine outer
  abstract interface
    subroutine prototype
    end subroutine
  end interface
  type :: record
    integer :: field
  end type
  type(record) :: item
contains
  function inner()
    integer :: local
  end function inner
end subroutine outer
function unknown()
end if
"""
        _, (outer, inner, unknown) = fortran_declarations(source, "example.f90")
        self.assertEqual([d["name"] for d in outer["declarations"]], ["item"])
        self.assertEqual([d["name"] for d in inner["declarations"]], ["local"])
        self.assertEqual((outer["end_line"], inner["end_line"]), (14, 13))
        self.assertIsNone(inner["result_type"])
        self.assertIsNone(unknown["end_line"])
        self.assertIsNone(unknown["result_type"])

    def test_ambiguous_header_or_end_is_not_guessed(self):
        source = b"""function bad(arg
real function visible()
end function other
"""
        _, (row,) = fortran_declarations(source, "example.f90")
        self.assertEqual(row["name"], "visible")
        self.assertIsNone(row["end_line"])

    def test_prior_declaration_and_separate_parameter(self):
        _, (row,) = fortran_declarations(
            b"function f()\n real(dp) :: A, B, x\n parameter (a = 1, b = max(2,3))\nend\n",
            "example.f90")
        self.assertEqual([d["parameter"] for d in row["declarations"]], [True, True, False])
