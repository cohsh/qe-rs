"""Audit synthetic fixed-form declarations and free-form comparison callers."""

import unittest

from lapack_calls import check_driver
from validate_tridiagonal import observe


def audit(driver, **files):
    sources = {f"external/lapack/SRC/{name}.f": text.encode() for name, text in files.items()}
    return check_driver(driver, tuple(files), sources.__getitem__)


class LapackCalls(unittest.TestCase):
    def test_current_tridiagonal_caller_and_missing_coefficient(self):
        # The synthetic headers keep the positional contracts of the batch.
        sources = {
            "dlagtm": "      SUBROUTINE DLAGTM(T,N,J,A,L,D,U,X,LDX,\n     + BETA,B,LDB)\n      END\n",
            "dgttrf": "      subroutine dgttrf(n,l,d,u,v,p,info)\n      end\n",
            "dgttrs": "      subroutine dgttrs(t,n,r,l,d,u,v,p,b,ld,info)\n      end\n",
            "dgtts2": "      subroutine dgtts2(t,n,r,l,d,u,v,p,b,ld)\n      end\n",
            "dgtsv": "      subroutine dgtsv(n,r,l,d,u,b,ld,info)\n      end\n",
        }
        driver, _ = observe("d", "real")
        self.assertEqual(audit(driver, **sources), {"checked": 5, "mismatches": []})
        broken = driver.replace(",beta,b(:,:,1)", ",b(:,:,1)")
        with self.assertRaisesRegex(ValueError, r"driver\.f90:\d+#1 dlagtm expected 12, got 11"):
            audit(broken, **sources)

    def test_literals_continuations_internal_call_and_same_file_helpers(self):
        source = """      SUBROUTINE APPLY(A,B,C)
      END
      COMPLEX*16 FUNCTION Pair(X,Y)
      END
      SUBROUTINE RESET()
      END
"""
        driver = """program demo
call work()
contains
subroutine work()
character(*) :: label
label = 'call apply(1)' ! call apply(2)
10 if (ready) call ApPlY('a,!''b', pair(a(:,1), &
        & cmplx(x,y,kind=rp)), [1,2,3]); call reset
call apply(1,2,3)
end subroutine
end program
"""
        self.assertEqual(audit(driver, apply=source)["checked"], 4)
        with self.assertRaisesRegex(ValueError, "pair expected 2, got 1"):
            audit(driver.replace("a(:,1),", ""), apply=source)

    def test_all_bad_calls_are_reported_with_distinct_sites(self):
        with self.assertRaisesRegex(ValueError, r":1#1 f expected 1, got 0, driver\.f90:1#2 f expected 1, got 2"):
            audit("x=f(); y=f(x,y)", f="      real function F(x)\n      end\n")

    def test_invalid_or_incomplete_declarations(self):
        ok = "      subroutine run(x)\n      end\n"
        for source in (ok + ok, ok.split("end")[0], ok.replace("run(x)", "run(x,*)"),
                       ok.replace("      end", "      optional x\n      end"),
                       ok.replace("      end", "      real, optional :: x\n      end"),
                       "#define ARG X\n" + ok):
            with self.subTest(source=source), self.assertRaises(ValueError):
                audit("call run(x)", run=source)

    def test_unresolved_and_nonpositional_calls_are_rejected(self):
        source = "      subroutine run(x)\n      end\n"
        for driver in ("call run(x=1)", "call run(a,,b)", "call run('x)", "call run(a(2,1)",
                       "call run(x) extra", "call unknown(x)", "v=run(x)", "call run(*10)",
                       "subroutine run(x)\nend\ncall run(x)", "call run(x)\n#if 0\n#endif"):
            with self.subTest(driver=driver), self.assertRaises(ValueError):
                audit(driver, run=source)

    def test_an_uncalled_primary_cannot_be_replaced_by_a_helper(self):
        source = "      subroutine run(x)\n      end\n      subroutine aux(x)\n      end\n"
        with self.assertRaisesRegex(ValueError, "missing LAPACK driver calls: run"):
            audit("call aux(1)", run=source)


if __name__ == "__main__":
    unittest.main()
