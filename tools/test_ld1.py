"""Reject missing, malformed and numerically different results of the atomic program."""

from contextlib import nullcontext
from decimal import Decimal
from functools import partial
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import oracle
import phonon_text
import pw_reference
import validate_ld1 as ld1


ARGON = """ &input
        zed=18.0, xmin=-6.0, beta=0.3,
        lsd=1, isic=1, Rel=0,
        config='[Ne] 3s2 3p6',
        dft='LDA',
 /
"""
MAGNESIUM = """ &input
        zed=12.0, xmin=-6.0, dx=0.0200, rmax=80,
        rel=2
 /
4
1S  1  0  2.0  0.0
2S  2  0  2.0  0.0
2P  2  1  6.0  0.0
3S  3  0  2.0  0.0
 &inputp
"""
OXYGEN = """ &input
        zed=8.0, lsd=1, dft='PBE'
 /
4
1S  1  0  2.0  1
2P  2  1  4.0  1
3D  3  2 -1.0  1
1S  1  0  2.0  2
"""
LEVEL = "     1 0     1S 1( 2.00){:15.4f}{:15.4f}{:15.4f}\n"
ENERGY = "     {:6}{:14.6f} Ry,{:15.6f} Ha,{:15.6f} eV\n"
WAVE = "{:20.12f}{:20.12f}\n"
HEADING = "     dft =LDA   lsd =0 sic =0 latt =0  beta=0.20 tr2=1.0E-14\n"
PUBLISHED = """     Program LD1       v.3.2cvs starts ...
     Computing logarithmic derivative in   2.40773

     -------------------- Compute C6 from polarizability with TFvW approx.----------

     Static polarizability:    0.44332 (in angstrom^3)   --->   2.99169  (in e^2a0^3)

     -------------------- End of C6 calculation --------------------

     -------------------- Compute C6 from polarizability.----------

 Vpot-Vnew  7.803076953025910E-008
  1  1  0  1   2.00000**********    0
     Static polarizability:    0.48143 (in angstrom^3)   --->   3.24887  (in e^2a0^3)
"""
REVISED = """
     ---------- Compute C6 from polarizability with TFvW approx.----------

     Static polarizability:    0.44332 (in A^3) --->   2.99169  (in e^2a0^3)

     -------------------- End of C6 calculation --------------------

     -------------------- Compute C6 from polarizability.----------

 Vpot-Vnew  7.803076953025910E-008
  1  1  0  1   2.00000**********    0
     Static polarizability:    0.48143 (in angstrom^3)   --->   3.24887  (in e^2a0^3)
"""
TABLE = """                   u          alpha(angstrong)       alpha(a.u.)

                   0.0000     4.433222E-01           2.991687E+00
"""


def observation(level=-1.0, energy=-2.0, wave=0.5, error="6.7E-15", steps=44, heading=HEADING, status=0):
    """A run with one level, two energies and one value of its wavefunction."""
    stdout = (heading + LEVEL.format(level, level / 2, 13.6 * level)
              + f"     final scf error:  {error} reached in {steps:3} iterations\n"
              + "".join(ENERGY.format(name, energy, energy / 2, 13.6 * energy) for name in ("Etot =", "Ekin =")))
    return dict(exit=status, files={"stdout": stdout, "ld1.wfc": WAVE.format(1.25, wave)})


def first_failure(left, right):
    row = phonon_text.compare_runs(["ar"], [left], [right], ld1.judge)
    return row["results"][0]["first_difference"].get("field")


def reference_options():
    """Inspect the callbacks registered by the ld1 driver."""
    with patch.object(pw_reference, "compare_programs") as harness:
        ld1.main()
    options = harness.call_args.kwargs
    return options, {item.label: item for item in options["diagnostics"]}


class Inputs(unittest.TestCase):
    def test_settings_are_replaced_or_added_in_the_first_namelist(self):
        text = ld1.variant(MAGNESIUM, dict(rel=1, dft="PBE", vdw=True, lsmall=False, xmin=-7))
        self.assertIn("xmin=-7, dx=0.0200,", text)
        self.assertIn("rel=1\n  dft='PBE',\n  vdw=.true.,\n  lsmall=.false.,\n /\n4\n", text)
        self.assertEqual(ld1.settings(text), dict(zed=12, xmin=-7, dx=0.02, rmax=80, rel=1, dft="PBE", vdw=True,
                                                  lsmall=False))
        self.assertIn("lsd=1, isic=0, rel=2,\n        config='1s2',", ld1.variant(ARGON, dict(rel=2, isic=0, config="1s2")))
        self.assertEqual(ld1.settings(" &input deld=0.02d0 /\n /\n"), dict(deld=0.02))
        with self.assertRaises(ValueError):
            ld1.variant(" &input\n lsd=1, lsd=0\n /\n", dict(lsd=0))

    def test_shells_come_from_the_configuration_or_from_the_lines(self):
        visible = dict.fromkeys(("1s", "2s", "2p", "3s", "3p"), False)
        self.assertEqual(ld1.shells("[Ne] 3s2 3p6", ""), visible)
        self.assertEqual(ld1.shells("[Ne]3s1.5 3p3 3p3 3d-1", ""), visible | {"3d": True})
        self.assertEqual(ld1.shells("1s2 2s0", ""), {"1s": False, "2s": False})
        self.assertEqual(len(ld1.shells("[Rn] 7s2 6d1 5f3", "")), 18)
        self.assertEqual(ld1.shells("", OXYGEN), {"1s": False, "2p": False, "3d": True})

    def test_the_grid_has_the_published_number_of_points(self):
        for zed, rmax, xmin, dx, vdw, points in (
            (18, 100, -6, 0.008, False, 1687), (29, 100, -6, 0.008, False, 1747), (6, 40, -6, 0.008, False, 1437),
            (12, 80, -6, 0.02, False, 645), (2, 100, -7, 0.008, False, 1539), (10, 100, -7, 0.0125, True, 1113),
            (36, 100, -7, 0.0125, True, 1217),
        ):
            text = f" &input\n zed={zed}, rmax={rmax}, xmin={xmin}, dx={dx}, rel=0, config='1s1'\n /\n"
            case = ld1.example("")
            self.assertEqual(ld1.counts(case, ld1.variant(text, dict(vdw=vdw)))["potential"], points)

    def test_the_number_of_values_follows_from_the_input(self):
        def counted(text, case=ld1.example(""), **changes):
            return {field: count for field, count in ld1.counts(case, ld1.variant(text, changes)).items() if count}

        # Five shells with three s and two p states for each spin.
        argon = dict(levels=3 * 10, scf_error=1, energies=3 * 11, averages=2 * (9 + 3 + 6 + 1), waves=1687 * 10,
                     potential=1687 * 2, grid=1687 * 4)
        self.assertEqual(counted(ARGON), argon)
        self.assertEqual(counted(ARGON, max_out_wfc=2, file_charge="charge.dat", nld=3),
                         argon | dict(waves=1687 * 4, charge=1687 * 2, grid=1687 * 5, derivatives=201 * 3 * 2))
        self.assertEqual(counted(ARGON, isic=0, write_coulomb=True),
                         argon | dict(energies=16, waves=1687 * 20, charge=1687, grid=1687 * 6))
        # The energies with exchange and correlation are not defined here.
        self.assertEqual(counted(ARGON, dft="PBE")["energies"], 3 * 5)
        self.assertEqual(counted(ARGON, isic=0, dft="BLYP")["energies"], 3 * 3)
        self.assertEqual(counted(ARGON, isic=0, dft="OEP")["levels"], 3 * (10 + 2))
        # The 2p shell of magnesium has two levels and an average.
        magnesium = dict(levels=3 * (5 + 4), scf_error=1, energies=3 * 5, averages=9 + 3 + 3 + 3, waves=645 * 5,
                         potential=645, grid=645 * 2)
        self.assertEqual(counted(MAGNESIUM), magnesium)
        self.assertEqual(counted(MAGNESIUM, lsmall=True, verbosity="high"),
                         magnesium | dict(waves=645 * 10, grid=645 * 3, norms=3 * 6))
        # A hidden state is only in the files.
        self.assertEqual(counted(OXYGEN)["levels"], 3 * 2 * 2)
        self.assertEqual(counted(OXYGEN)["averages"], 2 * (3 + 3))
        self.assertEqual(counted(OXYGEN)["waves"], counted(OXYGEN)["potential"] * 3)
        # First-order terms: two for an s and three for a p state, then one and two levels.
        levels = counted(ARGON, lsd=0, isic=0, relpert=True, verbosity="high")["levels"]
        self.assertEqual(levels, 3 * (5 + 3 * 2 + 2 * 3 + 3 + 2 * 2))
        self.assertEqual(counted(ARGON, lsd=0, isic=0, relpert=True)["levels"], 3 * (5 + 3 + 2 * 2))
        self.assertNotIn("energies", counted(ARGON, lsd=0, isic=0, noscf=True))
        found = counted(ARGON, lsd=0, isic=0, vdw=True)
        self.assertEqual((found["c6"], found["c6_levels"]), (6 + 2 * 231, 5))
        # An error before the results leaves none of them.
        self.assertEqual(counted(ARGON, ld1.stops("")), {})
        self.assertEqual(counted(ARGON, ld1.stops("")._replace(late=True), nld=2, write_coulomb=True), argon)


class TextComparison(unittest.TestCase):
    def test_direct_comparison_includes_the_dft_frequency_table(self):
        name = "freq-pol-dft.dat"
        table = TABLE + (TABLE.splitlines()[-1] + "\n") * 230
        original = {"stdout": "", name: table}
        changed = original | {name: table.replace("2.991687", "2.999999")}
        for direct in (False, True):
            check = oracle.Tally({})
            ld1.judge(check, "c6", original, changed, direct_c6=direct)
            self.assertEqual(check.failed, direct)
            self.assertEqual(check.counts.get("c6", 0), 462 if direct else 0)
        incomplete = original | {name: TABLE}
        check = oracle.Tally({})
        ld1.judge(check, "c6", incomplete, incomplete, direct_c6=True)
        self.assertEqual(check.first_difference["field"], name)

    def test_lines_and_files_select_the_rules(self):
        levels = "-70.1435       -35.0717      -954.3505"
        for name, tag, line, kind in (
            ("stdout", "", "     1 Ry =  13.60569193 eV, c = 137.03599966", "exact"),
            ("stdout", "", f"     2 1     2P 1( 6.00)       {levels}", ["exact", "levels"]),
            ("stdout", "", f"     2 1 0.5 2P 1( 2.00)       {levels}", ["exact", "exact", "levels"]),
            ("stdout", "", f"     2 1 1.5 2P 1              {levels}", ["exact", "levels"]),
            ("stdout", "", f"                  -E_vel       {levels}", "levels"),
            ("stdout", "", f"        spin 1   shift :       {levels}", "levels"),
            ("stdout", "", "     final scf error:  6.7E-15 reached in  44 iterations", "scf_error"),
            ("stdout", "", ENERGY.format("Eh   =", 1, 2, 3), "energies"),
            ("stdout", "", "     Total magnetization:    2.00 Bohr mag. ", "exact"),
            ("stdout", "", "     s(1S/1S) =  1.000000  <r> =   0.0861  <r2> =    0.0099  r(max) =   0.0565",
             ["averages", "averages", "averages", "exact"]),
            ("stdout", "", "     LC norm =  0.99900000 + SC norm =  0.00100000 =  1.00000000", "norms"),
            ("stdout", "", "  1  1  0  1   2.00000 -60.46947    0", ["exact", "c6_levels"]),
            ("stdout", "", "     C6 coefficient in units [e2*a0**5]    7.727553", "c6"),
            ("ld1.wfc.up", "", WAVE.format(1, 2), ("grid", "waves")),
            ("ld1.dlog", "", "  -3.00000   1.00000", ("exact", "derivatives")),
            ("vx.pot.dw", "", "  1.0  2.0", ("grid", "potential")),
            ("charge.dat", "", "  1.0  2.0", ("grid", "charge")),
            ("freq-pol.dat", "", "  1.0  2.0", ("exact", "c6")),
            ("H.UPF", "PP_INPUTFILE", "   zed=1.0", "exact"),
            ("H.UPF", "PP_HEADER", "  <PP_HEADER z_valence", ["exact", "energies", "exact"]),
            ("H.UPF", "PP_R", '  <PP_R type="real"', "exact"),
            ("H.UPF", "PP_R", "  1.0E-03  2.0E-03", "grid"),
            ("H.UPF", "PP_CHI.1", "  1.0E-03  2.0E-03", "waves"),
            ("H.UPF", "PP_RHOATOM", "  1.0E-03  2.0E-03", "charge"),
        ):
            self.assertEqual(ld1.kind(name, tag, line), kind, line)

    def test_the_last_rule_of_a_list_holds_for_all_other_numbers(self):
        check = oracle.Tally({})
        rules = dict(first=phonon_text.same, others=phonon_text.nearby(lambda value: abs(value) / 10))
        for kind in (["first", "others"], ("first", "others")):
            phonon_text.compare_lines(check, "table", "1.0 2.0 3.0\n", "1.0 2.2 2.6\n", lambda *_, k=kind: k, rules)
        self.assertEqual(check.counts, dict(lines=2, text=4, first=2, others=4))
        self.assertFalse(check.failed)
        phonon_text.compare_lines(check, "table", "1.0 2.0\n", "1.1 2.0\n", lambda *_: ["first", "others"], rules)
        self.assertEqual(check.first_difference["field"], "first")

    def test_every_rule_ends_at_its_limit(self):
        for rules, field, value, limit in (
            (ld1.RULES, "levels", "-100", "1.2e-8"),
            (ld1.RULES, "energies", "-1000", "2.0e-7"),
            (ld1.RULES, "waves", "1", "1.0e-8"),
            (ld1.RULES, "averages", "1000", "1.0e-8"),
            (ld1.RULES, "norms", "10", "1.1e-8"),
            (ld1.RULES, "grid", "100", "1.0e-13"),
            (ld1.RULES, "charge", "0.01", "1.0e-8"),
            (ld1.RULES, "charge", "10", "1.0e-7"),
            (ld1.RULES, "charge", "0", "1.0e-60"),
            (ld1.RULES, "derivatives", "3", "1.0e-7"),
            (ld1.RULES, "c6", "-50", "5.0e-4"),
            (ld1.RULES, "c6_levels", "-50", "1.0e-6"),
            (ld1.RULES, "potential", "1", "0"),
            (ld1.RULES, "exact", "1", "0"),
            (ld1.OPTIMIZED_RULES, "levels", "-100", "2.0e-7"),
            (ld1.OPTIMIZED_RULES, "energies", "-1000", "1.0e-5"),
            (ld1.OPTIMIZED_RULES, "potential", "-1", "1.0e-6"),
            (ld1.OPTIMIZED_RULES, "waves", "1", "1.0e-8"),
        ):
            value, limit = Decimal(value), Decimal(limit)
            for sign in (-1, 1):
                for change, passed in ((limit, True), (limit * Decimal("1.01") or Decimal("1e-20"), False)):
                    numbers = (phonon_text.Printed(x, Decimal(0)) for x in (value, value + sign * change))
                    self.assertIs(rules[field](*numbers), passed, (field, value, change))

    def test_the_roots_of_mean_squares_are_compared(self):
        for rules, left, right, passed in (
            (ld1.RULES, "6.4E-15", "8.2E-15", True),
            (ld1.RULES, "6.4E-15", "8.3E-15", False),
            (ld1.RULES, "0.0E+00", "9.9E-17", True),
            (ld1.RULES, "0.0E+00", "1.1E-16", False),
            (ld1.OPTIMIZED_RULES, "6.4E-15", "1.2E-14", True),
            (ld1.OPTIMIZED_RULES, "6.4E-15", "1.3E-14", False),
        ):
            for pair in ((left, right), (right, left)):
                self.assertIs(rules["scf_error"](*map(phonon_text.Printed.read, pair)), passed, pair)

    def test_undefined_numbers_and_dates_are_replaced(self):
        energies = "".join(ENERGY.format(name, -1, 2, 3) for name in ("Etot =", "Encl =", "tot-Exc="))
        text = ld1.comparable("stdout", energies, True)
        self.assertEqual(text, f"     Etot = undefined\n{ENERGY.format('Encl =', -1, 2, 3)}     tot-Exc= undefined\n")
        self.assertEqual(ld1.comparable("stdout", energies, False), energies)
        self.assertEqual(ld1.comparable("stdout", " Vpot-Vnew  7.803076953025910E-008\n", False), " Vpot-Vnew undefined\n")
        for value in ("NaN", "-Infinity", "1.00E+012"):
            line = f" Vpot-Vnew {value}\n"
            self.assertEqual(ld1.comparable("stdout", line, False), line)
            self.assertEqual(ld1.comparable("stdout", line, False, direct_c6=True), " Vpot-Vnew undefined\n")
        self.assertEqual(ld1.comparable("stdout", " Vpot-Vnew extra\n", False), " Vpot-Vnew extra\n")
        self.assertEqual(ld1.comparable("stdout", "  1  1  0  1   2.00000**********    0\n", False),
                         "  1  1  0  1   2.00000 too large    0\n")
        header = 'Generation date:  1Jan2027\n date=" 1Jan2027"\n'
        self.assertEqual(ld1.comparable("H.UPF", header, False), 'Generation date: date\n date="date"\n')
        self.assertEqual(ld1.comparable("freq-pol-dft.dat", TABLE, False).split()[-3:],
                         ["0.0000", "polarizable", "polarizable"])
        for name in ("freq-pol.dat", "vx.pot"):
            self.assertEqual(ld1.comparable(name, TABLE + header, True), TABLE + header)

    def test_every_kind_of_difference_fails(self):
        # Close values on both sides of a boundary between two printed numbers.
        below, above = (observation(level=-1.00005 + change, energy=-2.0000005 + change) for change in (-1e-9, 1e-9))
        self.assertNotEqual(below, above)
        self.assertIsNone(first_failure(below, above))
        failed = partial(first_failure, observation())
        self.assertIsNone(failed(observation(wave=0.5 + 9.0e-9, error="6.8E-15")))
        self.assertEqual(failed(observation(level=-1.0002)), "levels")
        self.assertEqual(failed(observation(energy=-2.000002)), "energies")
        self.assertEqual(failed(observation(wave=0.5 + 2.0e-8)), "waves")
        self.assertEqual(failed(observation(error="9.9E-15")), "scf_error")
        self.assertEqual(failed(observation(steps=43)), "text")
        self.assertEqual(failed(observation(status=1)), "exit")
        other = observation()
        other["files"]["vx.pot"] = ""
        self.assertEqual(failed(other), "files")
        other = observation()
        other["files"]["stdout"] += "\n"
        self.assertEqual(failed(other), "lines")

    def test_the_functional_selects_the_rules(self):
        plain, optimized = HEADING, HEADING.replace("LDA", "OEP")
        for heading, field in ((plain, "waves"), (optimized, None)):
            left, right = (observation(heading=heading) for _ in range(2))
            left["files"]["vx.pot"], right["files"]["vx.pot"] = "  1.0  0.5000000\n", "  1.0  0.5000009\n"
            self.assertEqual(first_failure(left, right), None if heading == optimized else "potential")
        # The energies of a gradient correction with two spins are undefined, the kinetic energy is not.
        gradient = HEADING.replace("LDA   lsd =0", "PBE   lsd =1")
        for heading, old, field in ((gradient, "Etot", None), (gradient, "Ekin", "energies"), (plain, "Etot", "energies")):
            left, right = (observation(heading=heading) for _ in range(2))
            text = right["files"]["stdout"]
            right["files"]["stdout"] = text.replace(ENERGY.format(old + " =", -2, -1, -27.2),
                                                    ENERGY.format(old + " =", -3, -1, -27.2))
            self.assertNotEqual(text, right["files"]["stdout"])
            self.assertEqual(first_failure(left, right), field)


class InputSelection(unittest.TestCase):
    def setUp(self):
        self.cases = dict.fromkeys(("mg", "ar", "h"))
        self.report = dict(reference_commit="qe", oracle_driver_sha256="ld1")
        self.args = SimpleNamespace(input_case=None, failed_from=None, report=None)

    def select(self):
        return pw_reference.select_inputs(self.cases, self.args, self.report)

    def test_named_selection_keeps_order_and_rejects_unknown_or_duplicate_inputs(self):
        self.assertIs(self.select(), self.cases)
        self.assertNotIn("input_selection", self.report)
        self.args.input_case = ["h", "mg"]
        self.assertEqual(list(self.select()), ["mg", "h"])
        for names in (["typo"], ["ar", "ar"]):
            self.args.input_case = names
            with self.assertRaises(ValueError):
                self.select()

    def test_retry_uses_each_failed_input_once_and_ignores_diagnostics(self):
        def row(flag, *names):
            return dict(failures=list(names), failed_cases=len(names),
                        fortran_flags=[flag], rust_profile="release",
                        results=[dict(case=n, failed=n in names) for n in self.cases])

        first, second = row("-O0", "h"), row("-O3", "ar", "h")
        previous = dict(self.report, inputs=self.cases, cases=3, comparisons=[first, second],
                        reference_variants={"extra": {"comparisons": [row("-O3", "mg")]}})
        with tempfile.TemporaryDirectory() as folder:
            path = self.args.failed_from = Path(folder) / "previous.json"
            path.write_text(json.dumps(previous))
            self.assertEqual(list(self.select()), ["ar", "h"])
            self.assertEqual(self.report["previous_report_sha256"], oracle.sha(path.read_bytes()))
            self.args.report = path
            with self.assertRaisesRegex(ValueError, "preserve"):
                self.select()
            self.args.report = None
            for change in (dict(oracle_driver_sha256="other"), dict(reference_commit="other"),
                           dict(comparisons=[row("-O0"), row("-O3")]), dict(comparisons=[first]),
                           dict(comparisons=[first, first]), dict(requested_profiles=["debug", "release"]),
                           dict(comparisons=[first, second | dict(failures=[])]),
                           dict(comparisons=[first, second | dict(results=[])]), dict(cases=2)):
                path.write_text(json.dumps(previous | change))
                with self.assertRaises(ValueError):
                    self.select()


class Runs(unittest.TestCase):
    SCRIPT = ("import pathlib, sys\n"
              "text = pathlib.Path(sys.argv[2]).read_text() if sys.argv[1:] else sys.stdin.read()\n"
              "pathlib.Path('vx.pot').write_text(text.upper())\n")

    def run_program(self, name, reference, files, script, **options):
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder) / "work"
            work.mkdir()
            for filename, data in files.items():
                (work / filename).write_bytes(data)
            program = Path(folder) / ("ld1.x" if reference else "ld1")
            program.write_text(f"#!{sys.executable}\n{self.SCRIPT}{script}")
            program.chmod(0o700)
            return ld1.execute(name, program.with_name("other.x") if reference else program,
                               reference, work, files, None, **options)

    def test_a_run_reads_its_file_or_the_standard_input(self):
        files = {"ld1.in": b"&input /\n"}
        for name, arguments in (("ar", ["-in", "ld1.in"]), ("mg_stdin", [])):
            with self.subTest(name):
                found = self.run_program(name, False, files, "print(sys.argv[1:])\n")
                self.assertEqual(found, dict(exit=0, files={"stdout": f"{arguments}\n", "vx.pot": "&INPUT /\n"}))

    def test_the_published_results_complete_the_original(self):
        files = {"ld1.in": b"with c6\n", ld1.WITHOUT_C6: b"without c6\n", "ne.out": PUBLISHED.encode(),
                 "ne.freq-pol.dat": TABLE.encode()}
        table = TABLE.replace("angstrong", "angstrom")
        script = f"print({phonon_text.HEADER!r} + 'Reading ' + sys.argv[2])\n"
        found = self.run_program("c6_ne_noc", True, files, script)
        self.assertEqual(found, dict(exit=0, files={
            "stdout": "Reading ld1.in\n" + REVISED, "vx.pot": "WITHOUT C6\n", "freq-pol.dat": table,
            "freq-pol-dft.dat": table}))
        _, variants = reference_options()
        changed = dict(found, files=found["files"] | {"freq-pol.dat": table.replace("2.991687", "2.999999")})
        row = variants["pinned"].compare(["c6_ne_noc"], [found], [changed])
        self.assertEqual(row["failures"], ["c6_ne_noc"])
        self.assertEqual(row["results"][0]["first_difference"]["field"], "c6")
        direct = self.run_program("c6_ne_noc", True, files, script, direct_c6=True)
        self.assertEqual(direct, dict(exit=0, files={"stdout": "Reading ld1.in\n", "vx.pot": "WITH C6\n"}))
        found = self.run_program("c6_ne_noc", False, files, "print('Reading ' + sys.argv[2])\n")
        self.assertEqual(found, dict(exit=0, files={"stdout": "Reading ld1.in\n", "vx.pot": "WITH C6\n"}))

    def test_pinned_link_keeps_the_original_c6_object_and_sources(self):
        options, variants = reference_options()
        self.assertIs(variants["pinned"].execute, options["execute"])
        self.assertIs(variants["pinned"].compare, options["compare"])
        objects = ["ld1.o", "c6_tfvw.o", "scf.o", "lschps.o", "-lopenblas"]

        def run(command, cwd, input_text=None, env=None):
            if command[0] == "make":
                return SimpleNamespace(stdout=" ".join(objects))
            output = cwd / command[-1]
            output.write_bytes(output.name.encode())
            commands[output.name] = command[1:-2]

        for label, variant in variants.items():
            commands = {}
            modified = label == "atomic"
            with (self.subTest(label), tempfile.TemporaryDirectory() as folder,
                  patch.object(oracle, "pinned_blob", return_value=b"makefile"),
                  patch.object(oracle, "pinned_blobs", return_value=nullcontext(str.encode)),
                  patch.object(oracle, "run", run),
                  patch.object(ld1, "return_derivative", return_value="modified") as repair):
                root = Path(folder)
                obj = root / "atomic/src"
                obj.mkdir(parents=True)
                (obj / "Makefile").write_bytes(b"makefile")
                report = dict(source_sha256={})
                exe, build = variant.build("fc", None, root, {}, "O3", report, root / "bin/pw.x",
                                           dict(ld1=oracle.sha(b"original")))
                work = exe.parent
                self.assertEqual(commands["original"], objects)
                self.assertEqual(repair.called, modified)
                self.assertEqual(build["source_modified"], modified)
                self.assertEqual("modified_c6_sha256" in build, modified)
                self.assertEqual("atomic/src/c6_tfvw.f90" in report["source_sha256"], modified)
                for source in report["source_sha256"]:
                    self.assertEqual((work / Path(source).name).read_bytes(), source.encode())
                replaced = ["c6_tfvw.o", "lschps.o"] if modified else ["lschps.o"]
                self.assertEqual(build["replaced_objects"], replaced)
                self.assertEqual([name for name in commands if name.endswith(".o")], replaced)
                self.assertEqual(build["lschps_flags"], ["-fno-tree-vectorize"])
                self.assertEqual(commands["lschps.o"][-3:], ["-fno-tree-vectorize", "-c", work / "lschps.f90"])
                flags = ["-O3", *oracle.FP_FLAGS, "-cpp", "-ffree-line-length-none"]
                self.assertEqual(build["configure"], flags[1:])
                self.assertEqual(build["pinned_linear_algebra"], ld1.PINNED_LINEAR_ALGEBRA)
                algebra = [work / Path(source).name for source in ld1.PINNED_LINEAR_ALGEBRA]
                linked = [str(work / name) if name in replaced else name for name in objects]
                self.assertEqual(commands["ld1.x"], [*flags, *algebra, *linked])

    def test_diagnostics_reuse_rust_and_keep_independent_verdicts(self):
        original = Path("original/pw.x"), dict(configure=[], ld1="original")
        for mode in ("off", "original", "pinned", "atomic", "unavailable"):
            args = SimpleNamespace(diagnose=mode != "off", profiles=("debug", "release"), report=None,
                                   input_case=["ar"], failed_from=None)
            report = dict(comparison_tools_sha256={}, expected_values={"ar": dict(levels=3, waves=1)})
            rust = {}

            def build(compiler, source, root, env, opt, extra, exe, record, *, direct_c6=False):
                self.assertEqual((exe, record), original)
                if mode == "unavailable" and not direct_c6:
                    raise ValueError("missing objects")
                label = "atomic" if direct_c6 else "pinned"
                return Path(label) / "ld1.x", dict(configure=[], ld1=label)

            def observe(program, label, *args, **kwargs):
                if label:
                    return observation(steps=45) if program.parent.name == mode else observation()
                self.assertNotIn(program, rust)
                rust[program] = observation()
                return rust[program]

            with (patch.object(oracle, "prepare", return_value=(args, None, None, {})),
                  patch.object(oracle, "metadata", return_value=report),
                  patch.object(oracle, "pinned_blob", return_value=b"source"),
                  patch.object(oracle, "build_programs", side_effect=lambda repo, profile, names, env: {names[0]: profile}),
                  patch.object(oracle, "compare_profile", wraps=oracle.compare_profile) as compare,
                  patch.object(pw_reference, "prepared", return_value=original),
                  patch.object(ld1, "input_files", return_value={"ar": {"ld1.in": b"input"}}),
                  patch.object(ld1, "atomic_reference", build),
                  patch.object(phonon_text, "observe", observe),
                  patch.object(oracle, "write_report", return_value=1)):
                ld1.main()
            self.assertEqual(list(rust), list(args.profiles))
            for call in compare.call_args_list:
                _, profile, _, _, _, actual, _ = call.args
                self.assertIs(actual[0], rust[profile])
            self.assertEqual("reference_variants" in report, args.diagnose)
            variants = report.get("reference_variants", {})
            self.assertEqual(set(variants), {"pinned", "atomic"} if args.diagnose else set())
            for label, variant in {"original": report, **variants}.items():
                missing = mode == "unavailable" and label == "pinned"
                if label != "original":
                    self.assertFalse(variant["required"])
                    self.assertEqual(variant["complete"], not missing)
                    self.assertEqual("error" in variant, missing)
                self.assertEqual(variant["passed"], not missing and mode != label)
                if not missing:
                    self.assertEqual([row["failed_cases"] for row in variant["comparisons"]], [int(mode == label)] * 4)


class Coverage(unittest.TestCase):
    def test_only_the_modified_reference_requires_both_c6_tables(self):
        _, variants = reference_options()
        ordinary = dict(expected_values={"a": {"c6": 468}, "b": {"c6": 0}},
                        inputs={"a": {ld1.WITHOUT_C6: "hash"}, "b": {}})
        selected = dict.fromkeys(ordinary["inputs"])
        pinned, atomic = {}, {}
        with patch.object(ld1, "coverage", return_value=False) as check:
            self.assertFalse(variants["pinned"].coverage(pinned, ordinary, selected))
            check.assert_called_once_with(pinned, selected)
            self.assertFalse(variants["atomic"].coverage(atomic, ordinary, selected))
            check.assert_called_with(atomic, selected)
        self.assertEqual(pinned["expected_values"], ordinary["expected_values"])
        self.assertEqual(atomic["expected_values"], {"a": {"c6": 930, "freq-pol.dat": 1, "freq-pol-dft.dat": 1},
                                                     "b": {"c6": 0}})
        self.assertEqual(ordinary["expected_values"]["a"]["c6"], 468)

    def test_derivative_change_requires_both_unique_statements(self):
        use = "use xc_lib, only : xclib_set_threshold, xclib_dft_is\n"
        free = "   deallocate( rho_d, dvxc_d )\n"
        changed = ld1.return_derivative(use + free)
        self.assertIn("xclib_dft_is, dmxc\n", changed)
        self.assertIn("dvxc(:) = dvxc_d(:,1,1)\n" + free, changed)
        for text in (use, free, use + free * 2, use * 2 + free):
            with self.assertRaisesRegex(ValueError, "unexpected dvxc_dn"):
                ld1.return_derivative(text)

    def test_every_case_needs_all_its_values_from_the_reference_program(self):
        values = {name: {} if case.exit else dict(levels=3, waves=9) for name, case in ld1.CASES.items()}

        def evidence():
            results = [dict(case=name, exit=case.exit, files=["stdout"], measurements=dict(lines=1, text=9, **values[name]))
                       for name, case in ld1.CASES.items()]
            return dict(cases=len(ld1.CASES), expected_values={name: dict(fields) for name, fields in values.items()},
                        reference_builds={opt: dict(ld1="a") for opt in ("O0", "O3")}, comparisons=[dict(results=results)])

        def first(report):
            return report["comparisons"][0]["results"][0]

        self.assertTrue(ld1.coverage(evidence()))
        for change in (
            lambda report: report["reference_builds"].pop("O3"),
            lambda report: report["reference_builds"]["O0"].pop("ld1"),
            lambda report: report["expected_values"].pop("ar"),
            lambda report: report["comparisons"][0]["results"].pop(),
            lambda report: first(report)["measurements"].update(waves=8),
            lambda report: first(report)["measurements"].pop("levels"),
            lambda report: first(report)["measurements"].update(lines=0),
            lambda report: first(report).update(exit=1),
        ):
            report = evidence()
            change(report)
            self.assertFalse(ld1.coverage(report))

    def test_the_cases_use_every_relevant_option(self):
        changed = {name for case in ld1.CASES.values() for name in case.changes}
        self.assertLessEqual({"lsd", "isic", "latt", "relpert", "noscf", "write_coulomb", "file_charge", "verbosity",
                              "lsmall", "rel_dist", "rytoev_fact", "cau_fact", "max_out_wfc"}, changed)
        self.assertEqual(len(ld1.CASES), 71)
        self.assertEqual(sum(case.exit for case in ld1.CASES.values()), 19)


if __name__ == "__main__":
    oracle.cli(unittest.main, "ld1 comparison")
