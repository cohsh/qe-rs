"""Reject missing, malformed and numerically different output of the converters of pseudopotentials."""

from decimal import Decimal
from itertools import pairwise
import math
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

import oracle
import phonon_text
import validate_upfconv as converters


CASES = converters.CASES


def integral(radii, function):
    """The trapezoidal rule."""
    return sum((b - a) * (function(a) + function(b)) / 2 for a, b in pairwise(radii))


class Inputs(unittest.TestCase):
    def test_a_line_of_a_table_has_at_most_four_numbers(self):
        self.assertEqual(converters.listed([1, 2, 3, 4, -0.5]), "1.00000000000E+00 2.00000000000E+00 "
                         "3.00000000000E+00 4.00000000000E+00\n-5.00000000000E-01\n")
        self.assertEqual(converters.rows([1, 2], [0, 4]),
                         "1.00000000000E+00 0.00000000000E+00\n2.00000000000E+00 4.00000000000E+00\n")
        with self.assertRaises(ValueError):
            converters.rows([1, 2], [0])

    def test_the_grids_have_an_odd_number_of_points(self):
        self.assertEqual({z: converters.mesh(z) for z in (1, 3, 6)}, {1: 929, 3: 1017, 6: 1073})
        for radii in (converters.RADII, converters.NEEDS):
            self.assertEqual(len(radii) % 2, 1)
            # A longer grid would be cut in front of the integral of the potential.
            self.assertLess(radii[-1], 10)
        self.assertEqual(converters.NEEDS[0], 0)

    def test_the_integrals_of_the_projectors_are_larger_than_a_tenth(self):
        def charge(r):
            return (2 * r * math.exp(-r)) ** 2

        def tables(r):
            (upper,), (local,) = converters.potentials([r], unit=2)
            return charge(r) * (upper - local)

        for radii in (converters.RADII, converters.NEEDS):
            self.assertGreater(integral(radii, tables), 0.1)
        def gaussians(r):
            """The difference between the two lines of the case cpmd_car."""
            return charge(r) * (6 + r * r) * math.exp(-(r / 0.7) ** 2)

        self.assertGreater(integral(converters.RADII, gaussians), 0.1)

    def test_names_are_in_the_columns_that_the_readers_take(self):
        self.assertEqual(converters.casino([1.0]).splitlines()[0][37:], b"H")
        labels = [line[13:15] for line in converters.orbitals([1.0], "2P", "1S", "2P").splitlines()
                  if line.startswith(b"Orbital")]
        self.assertEqual(labels, [b"1S", b"2P"])

    def test_a_file_of_cpmd_has_only_the_sections_with_a_text(self):
        lines = CASES["cpmd_car"].files["H.cpmd"].splitlines()
        self.assertEqual([line for line in lines if line.startswith(b"&")],
                         [b"&ATOM", b"&END", b"&INFO", b"&END", b"&POTENTIAL", b"&END", b"&WAVEFUNCTION", b"&END"])

    def test_a_table_of_fhi_has_numbered_lines(self):
        lines = CASES["fhi"].files["H.fhi"].decode().splitlines()
        tables = lines[lines.index("1.0 2") + 11:]
        self.assertEqual(len(tables), 2 * (1 + converters.POINTS))
        for table in (tables[:len(tables) // 2], tables[len(tables) // 2:]):
            self.assertEqual(table[0], "185 1.051271096376024")
            self.assertEqual([line.split()[0] for line in table[1:]], [str(1 + i) for i in range(converters.POINTS)])
            self.assertEqual({len(line.split()) for line in table[1:]}, {4})

    def test_an_output_has_the_name_of_the_input_before_its_ending(self):
        for name, stem in (("As.pbe-n-kjpaw_psl.0.2.upf", "As.pbe-n-kjpaw_psl.0.2"), ("H.psml", "H"),
                           ("RhUSPBEnlcc.RRKJ3.UPF", "RhUSPBEnlcc.RRKJ3"), ("H_US.van", "H_US.van")):
            self.assertEqual(converters.stem(name), stem)
        self.assertEqual(CASES["c_plot"].outputs, ("C-vofr.dat", "C-vofq.dat", "C-betar-1.dat", "C-betar-2.dat",
                                                   "C-betaq-1.dat", "C-betaq-2.dat"))
        self.assertEqual(CASES["psml_chain"].outputs, ("H.xml", "H.xml.UPF2"))

    def test_every_sample_is_read_once_from_the_sources(self):
        report = dict(source_sha256={})
        with patch.object(oracle, "pinned_blob", lambda source, path: f"{source}/{path}".encode()):
            files = converters.input_files("qe", report)
        self.assertEqual(files["c"], {"C.UPF": b"qe/pseudo/C.UPF"})
        self.assertEqual(files["pb_pb"], {"pb_s.UPF": b"qe/pseudo/pb_s.UPF"})
        self.assertEqual(files["numerical"], {"H.numerical": converters.NUMERICAL})
        self.assertEqual(files["help"], {})
        self.assertEqual(list(files), list(CASES))
        self.assertEqual(set(report["source_sha256"]),
                         {data for case in CASES.values() for data in case.files.values() if isinstance(data, str)})


def observation(radius=0.5, charge="0.25", potential=-1.0, core="2.500000000000000E-05", *,
                text="Simple functions", status=0):
    """A run of hgh2qe.x with one number of each kind in its UPF data."""
    data = dict(PP_R=f"{radius:.15E}", PP_LOCAL=f"{potential:.15E}", PP_NLCC=core, PP_DIJ="4.000000000000000E+00")
    stdout = f"{text}\n" + "".join(f"  <{tag}>\n  {value}\n  </{tag}>\n" for tag, value in data.items())
    return dict(exit=status, files={"stdout": stdout, "stderr": "", "fort.25": f"  {radius:.15E} {charge}\n"})


def first_failure(name, *sides):
    row = phonon_text.compare_runs([name], *([side] for side in sides), converters.judge)
    return row["results"][0]["first_difference"].get("field")


class Comparison(unittest.TestCase):
    def test_fixed_width_overflow_is_text_and_must_stay_in_the_same_column(self):
        def table(first, second):
            return dict(exit=0, files={"x.wfc": f"{first:12}{second:12}\n"})

        overflow = "*" * 12
        sample = table("    1.000000", overflow)
        self.assertIsNone(first_failure("ni_rrkj_tables", sample, sample))
        self.assertEqual(first_failure("ni_rrkj_tables", sample, table(overflow, "    1.000000")), "overflow")
        self.assertEqual(first_failure("ni_rrkj_tables", sample, table("    1.000000", "    0.000000")), "overflow")
        with self.assertRaisesRegex(ValueError, "undefined numbers"):
            first_failure("ni_rrkj_tables", table("         NaN", overflow), sample)

    def test_elements_names_and_messages_select_the_rules(self):
        number = "  1.000000000000000E+00"
        for case, name, tag, line, kind in (
            ("c", "C.UPF2", "PP_MESH", '  <PP_MESH mesh="461" dx="0.0125"', "grid"),
            ("c", "C.UPF2", "PP_R", number, "exact"),
            ("ni_rrkj", "NiUSPBE.RRKJ3.xml", "pp_rab", number, "grid"),
            ("ni_rrkj", "NiUSPBE.RRKJ3.xml", "pp_chi.1", number, "exact"),
            ("hgh", "stdout", "PP_BETA.2", number, "gaussians"),
            ("hgh", "stdout", "PP_HEADER", '  <PP_HEADER z_valence="1.0"', "exact"),
            ("hgh", "fort.25", "", number, ["grid", "exact"]),
            ("c_plot", "C-betar-1.dat", "", number, "exact"),
            ("c_plot", "C-betaq-1.dat", "", number, ["exact", "transforms"]),
            ("c_plot", "stdout", "", "v(0) = 12.5", "transforms"),
            ("h_rrkj_plot", "HUSPBE.RRKJ3-vofr.dat", "", number, ["grid", "exact", "grid"]),
            ("cpmd_core", "stdout", "", " amesh = log (amesh) = 0.05", "grid"),
        ):
            self.assertEqual(converters.kind(CASES[case].rules, name, tag, line), kind, (case, name, line))

    def test_the_allowances_are_those_of_the_description(self):
        for field, value, limit in (
            ("grid", "-20", "2.0e-13"), ("grid", "0", "0"), ("potentials", "-20", "1.0e-13"),
            ("transforms", "1000", "1.0e-10"), ("gaussians", "500", "1.0e-9"), ("gaussians", "0", "1.0e-317"),
            ("exact", "1", "0"),
        ):
            left, limit = Decimal(value), Decimal(limit)
            for distance in (limit, limit * 2 or Decimal("1.0e-20")):
                accepted = {converters.RULES[field](*(phonon_text.Printed(x, Decimal(0)) for x in (left, right)))
                            for right in (left - distance, left + distance)}
                self.assertEqual(accepted, {distance == limit}, (field, value, distance))

    def test_every_kind_of_difference_fails(self):
        def failed(*args, **changes):
            return first_failure("hgh_core", observation(), observation(*args, **changes))

        self.assertIsNone(failed(0.5 + 4.0e-15, potential=-1 - 9.0e-14, core="2.500000000004000E-05"))
        self.assertEqual(failed(0.5 + 6.0e-15), "grid")
        self.assertEqual(failed(potential=-1 - 1.2e-13), "potentials")
        self.assertEqual(failed(core="2.500000000006000E-05"), "gaussians")
        self.assertEqual(failed(charge="0.26"), "exact")
        self.assertEqual(failed(text="Simple function"), "text")
        self.assertEqual(failed(text="Simple\nfunctions"), "lines")
        self.assertEqual(failed(status=1), "exit")
        other = observation()
        other["files"]["fort.2"] = ""
        self.assertEqual(first_failure("hgh_core", observation(), other), "files")

    def test_exponents_without_a_letter_belong_to_their_numbers(self):
        def failed(*cores):
            return first_failure("hgh_core", *(observation(core=core) for core in cores))

        self.assertIsNone(failed("4.940656458412465-324", "9.881312916824931-324"))
        self.assertEqual(failed("4.940656458412465-324", "4.940656458412465-316"), "gaussians")
        self.assertIsNone(failed("1.000000000000000-105", "1.000000000001900-105"))
        self.assertEqual(failed("1.000000000000000-105", "1.000000000002100-105"), "gaussians")
        self.assertEqual(converters.comparable("C.UPF2", " 1.000000000000000E-05 -1.000000000000000E+00\n", 0),
                         " 1.000000000000000E-05 -1.000000000000000E+00\n")

    def test_dates_compiler_notes_and_runtime_errors_are_left_out(self):
        header = '    Generation date: 20270101\n  <PP_HEADER generated="x" date="20270101" l_max="1"\n'
        self.assertEqual(converters.comparable("NewPseudo.UPF", header, 0),
                         '    Generation date: day\n  <PP_HEADER generated="x" date="day" l_max="1"\n')
        self.assertEqual(converters.comparable("C.UPF2", header, 0), header)
        note = "Note: The following floating-point exceptions are signalling: IEEE_UNDERFLOW_FLAG IEEE_DENORMAL\n"
        self.assertEqual(converters.comparable("stderr", note + "STOP 1\n", 1), "STOP 1\n")
        self.assertEqual(converters.comparable("stdout", note, 2), note)
        for text in ("At line 1 of file a.f90\n", "another message\n"):
            self.assertEqual(converters.comparable("stderr", text, 2), "runtime error")


class Runs(unittest.TestCase):
    def observe(self, name, *statuses):
        """Run a case with programs that write one file, and return its calls and observations."""
        calls, remaining = [], iter(statuses)

        def run(command, work, text, *, env, check):
            program, *args = command
            calls.append((program.name, *args, text))
            (work / f"{len(calls)}.dat").write_text("data\n")
            return CompletedProcess(command, next(remaining), f"call {len(calls)}\n", f"note {len(calls)}\n")

        with tempfile.TemporaryDirectory() as folder, patch.object(oracle, "run", run):
            found = converters.execute(name, Path("bin/upfconv"), True, Path(folder), {}, None)
        return calls, found

    def test_a_second_call_follows_the_first_one(self):
        first, second = ("upfconv", "-x", "Mg.pz-n-vbc.UPF", ""), ("upfconv", "-u", "Mg.pz-n-vbc.xml", "")
        self.assertEqual(self.observe("mg_chain", 0, 0), ([first, second], dict(exit=0, files={
            "stdout": "call 1\ncall 2\n", "stderr": "note 1\nnote 2\n", "1.dat": "data\n", "2.dat": "data\n"})))
        self.assertEqual(self.observe("mg_chain", 2), ([first], dict(exit=2, files={
            "stdout": "call 1\n", "stderr": "note 1\n", "1.dat": "data\n"})))

    def test_the_other_programs_read_the_standard_input(self):
        for name, *call in (
            ("c_c", "virtual_v2", "C.UPF\nC_3.98148.UPF\n1.5\n0.5\n"),
            ("casino_absent", "casino2upf", "&inputpp /\n1\nh.awfn\n"),
            ("casino_states", "casino2upf", "&inputpp pp_data='h.pp', upf_file='h.UPF', tn_grid=.false., xmin=0.0, "
                                            "dx=0.05 /\n2\nh1.awfn h2.awfn\nh1.awfn h2.awfn\n"),
            ("gth", "hgh2qe", ""),
            ("fhi", "cpmd-fhi-probe", "H.fhi", "1 1\n1s 1.0\n2p 0.0\n"),
        ):
            self.assertEqual(self.observe(name, 0)[0], [tuple(call)])

    def compile_selection(self, selected, *, diagnostic=False):
        units, programs = [], {}

        def stage(source, work, names, report):
            return [Path(name).name for name in names]

        def run(command, work, *, env):
            units.append(command)

        def link(compiler, work, files, env, options, executable):
            programs[executable.name] = files
            executable.write_text(executable.name)

        with (tempfile.TemporaryDirectory() as folder, patch.object(oracle, "stage_sources", stage),
              patch.object(oracle, "run", run), patch.object(oracle, "compile_program", link)):
            targets = converters.programs_for(selected)
            args = ("fc", "qe", Path(folder), {}, "O3", {})
            if diagnostic:
                exe, record = converters.compiler_reference(*args, Path(targets[0]), dict.fromkeys(targets, "digest"))
            else:
                exe, record = converters.reference(*args, programs=targets)
            self.assertEqual(exe, Path(folder) / "O3" / targets[0])
            probe = exe.parent / "cpmd_fhi_probe.f90"
            self.assertEqual(probe.is_file(), "cpmd-fhi-probe" in targets)
            if probe.exists():
                self.assertEqual(probe.read_text(), converters.DRIVER)
        return units, programs, record

    def test_diagnostic_keeps_all_inputs_and_only_changes_the_two_program_flags(self):
        selected = {name: CASES[name] for name in ("casino", "gth", "fhi")}
        before, programs, record = self.compile_selection(selected)
        after, rebuilt, variant = self.compile_selection(selected, diagnostic=True)
        self.assertEqual(programs, rebuilt)
        self.assertEqual(record["configure"], variant["configure"])
        changes = {b[-1]: b for a, b in zip(before, after, strict=True) if a != b}
        self.assertEqual(set(changes), {"casino2upf.f90", "hgh2qe.f90"})
        for filename, command in changes.items():
            self.assertEqual(command[:2], ["fc", "-O3"])
            self.assertEqual(command[-2:], ["-c", filename])
            for option in variant["file_options"][filename]:
                self.assertIn(option, command)
        self.assertIn("-finit-derived", changes["casino2upf.f90"])
        self.assertIn("-finit-integer=0", changes["casino2upf.f90"])
        self.assertIn("-fno-frontend-optimize", changes["hgh2qe.f90"])
        self.assertIn("-finit-integer=4", changes["hgh2qe.f90"])
        self.assertEqual(self.compile_selection(selected), (before, programs, record))
        with self.assertRaisesRegex(ValueError, "no selected converter"):
            self.compile_selection({"mg_chain": CASES["mg_chain"]}, diagnostic=True)

    def test_focused_build_skips_unused_programs_and_sources(self):
        units, programs, record = self.compile_selection({"hgh": CASES["hgh"]})
        self.assertEqual([command[-1] for command in units], ["hgh2qe.f90"])
        self.assertEqual(programs, {"hgh2qe": ["hgh2qe.o", "-lopenblas"]})
        self.assertEqual(list(record["file_options"]), ["hgh2qe.f90"])
        _, programs, _ = self.compile_selection({name: CASES[name] for name in ("mg_chain", "fhi")})
        self.assertEqual(list(programs), ["upfconv", "cpmd-fhi-probe"])

    def test_every_program_is_linked_with_all_modules(self):
        units, programs, record = self.compile_selection(CASES)
        names = oracle.PROBES["upfconv"]
        mains = ["upfconv", "virtual_v2", "casino2upf", "hgh2qe", "cpmd_fhi_probe"]
        self.assertEqual([command[-1] for command in units], [f"{name}.f90" for name in (*converters.MODULES, *mains)])
        self.assertEqual(len(set(converters.MODULES)), len(converters.MODULES))
        self.assertEqual({command[:2] for command in map(tuple, units)}, {("fc", "-O3")})
        for option, filename in (("-finit-integer=4", "hgh2qe.f90"), ("-fcheck=no-bounds", "read_cpmd.f90")):
            self.assertEqual([command[-1] for command in units if option in command], [filename])
        modules = [f"{name}.o" for name in converters.MODULES]
        self.assertEqual(programs, {name: [*modules, f"{main}.o", "-lopenblas"]
                                    for name, main in zip(names, mains, strict=True)})
        self.assertEqual({name: record[name] for name in names}, {name: oracle.sha(name.encode()) for name in names})


class Coverage(unittest.TestCase):
    def evidence(self):
        results = []
        for name, case in CASES.items():
            files = sorted(("stdout", "stderr", *case.outputs))
            results.append(dict(case=name, exit=case.exit, files=files,
                                measurements=dict(lines=len(files), text=9, exact=5, **case.counts)))
        builds = {opt: dict.fromkeys(oracle.PROBES["upfconv"], "digest") for opt in ("O0", "O3")}
        return dict(cases=len(CASES), reference_builds=builds, comparisons=[dict(results=results)])

    def test_every_program_file_and_number_is_required(self):
        self.assertTrue(converters.coverage(self.evidence()))
        last = list(CASES).index("c_plot")
        for change in (
            lambda report, item: report["reference_builds"].pop("O0"),
            lambda report, item: report["reference_builds"]["O3"].pop("hgh2qe"),
            lambda report, item: report["comparisons"][0]["results"].remove(item),
            lambda report, item: item["files"].__setitem__(0, "C.dat"),
            lambda report, item: item["measurements"].update(transforms=24001),
            lambda report, item: item["measurements"].update(grid=1),
            lambda report, item: item["measurements"].update(lines=7),
            lambda report, item: item.update(exit=1),
        ):
            report = self.evidence()
            change(report, report["comparisons"][0]["results"][last])
            self.assertFalse(converters.coverage(report))

    def test_selected_inputs_require_the_full_chain_and_counts(self):
        selected = {"mg_chain": CASES["mg_chain"]}
        report = self.evidence()
        report["cases"] = 1
        row = report["comparisons"][0]
        row["results"] = [item for item in row["results"] if item["case"] in selected]
        self.assertFalse(converters.coverage(report))
        self.assertTrue(converters.coverage(report, selected))
        row["results"][0]["measurements"]["grid"] -= 1
        self.assertFalse(converters.coverage(report, selected))

    def test_the_cases_use_every_program_and_option(self):
        steps = [step for case in CASES.values() for step in case.steps]
        self.assertEqual({step.program for step in steps}, set(oracle.PROBES["upfconv"]))
        self.assertLessEqual({(), ("-h",)}, {step.args for step in steps})
        self.assertLessEqual(set(converters.ENDINGS), {step.args[0] for step in steps if len(step.args) == 2})
        self.assertEqual(len(CASES), 72)
        self.assertEqual([name for name, case in CASES.items() if case.exit == 2], ["virtual_ultrasoft"])
        self.assertEqual(sum(case.exit == 1 for case in CASES.values()), 4)
        # Every allowance has numbers.
        self.assertEqual({field for case in CASES.values() for field in case.counts}, set(converters.NOISE))


if __name__ == "__main__":
    oracle.cli(unittest.main, "converter comparison")
