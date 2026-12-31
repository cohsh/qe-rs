"""Accept equivalent and reject missing, malformed and numerically different output of matdyn.x."""

from fractions import Fraction
from functools import partial
from itertools import islice
import cmath
import math
from pathlib import Path, PurePosixPath
import tempfile
import unittest
from unittest import mock

import oracle
import phonon_modes
import phonon_text
from test_dynmat import fixed, frame, mode_lines, modes, replaced
import validate_matdyn as matdyn
import validate_q2r as q2r


UNITS = dict(amu_ry=900.0, ry_to_thz=3000.0)
CMM1 = UNITS["ry_to_thz"] / float(phonon_modes.THZ)
WIDTHS = matdyn.WIDTHS[:2]
# Two atoms with all files of a list of q points, and one atom with the linewidths and with the
# spectra for two broadenings.
SAMPLES = dict(
    modes=matdyn.Case("", (), "x.fc", (1.0, 3.0), "fildyn='m', asr='crystal', fleig='x.eig', fldyn='x.dyn'",
                      nq=2, tensors=1, written=36),
    widths=matdyn.Case("", WIDTHS, "x.frc", (4.0,), "la2F=.true.", nq=2),
    spectrum=matdyn.Case("", WIDTHS, "x.frc", (4.0,), "la2F=.true., dos=.true.", nq=2, rows=12),
)
# The squared frequencies at both q points in 1/cm^2. The first two modes of each atom are a pair.
SQUARES = dict(
    modes=[[-3.0e-9, 1.0e-10, 2.0e-9, 4.0e4, 4.0e4, 6.25e4], [6.4e3, 6.4e3, 2.25e4, 4.84e4, 4.84e4, 6.76e4]],
    widths=[[1.0e4, 1.0e4, 4.0e4], [9.0e3, 9.0e3, 1.0e5]],
)
SQUARES["spectrum"] = SQUARES["widths"]
POINTS = [[0.0, 0.0, 0.0], [0.5, 0.25, 0.0]]
GAMMA = [[3.0e-6, 1.0e-6, 0.0], [1.0e-6, 2.0e-6, 0.0], [0.0, 0.0, 5.0e-6]]  # linewidths in Ry
CONSTANTS = [0.21 / (n + 1) for n in range(36)]
NORM = " Norm of the difference between old and new effective charges:    0.00000000000000000000"
STRESS = " Huang before:    1   1   1   2,   residual stress:   0.0000000000000000"
# The first three lines are messages of q2r.x.
MESSAGES = [" q=   0.50000000  0.25000000  0.00000000", 6 * " " + q2r.SUCCESS, " " + NORM, NORM, STRESS]


def basis(name, mixing=0.5, tilt=0.7, phase=0.0):
    """Eigenvectors at both q points. `mixing` rotates each pair, `tilt` also moves the other modes."""
    point = frame(mixing, tilt)
    if len(SAMPLES[name].masses) == 2:
        point = modes(frame(mixing, 1.1), point)
    return [point, [[cmath.rect(1.0, phase * nu) * x for x in vector] for nu, vector in enumerate(point)]]


def free(value):
    """A number in the list-directed form of gfortran without the blanks around it."""
    if value and abs(value) < 0.1:
        mantissa, exponent = f"{value:.16E}".split("E-")
        return f"{mantissa}E-{int(exponent):03}"
    whole = len(str(int(abs(value)))) if abs(value) >= 1.0 or not value else 0
    return f"{value:.{17 - whole}f}"


def for_plotband(values, *weight):
    lines = [f" &plot nbnd={len(values[0]):4}, nks={len(values):4} /"]
    for q, row in zip(POINTS, values):
        lines += [10 * " " + fixed([*q, *weight], 10, 6), fixed(row, 10, 4)]
    return lines


def matrix_lines(q, squares, vectors, tensors):
    """A matrix with these eigenvalues and eigenvectors, which does not depend on the basis of a pair."""
    atoms = range(len(squares) // 3)
    lines = ["", "     Dynamical  Matrix in cartesian axes", "", "     q = ( " + fixed(q, 14, 9) + " ) ", ""]
    for na in atoms:
        for nb in atoms:
            lines.append(f"{na + 1:5}{nb + 1:5}")
            for i in range(3 * na, 3 * na + 3):
                row = [sum(1.0e-6 * w2 * e[i] * complex(e[j]).conjugate() for w2, e in zip(squares, vectors))
                       for j in range(3 * nb, 3 * nb + 3)]
                lines.append("".join(f"{x.real:12.8f} {x.imag:12.8f}   " for x in row))
    if tensors:
        tensor = [fixed([13.5 * (i == j) for j in range(3)], 24, 12) for i in range(3)]
        lines += ["", "     Dielectric Tensor:", "", *tensor, "", "     Effective Charges E-U: Z_{alpha}{s,beta}", ""]
        for na in atoms:
            lines += [f"     atom # {na + 1:4}", *tensor]
    return lines


def spectrum_lines(case, frequencies, offset):
    """The density of states and an Eliashberg function on energies that `offset` moves."""
    def density(energy):
        return 0.02 + 0.01 * math.sin(energy / 100.0)

    every = [x for row in frequencies for x in row]
    low = min(0.0, *every)
    step = (max(every) - low) / (case.rows - 1)
    energies = [low + offset + n * step for n in range(case.rows)]
    states = [" # Frequency[cm^-1] DOS PDOS",
              *(f"{e:18.10E}{density(e):18.10E}{density(e):12.4E}" for e in energies)]
    coupling, table = 0.0, []
    for e in energies:
        parts = [n * density(e + step / 2) for n in (1, 2, 3)]
        coupling += 2.0 * sum(parts) / (e + step / 2) * step
        table.append("   " + "".join(f"{x:16.6E}" for x in ((e + step / 2) / CMM1, sum(parts), *parts)))
    function = ["", " # Eliashberg function a2F (per both spin)", "", *table,
                f"  lambda =  {free(coupling)}         Delta =   {free(step / CMM1)}"]
    averages = ["", *(f" Broadening {0.005:8.4f} lambda {coupling:12.4f} dos(Ef){1.3392:8.4f} omega_ln [K]{301.2:12.4f}"
                      for _ in range(case.sigmas))]
    return states, function, averages


def output(name, squares, vectors, offset=0.0):
    """The observation of a run with these squared frequencies and eigenvectors at each q point."""
    case = SAMPLES[name]
    frequencies = [[math.copysign(math.sqrt(abs(x)), x) for x in row] for row in squares]
    roots = [math.sqrt(mass) for mass in case.masses for _ in range(3)]
    moves = [[[x / root for x, root in zip(vector, roots)] for vector in point] for point in vectors]

    def listing(vectors):
        return [line for q, row, point in zip(POINTS, frequencies, vectors)
                for line in mode_lines(" q = " + fixed(q, 12, 4), row, point)]

    files = {
        "stdout": [],
        "matdyn.freq": for_plotband(frequencies, 0.5),
        "matdyn.freq.gp": [f"{path:10.6f}   " + fixed(row, 10, 4) for path, row in zip((0.0, 0.559017), frequencies)],
        "matdyn.modes": listing([[[x / math.hypot(*map(abs, move)) for x in move] for move in point]
                                 for point in moves]),
    }
    if name == "modes":
        files["stdout"] = MESSAGES
        files["x.eig"] = listing(vectors)
        files["x.dyn"] = [line for n, point in enumerate(zip(POINTS, squares, vectors))
                          for line in matrix_lines(*point, n == 0)]
        files["x.fc"] = [f"   1   1   1  {value:18.11E}" for value in CONSTANTS]
        return dict(exit=0, files={key: "\n".join([*text, ""]) for key, text in files.items()})
    scale = math.sqrt(UNITS["amu_ry"])
    files["dyna2F"] = []
    for n, point in enumerate(moves, 1):
        files["dyna2F"].append(f"{n:12}")
        for row in zip(*point):
            pairs = (f"({free(complex(x).real / scale)},{free(complex(x).imag / scale)})" for x in row)
            files["dyna2F"].append("".join(f"{pair:>54}" for pair in pairs))
    if name == "spectrum":
        files["matdyn.dos"], function, files["lambda"] = spectrum_lines(case, frequencies, offset)
        files |= {"a2F.dos1": function, "a2F.dos2": function}
    else:
        widths = [[sum((complex(e[i]).conjugate() * GAMMA[i][j] * e[j]).real for i in range(3) for j in range(3))
                   for e in point] for point in vectors]
        for key, factor, form in (("gam.lines", UNITS["ry_to_thz"], (8, 4)), ("stdout", 1.0, (12, 9))):
            files[key] = ["", " Gamma lines for all modes ", ""]
            for _ in range(case.sigmas):
                files[key].append(f" Broadening {0.005:8.4f}")
                for n, row in enumerate(widths, 1):
                    files[key] += [f"   {n:5}", fixed([factor * x for x in row], *form)]
        table = for_plotband([[1000.0 * UNITS["ry_to_thz"] * x for x in row] for row in widths])
        files |= {"elph.gamma.1": table, "elph.gamma.2": table}
    return dict(exit=0, files={key: "\n".join([*text, ""]) for key, text in files.items()})


def run(name, squares=None, offset=0.0, **options):
    return output(name, squares or SQUARES[name], basis(name, **options), offset)


def compare(name, left, right):
    """Return the kind of the first difference and the number of values of each kind."""
    result = phonon_text.compare_runs([name], [left], [right], partial(matdyn.judge, units=UNITS))
    return result["results"][0]["first_difference"].get("field"), result["results"][0]["measurements"]


def disturbed(text):
    """Yield each number of a text and the text with this number moved by many units of its last digit."""
    for found in phonon_text.NUMBER.finditer(text):
        number = phonon_text.Printed.read(found[1])
        mantissa, _, exponent = found[1].partition("E")
        form = f"{len(found[0])}.{len(mantissa.partition('.')[2])}{'E' if exponent else 'f'}"
        if number.unit:
            value = float(number.value + 1000 * number.unit)
            yield found[1], text[:found.start()] + f"{value:{form}}" + text[found.end():]


class Sampled(unittest.TestCase):
    def setUp(self):
        samples = mock.patch.dict(matdyn.CASES, SAMPLES)
        samples.start()
        self.addCleanup(samples.stop)


class Comparison(Sampled):
    def test_every_basis_of_a_pair_is_accepted_with_all_values(self):
        for name in SAMPLES:
            with self.subTest(name):
                left, right = run(name), run(name, mixing=2.0, phase=0.4)
                self.assertNotEqual(left, right)
                field, counts = compare(name, left, right)
                self.assertIsNone(field)
                expected = matdyn.expected_counts(SAMPLES[name])
                self.assertEqual({key: counts.get(key, 0) for key in expected}, expected)

    def test_soft_modes_may_change_their_sign(self):
        first, second = SQUARES["modes"]
        for soft, field in (([-2.0e-9, 0.0, 3.0e-9], None), ([-2.0e-9, 0.0, 3.0e-8], "w2")):
            right = run("modes", [[*soft, *first[3:]], second], mixing=-1.0)
            self.assertEqual(compare("modes", run("modes"), right)[0], field)
        # The error is larger if each program wrote the force constants of a grid.
        with mock.patch.dict(matdyn.CASES, modes=SAMPLES["modes"]._replace(noise=matdyn.ROUNDED)):
            self.assertIsNone(compare("modes", run("modes"), right)[0])

    def test_the_order_of_the_modes_is_free_but_common(self):
        order = [1, 5, 0, 3, 4, 2]
        squares, vectors = ([[point[nu] for nu in order] for point in both]
                            for both in (SQUARES["modes"], basis("modes")))
        left = output("modes", squares, vectors)
        self.assertIsNone(compare("modes", left, output("modes", squares, vectors))[0])
        self.assertEqual(compare("modes", left, run("modes"))[0], "w2")
        # The lists of the modes give two of them each other's displacements.
        broken = output("modes", squares, [[point[0], point[5], *point[2:5], point[1]] for point in vectors])
        broken["files"]["x.dyn"] = left["files"]["x.dyn"]
        self.assertEqual(compare("modes", left, broken)[0], "vectors")

    def test_other_modes_are_rejected(self):
        first, second = SQUARES["modes"]
        for name, field, right in (
            ("modes", "w2", run("modes", [first, [*second[:5], 6.76e4 + 1.0e-2]])),
            # The matrix has fewer digits than these displacements.
            ("modes", "file_matrices", run("modes", tilt=0.701)),
            ("widths", "vectors", run("widths", tilt=0.7001)),
            ("spectrum", "vectors", run("spectrum", tilt=0.7001)),
        ):
            self.assertEqual(compare(name, run(name), right)[0], field)

    def test_every_printed_number_is_compared(self):
        checked = set()
        for name, stride in (("modes", 7), ("widths", 2), ("spectrum", 3)):
            left = run(name)
            for key, text in left["files"].items():
                # The other numbers of these files have more digits than their rules allow for.
                if key in ("dyna2F", "x.fc") or name == "modes" and key == "stdout":
                    continue
                for number, other in islice(disturbed(text), None, None, stride):
                    if len(number) < 18:
                        with self.subTest(name, file=key, number=number):
                            right = left | dict(files=left["files"] | {key: other})
                            checked.add(compare(name, left, right)[0])
        self.assertEqual(checked, {"w2", "path", "vectors", "lengths", "file_matrices", "file_tensors",
                                   "file_geometry", "linewidths", "energies", "densities", "averages"})

    def test_each_quantity_has_its_own_limit(self):
        constant, zero = f"{CONSTANTS[0]:18.11E}", "0." + 20 * "0"
        for name, key, old, new, field in (
            ("modes", "stdout", " q=   0.50000000", " q=   0.50000001", "exact"),
            ("modes", "stdout", " " + NORM, " " + NORM.replace(zero, "0.00000000000000900000"), None),
            ("modes", "stdout", " " + NORM, " " + NORM.replace(zero, "0.00000000000001100000"), "charges"),
            ("modes", "stdout", q2r.SUCCESS, q2r.WARNING + "1.500000E-12", None),
            ("modes", "stdout", q2r.SUCCESS, q2r.WARNING + "3.000000E-12", "imaginary"),
            ("modes", "stdout", "stress:   0.0000000000000000", "stress:   0.0000000000009000", None),
            ("modes", "stdout", "stress:   0.0000000000000000", "stress:   0.0000000000011000", "norms"),
            ("modes", "x.fc", constant, f"{CONSTANTS[0] + 1.0e-12:18.11E}", None),
            ("modes", "x.fc", constant, f"{CONSTANTS[0] + 2.0e-12:18.11E}", "force_constants"),
            ("modes", "x.dyn", "13.500000000000", "13.500000000001", None),
            ("modes", "x.dyn", "13.500000000000", "13.500000000002", "file_tensors"),
            ("modes", "matdyn.freq", "  0.500000  0.250000", "  0.500001  0.250000", None),
            ("modes", "matdyn.freq", "  0.500000  0.250000", "  0.500002  0.250000", "file_geometry"),
            ("modes", "matdyn.freq.gp", "0.559017", "0.559018", None),
            ("modes", "matdyn.freq.gp", "0.559017", "0.559019", "path"),
            ("widths", "stdout", "0.000005000", "0.000005001", None),
            ("widths", "stdout", "0.000005000", "0.000005002", "linewidths"),
            ("spectrum", "lambda", "301.2000", "301.2001", None),
            ("spectrum", "lambda", "301.2000", "301.2002", "averages"),
        ):
            left = run(name, tilt=0.0)
            with self.subTest(file=key, new=new):
                self.assertEqual(compare(name, left, replaced(left, key, old, new))[0], field)

    def test_displacements_for_the_linewidths_have_the_length_of_eigenvectors(self):
        left = run("widths")
        found = matdyn.PAIR.search(left["files"]["dyna2F"])
        for factor, field in ((1.0 + 1.0e-15, None), (1.0 + 1.0e-6, "lengths"), (-1.0, "vectors")):
            pair = f"({free(factor * float(found[1]))},{found[2]})"
            right = replaced(left, "dyna2F", found[0], f"{pair:>{len(found[0])}}")
            self.assertEqual(compare("widths", left, right)[0], field)
        # Both programs could use another unit of mass.
        with mock.patch.dict(UNITS, amu_ry=901.0):
            self.assertEqual(compare("widths", left, left)[0], "lengths")

    def test_text_files_and_the_exit_status_are_exact(self):
        rap = {"matdyn.freq.rap": " &plot_rap nbnd_rap=   6, nks_rap=   1 /\n            0.500000  0.250000  0.000000"
                                  "     F\n         3         4         1         3         4         1\n"}
        left = run("modes")
        left["files"] |= rap
        self.assertIsNone(compare("modes", left, left)[0])
        for field, right in (
            ("text", replaced(left, "matdyn.freq.rap", "         4", "         3")),
            ("text", replaced(left, "matdyn.freq.rap", "     F", "     T")),
            ("text", replaced(left, "x.dyn", "    1    2", "    2    1")),
            ("text", replaced(left, "matdyn.freq.gp", "  0.559017", " 0.5590170")),
            ("lines", replaced(left, "matdyn.modes", " q = ", "\n q = ")),
            ("files", run("modes")),
            ("exit", left | dict(exit=1)),
        ):
            self.assertEqual(compare("modes", left, right)[0], field)
        self.assertEqual(compare("widths", run("widths"), replaced(run("widths"), "dyna2F", " (", "("))[0], "text")

    def test_an_incomplete_or_undefined_reference_is_not_accepted(self):
        short = output("modes", SQUARES["modes"][:1], basis("modes")[:1])
        broken = replaced(run("spectrum"), "matdyn.dos", f"{0.0:18.10E}", 15 * " " + "NaN")
        for name, left in (("modes", short), ("spectrum", broken)):
            with self.assertRaises(ValueError):
                compare(name, left, left)


class Spectra(Sampled):
    """The rules for the densities of states with hard and with soft modes."""

    def test_the_change_of_a_frequency_follows_from_its_square(self):
        error = Fraction(1, 10**8)
        self.assertAlmostEqual(matdyn.largest_shift([Fraction(-100), Fraction(400)], error), 1.0e-9, delta=1.0e-20)
        for square in ("1e-8", "-1e-9", "0"):
            self.assertEqual(matdyn.largest_shift([Fraction(square), Fraction(400)], error), math.sqrt(2.0e-8))

    def test_soft_modes_move_all_energies(self):
        hard = SQUARES["spectrum"]
        soft, moved = ([[square, *hard[0][1:]], hard[1]] for square in (-1.0e-10, -8.0e-9))
        left = run("spectrum", soft)
        right = run("spectrum", moved)
        self.assertNotEqual(left["files"]["matdyn.dos"], right["files"]["matdyn.dos"])
        self.assertNotEqual(left["files"]["a2F.dos1"], right["files"]["a2F.dos1"])
        self.assertIsNone(compare("spectrum", left, right)[0])
        # The limit is 1.4e-4 with soft modes and 1.1e-10 without them.
        for squares, offset, field in ((soft, 1.3e-4, None), (soft, 1.6e-4, "energies"), (hard, 1.0e-6, "energies")):
            left, right = run("spectrum", squares), run("spectrum", squares, offset)
            self.assertEqual(compare("spectrum", left, right)[0], field)

    def test_the_slope_limits_the_densities(self):
        def table(*densities):
            return [[phonon_text.Printed.read(f"{x:.4E}") for x in (10.0 * n, y, 0.5)]
                    for n, y in enumerate(densities)]

        def failed(row, value, shift=0.1):
            densities = [1.0, 1.0, 1.0, 1.0, 3.0, 3.0]
            other = [*densities[:row], value, *densities[row + 1:]]
            check = oracle.Tally({})
            matdyn.compare_density(check, table(*densities), table(*other), shift)
            return check.first_difference.get("field")

        # The slope 0.2 between the fourth and the fifth row allows for 0.02 in all rows that are at
        # most two rows away from both.
        self.assertEqual([failed(row, 1.02) for row in range(4)], ["densities", "densities", None, None])
        self.assertEqual([failed(row, 1.0202) for row in range(4)], 4 * ["densities"])
        self.assertIsNone(failed(0, 1.0001))
        self.assertEqual(failed(2, 1.02, shift=0.05), "densities")

    def test_the_coupling_constant_has_the_error_of_its_sum(self):
        hard = SQUARES["spectrum"]
        soft = [[-1.0e-10, *hard[0][1:]], hard[1]]
        for squares, change, field in ((hard, 1.0e-13, None), (hard, 1.0e-8, "coupling"),
                                       (soft, 1.0e-8, None), (soft, 1.0e-3, "coupling")):
            left = run("spectrum", squares)
            last = left["files"]["a2F.dos1"].splitlines()[-1]
            for old in (last.split()[2], last.split()[-1]):
                right = replaced(left, "a2F.dos1", old, free(float(old) * (1.0 + change)))
                with self.subTest(old=old, change=change):
                    self.assertEqual(compare("spectrum", left, right)[0], field)


class Readers(unittest.TestCase):
    def test_a_table_is_separated_from_its_text(self):
        text = " # DOS\n  0.5000  1.2E-03 -2.500\n   4.5 [K]\n     7\n\n  lambda =  0.25   Delta =   1.0E-05\n"
        found, table = matdyn.read_table(text)
        self.assertEqual([[str(number.value) for number in row] for row in table],
                         [["0.5000", "0.0012", "-2.500"], ["0.25", "0.000010"]])
        lines = found.split("\n")
        self.assertEqual((lines[0], *lines[2:5]), (" # DOS", "   4.5 [K]", "     7", ""))
        self.assertNotIn("0.5000", found)
        # An undefined number leaves its row in the text, where a reference is refused.
        self.assertEqual(matdyn.read_table("  0.5  NaN\n"), ("  0.5  NaN\n", []))

    def test_the_rows_of_the_displacements_are_directions(self):
        rows = ["           1", *("".join(f"({nu}.{i},0.{i})" for nu in (1, 2, 3)) for i in (1, 2, 3))]
        text, vectors = matdyn.read_displacements("\n".join(rows), 3)
        self.assertEqual([[str(x.value) for x in vector[::2]] for vector in vectors],
                         [[f"{nu}.{i}" for i in (1, 2, 3)] for nu in (1, 2, 3)])
        self.assertEqual([str(x.value) for x in vectors[0][1::2]], ["0.1", "0.2", "0.3"])
        self.assertEqual(text.split("\n")[1], "(9)(18)(27)")
        with self.assertRaises(ValueError):
            matdyn.read_displacements("\n".join([*rows[:3], "(1.0,2.0)"]), 3)

    def test_each_line_has_a_rule(self):
        for name, tag, line, field in (
            ("stdout", "", "          xq=  0.5000  0.0000  0.0000", "file_geometry"),
            ("stdout", "", STRESS, "norms"),
            ("stdout", "", " Norm of the difference between old and new force-constants:   0.10", "norms"),
            ("stdout", "", "  Norm of the difference between old and new effective charges:  0.10", "charges"),
            ("stdout", "", "  q=   0.50000000  0.50000000  0.50000000", "exact"),
            ("alas.dyn", "Dynamical  Matrix", "  0.22440594  0.00000000", "file_matrices"),
            ("alas.dyn", "Dynamical  Matrix", "     q = (    0.500000000 ) ", "file_geometry"),
            ("alas.dyn", "Effective Charges", "          2.558192938042", "file_tensors"),
            ("alas.444.fc.matdyn", "", "   1   1   1   2.24440593487E-01", "force_constants"),
            ("alas.444.fc.matdyn", "", "  2    2  2 10.5000000", "exact"),
            ("alas.444.fc.matdyn.xml", "IFC", " 2.244405934874809E-001", "force_constants"),
            ("alas.tau", "", "    0.250000    0.250000    0.250000  2", "file_geometry"),
            ("lambda", "", " Broadening   0.0050 lambda       0.2189", "averages"),
        ):
            self.assertEqual(matdyn.kind(name, tag, line), field, line)
            self.assertIn(field, matdyn.RULES)


class Runs(unittest.TestCase):
    def test_the_number_of_points_follows_from_the_input(self):
        for name, case in matdyn.CASES.items():
            if case.exit or case.rows:
                continue
            count, *lines = case.cards.removeprefix(matdyn.GRID).splitlines()
            self.assertEqual(int(count), len(lines), name)
            path = "q_in_band_form=.true." in case.settings
            steps = [int(line.split()[3]) for line in lines[:-1]] if path else [1] * (len(lines) - 1)
            self.assertEqual(case.nq, sum(steps) + 1, name)
            zeros = sum(set(line.split()[:3]) <= {"0", "0.0"} for line in lines)
            self.assertEqual(case.tensors, zeros * ("fldyn" in case.files), name)

    def test_the_input_names_the_output_files(self):
        self.assertEqual(matdyn.CASES["alas"].files, dict(flfrq="alas.freq", flvec="matdyn.modes"))
        self.assertEqual(matdyn.CASES["diamond"].files, dict(flvec="diam.modes"))
        self.assertEqual(matdyn.CASES["al_spectrum"].files,
                         dict(flfrq="Al444.freq", flvec="matdyn.modes", fldos="phonon.dos"))

    def test_the_program_receives_the_public_files(self):
        def pinned(source, report, folder, names):
            return {PurePosixPath(name).name: b"<Root>\n<DIELECTRIC_PROPERTIES>\n</Root>\n" for name in names}

        units = {}
        with (mock.patch.object(phonon_text, "pinned", pinned),
              mock.patch.object(matdyn, "constants", lambda source, report: UNITS)):
            samples = matdyn.input_files("source", {}, units)
        self.assertEqual((units, list(samples)), (UNITS, list(matdyn.CASES)))
        for name, files in samples.items():
            case = matdyn.CASES[name]
            self.assertEqual(case.flfrc in files, "fildyn=" not in case.settings and name != "missing_file", name)
            self.assertEqual(f"flfrc='{case.flfrc}'" in files[matdyn.INPUT].decode(), name != "missing_namelist", name)
        self.assertIn(b'<DIELECTRIC_PROPERTIES epsil="true" zstar="true">\n', samples["alas_xml"]["alas.444.fc.xml"])
        self.assertIn(b"<DIELECTRIC_PROPERTIES>\n", samples["alas_xml_broadened"]["alas.444.fc.xml"])
        self.assertEqual(sum(name.startswith("a2Fmatdyn.") for name in samples["al_spectrum"]), 10)

    def test_a_run_finds_the_linewidths_in_their_folder(self):
        calls = []

        def observe(program, label, work, env, command, *, args=()):
            folder = work / "elph_dir"
            calls.append((str(program), label, command, args, sorted(x.name for x in folder.glob("*"))))

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(phonon_text, "observe", observe):
            work = Path(folder)
            files = {matdyn.INPUT: b" &input\n /\n"}
            matdyn.execute("alas", Path("qe/pw.x"), True, work, files, {})
            matdyn.execute("alas_none", Path("rust/matdyn"), False, work, files, {})
            (work / "a2Fmatdyn.61").write_bytes(b"0.005\n")
            matdyn.execute("al_linewidth", Path("rust/matdyn"), False, work, files, {})
        text = " &input\n /\n"
        self.assertEqual(calls, [("qe/matdyn.x", "MATDYN", text, (), []),
                                 ("rust/matdyn", None, "", ("-in", matdyn.INPUT), []),
                                 ("rust/matdyn", None, text, (), ["a2Fmatdyn.61"])])

    def test_every_case_needs_all_its_values(self):
        def covered(name, change, program="matdyn"):
            results = []
            for key, case in matdyn.CASES.items():
                counts = dict(lines=2, text=5) | matdyn.expected_counts(case) | (change if key == name else {})
                results.append(dict(case=key, exit=case.exit, files=["stdout", "matdyn.modes"], measurements=counts))
            builds = {build: {program: "digest"} for build in ("O0", "O3")}
            comparisons = [dict(results=results)]
            return matdyn.coverage(dict(cases=len(results), comparisons=comparisons, reference_builds=builds))

        self.assertTrue(covered("", {}))
        self.assertFalse(covered("", {}, "q2r"))
        required = set()
        for name in ("alas_none", "al_linewidth", "al_spectrum", "alas_long_range"):
            for field, count in matdyn.expected_counts(matdyn.CASES[name]).items():
                if count:
                    required.add(field)
                    self.assertFalse(covered(name, {field: count - 1}), (name, field))
        self.assertEqual(required, set(matdyn.expected_counts(matdyn.CASES["alas"])))
        self.assertEqual(matdyn.expected_counts(matdyn.CASES["missing_file"]), {})


if __name__ == "__main__":
    oracle.cli(unittest.main, "matdyn comparison")
