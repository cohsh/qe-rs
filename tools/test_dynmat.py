"""Accept equivalent and reject missing, malformed and numerically different output of dynmat.x."""

from fractions import Fraction
from functools import partial
import cmath
import math
from pathlib import Path
import re
from typing import NamedTuple
import unittest
from unittest import mock

import oracle
import phonon_modes
import phonon_text
import validate_dynmat as dynmat


THZ = float(phonon_modes.THZ)


class Crystal(NamedTuple):
    """The numbers that determine the output for given modes."""

    masses: list
    charges: list  # effective charges [atom][i][j]
    tensors: list  # Raman tensors [atom][i][j][direction], empty without them
    positions: list
    cell: list
    plasma: float  # plasma frequency in 1/cm of a unit mode charge


def zinc_blende():
    """Two atoms with opposite isotropic charges and Raman tensors that couple three different axes."""
    axes = range(3)
    return Crystal(
        masses=[1.0, 3.0],
        charges=[[[charge * (i == j) for j in axes] for i in axes] for charge in (2.0, -2.0)],
        tensors=[[[[size * ({i, j, k} == {0, 1, 2}) for k in axes] for j in axes] for i in axes]
                 for size in (-5.0, 5.0)],
        positions=[[0.0, 0.0, 0.0], [2.5, 2.5, 2.5]],
        cell=[[-5.0, 0.0, 5.0], [0.0, 5.0, 5.0], [-5.0, 5.0, 0.0]],
        plasma=600.0,
    )


def rows(values):
    return [values[start:start + 3] for start in range(0, len(values), 3)]


def fixed(values, width, decimals):
    return "".join(f"{value:{width}.{decimals}f}" for value in values)


def quotient(above, below):
    """A division as in the original, where zero by zero is undefined."""
    return above / below if below else math.nan


def fortran(line):
    """Python prints an undefined number in lower case."""
    return line.replace("nan", "NaN")


def product(tensor, vector):
    return [sum(a * b for a, b in zip(line, vector)) for line in tensor]


def add(vectors):
    return [sum(values) for values in zip(*vectors)]


def mode_lines(heading, frequencies, vectors):
    """The format of the files with the frequencies and complex vectors."""
    lines = ["     diagonalizing the dynamical matrix ...", "", heading, " " + 74 * "*"]
    for nu, (frequency, vector) in enumerate(zip(frequencies, vectors), 1):
        lines.append(f"     freq ({nu:5}) ={frequency * THZ:15.6f} [THz] ={frequency:15.6f} [cm-1]")
        lines += [" (" + "".join(f"{x.real:10.6f} {x.imag:10.6f}   " for x in row) + ")" for row in rows(vector)]
    return [*lines, " " + 74 * "*"]


def output(name, crystal, squares, eigenvectors, norms=(0.0, 0.25)):
    """The observation of a run with these squared frequencies in 1/cm and eigenvectors."""
    case = dynmat.CASES[name]
    frequencies = [math.copysign(math.sqrt(abs(square)), square) for square in squares]
    roots = [math.sqrt(mass) for mass in crystal.masses for _ in range(3)]
    moves = [[x / root for x, root in zip(vector, roots)] for vector in eigenvectors]
    unit = [[x / math.hypot(*map(abs, move)) for x in move] for move in moves]
    plain = unit if case.gamma else [[abs(x) for x in vector] for vector in unit]
    atoms = range(len(crystal.masses))

    lines = ["", "     Reading Dynamical Matrix from file dyn"]
    if re.search("asr='(crystal|one-dim|zero-dim)'", case.settings):
        lines += [f"     Acoustic Sum Rule: || Z*(ASR) - Z*(orig)|| = {norms[0]:15.6E}",
                  f"     Acoustic Sum Rule: ||dyn(ASR) - dyn(orig)||= {norms[1]:15.6E}"]
    if case.skew:
        lines.append("     Max |d(i,j)-d*(j,i)| = 0.058500 / Max |d(i,j)-d*(j,i)|/|d(i,j)|: 1.2500%")
    files = {}
    key = "filout" in case.files
    modes = mode_lines(" q = " + fixed(3 * [0.0 if case.gamma else 0.5], 15, 8), frequencies, unit)
    if key:
        files[case.files["filout"]] = modes
    else:
        lines += modes
    if "fileig" in case.files:
        files[case.files["fileig"]] = mode_lines(" q = " + fixed(3 * [0.0], 12, 4), frequencies, eigenvectors)
    if "filmol" in case.files:
        molden = ["[Molden Format]", "[FREQ]", *(f"{max(frequency, 0.0):8.2f}" for frequency in frequencies),
                  "[FR-COORD]", *("   X   " + fixed(position, 15, 5) for position in crystal.positions),
                  "[FR-NORM-COORD]"]
        for nu, vector in enumerate(plain, 1):
            molden += [f" vibration{nu:6}", *(fixed(row, 10, 5) for row in rows(vector))]
        files[case.files["filmol"]] = molden
    if "filxsf" in case.files:
        xsf = [f"ANIMSTEPS {len(plain):4}", "CRYSTAL", "PRIMVEC", *(fixed(row, 15, 9) for row in crystal.cell)]
        for nu, vector in enumerate(plain, 1):
            xsf += [f"PRIMCOORD {nu:4}", f"   {len(atoms):4}{1:4}"]
            xsf += ["   X   " + fixed(position, 10, 5) + fixed([x / 10 for x in row], 10, 5)
                    for position, row in zip(crystal.positions, rows(vector))]
        files[case.files["filxsf"]] = xsf
    if case.gamma:
        lines += activities(case, crystal, frequencies, squares, [rows(move) for move in moves])
    texts = {"stdout": lines, **files}
    return dict(exit=0, files={key: "\n".join([*text, ""]) for key, text in texts.items()})


def activities(case, crystal, frequencies, squares, moves):
    """The tables with the activities and the mode charges."""
    zero = [5 * " " + fixed(3 * [0.0], 12, 6)] * 3
    lines = ["", "     Polarizability (A^3 units)",
             "     multiply by 1.000000 for Clausius-Mossotti correction", *zero,
             "", "     IR activities are in (D/A)^2/amu units"]
    if case.raman:
        lines += ["     Raman activities are in A^4/amu units",
                  "     multiply Raman by 1.000000 for Clausius-Mossotti correction"]
    lines += ["", "# mode   [cm-1]    [THz]      IR" + "          Raman   depol.fact" * case.raman]
    charges = [add(product(tensor, u) for tensor, u in zip(crystal.charges, move)) for move in moves]
    for nu, (frequency, charge, move) in enumerate(zip(frequencies, charges, moves), 1):
        line = f"{nu:5}{frequency:10.2f}" + fixed([frequency * THZ, 23.071 * sum(x * x for x in charge)], 10, 4)
        if case.raman:
            tensors = [[product(row, u) for row in tensor] for tensor, u in zip(crystal.tensors, move)]
            tensor = [[sum(t[i][j] for t in tensors) for j in range(3)] for i in range(3)]
            alpha = sum(tensor[i][i] for i in range(3)) / 3
            beta2 = sum((tensor[i][i] - tensor[j][j])**2 + 6 * tensor[i][j]**2 for i, j in ((0, 1), (0, 2), (1, 2))) / 2
            line += f"{45 * alpha**2 + 7 * beta2:15.4f}{quotient(3 * beta2, 45 * alpha**2 + 4 * beta2):10.4f}"
        lines.append(fortran(line))
    if case.uses("lplasma"):
        lines += ["", "# mode    freq           Z~*_x         Z~*_y         Z~*_z         W_eff         deps",
                  "#        [cm^-1]                  [e*Bohr/sqrt(2)]                 [cm^-1]     [C^2/J*m^2]"]
        for nu, (frequency, charge, square) in enumerate(zip(frequencies, charges, squares), 1):
            plasma = crystal.plasma * math.hypot(*charge)
            lines.append(fortran(f"{nu:5}" + fixed([frequency, *charge, plasma, quotient(plasma**2, square)], 14, 6)))
    if case.uses("lperm", "lplasma"):
        lines += ["", "Electronic dielectric permittivity tensor (relative, adimensional)", *zero,
                  "", " ... with zone-center polar mode contributions", *zero, ""]
    return lines


def frame(first, second):
    """Orthonormal rows. The first angle mixes only the first two of them."""
    a, b, c, d = math.cos(first), math.sin(first), math.cos(second), math.sin(second)
    return [[a, b * c, b * d], [-b, a * c, a * d], [0.0, -d, c]]


CRYSTAL = zinc_blende()
ROOTS = [math.sqrt(mass) for mass in CRYSTAL.masses]
SOFT = [-3.0e-9, 1.0e-10, 2.0e-9]
SQUARES = [*SOFT, 1.2e5, 1.2e5, 1.2e5]
SPLIT = [-25.0, -25.0, -25.0, 1.2e5, 1.2e5, 1.4e5]


def modes(translation, optical):
    """Rigid translations and the opposite displacements of both atoms along two frames."""
    size = math.hypot(*ROOTS)
    return [[factor / size * x for factor in factors for x in row]
            for factors, axes in ((ROOTS, translation), ((ROOTS[1], -ROOTS[0]), optical)) for row in axes]


def run(name, squares=SQUARES, translation=(0.3, 1.1), optical=(0.5, 0.7), change=lambda vectors: vectors):
    return output(name, CRYSTAL, squares, change(modes(frame(*translation), frame(*optical))))


def compare(name, left, right):
    """Return the kind of the first difference and the number of values of each kind."""
    judge = partial(dynmat.judge, roots={name: ROOTS})
    (row,) = phonon_text.compare_runs([name], [left], [right], judge)["results"]
    return row["first_difference"].get("field"), row["measurements"]


def replaced(observation, key, old, new):
    """Replace the first occurrence of a text in one file."""
    if old not in observation["files"][key]:
        raise ValueError(f"no {old!r} in {key}")
    text = observation["files"][key].replace(old, new, 1)
    return observation | dict(files=observation["files"] | {key: text})


class Modes(unittest.TestCase):
    def test_every_basis_of_a_group_and_rounding_errors_are_accepted(self):
        def signs(vectors):
            return [[sign * x for x in vector] for sign, vector in zip((1, -1, -1, 1, -1, 1), vectors)]

        noise = [3.0e-9, 4.0e-9, 5.0e-9]
        for name, squares, optical in (
            ("alas_plasma", [*noise, *SQUARES[3:]], (2.0, -0.4)),
            ("alas_oblique", [*noise, *SQUARES[3:]], (2.0, -0.4)),
            ("alas_direction", SPLIT, (2.0, 0.7)),
            ("alas_screen", SPLIT, (2.0, 0.7)),
        ):
            with self.subTest(name):
                left = run(name, squares=SPLIT if squares == SPLIT else SQUARES)
                right = run(name, squares, translation=(-1.0, 0.2), optical=optical, change=signs)
                self.assertNotEqual(left, right)
                field, counts = compare(name, left, right)
                self.assertIsNone(field)
                expected = dynmat.expected_counts(dynmat.CASES[name])
                self.assertEqual({key: counts.get(key, 0) for key in expected}, expected)

    def test_a_phase_is_free_away_from_the_zone_center(self):
        def phases(*angles):
            return lambda vectors: [[cmath.rect(1.0, angle) * x for x in vector]
                                    for angle, vector in zip(angles, vectors)]

        name = "alas_sigma"
        squares = [1.0e4, 1.1e4, 2.0e4, 1.0e5, 1.1e5, 1.2e5]
        left = run(name, squares, change=phases(0, 0, 0, 0, 0, 0))
        right = run(name, squares, change=phases(1, 2, 3, 4, 5, 6))
        self.assertNotEqual(left["files"]["dynmat.eig"], right["files"]["dynmat.eig"])
        self.assertIsNone(compare(name, left, right)[0])
        # The files for viewers contain no phase, but the others show a relative one.
        twisted = [cmath.rect(1.0, 0.01 * i) for i in range(6)]
        right = run(name, squares,
                    change=lambda vectors: [[x * y for x, y in zip(vectors[0], twisted)], *vectors[1:]])
        self.assertEqual(compare(name, left, right)[0], "vectors")

    def test_other_modes_are_rejected(self):
        left = run("alas_direction", SPLIT)
        for field, right in (
            ("w2", run("alas_direction", [*SPLIT[:5], 1.4e5 + 1.0e-2])),
            # The third direction has its own frequency.
            ("vectors", run("alas_direction", SPLIT, optical=(0.5, 0.701))),
            ("vectors", run("alas_direction", SPLIT, change=lambda vectors: [*vectors[:4], vectors[3], vectors[5]])),
        ):
            self.assertEqual(compare("alas_direction", left, right)[0], field)

    def test_every_printed_number_is_compared(self):
        name = "alas_plasma"
        left = run(name)
        checked = 0
        for key, text in left["files"].items():
            for index, found in enumerate(phonon_text.NUMBER.finditer(text)):
                line = text[text.rfind("\n", 0, found.start()) + 1:text.find("\n", found.end())]
                row = re.match(r"    (\d) ", line)
                mode = int(row[1]) if row else 0
                # The sample contains all columns of the tables. The last ones are quotients of
                # rounding errors for the first three modes.
                if (index % 11 and mode != 4) or (mode in (1, 2, 3) and line.endswith(found[1])):
                    continue
                number = phonon_text.Printed.read(found[1])
                other = f"{number.value + 1000 * number.unit:{len(found[0])}}"
                changed = text[:found.start()] + other + text[found.end():]
                right = left | dict(files=left["files"] | {key: changed})
                with self.subTest(file=key, line=line, number=found[1]):
                    self.assertIsNotNone(compare(name, left, right)[0])
                checked += 1
        self.assertGreater(checked, 35)

    def test_undefined_numbers_are_accepted_only_for_vanishing_denominators(self):
        name = "alas_plasma"
        still = run(name, [0.0, 0.0, 0.0, *SQUARES[3:]], translation=(0.0, 0.0))
        self.assertIn("NaN", still["files"]["stdout"])
        for pair in ((still, run(name)), (run(name), still)):
            self.assertIsNone(compare(name, *pair)[0])
        # The rows of an optical mode in both tables, without the last number or with one digit less.
        table = re.findall(r"^    4 .*$", still["files"]["stdout"], re.M)
        self.assertEqual(len(table), 2)
        for row in table:
            for end in ("       NaN", "     0.750"):
                broken = replaced(still, "stdout", row, row[:-10] + end)
                self.assertEqual(compare(name, still, broken)[0], "forms")
        # An infrared activity is always defined.
        plain = run("alas_screen", SPLIT)
        (row,) = re.findall(r"^    4 .*$", plain["files"]["stdout"], re.M)
        broken = replaced(plain, "stdout", row, row[:-10] + "       NaN")
        self.assertEqual(compare("alas_screen", plain, broken)[0], "text")
        with self.assertRaises(ValueError):
            compare("alas_screen", broken, plain)

    def test_text_and_corrections_are_compared(self):
        name = "alas_plasma"
        left = run(name)
        for field, right in (
            ("text", replaced(left, "stdout", "file dyn", "file din")),
            ("lines", replaced(left, "dynmat.mold", "[FREQ]\n", "")),
            ("text", replaced(left, "dynmat.axsf", "PRIMCOORD    2", "PRIMCOORD    3")),
            ("text", replaced(left, "dynmat.out", "   0.000000   )", "  0.0000000   )")),
            ("norms", replaced(left, "stdout", "2.500000E-01", "2.500020E-01")),
            ("exit", left | dict(exit=1)),
        ):
            self.assertEqual(compare(name, left, right)[0], field)
        tiny = replaced(left, "stdout", "   0.000000E+00", "   3.000000E-16")
        self.assertIsNone(compare(name, left, tiny)[0])

    def test_an_incomplete_reference_is_not_accepted(self):
        name = "alas_plasma"
        short = output(name, CRYSTAL, SQUARES[:5], modes(frame(0.0, 0.0), frame(0.0, 0.0))[:5])
        with self.assertRaises(ValueError):
            compare(name, short, short)

    def test_gaps_separate_the_groups(self):
        spectrum = [Fraction(x) for x in ("-0.5", "0", "0.4", "10", "10.5", "20")]
        groups = phonon_modes.degenerate_groups(spectrum, Fraction(1, 10**7))
        self.assertEqual([[*group.modes] for group in groups], [[0, 1, 2], [3, 4], [5]])
        self.assertEqual([group.soft for group in groups], [True, False, False])
        self.assertEqual(groups[1].rotation, Fraction(4, 10**7) / Fraction("9.5"))
        with self.assertRaises(ValueError):
            phonon_modes.degenerate_groups(spectrum[::-1], Fraction(1, 10**7))


class Runs(unittest.TestCase):
    def test_masses_come_from_the_file_unless_the_input_sets_them(self):
        text = (b"           1  'Al  '    2.000     \n           2  'As  '    8.000     \n"
                b"    1    1      0.0000000000      0.0000000000      0.0000000000\n"
                b"    2    2      0.2500000000      0.2500000000      0.2500000000\n")
        case = dynmat.CASES["alas"]
        self.assertEqual(dynmat.mass_roots(case, text, 2.0), [1.0, 2.0])
        self.assertEqual(dynmat.mass_roots(case._replace(settings="amass(2)=9.0"), text, 2.0), [1.0, 3.0])
        xml = (b'<MASS.1 type="real" size="1">\n 1.0E+000\n</MASS.1>\n<MASS.2 type="real" size="1">\n 4.0E+000\n'
               b'</MASS.2>\n<ATOM.1 SPECIES="Al " INDEX="2" TAU="0"/>\n<ATOM.2 SPECIES="As " INDEX="1" TAU="0"/>\n')
        self.assertEqual(dynmat.mass_roots(dynmat.CASES["xml"], xml, 2.0), [2.0, 1.0])
        with self.assertRaises(ValueError):
            dynmat.mass_roots(dynmat.CASES["zno"], text, 2.0)

    def test_the_input_names_the_output_files(self):
        self.assertEqual(dynmat.CASES["alas"].files,
                         dict(filout="dynmat.out", filmol="dynmat.mold", filxsf="dynmat.axsf"))
        self.assertEqual(dynmat.CASES["alas_screen"].files, {})
        self.assertEqual(dynmat.CASES["alas_names"].files,
                         dict(filout="a.out", fileig="a.eig", filmol="a.mold", filxsf="a.axsf"))

    def test_the_derived_matrices_lose_a_block_or_receive_tensors(self):
        row = b"  1.00000000  0.00000000    0.00000000  0.00000000    0.00000000  0.00000000\n"
        text = b"    4    3\n" + 3 * row + b"    4    4\n" + 3 * row + b"\n"
        block = dynmat.without_block(text).split(b"    4    4\n")
        self.assertEqual(block[0], b"    4    3\n" + 3 * row)
        self.assertEqual(sum(map(float, block[1].split())), 0.0)
        self.assertEqual((len(block[1].split()), block[1][-2:]), (18, b"\n\n"))
        text = b"<Root>\n<DIELECTRIC_PROPERTIES>\n<EPSILON>\n</EPSILON>\n</DIELECTRIC_PROPERTIES>\n</Root>\n"
        found = dynmat.with_tensors(text)
        self.assertIn(b'<DIELECTRIC_PROPERTIES epsil="true" zstar="true" raman="true">\n<EPSILON>', found)
        tags = [b"RAMAN_S_ALPHA.%d.%d" % (na, kc) for na in (1, 2) for kc in (1, 2, 3)]
        self.assertEqual(re.findall(rb"<(RAMAN[\w.]*)>", found), [b"RAMAN_TENSOR_A2", *tags])
        self.assertIn(b"<RAMAN_S_ALPHA.2.1>\n0.0 0.0 0.0\n0.0 0.0 5.3\n0.0 5.3 0.0\n</RAMAN_S_ALPHA.2.1>", found)

    def test_a_run_reads_the_named_file_or_the_standard_input(self):
        calls = []
        files = {"dynmat.in": b"&input /\n"}
        with mock.patch.object(phonon_text, "observe", lambda *args, **options: calls.append((args, options))):
            for name in ("alas", "alas_names"):
                for program, reference in (("rust/dynmat", False), ("qe/pw.x", True)):
                    dynmat.execute(name, Path(program), reference, "work", files, "env")
        # The program, its label for the messages of the environment and the standard input.
        rust, qe = (Path("rust/dynmat"), None), (Path("qe/dynmat.x"), "DYNMAT")
        text, named = "&input /\n", dict(args=("-in", "dynmat.in"))
        self.assertEqual(calls, [((*first, "work", "env", command), options)
                                 for command, options in ((text, {}), ("", named)) for first in (rust, qe)])

    def test_every_case_needs_all_its_values(self):
        def covered(name="alas_plasma", program="dynmat", **changes):
            counts = {key: dict(lines=1, text=1) | dynmat.expected_counts(case) for key, case in dynmat.CASES.items()}
            counts[name].update(changes)
            rows = [dict(case=key, exit=dynmat.CASES[key].exit, files=["stdout"], measurements=found)
                    for key, found in counts.items()]
            return dynmat.coverage(dict(cases=len(rows), comparisons=[dict(results=rows)],
                                        reference_builds=dict(O0={program: "a"}, O3={program: "b"})))

        self.assertTrue(covered())
        self.assertFalse(covered(program="ph"))
        for field, count in dynmat.expected_counts(dynmat.CASES["alas_plasma"]).items():
            self.assertGreater(count, 0)
            self.assertFalse(covered(**{field: count - 1}), field)
        self.assertEqual(dynmat.expected_counts(dynmat.CASES["missing_file"]), {})


if __name__ == "__main__":
    oracle.cli(unittest.main, "dynmat comparison")
