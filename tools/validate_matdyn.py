#!/usr/bin/env python3
"""Compare the interpolated modes and all messages of the original matdyn.x and of the Rust program.

Both programs read the same namelist, the same lines after it and the same files in separate
fresh directories. The force constants, in text and XML format, and the matrices of the phonon
linewidths come from the public PHonon examples, so that q2r.x has no part in the comparison.
Two cases add the attributes that mark the tensors of the XML file as present. The cases with
`fildyn` start from dynamical matrices. There each program reads the force constants that it
wrote.
Every output file and the messages are compared line by line as described in phonon_text.

The acceptance below was fixed before the first run.

Exact: the exit status, the names of the output files, all text and integers, which include the
representations of the modes, and the columns and forms of all real numbers. The rules below
apply to their values and hold before printing.

Geometry, which includes the q points, their weights, the length of the path and the broadenings:
1.0e-13 times the larger of one and the value. A few operations derive them from the input.

Written force constants and the messages of q2r.x: the rules of validate_q2r. Dynamical matrices,
dielectric tensor and effective charges: 1.0e-14 as there, because the transform to a q point adds
a similar number of terms. Norms and residual stresses of the sum rules: 1.0e-12. They are
projections of at most 2304 numbers below ten.

Error E of the squared frequencies w2: 1.0e-13 of the largest |w2| of the case. The matrices have
at most 24 rows. Their roundoff and that of a backward-stable solver change w2 by a few 1e-15 of
the largest one. If each program wrote the force constants of a grid itself, the last of their 12
digits may differ. A change of every last digit by one moves the w2 of AlAs by at most 8.4e-12 of
the largest one, so E is 1.0e-11 of it there.

Frequencies: the signed squares differ at most by E.

Eigenvectors: the rules of validate_dynmat for the modes of each q point, sorted by their
frequency because eigen_similarity lists them in another order. The displacements in dyna2F are
not normalized. The square root of amu_ry times the mass turns them into the eigenvector.

Linewidths: they are quadratic in the eigenvector. Their sums over a group of modes follow the
rule of validate_dynmat for the activities, 4 E / gap times the sum over all modes.

Energies of a density of states: they run from the lowest frequency, or zero, to the highest one.
A frequency f changes at most by E / |f|, or by sqrt(2 E) if f^2 is not above E. The largest of
these changes, s, bounds the change of every energy. The step between the energies changes at most
by 2 s divided by the number of steps.

Densities of states and Eliashberg functions: they depend on the differences between their energy
and the frequencies. They change at most by s times the largest slope, which is the change of any
column of the reference between neighboring rows, up to two rows away, divided by the step. The
coupling constant after them is the sum of 2 a dE / e over the energies e with the step dE and the
total function a. The changes of a, dE and e that these rules allow limit its change.

Averages in the file `lambda`: they have at most four decimals, so only the last rounding can
differ.

Not compared, because rounding errors decide the results of the original:
- The broadened density of states uses only the real parts of the eigenvectors. Their phases and
  the basis of degenerate modes are arbitrary, and in a model a change of the matrix by 1e-16
  changes the density of AlAs on a grid by ten percent. One case has a real matrix. The other one
  is a crystal of isotopes without symmetry or degenerate modes, where the convention of LAPACK
  fixes the phases and the same change of the matrix moves the density by 1e-15.
- The projected densities of a supercell differ in the same test by 30 percent on the grid 2 2 2,
  where a point and an equivalent one of the original cell fold together. On the grid 1 2 2 they
  differ by 2e-14.
- The density from tetrahedra divides by the frequencies and is undefined if one of them is zero.
- asr='one-dim' with a grid in several directions uses an unset variable.
- With an XML file, a point is one of high symmetry only if its point group differs from that of
  the previous point, which is unset at the first one. The program does not analyze the points
  with an electric field, and it assumes one at the first point of all these cases.
"""

from decimal import Decimal
from fractions import Fraction
from functools import partial
from itertools import chain
import math
import re
import shutil
from typing import NamedTuple

import oracle
import phonon_files
from phonon_modes import THZ, Span, compare_frequencies, compare_vectors, degenerate_groups, read, split
import phonon_text
import pw_reference
from validate_crystal import changed
from validate_dynmat import compare_table
from validate_phonon import constants
import validate_q2r as q2r


INPUT = "matdyn.in"
# The names of the output files, as in the program.
FILES = dict(flfrq="matdyn.freq", flvec="matdyn.modes", fleig=" ", fldyn=" ", fltau=" ", fldos="matdyn.dos")
LINEWIDTHS = "a2Fmatdyn."
NOISE = Fraction(1, 10**13)  # relative error of the squared frequencies
ROUNDED = Fraction(1, 10**11)  # the same with force constants of a grid that each program wrote


class Case(NamedTuple):
    """One run of matdyn.x on files that a PHonon example provides."""

    folder: str
    names: tuple  # files of this folder
    flfrc: str  # the force constants, one of the files unless the program writes them
    masses: tuple  # of all atoms in atomic mass units
    settings: str = ""
    cards: str = ""  # the lines after the namelist
    nq: int = 0
    rows: int = 0  # energies of each density of states
    written: int = 0  # force constants in the output files
    tensors: int = 0  # matrices in fldyn that the dielectric tensor and the charges follow
    noise: Fraction = NOISE
    exit: int = 0

    @property
    def files(self):
        """The names of the output files without those that the input leaves blank."""
        names = FILES | dict(re.findall(r"(fl\w+)='([^']*)'", self.settings))
        return {key: names[key] for key in FILES if names[key].strip() and (key != "fldos" or self.rows)}

    @property
    def sigmas(self):
        """The number of broadenings with linewidths."""
        return sum(LINEWIDTHS in name for name in self.names)

    @property
    def command(self):
        return f" &input\n flfrc='{self.flfrc}', {self.settings}\n /\n{self.cards}"

    def is_table(self, name):
        """Whether the numbers that depend on the modes form the rows of a file."""
        return (name.endswith(".gp") or name == "gam.lines" or name.startswith("a2F.dos")
                or name == self.files.get("fldos") or name == "stdout" and self.sigmas > 0)


def listed(*rows):
    """The number of q points, or of the corners of a path, and one line for each."""
    return "\n".join([str(len(rows)), *rows, ""])


MASSES = "amass(1)=26.98, amass(2)=74.922"
ALAS = Case("GRID_recover_example/reference", ("alas.444.fc",), "alas.444.fc", (26.98, 74.92))
EXAMPLE = ALAS._replace(masses=(26.98, 74.922))  # with the masses that the public example sets
MATRICES = ALAS._replace(names=tuple(f"alas.dyn{n}" for n in range(9)), flfrc="alas.fc")
XML = ALAS._replace(folder="GRID_example/reference_3", names=("alas.444.fc.xml",), flfrc="alas.444.fc.xml")
AL = Case("Recover_example/reference_1", ("Al444.fc",), "Al444.fc", (26.98,))
BN = Case("example17/reference", ("bn881.fc",), "bn881.fc", (10.81, 14.0067))
DIAMOND = Case("example19/reference", ("diam.ifc",), "diam.ifc", (12.01078, 12.01078))
ZNO = Case("example15/reference", ("dmat.zno",), "zno.fc", (65.409, 65.409, 15.999, 15.999), written=144)
GRID = "1 1 1\n1\ndmat.zno\n"  # the matrices of ZnO, which have no file with their grid
GAMMA = listed("0 0 0")
PATH = listed("0.0 0.0 0.0 40", "1.0 0.0 0.0 20", "1.0 0.5 0.0 20", "1.0 1.0 0.0 40", "0.0 0.0 0.0 40", "0.5 0.5 0.5 1")
# A fourth of the fcc crystal in an oblique cell with eight different masses.
ISOTOPES = (26.98, 74.922, 30.0, 70.0, 22.0, 80.0, 33.0, 65.0)
OBLIQUE = "at(1,1)=-0.5, at(3,1)=0.5, at(2,2)=1.0, at(3,2)=1.0, at(1,3)=-1.0, at(2,3)=1.5, at(3,3)=0.5"
POSITIONS = ("0 0 0", "0.25 0.25 0.25", "0 0.5 0.5", "0.25 0.75 0.75",
             "-0.5 0.5 0", "-0.25 0.75 0.25", "-0.5 1 0.5", "-0.25 1.25 0.75")
WIDTHS = tuple(f"elph_dir/{LINEWIDTHS}{n}" for n in range(61, 71))
CASES = {
    # The path of the public example.
    "alas": EXAMPLE._replace(settings=f"asr='simple', {MASSES}, flfrq='alas.freq', q_in_band_form=.true.",
                             cards=PATH, nq=161),
    # The field at the zone center has the direction to a neighbor in the list. A reciprocal
    # lattice vector is another zone center, but without the tensors in the file of the matrices.
    "alas_none": ALAS._replace(settings="fleig='alas.eig', fldyn='alas.dyn'", nq=6, tensors=3,
                               cards=listed("0 0 0", "0.1 0.2 0.3", "0 0 0", "0 0 0", "1 0 0", "1 1 1")),
    "alas_crystal": ALAS._replace(
        settings="asr='crystal', q_in_cryst_coord=.true., loto_disable=.true., fleig='alas.eig', flfrq=' ', "
                 "write_frc=.true.",
        cards=listed("0 0 0", "0.5 0 0", "0.25 0.5 0.75", "0.1 0.2 -0.3"), nq=4, written=2304),
    # Two modes cross along this line.
    "alas_similarity": EXAMPLE._replace(
        settings=f"asr='simple', {MASSES}, q_in_band_form=.true., eigen_similarity=.true.",
        cards=listed("0.1 0.1 0 16", "0.9 0.9 0 1"), nq=17),
    "alas_finite": ALAS._replace(settings="asr='simple', na_ifc=.true., fd=.true.", nq=4,
                                 cards=listed("0 0 0", "0.5 0 0", "0.1 0.2 0.3", "1 0 0")),
    # The second point is a reciprocal lattice vector of the supercell alone.
    "alas_supercell": ALAS._replace(
        masses=ALAS.masses * 2, settings="l1=2, fleig='alas.eig', fldyn='alas.dyn', fltau='alas.tau'",
        cards=listed("0.1 0.2 0.3", "-0.5 -0.5 0.5", "0.5 0.5 0.5"), nq=3),
    "alas_isotopes": ALAS._replace(
        masses=ISOTOPES, rows=80, nq=2,
        settings=", ".join([OBLIQUE, "readtau=.true., ntyp=8",
                            *(f"amass({nt})={mass}" for nt, mass in enumerate(ISOTOPES, 1)),
                            "dos=.true., nk1=1, nk2=3, nk3=1, degauss=10.0, ndos=80"]),
        cards="".join(f"{position} {nt}\n" for nt, position in enumerate(POSITIONS, 1))),
    # The density of states of the public example.
    "alas_dos": EXAMPLE._replace(
        settings=f"asr='simple', dos=.true., {MASSES}, fldos='alas.phdos', nk1=6, nk2=6, nk3=6", nq=16, rows=415),
    "alas_dos_nosym": ALAS._replace(settings="dos=.true., nosym=.true., nk1=3, nk2=3, nk3=2, ndos=60", nq=18, rows=60),
    "alas_dos_supercell": ALAS._replace(
        masses=ALAS.masses * 2, settings="l1=2, dos=.true., nk1=1, nk2=2, nk3=2, deltaE=2.0", nq=2, rows=207),
    "alas_xml": XML._replace(masses=EXAMPLE.masses, settings=f"asr='simple', {MASSES}, q_in_band_form=.true.",
                             cards=PATH, nq=161),
    # Without its attributes the file has no effective charges for the program.
    "alas_xml_broadened": XML._replace(settings="dos=.true., nk1=1, nk2=1, nk3=1, degauss=20.0, ndos=40",
                                       nq=1, rows=40),
    "alas_xml_written": XML._replace(settings="asr='crystal', write_frc=.true.", written=2304,
                                     cards=listed("0 0 0", "0.5 0.5 0.5"), nq=2),
    "al_linewidth": AL._replace(
        names=AL.names + WIDTHS[:2], nq=19,
        settings="asr='simple', amass(1)=26.98, flfrq='Al444.freq', la2F=.true., el_ph_nsigma=2",
        cards=listed("0.000 0.0 0.0", "0.125 0.0 0.0", "0.250 0.0 0.0", "0.375 0.0 0.0", "0.500 0.0 0.0",
                     "0.750 0.0 0.0", "1.000 0.0 0.0", "0.825 0.125 0.125", "0.750 0.250 0.250",
                     "0.625 0.375 0.375", "0.500 0.500 0.500", "0.325 0.325 0.325", "0.250 0.250 0.250",
                     "0.125 0.125 0.125", "0.000 0.000 0.000", "0.125 0.125 0.000", "0.250 0.250 0.000",
                     "0.325 0.325 0.000", "0.500 0.500 0.000")),
    # The Eliashberg functions of the public example.
    "al_spectrum": AL._replace(
        names=AL.names + WIDTHS, nq=47, rows=50,
        settings="asr='simple', amass(1)=26.98, flfrq='Al444.freq', la2F=.true., dos=.true., fldos='phonon.dos', "
                 "nk1=10, nk2=10, nk3=10, ndos=50"),
    "al_all": AL._replace(settings="asr='all'", cards=listed("0 0 0", "0.1 0.2 0.3", "0.5 0.5 0.5"), nq=3),
    "al_rotations": AL._replace(settings="asr='all', huang=.false.", cards=listed("0.1 0.2 0.3"), nq=1),
    # The path of the public example of a two-dimensional crystal.
    "bn": BN._replace(settings="asr='simple', flfrq='bn.freq', q_in_band_form=.true., loto_2d=.true.", nq=91,
                      cards=listed("0.00000000 0.00000000 0.0 40", "0.33333333 0.57735027 0.0 20",
                                   "0.00000000 0.57735027 0.0 30", "0.00000000 0.00000000 0.0 1")),
    "bn_crystal": BN._replace(
        settings="asr='crystal', loto_2d=.true., q_in_band_form=.true., q_in_cryst_coord=.true.", nq=41,
        cards=listed("0.5  0.0  0.0  20   !M", "0.0  0.0  0.0  20   !G", "-0.3333 0.6667 0.0  20 !K")),
    # The program warns that the long-range part is missing.
    "bn_all": BN._replace(settings="asr='all', loto_2d=.true.", cards=listed("0 0 0", "0.1 0.2 0"), nq=2),
    "diamond": DIAMOND._replace(
        settings="asr='crystal', amass(1)=12.01078, flvec='diam.modes', flfrq='', loto_disable=.true.", nq=4,
        cards=listed("0.0 0.0 0.0", "-0.333333333333333 0.333333333333333 -0.333333333333333",
                     "0.0 0.666666666666667 0.0", "0.666666666666667 0.0 0.666666666666667")),
    # One cell of a molecule or a chain. All public force constants have several directions of
    # periodicity, so q2r.x writes these from a matrix.
    "zno_one_dim": ZNO._replace(settings="fildyn='dmat', asr='one-dim', fleig='zno.eig'", cards=GRID + GAMMA, nq=1),
    "zno_zero_dim": ZNO._replace(settings="fildyn='dmat', asr='zero-dim'", nq=2,
                                 cards=GRID + listed("0 0 0", "0 0 0.25")),
    "alas_long_range": MATRICES._replace(
        settings="fildyn='alas.dyn', asr='crystal', read_lr=.true.", noise=ROUNDED, written=2 * 2304,
        cards=listed("0 0 0", "0.1 0.2 0.3", "1 0 0"), nq=3),
    # Errors that stop the original. The library of the compiler reports the missing file.
    "missing_namelist": ALAS._replace(exit=1),
    "missing_file": ALAS._replace(names=(), cards=GAMMA, exit=2),
    "missing_grid": ALAS._replace(settings="dos=.true.", exit=1),
    "missing_mass": ALAS._replace(settings="ntyp=3", exit=1),
    "missing_lines": ALAS._replace(settings="q_in_band_form=.true.", cards="2\n0 0 0 4\n", exit=1),
    "wrong_rule": ALAS._replace(settings="asr='none'", cards=GAMMA, exit=1),
    "wrong_charge_rule": MATRICES._replace(settings="fildyn='alas.dyn', asr='all'", cards=GAMMA, exit=1),
    "wrong_splitting": ALAS._replace(settings="loto_2d=.true., loto_disable=.true.", exit=1),
    "wrong_species": ALAS._replace(settings="ntyp=-1", exit=1),
    "wrong_mass": ALAS._replace(settings="amass(2)=-1.0", exit=1),
    "wrong_cell": ALAS._replace(settings="l1=0", exit=1),
    "wrong_axes": ALAS._replace(settings="at(1,1)=0.3", exit=1),
    "wrong_type": ALAS._replace(settings="readtau=.true.", cards="0 0 0 3\n", exit=1),
    "wrong_position": ALAS._replace(settings="readtau=.true.", cards="0.1 0 0 1\n", exit=1),
}

NORMS = (" Norm of the difference", " Huang before")
COPIES = ("          xq=", " Broadening ")
COUPLING = "  lambda ="
PAIR = re.compile(r" *\(([-+.\dE]+),([-+.\dE]+)\)")
LIMITS = dict(matrices="1.0e-14", tensors="1.0e-14", norms="1.0e-12", averages="0")
RULES = {
    **q2r.RULES,
    **phonon_files.rules(LIMITS["matrices"], LIMITS["tensors"]),
    **{field: phonon_text.nearby(LIMITS[field]) for field in ("norms", "averages")},
}
ACCEPTANCE = dict(
    before_printing=dict(w2="1.0e-13 of the largest |w2|", w2_with_written_constants="1.0e-11 of the largest |w2|",
                         geometry=phonon_files.ACCEPTANCE["geometry"], energies="largest change s of a frequency",
                         densities="s times the largest slope within two rows", **LIMITS, **q2r.NOISE),
    after_printing="one unit of the last digit in addition",
    modes="invariants of each group of modes with relative gaps below 1.0e-6",
    exact=["exit status", "names of the files", "text and integers", "columns and forms of the numbers"],
)
EDITS = dict.fromkeys(("alas_xml", "alas_xml_written"),
                      partial(changed, old=b"<DIELECTRIC_PROPERTIES>",
                              new=b'<DIELECTRIC_PROPERTIES epsil="true" zstar="true">'))


def input_files(source, report, units):
    """Return the files of each case and store the units of mass and frequency."""
    units |= constants(source, report)
    samples = {}
    for name, case in CASES.items():
        files = phonon_text.pinned(source, report, case.folder, case.names)
        if name in EDITS:
            files[case.flfrc] = EDITS[name](files[case.flfrc])
        command = "" if name == "missing_namelist" else case.command
        samples[name] = files | {INPUT: command.encode()}
    return samples


def execute(name, exe, reference, work, files, env):
    for path in work.glob(LINEWIDTHS + "*"):
        (work / "elph_dir").mkdir(exist_ok=True)
        shutil.copy(path, work / "elph_dir")
    # One case names the input file instead of using the standard input.
    command, args = ("", ("-in", INPUT)) if name == "alas_none" else (files[INPUT].decode(), ())
    program, label = (exe.with_name("matdyn.x"), "MATDYN") if reference else (exe, None)
    return phonon_text.observe(program, label, work, env, command, args=args)


def kind(name, tag, line):
    """The rule of the real numbers in one line outside the modes and the tables."""
    if line.startswith(NORMS):
        return "norms"
    # The names of all files with force constants contain this extension.
    if ".fc" in name or name == "stdout" and not line.startswith(COPIES):
        return q2r.kind(name, tag, line)
    return "averages" if name == "lambda" else phonon_files.kind(name, tag, line)


def read_table(text):
    """Separate the lines that hold only real numbers, and the coupling constant, from a text."""
    lines, rows = [], []
    for line in text.split("\n"):
        if line.startswith(COUPLING) or line.strip() and not phonon_text.NUMBER.sub("", line).strip():
            line, numbers = split(line)
            rows.append(numbers)
        lines.append(line)
    return "\n".join(lines), rows


def read_displacements(text, size):
    """Separate the complex displacements of the modes from a text, whose rows belong to the directions.

    The digits of these numbers depend on their size. Only the last columns of the pairs are kept.
    """
    lines, rows = [], []

    def mark(found):
        rows[-1].append([phonon_text.Printed.read(number) for number in found.groups()])
        return f"({found.end()})"

    for line in text.split("\n"):
        if PAIR.match(line):
            rows.append([])
            line = PAIR.sub(mark, line)
        lines.append(line)
    points = [rows[first:first + size] for first in range(0, len(rows), size)]
    return "\n".join(lines), [list(chain(*mode)) for point in points for mode in zip(*point, strict=True)]


class Output(NamedTuple):
    """The text of a file and the numbers that depend on the modes."""

    text: str
    modes: dict
    rows: list

    @classmethod
    def read(cls, case, name, text):
        if name == "dyna2F":
            text, vectors = read_displacements(text, 3 * len(case.masses))
            return cls(text, dict(vectors=vectors), [])
        text, modes = read(text)
        text, rows = read_table(text) if case.is_table(name) else (text, [])
        # A sum of imaginary parts below a threshold is not printed.
        return cls(text.replace(q2r.SUCCESS, q2r.WARNING + "0.000000E+00"), modes, rows)


def signed_squares(output):
    """The squared frequencies of a file in 1/cm^2, negative without a restoring force."""
    shown = [Fraction(number.value) for number in output.modes["cmm1"]]
    return [x * abs(x) for x in shown]


def mode_groups(squares, size, error):
    """Group the modes of each q point. The numbers of the modes refer to their order in the file."""
    points = []
    for first in range(0, len(squares), size):
        spectrum = squares[first:first + size]
        order = sorted(range(size), key=spectrum.__getitem__)
        groups = degenerate_groups([spectrum[nu] for nu in order], error)
        points.append([group._replace(modes=[order[nu] for nu in group.modes]) for group in groups])
    return points


def by_point(points, size, left, right):
    """Yield the groups and the part of both lists for each q point. The lists may repeat all points."""
    for n, first in enumerate(range(0, len(left), size)):
        yield points[n % len(points)], left[first:first + size], right[first:first + size]


def eigenvectors(output, roots, amu_ry):
    """Turn the displacements of dyna2F into eigenvectors, which have the length one."""
    scales = [Decimal(root * math.sqrt(amu_ry)) for root in roots for _ in range(2)]
    return [[phonon_text.Printed(x.value * scale, x.unit * scale) for x, scale in zip(vector, scales, strict=True)]
            for vector in output.modes["vectors"]]


def largest_shift(squares, error):
    """The largest change of a frequency if every signed square changes at most by `error`."""
    lowest = min(map(abs, squares))
    return float(error) / math.sqrt(lowest) if lowest > error else math.sqrt(2 * error)


def compare_numbers(check, field, rule, left, right):
    """Judge two lists of printed numbers by one rule."""
    for pair in zip(left, right, strict=True):
        values = [number.value for number in pair]
        check.record(field, rule(*pair), float(abs(values[0] - values[1])), *map(str, values))


def compare_density(check, left, right, shift):
    """Compare rows of an energy and densities if the frequencies change at most by `shift`.

    Returns the bound for the change of the sum of 2 a dE / e over the energies e with the step
    dE and the total densities a.
    """
    energies, totals = ([float(row[column].value) for row in left] for column in (0, 1))
    step = (energies[-1] - energies[0]) / (len(left) - 1)
    slopes = [max(float(abs(a.value - b.value)) for a, b in zip(row[1:], other[1:])) / step
              for row, other in zip(left, left[1:])]
    changes = [shift * max(slopes[max(n - 2, 0):n + 2]) for n in range(len(left))]
    for row, other, change in zip(left, right, changes, strict=True):
        compare_numbers(check, "energies", phonon_text.nearby(shift), row[:1], other[:1])
        compare_numbers(check, "densities", phonon_text.nearby(change), row[1:], other[1:])
    relative = 2 * shift / (energies[-1] - energies[0])
    return sum(2 * step / abs(e) * (change + abs(a) * (relative + shift / abs(e)))
               for e, a, change in zip(energies, totals, changes) if e)


def compare_modes(check, case, left, right, units):
    """Compare the numbers of all files that depend on the modes."""
    size = 3 * len(case.masses)
    roots = [math.sqrt(mass) for mass in case.masses for _ in range(3)]
    files = {key: (left[name], right[name]) for key, name in case.files.items()}
    squares = signed_squares(files["flvec"][0])
    if len(squares) != size * case.nq:
        raise ValueError(f"expected {size * case.nq} modes, found {len(squares)}")
    error = case.noise * max(map(abs, squares))
    points = mode_groups(squares, size, error)

    def compare_points(ordered, weights, *sides):
        for groups, *pair in by_point(ordered, size, *sides):
            compare_vectors(check, *pair, groups, weights, False)

    def compare_widths(*sides):
        for groups, *pair in by_point(points, size, *sides):
            compare_table(check, dict(linewidths=Span.of), *pair, groups)

    for key in ("flfrq", "flvec", "fleig"):
        if key in files:
            compare_frequencies(check, "w2", *(side.modes for side in files[key]), error)
    compare_points(points, roots, *(side.modes["vectors"] for side in files["flvec"]))
    if "fleig" in files:
        # This file has the order of the solver even with eigen_similarity.
        ordered = mode_groups(signed_squares(files["fleig"][0]), size, error)
        compare_points(ordered, [1.0] * size, *(side.modes["vectors"] for side in files["fleig"]))
    if "flfrq" in files:
        # The first column is the length of the path.
        rows = [side[case.files["flfrq"] + ".gp"].rows for side in (left, right)]
        compare_numbers(check, "path", RULES["file_geometry"], *([row[0] for row in side] for side in rows))
        compare_frequencies(
            check, "w2", *(dict(thz=[], cmm1=[x for row in side for x in row[1:]]) for side in rows), error)
    shift = largest_shift(squares, error)
    if "fldos" in files:
        compare_density(check, *(side.rows for side in files["fldos"]), shift)
    if case.sigmas:
        compare_points(points, [1.0] * size,
                       *(eigenvectors(side["dyna2F"], roots, units["amu_ry"]) for side in (left, right)))
    for name, output in left.items():
        pair = output, right[name]
        if name.startswith("elph.gamma."):
            compare_widths(*(side.modes["cmm1"] for side in pair))
        elif name == "gam.lines" or name == "stdout" and case.is_table(name):
            compare_widths(*([x for row in side.rows for x in row] for side in pair))
        elif name.startswith("a2F.dos"):
            # These energies are in Ry. The last line has the coupling constant and the step.
            (*rows, last), (*others, found) = (side.rows for side in pair)
            change = shift * float(THZ) / units["ry_to_thz"]
            bounds = compare_density(check, rows, others, change), 2 * change / (len(rows) - 1)
            for a, b, bound in zip(last, found, bounds, strict=True):
                compare_numbers(check, "coupling", phonon_text.nearby(bound), [a], [b])


def expected_counts(case):
    """The number of judged values of each kind in complete output files."""
    if case.exit:
        return {}
    files, atoms = case.files, len(case.masses)
    modes = 3 * atoms * case.nq
    vectors = modes * (1 + ("fleig" in files) + bool(case.sigmas))
    spectra = case.sigmas if case.rows else 0
    projected = re.search("asr='(crystal|one-dim|zero-dim|all)'", case.settings)
    stresses = "asr='all'" in case.settings and "huang=.false." not in case.settings
    return dict(
        w2=2 * modes * sum(key in files for key in ("flfrq", "flvec", "fleig")),
        path=case.nq * ("flfrq" in files), vectors=vectors, lengths=vectors,
        linewidths=3 * modes * (case.sigmas - spectra),
        energies=case.rows * (1 + spectra),
        densities=case.rows * (1 + atoms + spectra * (1 + 3 * atoms)),
        coupling=2 * spectra, averages=4 * spectra,
        file_matrices=6 * atoms * modes * ("fldyn" in files),
        file_tensors=9 * (1 + atoms) * case.tensors,
        norms=2 * bool(projected) + 15 * stresses,
        force_constants=case.written, imaginary=int("fildyn=" in case.settings),
    )


def judge(check, name, left, right, units):
    case = CASES[name]
    sides = [{key: Output.read(case, key, text) for key, text in files.items()} for files in (left, right)]
    for key, output in sides[0].items():
        phonon_text.compare_lines(check, key, output.text, sides[1][key].text, kind, RULES, tags=phonon_files.SECTION)
    if not check.failed and not case.exit:
        compare_modes(check, case, *sides, units)


def coverage(report):
    """Require every number of the complete output files of every case."""
    expected = {name: (case.exit, expected_counts(case)) for name, case in CASES.items()}
    return phonon_text.coverage(report, expected, ("matdyn",))


def main():
    units = {}
    return pw_reference.compare_programs(
        __file__,
        __doc__,
        tools=("tools/phonon_files.py", "tools/phonon_modes.py", "tools/phonon_text.py", "tools/validate_crystal.py",
               "tools/validate_dynmat.py", "tools/validate_phonon.py", "tools/validate_q2r.py"),
        inputs=partial(input_files, units=units),
        acceptance=ACCEPTANCE,
        driver="PHonon/PH/matdyn.f90",
        execute=execute,
        compare=partial(phonon_text.compare_runs, judge=partial(judge, units=units)),
        phonon=("matdyn",),
    )


if __name__ == "__main__":
    oracle.cli(main, "matdyn")
