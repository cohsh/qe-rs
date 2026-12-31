#!/usr/bin/env python3
"""Compare interpolated phonon frequencies of whole calculations with QE 7.6 and with the Rust programs.

Each side computes the ground state, the response on a grid of q points, the force constants and
the frequencies at other q points. It runs pw.x, ph.x, q2r.x and matdyn.x, or qe-pw, q2r and
matdyn, one after the other in a fresh directory. Every program reads the files that the ones
before it wrote on the same side. The inputs are the same bytes on both sides. The other PHonon
drivers compare each program alone and all messages.

The acceptance below was fixed before the first run.

Exact: the exit status, the names of the written files, their text and integers, and the columns
and forms of the real numbers.

Geometry: the rule of phonon_files.

Force constants: validate_phonon accepts a change of m in the real and in the imaginary part of
each element of the dynamical matrices and of t in each element of the dielectric tensor and of
the effective charges. A force constant is the average of an element over the grid times phase
factors, so it changes at most by sqrt(2) m. In an insulator q2r.x subtracts a long-range part
first. In a model with the charges and the volume of MgO, changes of t in the dielectric tensor
and of 2 t in the charges move its elements by less than l = 1.0e-5 Ry/bohr^2, which is added.

Dielectric tensor and effective charges in the file of the force constants: t and 2 t. The simple
sum rule subtracts the average over the atoms from each charge.

Squared frequencies: the squares of the changes of all force constants add up to at most
(3 nat (sqrt(2) m + l))^2, and the projection of the acoustic sum rule cannot increase this sum.
The matrix at any q point is a sum over the N cells of the grid, so its norm changes at most by
3 nat sqrt(N) (sqrt(2) m + l), and by 3 nat l more when matdyn.x adds the long-range part. The
bound for the eigenvalues follows after a division by the smallest mass.

The displacements are not compared here, because this bound leaves many modes undistinguished.

The file with the representations also marks the points of high symmetry. The marks are left out.
matdyn.x compares the point group of the first point with an unset variable, except in an electric
field, and each of the other marks depends on the one before.

The first run did not compare the files for plots and with the representations. They were added
after it with these rules.
"""

from functools import partial
import math
import re
import shutil
from typing import NamedTuple

import oracle
import phonon_files
from phonon_modes import THZ, compare_frequencies, read
import phonon_text
from validate_crystal import changed
from validate_matdyn import compare_numbers, read_table
import validate_phonon as phonon
import validate_q2r as q2r


FOLDER = oracle.PROJECT / "tests/ph"
INPUTS = ("q2r.in", "matdyn.in")
GRID = b"nq1=2, nq2=2, nq3=2"
LONG_RANGE = 1.0e-5  # Ry/bohr^2
CONSTANTS = "crystal.fc"
FREQUENCIES = ("matdyn.freq", "matdyn.modes")
TABLE = "matdyn.freq.gp"  # the length of the path and the frequencies of each point
GROUPS = "matdyn.freq.rap"  # the representations of the modes
MARK = re.compile("[TF]$", re.MULTILINE)
POINTS = 5  # q points in the input of matdyn.x


class Case(NamedTuple):
    """One crystal on a grid of q points."""

    sample: str  # the direct PW input that supplies the ground state
    lightest: float  # smallest mass in atomic mass units
    grid: tuple = (2, 2, 2)
    degenerate: bool = False  # whether the response needs the low threshold of the cubic crystals
    metal: bool = False
    xml: bool = False

    @property
    def cells(self):
        return math.prod(self.grid)

    @property
    def constant(self):
        """The largest accepted change of a force constant."""
        return math.sqrt(2.0) * phonon.MATRIX + (0.0 if self.metal else LONG_RANGE)

    @property
    def square(self):
        """The largest accepted change of a squared frequency times the smallest mass."""
        return 3 * phonon.NAT * (math.sqrt(self.cells) * self.constant + (0.0 if self.metal else LONG_RANGE))

    @property
    def rules(self):
        return phonon_files.rules(self.constant, phonon.TENSOR) | dict(
            charges=phonon_text.nearby(2.0 * phonon.TENSOR))


CASES = {
    "si_c2h": Case("si-c2h", 28.0855),
    "mgo_sym": Case("mgo-sym", 15.999, degenerate=True),
    # A metal has neither a dielectric tensor nor charges.
    "al2_sym": Case("al2-sym", 26.98, grid=(1, 2, 2), metal=True, xml=True),
}
ACCEPTANCE = dict(
    before_printing={name: dict(force_constants=case.constant, tensors=phonon.TENSOR, charges=2.0 * phonon.TENSOR,
                                w2=f"{case.square} / (smallest mass * AMU_RY)") for name, case in CASES.items()},
    after_printing="one unit of the last digit in addition",
    geometry=phonon_files.ACCEPTANCE["geometry"],
    exact=["exit status", "names of the files", "text and integers", "columns and forms of the numbers"],
)
TENSOR = re.compile(r"( *-?\d+\.\d{12}){3}")
TAGS = {"IFC": "file_matrices", "EPSILON": "file_tensors", "Z_AT_": "charges"}


def input_files(source, report):
    """The inputs of all programs. Only the grid, the format and the threshold depend on the case."""
    texts = {}
    response = (FOLDER / "grid.in").read_bytes()
    for name, case in CASES.items():
        text = changed(response, GRID, ", ".join(f"nq{n}={size}" for n, size in enumerate(case.grid, 1)).encode())
        if case.degenerate:
            text = changed(text, b"tr2_ph=1.0d-14", b"tr2_ph=1.0d-18")
        texts[name] = named(case, "grid.in", text)
    samples = phonon.with_ground_state(source, report, {name: (CASES[name].sample, text)
                                                        for name, text in texts.items()})
    for name, files in samples.items():
        files.update((key, named(CASES[name], key, (FOLDER / key).read_bytes())) for key in INPUTS)
    return samples


def named(case, key, text):
    """Select the format of one input by the name of a file. q2r.x adds the extension to its output itself."""
    name = b"'crystal.fc'" if key == "matdyn.in" else b"'dyn'"
    return changed(text, name, name[:-1] + b".xml'") if case.xml else text


def execute(name, exe, reference, work, files, env):
    case = CASES[name]
    if reference:
        phonon.original_response(exe, work, case.sample, env)
    else:
        phonon.response(exe, work, env)
    if case.xml:
        # q2r.x expects this name. The public example renames the file as well.
        shutil.copyfile(work / "dyn0", work / "dyn0.xml")
    written = {}
    status = []
    for key, label in zip(INPUTS, ("Q2R", "MATDYN")):
        program = key.removesuffix(".in")
        program, label = (exe.with_name(f"{program}.x"), label) if reference else (exe.with_name(program), None)
        found = phonon_text.observe(program, label, work, env, files[key].decode())
        status.append(found["exit"])
        written |= found["files"]
    del written["stdout"]
    return dict(exit=max(status), files=written)


def kind(name, tag, line):
    """The rule of the real numbers in one line outside the modes."""
    if name.startswith(CONSTANTS):
        if name.endswith(".xml"):
            return next((rule for start, rule in TAGS.items() if tag.startswith(start)), "file_geometry")
        if q2r.CONSTANT.match(line):
            return "file_matrices"
        if TENSOR.fullmatch(line):
            return "file_tensors"
        if q2r.CHARGES.fullmatch(line):
            return "charges"
    return "file_geometry"


def separate(name, text):
    """Take the frequencies and the marks out of a file. The path is a sum of distances between the q points."""
    if name in FREQUENCIES:
        return read(text)
    if name == GROUPS:
        text = MARK.sub("", text)
    text, rows = read_table(text) if name == TABLE else (text, [])
    return text, dict(thz=[], cmm1=[number for _, *row in rows for number in row], path=[row[0] for row in rows])


def judge(check, name, left, right, units):
    case = CASES[name]
    error = case.square / (case.lightest * units["amu_ry"]) * (units["ry_to_thz"] / float(THZ)) ** 2
    for key in left:
        (text, modes), (other, found) = (separate(key, side[key]) for side in (left, right))
        if phonon_text.compare_lines(check, key, text, other, kind, case.rules):
            compare_frequencies(check, "w2", modes, found, error)
            compare_numbers(check, "file_geometry", case.rules["file_geometry"], modes.get("path", []),
                            found.get("path", []))


def expected_counts(case):
    """The number of judged values of each kind. One file has the frequencies in two units."""
    tensors = 0 if case.metal else 9
    return dict(file_matrices=(3 * phonon.NAT) ** 2 * case.cells, w2=4 * POINTS * 3 * phonon.NAT,
                file_tensors=tensors, charges=phonon.NAT * tensors)


def coverage(report):
    """Require every force constant and frequency of every crystal."""
    return phonon_text.coverage(report, {name: (0, expected_counts(case)) for name, case in CASES.items()},
                                ("ph", "q2r", "matdyn"))


def compare(cases, expected, actual, units):
    return phonon_text.compare_runs(cases, expected, actual, partial(judge, units=units))


def main():
    return phonon.run_comparison(
        __file__, __doc__, inputs=input_files, execute=execute, compare=compare, acceptance=ACCEPTANCE,
        tools=("tools/validate_dynmat.py", "tools/validate_matdyn.py", "tools/validate_phonon.py",
               "tools/validate_q2r.py"),
        phonon=("ph", "q2r", "matdyn"))


if __name__ == "__main__":
    oracle.cli(main, "Phonon interpolation")
