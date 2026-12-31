#!/usr/bin/env python3
"""Compare the force constants and all messages of the original q2r.x and of the Rust program.

Both programs read the same bytes in separate fresh directories: the dynamical matrices of
the public PHonon examples, in text and XML format, with and without macroscopic fields and
matrices of phonon linewidths. Every output file and the messages are compared line by line as
described in phonon_text.

The acceptance below was fixed before the first run.

Exact: the exit status, the names of the output files, all text, all integers and all numbers
that the program copies from its input or derives from the lattice alone, which are the q
points, the crystal, the masses, the dielectric tensor and the Ewald parameter.

Force constants and transformed linewidth matrices: 1.0e-14 before printing, in Ry/bohr^2 for
the force constants. The largest elements are about one. A transform adds up to 64 values, so
binary64 roundoff is near 1e-15 for the most unfavourable signs. The long-range part sums at
most a few thousand terms below 0.1, which adds errors of the same size. The programs print 12
digits in text files and 16 in XML files.

Effective charges after the sum rule and the norm of their change: 1.0e-14 before printing.
They are projections of at most 18 numbers below ten.

Sum of the imaginary parts: at most 2304 elements enter, each with roundoff near 1e-17. Their
sum may differ by 1.0e-12, the threshold of the original between success and a warning. The
message of success stands for a sum between zero and this threshold and is compared as zero,
which doubles the allowance.
"""

from functools import partial
import re
import shutil
from typing import NamedTuple

import oracle
import phonon_text
import pw_reference


class Case(NamedTuple):
    """One run of q2r.x on files that a PHonon example provides."""

    folder: str
    fildyn: str  # common part of the names of the matrices, before the number
    nr: tuple  # grid of q points
    nfile: int  # files of the grid
    nat: int
    settings: str = ""
    order: tuple = ()  # files named in the input instead of the file with the grid
    suffix: str = ""  # of the names of the matrices
    sigmas: int = 0  # broadenings with linewidth matrices
    exit: int = 0

    @property
    def cells(self):
        """Numbers of one matrix on the grid, which are the lines of its text file."""
        nr1, nr2, nr3 = self.nr
        return 9 * self.nat**2 * nr1 * nr2 * nr3

    @property
    def constants(self):
        """Force constants and linewidth matrices in all output files."""
        if self.exit:
            return 0
        return self.cells * (1 + ("write_lr=.true." in self.settings) + self.sigmas)

    @property
    def command(self):
        settings = f"fildyn='{self.fildyn}{self.suffix}', flfrc='crystal.fc', {self.settings}"
        lines = ["&input", settings, "/"]
        if self.order:
            lines += [" ".join(map(str, self.nr)), str(len(self.order))]
            lines += [f"{self.fildyn}{number}" for number in self.order]
        return "\n".join(lines) + "\n"


ALAS = Case("GRID_recover_example/reference", "alas.dyn", (4, 4, 4), 8, 2)
XML = ALAS._replace(folder="GRID_example/reference_3", suffix=".xml")
AL = Case("example14/reference", "al.disp.dyn", (4, 4, 4), 8, 1)
BN = Case("example17/reference", "bn.disp.dyn", (8, 8, 1), 10, 2)
CASES = {
    "alas": ALAS._replace(settings="zasr='simple'"),
    "alas_none": ALAS,
    "alas_long_range": ALAS._replace(settings="zasr='crystal', write_lr=.true."),
    "alas_zero_dim": ALAS._replace(settings="zasr='zero-dim'"),
    "alas_2d": ALAS._replace(settings="zasr='simple', loto_2d=.true., write_lr=.true."),
    # The input supplies the grid and the names of the files.
    "alas_list": ALAS._replace(settings="zasr='simple'", order=(1, 8, 2, 7, 3, 6, 4, 5)),
    # A single cell has its rotation axis along z, which the fcc lattice makes doubtful.
    "alas_one_dim": ALAS._replace(settings="zasr='one-dim'", nr=(1, 1, 1), order=(1,)),
    "alas_xml": XML._replace(settings="zasr='simple'"),
    "alas_xml_long_range": XML._replace(settings="zasr='crystal', write_lr=.true."),
    # Only the first file decides whether an XML crystal has macroscopic fields.
    "alas_xml_unordered": XML._replace(order=(2, 1, 3, 4, 5, 6, 7, 8)),
    "al": AL._replace(settings="zasr='simple'"),
    "bn": BN._replace(settings="zasr='simple', loto_2d=.true."),
    "bn_long_range": BN._replace(settings="zasr='crystal', loto_2d=.true., write_lr=.true."),
    "diamond": Case("example19/reference", "diam.dyn", (3, 3, 3), 4, 2, "zasr='crystal'"),
    "al_linewidth": Case("Recover_example/reference_1", "al.dyn", (4, 4, 4), 8, 1,
                         "zasr='simple', la2F=.true.", sigmas=10),
    # Errors that stop the original.
    "missing_points": ALAS._replace(order=(1, 2, 3, 4, 5, 6, 7), exit=1),
    "repeated_point": ALAS._replace(order=(1, 2, 2), exit=1),
    "wrong_rule": ALAS._replace(settings="zasr='all'", exit=1),
    "missing_file": ALAS._replace(order=(1, 9), exit=1),
}
LINEWIDTHS = "a2Fq2r."
SUCCESS = "fft-check success (sum of imaginary terms < 10^-12)"
WARNING = "fft-check warning: sum of imaginary terms = "
CONSTANT = re.compile(r"( *\d+){3}  [- ]\d\.\d{11}E")
CHARGES = re.compile(r"( *-?\d+\.\d{7}){3}")
NOISE = dict(force_constants="1.0e-14", charges="1.0e-14", imaginary="2.0e-12")
RULES = dict(exact=phonon_text.same, **{field: phonon_text.nearby(noise) for field, noise in NOISE.items()})
ACCEPTANCE = dict(before_printing=NOISE, after_printing="one unit of the last digit in addition",
                  exact=["exit status", "names of the files", "text and integers",
                         "columns and forms of the numbers", "numbers of all other lines"])


def input_files(source, report):
    samples = {}
    for name, case in CASES.items():
        numbers = sorted({*range(1, case.nfile + 1)} & {*case.order}) if case.order else range(1, case.nfile + 1)
        names = [f"{case.fildyn}{number}{case.suffix}" for number in numbers]
        files = phonon_text.pinned(source, report, case.folder, names)
        if not case.order:
            (grid,) = phonon_text.pinned(source, report, case.folder, [f"{case.fildyn}0"]).values()
            # The XML example renames this text file.
            files[f"{case.fildyn}0{case.suffix}"] = grid
        for isig in range(51, 51 + case.sigmas):
            names = [f"elph_dir/{LINEWIDTHS}{isig}.{number}" for number in numbers]
            files |= phonon_text.pinned(source, report, case.folder, names)
        samples[name] = files | {"q2r.in": case.command.encode()}
    return samples


def execute(name, exe, reference, work, files, env):
    linewidths = [filename for filename in files if filename.startswith(LINEWIDTHS)]
    if linewidths:
        (work / "elph_dir").mkdir()
        for filename in linewidths:
            shutil.copyfile(work / filename, work / "elph_dir" / filename)
    program, label = (exe.with_name("q2r.x"), "Q2R") if reference else (exe, None)
    command = files["q2r.in"].decode()
    # One case names the input file instead of using the standard input.
    if name == "al":
        return phonon_text.observe(program, label, work, env, "", args=("-in", "q2r.in"))
    return phonon_text.observe(program, label, work, env, command)


def kind(name, tag, line):
    """The rule of the real numbers in one line of a file."""
    if name == "stdout":
        if WARNING in line:
            return "imaginary"
        return "charges" if line.startswith("  Norm of the difference") else "exact"
    if name.endswith(".xml"):
        if tag in ("IFC", "IFC_LR"):
            return "force_constants"
        return "charges" if tag.startswith("Z_AT_") else "exact"
    if CONSTANT.match(line):
        return "force_constants"
    return "charges" if CHARGES.fullmatch(line) else "exact"


def judge(check, _, left, right):
    for name in left:
        sides = [side[name].replace(SUCCESS, WARNING + "0.000000E+00") for side in (left, right)]
        phonon_text.compare_lines(check, name, *sides, kind, RULES)


def coverage(report):
    """Require every force constant and the sum of the imaginary parts of every transform."""
    expected = {name: (case.exit, dict(force_constants=case.constants,
                                       imaginary=0 if case.exit else 1 + case.sigmas))
                for name, case in CASES.items()}
    return phonon_text.coverage(report, expected, ("q2r",))


def main():
    return pw_reference.compare_programs(
        __file__,
        __doc__,
        tools=("tools/phonon_text.py",),
        inputs=input_files,
        acceptance=ACCEPTANCE,
        driver="PHonon/PH/q2r.f90",
        execute=execute,
        compare=partial(phonon_text.compare_runs, judge=judge),
        phonon=("q2r",),
    )


if __name__ == "__main__":
    oracle.cli(main, "q2r")
