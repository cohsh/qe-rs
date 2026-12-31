#!/usr/bin/env python3
"""Compare the modes and all messages of the original dynmat.x and of the Rust program.

Both programs read the same namelist and the same dynamical matrix in separate fresh
directories. The matrices come from the public PHonon examples, in text and XML format. One
of them loses a diagonal block, the situation of the option remove_interaction_blocks. One
XML file receives the attributes and the Raman tensors that the examples of this format lack.
Every output file and the messages are compared line by line as described in phonon_text.

The acceptance below was fixed before the first run.

Exact: the exit status, the names of the output files, all text and integers, and the columns
and forms of all real numbers. The rules below apply to their values.

Numbers without a dependence on the eigenvectors, such as the crystal, the polarizability,
the sums over all modes and the deviation from a Hermitian matrix: one unit of the last digit.
The programs apply the same operations to the same decimals, so only the last rounding can
differ.

Norms of the changes by the sum rules: 1.0e-12 before printing. They are projections of
numbers below ten. A rule that holds already leaves a norm of rounding errors.

Error E of the squared frequencies w2: 1.0e-13 of the largest |w2|. The matrices have at most
12 rows. Changes of the atomic positions by their last bit, which imitate rounding errors in
the sum rules, move the w2 of these inputs by less than 1.0e-15 of the largest one, and
backward-stable solvers of this size add errors of the same order.

Frequencies: the signed squares differ at most by E before printing.

Eigenvectors: modes are one group if no gap between their w2 exceeds 1.0e7 E, a relative
distance of 1.0e-6. Inside a group every orthonormal basis is a valid result. Each printed
displacement is multiplied by the square roots of the masses and normalized, which recovers
the eigenvector e. The elements of the sum of e e^+ over a group differ at most by the rounding
of the printed numbers and by 4 E / gap, a bound for the rotation of the eigenvectors, where
gap is the distance to the next group. The files for molden and xcrysden contain absolute values
away from the zone center. Then only the diagonal elements are defined. The length of every
printed vector is one, or 0.1 for xcrysden, within the rounding of its numbers.

Activities: the infrared and the Raman activity of a mode and the anisotropic part of the
latter, which follows from the depolarization ratio, are quadratic in e. Their sums over a
group differ at most by the rounding of the printed numbers and by 4 E / gap times the sum over
all modes.

Mode charges: the same rule applies to the products of two components of the effective charge
and to the square of the plasma frequency. The contributions to the permittivity divide this
square by w2, which adds the relative error E / w2. A mode with |w2| below 1.0e7 E has a quotient
of two rounding errors there, which may be undefined. Only its columns are compared.

Not compared: the rotational sum rules of CO2, which example 15 applies. The atoms deviate by
1.0e-4 alat from a line, and the orthogonalization keeps a vector whose squared norm 1.5e-16 is
next to the threshold 1.0e-16 of the original. A change of the positions by their last bit moves
the squared frequencies by 14 percent of the largest one, so rounding errors decide the result.
"""

from fractions import Fraction
from functools import partial
import math
import re
from typing import NamedTuple

import oracle
from phonon_modes import THZ, Span, compare_vectors, degenerate_groups, meet, read
import phonon_text
import pw_reference
from validate_crystal import changed
from validate_phonon import constants


# The names of the output files, as in the program.
FILES = dict(filout="dynmat.out", fileig=" ", filmol="dynmat.mold", filxsf="dynmat.axsf")
INPUT = "dynmat.in"
EIGENVECTORS = "fileig='dynmat.eig'"


class Case(NamedTuple):
    """One run of dynmat.x on a matrix that a PHonon example provides."""

    matrix: str
    nat: int
    settings: str = ""
    raman: bool = False  # the file contains Raman tensors
    skew: bool = False  # the matrix is not Hermitian, which the program reports
    gamma: bool = True
    soft: int = 0  # modes without a restoring force
    exit: int = 0

    @property
    def fildyn(self):
        return "dyn.xml" if self.matrix.endswith(".xml") else "dyn"

    @property
    def files(self):
        """The names of the output files without those that the input leaves blank."""
        names = FILES | dict(re.findall(r"(\w+)='([^']*)'", self.settings))
        return {key: names[key] for key in FILES if names[key].strip()}

    def uses(self, *options):
        return any(f"{option}=.true." in self.settings for option in options)


ALAS = Case("example05/reference/alas.dynG", 2, raman=True)
POLAR = Case("GRID_recover_example/reference/alas.dyn1", 2)
AL = Case("example14/reference/al.dyn1", 1)
CO2 = Case("example15/reference/dmat.co2", 3)
ZNO = Case("example15/reference/dmat.zno", 4)
BN = Case("example17/reference/bn.disp.dyn1", 2)
XML = Case("GRID_example/reference_3/alas.dyn1.xml", 2)
CASES = {
    "alas": ALAS,
    "alas_direction": ALAS._replace(settings=f"asr='simple', q(1)=1.0, lperm=.true., {EIGENVECTORS}"),
    "alas_plasma": ALAS._replace(settings="asr='crystal', lplasma=.true.", soft=3),
    "alas_oblique": POLAR._replace(
        settings="asr='crystal', q(1)=0.5, q(2)=-0.25, q(3)=1.0, lplasma=.true.", soft=3),
    "alas_zero_dim": ALAS._replace(settings="asr='zero-dim', q(3)=1.0"),
    # One mass comes from the input and one from the file.
    "alas_masses": ALAS._replace(settings=f"amass(2)=70.0, {EIGENVECTORS}"),
    "alas_names": POLAR._replace(
        settings="filout='a.out', fileig='a.eig', ! two files with vectors\n filmol='a.mold', filxsf='a.axsf'"),
    "alas_screen": POLAR._replace(settings="filout=' ', filmol=' ', filxsf=' '"),
    "al": AL,
    # Without a frequency the contributions to the permittivity are undefined.
    "al_plasma": AL._replace(settings="asr='crystal', lplasma=.true.", soft=3),
    "bn_2d": BN._replace(settings="asr='simple', loto_2d=.true., q(1)=1.0, lperm=.true."),
    "co2": CO2._replace(settings=EIGENVECTORS, skew=True),
    "co2_simple": CO2._replace(settings="asr='simple', lperm=.true.", skew=True),
    "co2_crystal": CO2._replace(settings="asr='crystal', q(1)=1.0, q(3)=0.5, lplasma=.true.", soft=3),
    "zno": ZNO._replace(settings=EIGENVECTORS),
    "zno_one_dim": ZNO._replace(settings="asr='one-dim'"),
    "zno_axis_1": ZNO._replace(settings="asr='one-dim', axis=1"),
    "zno_axis_2": ZNO._replace(settings="asr='one-dim', axis=2"),
    "zno_zero_dim": ZNO._replace(settings="asr='zero-dim'"),
    "zno_open": ZNO._replace(settings=f"remove_interaction_blocks=.true., {EIGENVECTORS}"),
    # A wave vector with three different directions and one with degenerate modes.
    "alas_sigma": Case("GRID_recover_example/reference/alas.dyn6", 2, f"lperm=.true., {EIGENVECTORS}", gamma=False),
    "alas_lambda": Case("GRID_recover_example/reference/alas.dyn2", 2, EIGENVECTORS, gamma=False),
    "xml": XML,
    "xml_tensors": XML._replace(settings="asr='simple', lplasma=.true.", raman=True, soft=3),
    # Errors that stop the original.
    "missing_file": Case("", 0, exit=1),
    "missing_namelist": ALAS._replace(exit=1),
    "wrong_rule": ALAS._replace(settings="asr='all'", exit=1),
    "general_rule": Case("GRID_recover_example/reference/alas.dyn6", 2, "asr='simple'", exit=1),
}

NOISE = Fraction(1, 10**13)  # relative error of the squared frequencies
NORM = "(orig)||"
RULES = dict(decimals=phonon_text.nearby(0), norms=phonon_text.nearby("1.0e-12"))
ACCEPTANCE = dict(before_printing=dict(w2="1.0e-13 of the largest |w2|", norms="1.0e-12", others="0"),
                  after_printing="one unit of the last digit in addition",
                  modes="invariants of each group of modes with relative gaps below 1.0e-6",
                  exact=["exit status", "names of the files", "text and integers",
                         "columns and forms of the numbers"])


def without_block(text):
    """Remove the block that couples the last atom of ZnO to itself."""
    lines = text.splitlines(keepends=True)
    start = lines.index(b"    4    4\n") + 1
    zero = b"  ".join([b"  0.00000000  0.00000000"] * 3) + b"\n"
    return b"".join([*lines[:start], *[zero] * 3, *lines[start + 3:]])


def with_tensors(text):
    """Mark the dielectric properties as present and add tensors with the symmetry of zinc blende."""
    raman = ["<RAMAN_TENSOR_A2>"]
    for na, size in enumerate(("-5.2", "5.3"), 1):
        for kc in range(3):
            tag = f"RAMAN_S_ALPHA.{na}.{kc + 1}"
            rows = [" ".join(size if {i, j, kc} == {0, 1, 2} else "0.0" for i in range(3)) for j in range(3)]
            raman += [f"<{tag}>", *rows, f"</{tag}>"]
    tag = b"<DIELECTRIC_PROPERTIES"
    text = changed(text, tag + b">", tag + b' epsil="true" zstar="true" raman="true">')
    end = b"</DIELECTRIC_PROPERTIES>"
    return changed(text, end, "\n".join([*raman, "</RAMAN_TENSOR_A2>", ""]).encode() + end)


EDITS = dict(zno_open=without_block, xml_tensors=with_tensors)


def mass_roots(case, matrix, amu_ry):
    """The square roots of the masses of all atoms in atomic mass units."""
    if case.fildyn.endswith(".xml"):
        masses = [float(mass) for mass in re.findall(rb"<MASS\.\d+[^>]*>\s*(\S+)", matrix)]
        species = re.findall(rb'INDEX="(\d+)"', matrix)
    else:
        masses = [float(mass) / amu_ry for mass in re.findall(rb"^ +\d+ +'[^']*' +(\S+) *$", matrix, re.M)]
        species = re.findall(rb"^ +\d+ +(\d+)(?: +-?\d+\.\d{10}){3} *$", matrix, re.M)
    for nt, mass in re.findall(r"amass\((\d+)\)=([\d.]+)", case.settings):
        masses[int(nt) - 1] = float(mass)
    if len(species) != case.nat:
        raise ValueError(f"expected {case.nat} atoms, found {len(species)}")
    return [math.sqrt(masses[int(nt) - 1]) for nt in species]


def input_files(source, report, roots):
    """Return the files of each case and store the roots of its masses."""
    amu_ry = constants(source, report)["amu_ry"]
    samples = {}
    for name, case in CASES.items():
        files = {}
        if case.matrix:
            (matrix,) = phonon_text.pinned(source, report, "", [case.matrix]).values()
            files[case.fildyn] = EDITS.get(name, bytes)(matrix)
            roots[name] = mass_roots(case, matrix, amu_ry)
        command = "" if name == "missing_namelist" else f" &input fildyn='{case.fildyn}', {case.settings}\n /\n"
        samples[name] = files | {INPUT: command.encode()}
    return samples


def execute(name, exe, reference, work, files, env):
    program, label = (exe.with_name("dynmat.x"), "DYNMAT") if reference else (exe, None)
    # One case names the input file instead of using the standard input.
    if name == "alas_names":
        return phonon_text.observe(program, label, work, env, "", args=("-in", INPUT))
    return phonon_text.observe(program, label, work, env, files[INPUT].decode())


def anisotropy(activity, ratio):
    """The part beta^2 of the Raman activity 45 alpha^2 + 7 beta^2.

    The depolarization ratio is 3 beta^2 / (45 alpha^2 + 4 beta^2) and at most 3/4. It is
    undefined without an activity.
    """
    low, high = max(activity.low, Fraction(0)), max(activity.high, Fraction(0))
    if ratio is None:
        return Span(Fraction(0), high / 7)
    start, end = max(ratio.low, Fraction(0)), max(ratio.high, Fraction(0))
    return Span(low * start / (3 * (1 + start)), high * end / (3 * (1 + end)))


def compare_table(check, columns, left, right, groups):
    """Compare the sums over each group of quantities that are quadratic in the eigenvectors."""
    for field, quantity in columns.items():
        a, b = ([quantity(row) for row in side] for side in (left, right))
        total = Span.total(a).high
        for group in groups:
            pair = [Span.total(side[nu] for nu in group.modes) for side in (a, b)]
            meet(check, field, *pair, group.rotation * abs(total), len(group.modes))


def compare_charges(check, left, right, groups, error):
    """Compare the effective charges, the plasma frequencies and the contributions to the permittivity."""
    for i in range(1, 4):
        for j in range(1, i + 1):
            sides = [[Span.of(row[i]) * Span.of(row[j]) for row in side] for side in (left, right)]
            total = Span.total(Span.of(row[k]) * Span.of(row[k]) for row in left for k in (1, 2, 3)).high
            for group in groups:
                pair = [Span.total(side[nu] for nu in group.modes) for side in sides]
                meet(check, "charges", *pair, group.rotation * total, len(group.modes))
    compare_table(check, dict(plasma=lambda row: Span.of(row[4]) * Span.of(row[4])), left, right, groups)
    total = Span.total(Span.of(row[4]) * Span.of(row[4]) for row in left).high
    for group in groups:
        if not group.soft:
            pair = [Span.total(Span.of(side[nu][5]) for nu in group.modes) for side in (left, right)]
            slack = (group.rotation + error / group.lowest) * total / group.lowest
            meet(check, "permittivity", *pair, slack, len(group.modes))


def compare_forms(check, left, right, vanishes):
    """Compare the forms of the last numbers of all rows.

    The number may be a quotient and undefined if its denominator `vanishes(nu, row)`.
    """
    for nu, rows in enumerate(zip(left, right, strict=True)):
        units = [str(row[-1].unit) if row[-1] else "" for row in rows]
        passed = (all(unit or vanishes(nu, row) for unit, row in zip(units, rows))
                  and ("" in units or units[0] == units[1]))
        check.record("forms", passed, 0.0, *units)


def compare_modes(check, case, left, right, roots):
    """Compare the numbers of all files that depend on the eigenvectors."""
    main = left[case.files.get("filout", "stdout")]
    spectrum = [Fraction(x.value) * abs(Fraction(x.value)) for x in main["cmm1"][:3 * case.nat]]
    error = NOISE * max(map(abs, spectrum))
    groups = degenerate_groups(spectrum, error)
    soft = {nu for group in groups if group.soft for nu in group.modes}
    for key, ref in left.items():
        compare_forms(check, ref["activities"], right[key]["activities"], lambda nu, row: not row[3].value)
        compare_forms(check, ref["charges"], right[key]["charges"], lambda nu, row: nu in soft)
    if check.failed:
        return
    weights = [root for root in roots for _ in range(3)]
    for key, ref in left.items():
        got = right[key]
        for unit, scale in (("thz", THZ), ("cmm1", 1)):
            column = int(unit == "thz")
            tables = [[*side[unit], *(row[column] for row in side["activities"]),
                       *(row[0] for row in side["charges"] if unit == "cmm1")] for side in (ref, got)]
            for pair in zip(*tables, strict=True):
                ends = [[x * abs(x) for x in (span.low, span.high)] for span in map(Span.of, pair)]
                meet(check, "w2", *(Span(*x) for x in ends), error * scale**2)
        if ref["vectors"]:
            normal = key == case.files.get("fileig")
            moduli = not case.gamma and len(ref["vectors"][0]) == len(weights)
            compare_vectors(check, ref["vectors"], got["vectors"], groups,
                            [1.0] * len(weights) if normal else weights, moduli)
        if ref["activities"]:
            columns = dict(infrared=lambda row: Span.of(row[2]))
            if case.raman:
                columns |= dict(
                    raman=lambda row: Span.of(row[3]),
                    depolarization=lambda row: anisotropy(Span.of(row[3]), row[4] and Span.of(row[4])))
            compare_table(check, columns, ref["activities"], got["activities"], groups)
        if ref["charges"]:
            compare_charges(check, ref["charges"], got["charges"], groups, error)


def expected_counts(case):
    """The number of judged values of each kind in complete output files."""
    if case.exit:
        return {}
    files = case.files
    modes = 3 * case.nat
    vectors = modes * (len(files) + ("filout" not in files))
    projected = re.search("asr='(crystal|one-dim|zero-dim)'", case.settings) is not None
    plasma = modes * case.uses("lplasma")
    raman = modes * case.raman
    return dict(
        w2=modes * (2 + 2 * ("fileig" in files) + ("filmol" in files) + 2 * case.gamma) + plasma,
        vectors=vectors, lengths=vectors, norms=2 * projected,
        forms=modes * case.gamma + plasma, infrared=modes * case.gamma, raman=raman, depolarization=raman,
        charges=6 * plasma, plasma=plasma, permittivity=plasma and modes - case.soft,
        # The wave vectors, the crystal in two files, the factors and tensors of the messages.
        decimals=(3 * (1 + ("fileig" in files)) + 3 * case.nat * ("filmol" in files)
                  + (9 + 3 * case.nat * modes) * ("filxsf" in files) + 2 * case.skew
                  + case.gamma * (10 + case.raman + 18 * case.uses("lperm", "lplasma"))),
    )


def judge(check, name, left, right, roots):
    case = CASES[name]
    sides = [{key: read(text) for key, text in files.items()} for files in (left, right)]
    for key, (text, _) in sides[0].items():
        phonon_text.compare_lines(check, key, text, sides[1][key][0],
                                  lambda name, tag, line: "norms" if NORM in line else "decimals", RULES)
    if check.failed or case.exit:
        return
    compare_modes(check, case, *({key: modes for key, (_, modes) in side.items()} for side in sides), roots[name])
    counts = {field: check.counts.get(field, 0) for field in expected_counts(case)}
    if not check.failed and counts != expected_counts(case):
        raise ValueError(f"{name}: incomplete output {counts}")


def coverage(report):
    """Require every number of the complete output files of every case."""
    expected = {name: (case.exit, expected_counts(case)) for name, case in CASES.items()}
    return phonon_text.coverage(report, expected, ("dynmat",))


def main():
    roots = {}
    return pw_reference.compare_programs(
        __file__,
        __doc__,
        tools=("tools/phonon_modes.py", "tools/phonon_text.py", "tools/validate_crystal.py",
               "tools/validate_phonon.py"),
        inputs=partial(input_files, roots=roots),
        acceptance=ACCEPTANCE,
        driver="PHonon/PH/dynmat.f90",
        execute=execute,
        compare=partial(phonon_text.compare_runs, judge=partial(judge, roots=roots)),
        phonon=("dynmat",),
    )


if __name__ == "__main__":
    oracle.cli(main, "dynmat")
