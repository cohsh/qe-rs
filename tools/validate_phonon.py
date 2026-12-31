#!/usr/bin/env python3
"""Compare phonons at one wave vector from serial pw.x and ph.x with one qe-pw --ph run.

Both sides receive the same PW input, pseudopotential and phonon input bytes in
separate fresh directories. The reference runs unmodified pw.x and then ph.x. The
candidate computes the ground state and the response in one process. The reference
observables come from the restart files, the XML dynamical matrix and the text that
ph.x writes by itself.

The acceptance below was fixed before the first run. The cells with point symmetry
were added later, then the cells with the PBE functional and the metals, then the names
of the representations, then the wave vectors away from the zone center and the new grid
of k points, then the response to an electric field, then the effective charges from the
displacements, then the files that the programs write. The rules of each addition were fixed
before any run with it, except for the names of the displacement patterns, which QE 7.6 does
not print. The first run with other
wave vectors showed that the original does not determine the history in the cubic crystals.
It is no longer judged there, as the last rule explains. No limit has changed.

Exact: the q point, the order of the small group of q and its time reversal, the
number of representations and their dimensions, the number of DFPT iterations of
each representation of dimension one, alpha_mix at its three printed decimals and
the SCF stopping iteration. With search_sym also the point group and the range and the
label of every normal mode. One symmetric cell keeps search_sym=.false. and must report
no names. Neither may the nonsymmorphic crystal at its zone boundary, where the original
switches the classification off. The orders of the crystal group and of the small group
of q and the size of the star of q follow from the cell and are required of both programs.

Star of q: as many wave vectors as the original writes, in the same order and starting at
q, each component within 1.0e-13 in units of 2 pi / alat, the rule of the k points in the
direct PW comparison. The members -q that only time reversal supplies are included.

Bands at k and k+q: away from the zone center, and with a new grid of k points, both
programs diagonalize the Hamiltonian of the converged potential once more. The number,
the order and the plane waves of the k points are exact. Coordinates, weights, energies
and the occupations of an insulator follow the direct PW comparison, 1.0e-13, 1.0e-14,
3.0e-6 Ry and 1.0e-14. The Fermi energy follows the energies, from which it is
interpolated. The occupation of a metal has at most the slope 2 * 0.76 / degauss, with
the largest weight 2 and the largest value 0.76 of the smearing functions used here. The
errors of the level and of the Fermi energy allow 2.3e-4 with degauss = 0.04 Ry.

Names of the displacement patterns: QE 7.6 does not write them to the file that carries
the patterns, so its list of representations shows blanks. The patterns and the normal
modes span the same displacements, whose decomposition into irreducible representations
is unique. Each name of a pattern must therefore occur, counted with the dimension, as
often as among the labels of the original modes.

Patterns: every representation spans the same displacements in both programs. Each
real and imaginary part of its projector, the sum of u u^+ over its patterns, agrees
within 1.0e-9. The original groups the eigenvectors of a random matrix and separates
eigenvalues with a relative gap above 1e-4, so binary64 roundoff moves a projector by
about 1e-11. In a crystal without point symmetry both programs use the Cartesian
displacements, and the reference must report exactly that basis.

Dynamical matrices (after dynmat0, after each representation, and the Cartesian matrices
of the star of q): each real and imaginary part within 3.0e-6 Ry/bohr^2. They
are first-order quantities of a ground state converged to 1e-12 Ry and follow the
rule of the eigenvalues in the direct PW comparison. The matrices in the pattern
basis are first taken to the Cartesian displacements with the patterns of the program
that wrote them, u D u^+. The identity patterns leave their elements unchanged.

Electric field: every element of the dielectric tensor and of the effective charges, dP/du
from the response to the field and dF/dE from the response to the displacements, within
1.0e-5, the five decimals to which ph.x prints the charges. A tensor that the input does
not request must be absent.

Squared frequencies: within 3.0e-6 * 3 nat / (smallest mass in Ry atomic units),
in Ry^2. An eigenvalue of the mass-scaled Hermitian matrix moves by at most the
norm of its perturbation, which this bound takes from the element tolerance. The
reference value is the signed square of the XML frequency. Frequencies are
reported and not judged, because their error has no bound near zero.

Fermi energy shift of a metal at the zone center at every iteration: each real and
imaginary part within 1.0e-6 Ry/bohr + 1.0e-3 times the reference, the rule of the
residual norm below. The shift is another first-order quantity of the iteration and has
five printed digits.

Iteration history: thresh within 1e-3 relative (four printed digits), the residual
norm sqrt(|ddv_scf|^2) within 1.0e-6 + 1.0e-3 times the reference (a first-order
quantity limited by the square root of the SCF threshold and by the printed
digits), the average solver iteration count within 0.05 (one printed decimal) and
the Ewald alpha within 5e-5 (four printed decimals). Both programs apply the electric
field along the crystal axes, so its history follows the same rules, with an exact number
of iterations. Roundoff selects the basis of the patterns of a representation of higher
dimension. The solver stops each equation separately, so the truncation errors below its
threshold depend on that basis. The history of such a representation, with its Fermi
energy shifts, is reported and not judged. Its matrices are.

Roundoff also selects the basis of degenerate bands, for each of which the solver stops
separately. In the cubic crystals symmetry joins occupied bands at the k points. The O0 and O3
builds of the original differ there by two percent in the last value of thresh for a
representation of dimension one, twenty times its rule. All histories of these
crystals are reported and not judged. Their inputs have tr2_ph=1.0d-18 instead of 1.0d-14, so
that the truncation errors stay below the unchanged rule of the matrices. Both programs must
find two occupied bands of a k point within 3.0e-6 Ry, the rule of the energies, in every one of
these crystals. Bands also coincide in some inputs with nosym=.true., whose histories are judged.

Written files: both programs write the same files, whose numbers follow the rules of
phonon_files. Its rules for the matrices, the tensors and the squared frequencies are those above.
The displacements of the modes occur only there.
"""

from collections import Counter
from fractions import Fraction
from functools import partial
from itertools import pairwise, product, repeat
import math
from pathlib import Path
import re
from typing import NamedTuple
from xml.etree import ElementTree

import oracle
import phonon_files
from phonon_modes import THZ
import pw_reference
import validate_crystal as crystal


GAMMA = "0.0 0.0 0.0"


class Cell(NamedTuple):
    """One phonon case with the orders that follow from its symmetry."""

    sample: str  # the direct PW input that supplies the ground state
    q: str = GAMMA  # wave vector in units of 2 pi / alat
    crystal: int = 1  # operations of the crystal
    group: int = 1  # operations of the small group of q
    star: int = 1  # wave vectors with a matrix, including -q
    named: bool = True  # whether the original classifies the modes
    settings: str = ""  # further settings of the phonon input
    redone: bool = False  # whether the zone center is a later point of a list
    listed: int = 0  # q points in the list that the first computed point receives
    plotted: int = 0  # q points along lines, whose frequencies have a file of their own

    @property
    def vector(self):
        return tuple(map(float, self.q.split()))

    @property
    def nscf(self):
        """Whether the original computes the bands once more."""
        return self.q != GAMMA or self.redone or "nk1" in self.settings

    @property
    def degenerate(self):
        """Whether the operations join occupied bands at the k points, which compare_point verifies."""
        return self.crystal == 48

    @property
    def metal(self):
        return self.sample in crystal.METALS

    @property
    def shifted(self):
        """Whether the Fermi energy of the cell moves."""
        return self.metal and self.q == GAMMA

    @property
    def field(self):
        """Whether the original solves the response to an electric field."""
        return "epsil=.true." in self.settings

    @property
    def tensors(self):
        """The requested dielectric tensor and effective charges."""
        requested = dict(epsilon=self.field, zstareu=self.field and "zeu=.false." not in self.settings,
                         zstarue="zue=.true." in self.settings)
        return tuple(name for name, wanted in requested.items() if wanted)

    def files(self, iq=None):
        """The names of the files of this point, which has the number `iq` in a list."""
        return phonon_files.names(iq, listed=self.listed, plotted=self.plotted)


# The direct comparison checks the complete SCF observables of the same PW input bytes.
CASES = {
    "si": Cell("si"),
    "si_inv": Cell("si-inv"),
    "si_nlcc": Cell("si-nlcc"),
    "mgo_pz": Cell("mgo-pz"),
    "si_c2h": Cell("si-c2h", crystal=4, group=4),
    "si_sym": Cell("si-sym", crystal=48, group=48),
    "mgo_pz_sym": Cell("mgo-pz-sym", crystal=48, group=48, named=False, settings="search_sym=.false."),
    "mgo": Cell("mgo"),
    "si_nlcc_pbe": Cell("si-nlcc-pbe"),
    "mgo_sym": Cell("mgo-sym", crystal=48, group=48),
    "al2": Cell("al2-gaussian"),
    "al2_mv": Cell("al2-mv"),
    "al2_sym": Cell("al2-sym", crystal=8, group=8),
    # A new grid of k points at the zone center.
    "si_sym_grid": Cell("si-sym", crystal=48, group=48, settings="nk1=3, nk2=3, nk3=3"),
    # General wave vectors. Without an operation from q to -q the file also has -q.
    "si_q": Cell("si", "0.1 0.25 0.45", star=2),
    "si_nlcc_pbe_q": Cell("si-nlcc-pbe", "0.25 0.25 0.0", star=2),
    "al2_mv_q": Cell("al2-mv", "0.25 0.1 0.0", star=2),
    "si_c2h_q": Cell("si-c2h", "0.3 -0.1 0.2", crystal=4, star=4),
    # A line of the zone with an explicit list of k points.
    "si_list_delta": Cell("si-list-sym", "0.0 0.0 0.5", crystal=48, group=8, star=6),
    # The zone boundary, where q and -q are equivalent. Time reversal joins the small
    # group of the first two cells.
    "si_inv_l": Cell("si-inv", "0.5 0.5 0.5"),
    "si_c2h_l": Cell("si-c2h", "0.5 0.5 0.5", crystal=4, group=4),
    "si_sym_x": Cell("si-sym", "0.0 0.0 1.0", crystal=48, group=16, star=3, named=False),
    "mgo_sym_l": Cell("mgo-sym", "0.5 0.5 0.5", crystal=48, group=12, star=4),
    "mgo_pz_sym_x": Cell("mgo-pz-sym", "0.0 0.0 1.0", crystal=48, group=16, star=3,
                         settings="nk1=4, nk2=4, nk3=4, k1=1, k2=1, k3=1"),
    "al2_sym_y": Cell("al2-sym", "0.0 0.5 0.0", crystal=8, group=4, star=2),
    # The response to an electric field precedes the displacements.
    "mgo_pz_field": Cell("mgo-pz", settings="epsil=.true."),
    "si_c2h_field": Cell("si-c2h", crystal=4, group=4, settings="epsil=.true."),
    "si_nlcc_pbe_field": Cell("si-nlcc-pbe", settings="epsil=.true., zue=.true."),
    "mgo_sym_field": Cell("mgo-sym", crystal=48, group=48, settings="epsil=.true."),
    "si_sym_grid_field": Cell("si-sym", crystal=48, group=48,
                              settings="nk1=3, nk2=3, nk3=3, epsil=.true., zeu=.false."),
    # The effective charges from the response to the displacements.
    "mgo_pz_zue": Cell("mgo-pz", settings="zue=.true."),
    "si_c2h_charges": Cell("si-c2h", crystal=4, group=4, settings="epsil=.true., zue=.true."),
}
NAT = 2  # atoms in every input cell
MODES = 3 * NAT
ATOMS, AXES = (range(1, size + 1) for size in (NAT, 3))


class Tensor(NamedTuple):
    """A dielectric tensor (field, field) or effective charges of the atoms.

    The charges dP/du have the indices (field, displacement, atom) and dF/dE has
    (displacement, field, atom).
    """

    record: str  # of qe-pw
    cells: list  # the one-based indices in the order of the original restart file
    done: str  # the flag and the tag in this file
    tag: str


TENSORS = dict(
    epsilon=Tensor("ph_epsil", [(i, j) for j, i in product(AXES, AXES)],
                   "DONE_ELECTRIC_FIELD", "DIELECTRIC_CONSTANT"),
    zstareu=Tensor("ph_zeu", [(i, j, na) for na, j, i in product(ATOMS, AXES, AXES)],
                   "DONE_EFFECTIVE_CHARGE_EU", "EFFECTIVE_CHARGES_EU"),
    # The array zstarue(3,nat,3) has the atom before the field.
    zstarue=Tensor("ph_zue", [(i, j, na) for j, na, i in product(AXES, ATOMS, AXES)],
                   "DONE_EFFECTIVE_CHARGE_PH", "EFFECTIVE_CHARGES_UE"),
)
PH_INPUT = "tests/ph/gamma.in"
PHONON = "phonon.in"  # its name in the directory of a run
# ph.x keeps its restart files under outdir/_ph<image>/<prefix>.phsave and the bands of
# its own run next to them.
SAVE = "_ph0/crystal.phsave"
BANDS = "crystal.save/data-file-schema.xml"
MATRIX = 3.0e-6
TENSOR = 1.0e-5
ENERGY = crystal.EXTRA_LIMITS["nscf"]
# Absolute and relative allowance. The reference scales the relative part.
LIMITS = dict(
    patterns=(1.0e-9, 0.0),
    dyn0=(MATRIX, 0.0),
    rec=(MATRIX, 0.0),
    phi=(MATRIX, 0.0),
    **dict.fromkeys(TENSORS, (TENSOR, 0.0)),
    ewald_alpha=(5.0e-5, 0.0),
    thresh=(0.0, 1.0e-3),
    residual=(1.0e-6, 1.0e-3),
    fermi_shift=(1.0e-6, 1.0e-3),
    star=(crystal.LIMITS["k"], 0.0),
    nscf=(ENERGY, 0.0),
    nscf_fermi=(ENERGY, 0.0),
    fractional=(2.3e-4, 0.0),
    **{field: (crystal.LIMITS[field], 0.0) for field in ("k", "weight", "occupation")},
)
AVERLT = Fraction(1, 20)
# Smallest accepted size of the largest Fermi energy shift of a metal cell, in Ry/bohr.
SHIFTED = 1.0e-4
STEP_FIELDS = ("thresh", "alpha_mix", "residual", "averlt")
RULES = {field: oracle.core.Rule("absolute_relative", atol=a, rtol=r) for field, (a, r) in LIMITS.items()}
RULES["etot"] = crystal.RULES["etot"]
FILE_RULES = phonon_files.rules(MATRIX, TENSOR)
ACCEPTANCE = dict(
    absolute_relative={field: list(pair) for field, pair in LIMITS.items()},
    etot=crystal.LIMITS["etot"],
    w2=dict(matrix=MATRIX, rule="matrix * 3 nat / (smallest mass * AMU_RY), reported for each case"),
    averlt=float(AVERLT),
    files=phonon_files.ACCEPTANCE,
    exact=["q point", "small group", "star size", "k points and plane waves of the bands",
           "representations", "perturbations", "DFPT iterations",
           "alpha_mix at three decimals", "SCF steps", "point group and labels of the modes",
           "multiplicity of each representation among the patterns and the original modes",
           "names, text and integers of the written files"],
    history="judged for the electric field and the representations of dimension one without degenerate bands",
    reported=["frequencies", "history of the other representations and of the cubic crystals"],
)
# Leading one-based indices, integers and binary64 values of each qe-pw phonon record.
RECORDS = {
    "ph_xq": (0, 0, 3),
    "ph_ewald_alpha": (0, 0, 1),
    "ph_group": (0, 2, 0),
    "ph_nirr": (0, 1, 0),
    "ph_npert": (1, 1, 0),
    "ph_u": (2, 0, 2),
    "ph_dyn0": (2, 0, 2),
    "ph_iter": (2, 0, 4),
    "ph_def": (3, 0, 2),
    "ph_iter_e": (1, 0, 4),
    "ph_epsil": (2, 0, 1),
    "ph_zeu": (3, 0, 1),
    "ph_zue": (3, 0, 1),
    "ph_rec": (3, 0, 2),
    "ph_star": (1, 0, 3),
    "ph_phi": (5, 0, 2),
    "ph_w2": (1, 0, 1),
    "ph_freq": (1, 0, 2),
}
# phescf.f90 encloses the iterations of the electric field in this pair of lines.
FIELD = ("Electric Fields Calculation", "End of electric fields calculation")
# phqscf.f90, dfpt_kernels.f90, efermi_shift.f90 and d2ionq.f90 write these lines.
HEADING = re.compile(r"Representation #\s*(\d+) (?:mode #\s*(\d+)|modes #((?:\s*\d+){2,}))$")
ITERATION = re.compile(r"iter #\s*(\d+) total cpu time :\s*\S+ secs\s+av\.it\.:\s*(\S+)$")
RESIDUAL = re.compile(r"thresh=\s*(\S+) alpha_mix =\s*(\S+) \|ddv_scf\|\^2 =\s*(\S+)$")
SHIFT = re.compile(r"Pert\. #\s*(\d+): Fermi energy shift \(Ry\) =\s*(\S+)\s+(\S+)$")
EWALD = re.compile(r"Alpha used in Ewald sum =\s*(\S+)$")
# find_mode_sym.f90 writes the point group and the labels of the modes, phq_summary.f90 the
# list of the representations. A label holds a name of 15 characters and the activity.
POINT_GROUP = re.compile(r"Mode symmetry, (.{11}) point group:$")
NAME = re.compile(r"Representation\s+(\d+)\s+(\d+) modes -(.*)  To be done$")
LABEL = re.compile(r"freq \(\s*(\d+)-\s*(\d+)\) =\s*\S+  \[cm-1\]   --> (.+)$")
NAME_WIDTH = 15


def expected_counts(cell, npert, steps, points, field=0):
    """Observation counts of one q point whose representations took the given iterations.

    `points` is the number of k points, with their partners k+q, of the bands that ph.x computes
    and `field` the number of iterations of the electric field.
    """
    square = 2 * MODES * MODES
    single = [count for size, count in zip(npert, steps, strict=True) if size == 1 and not cell.degenerate]
    if cell.field and not cell.degenerate:
        single.append(field)
    judged = dict(iterations=len(single), **dict.fromkeys(STEP_FIELDS, sum(single))) if single else {}
    if cell.shifted and single:
        judged["fermi_shift"] = 2 * sum(single)
    judged |= {name: len(TENSORS[name].cells) for name in cell.tensors}
    if cell.named:
        judged["names"] = 1 + 2 * MODES
    if cell.nscf:
        states = points * crystal.band_count(cell.sample)
        judged |= {"k": 3 * points, "weight": points, "nscf": states, "nscf_fermi": 1,
                   "fractional" if cell.metal else "occupation": states}
    # The file has the tensors only if both responses to the field were requested.
    judged |= phonon_files.expected_counts(NAT, len(crystal.CASES[cell.sample][0]), cell.star,
                                           tensors="zstareu" in cell.tensors, listed=cell.listed,
                                           plotted=cell.plotted)
    return dict(etot=1, ewald_alpha=1, patterns=len(npert) * square, dyn0=square, rec=len(npert) * square,
                star=3 * cell.star, phi=cell.star * square, w2=MODES, **judged)


def coverage(report, cells=None, count=None):
    """Require every q point, both phonon references and all fixed observation counts.

    `cells` holds the cell of each compared q point by its label and `count` the number of inputs.
    """
    cells = CASES if cells is None else cells
    builds = report["reference_builds"]
    if (report["cases"] != (len(cells) if count is None else count) or set(builds) != {"O0", "O3"}
            or any(not isinstance(record.get("ph"), str) for record in builds.values())):
        return False
    for row in report["comparisons"]:
        results = row["results"]
        if not oracle.core.case_coverage(cells, (item["case"] for item in results))["complete"]:
            return False
        for item in results:
            cell = cells[item["case"]]
            steps, npert, points = (item[key][0] for key in ("iterations", "npert", "points"))
            field = len(item["field"][0])
            # Away from the zone center every k point has a partner.
            expected = points >= 1 and (cell.q == GAMMA or points % 2 == 0) if cell.nscf else points == 0
            if (len(steps) != len(npert) or any(type(n) is not int or n < 1 for n in (*steps, *npert))
                    or sum(npert) != MODES or item["patterns"]["nsymq"] != cell.group or not expected
                    or bool(field) != cell.field or not item["text_lines"]
                    or item["measurements"] != expected_counts(cell, npert, steps, points, field)):
                return False
    return True


def constants(source, report):
    """Rebuild the mass and frequency units from the measured values of the pinned module."""
    name = "Modules/constants.f90"
    data = oracle.pinned_blob(source, name)
    report["source_sha256"][name] = oracle.sha(data)

    def value(symbol):
        (text,) = re.findall(rb"PARAMETER\s*::\s*" + symbol + rb"\s*=\s*([0-9.]+E[-+][0-9]+)_DP", data)
        return float(text)

    # AU_SEC = H_PLANCK_SI/tpi/HARTREE_SI and RY_TO_THZ = 1/(AU_SEC*1.0E+12)/fpi.
    seconds = value(b"H_PLANCK_SI") / (2.0 * math.pi) / value(b"HARTREE_SI")
    return dict(
        amu_ry=value(b"AMU_SI") / value(b"ELECTRONMASS_SI") / 2.0,
        ry_to_thz=1.0 / (seconds * 1.0e12) / (4.0 * math.pi),
    )


def threshold(text):
    """Read tr2_ph from the phonon input that both programs receive."""
    ((mantissa, exponent),) = re.findall(rb"tr2_ph\s*=\s*([0-9.]+)[dD]([-+]?[0-9]+)", text)
    return float(mantissa + b"e" + exponent)


def response_input(line, settings, degenerate):
    """The shared phonon input with further settings and another line of the wave vector."""
    text = crystal.changed((oracle.PROJECT / PH_INPUT).read_bytes(), f"{GAMMA}\n".encode(), line.encode())
    if degenerate:
        text = crystal.changed(text, b"tr2_ph=1.0d-14", b"tr2_ph=1.0d-18")
    if settings:
        text = crystal.changed(text, b"fildyn='dyn.xml',", f"fildyn='dyn.xml', {settings},".encode())
    return text


def with_ground_state(source, report, inputs):
    """Take the PW input and the potentials of each phonon input from the direct comparison.

    `inputs` holds the name of the PW sample and the text of the phonon input by case.
    """
    record = dict(source_sha256={})
    every = crystal.input_files(source, record)
    samples = {}
    for name, (sample, text) in inputs.items():
        files = {"crystal.in": every[sample]["crystal.in"], PHONON: text}
        for upf, path, _ in crystal.CASES[sample][0]:
            files[upf] = every[sample][upf]
            report["source_sha256"][path] = record["source_sha256"][path]
        samples[name] = files
    return samples


def input_files(source, report):
    return with_ground_state(source, report, {
        name: (cell.sample, response_input(f"{cell.q}\n", cell.settings, cell.degenerate))
        for name, cell in CASES.items()})


def document(path):
    """Read an XML file. The original also indents the declaration while it writes another file."""
    try:
        return ElementTree.fromstring(path.read_bytes().lstrip(b" "))
    except ElementTree.ParseError as error:
        raise ValueError(f"malformed {path.name}: {error}") from error


def child(node, tag):
    """Return the only direct child with this exact name, which may contain dots."""
    found = [item for item in node if item.tag == tag]
    if len(found) != 1:
        raise ValueError(f"expected one {tag} in the PHonon output")
    return found[0]


def words(node, tag):
    return (child(node, tag).text or "").split()


def integer(node, tag):
    (word,) = words(node, tag)
    return int(word)


def numbers(node, tag, size):
    values = [float(word) for word in words(node, tag)]
    if len(values) != size or not all(map(math.isfinite, values)):
        raise ValueError(f"incomplete {tag} in the PHonon output")
    return values


def matrix(node, tag, order):
    """Index a complex square matrix stored by columns as pairs of real numbers."""
    flat = numbers(node, tag, 2 * order * order)
    cells = product(range(order), repeat=2)
    return {(row + 1, column + 1): tuple(flat[2 * (row + order * column):][:2]) for column, row in cells}


def partial_matrix(path):
    """Read dyn_rec from a finished ph_restart record of one representation."""
    root = document(path)
    if words(child(root, "PM_HEADER"), "DONE_IRR") != ["true"]:
        raise ValueError(f"unfinished representation in {path.name}")
    return matrix(child(root, "PARTIAL_MATRIX"), "PARTIAL_DYN", MODES)


def field_tensors(path, wanted):
    """Read the requested tensors of the electric field by their one-based indices."""
    root = child(document(path), "EF_TENSORS")
    found = {}
    for name, tensor in TENSORS.items():
        if words(root, tensor.done) != [str(name in wanted).lower()]:
            raise ValueError(f"unexpected state of {tensor.tag} in the PHonon output")
        if name in wanted:
            values = numbers(root, tensor.tag, len(tensor.cells))
            found[name] = dict(zip(tensor.cells, values, strict=True))
    return found


def iterations(output, npert, metal=False, field=False):
    """Read the Ewald parameter and the printed history of every converged representation.

    A metal prints the Fermi energy shift of each perturbation before the iteration. With
    `field` the history of the electric field is the first one.
    """
    alpha = []
    rows = []
    shifts = []
    pending = []
    done = []
    average = None
    for line in map(str.strip, output.splitlines()):
        match = HEADING.match(line)
        if match or line == FIELD[0]:
            irr = len(rows) - field
            if match and 0 <= irr < len(npert):
                first = sum(npert[:irr]) + 1
                shown = [int(word) for word in (match[2] or match[3]).split()]
                known = int(match[1]) == irr + 1 and shown == list(range(first, first + npert[irr]))
            else:
                known = not match and irr == -1
            if average is not None or pending or len(done) != len(rows) or not known:
                raise ValueError("unexpected representation in the PHonon output")
            rows.append([])
            shifts.append([])
        elif match := SHIFT.match(line):
            if average is not None or len(done) == len(rows) or int(match[1]) != len(pending) + 1:
                raise ValueError("unexpected Fermi energy shift in the PHonon output")
            pending.append((float(match[2]), float(match[3])))
        elif match := ITERATION.match(line):
            if (average is not None or len(done) == len(rows) or int(match[1]) != len(rows[-1]) + 1
                    or len(pending) != (npert[len(rows) - field - 1] if metal else 0)):
                raise ValueError("unexpected DFPT iteration in the PHonon output")
            average = match[2]
            shifts[-1].append(pending)
            pending = []
        elif match := RESIDUAL.match(line):
            if average is None:
                raise ValueError("missing DFPT iteration heading in the PHonon output")
            rows[-1].append((float(match[1]), match[2], float(match[3]), average))
            average = None
        elif line in ("Convergence has been achieved", FIELD[1]):
            # The end of the first history with a field differs from the other reports.
            if (average is not None or pending or len(done) == len(rows) or not rows[-1]
                    or (line == FIELD[1]) != (field and len(rows) == 1)):
                raise ValueError("unexpected convergence report in the PHonon output")
            done.append(len(rows))
        elif line == "No convergence has been achieved":
            raise ValueError("unconverged representation in the PHonon output")
        elif match := EWALD.match(line):
            alpha.append(float(match[1]))
    if len(alpha) != 1 or len(done) != len(npert) + field or len(rows) != len(done):
        raise ValueError("incomplete PHonon output")
    return alpha[0], rows, shifts


def mode_labels(lines):
    """Read the list of print_mode_sym: the point group, the range and label of every mode and its name."""
    lines = list(map(str.strip, lines))
    groups = {match[1] for match in map(POINT_GROUP.match, lines) if match}
    labels = []
    names = []
    for match in filter(None, map(LABEL.match, lines)):
        first, last = int(match[1]), int(match[2])
        if first != len(labels) + 1 or last < first:
            raise ValueError("unexpected range of modes in the list of their symmetry")
        labels += [f"{first}-{last} {match[3]}"] * (last - first + 1)
        names += [match[3][:NAME_WIDTH].strip()] * (last - first + 1)
    if len(groups) != 1 or len(labels) != MODES or not all(names):
        raise ValueError("incomplete list of the symmetry of the modes")
    return [*groups, *labels], names


def representation_names(output, npert):
    """Read the point group, the labels of the modes and the sorted names that they contain.

    The names in the list of the representations are blank in QE 7.6. Without search_sym the
    list of the modes is missing.
    """
    found = [match for match in map(NAME.match, map(str.strip, output.splitlines())) if match]
    if [(int(match[1]), int(match[2])) for match in found] != list(enumerate(npert, 1)):
        raise ValueError("unexpected list of representations in the PHonon output")
    if any(match[3] for match in found):
        raise ValueError("the PHonon output names the patterns, which needs a direct comparison")
    if "Mode symmetry" not in output:
        return []
    labels, names = mode_labels(output.splitlines())
    return [*labels, *sorted(names)]


def displacements(info, nsym):
    """Read the dimension of every representation and its patterns u(3*nat,3*nat)."""
    npert = []
    u = {}
    for irr in range(1, integer(info, "NUMBER_IRR_REP") + 1):
        representation = child(info, f"REPRESENTION.{irr}")
        npert.append(integer(representation, "NUMBER_OF_PERTURBATIONS"))
        for ipert in range(1, npert[-1] + 1):
            mode = sum(npert[:-1]) + ipert
            flat = numbers(child(representation, f"PERTURBATION.{ipert}"), "DISPLACEMENT_PATTERN", 2 * MODES)
            u.update({(mu + 1, mode): tuple(flat[2 * mu:][:2]) for mu in range(MODES)})
    if min(npert, default=0) < 1 or sum(npert) != MODES:
        raise ValueError("expected a complete set of displacement patterns")
    if nsym == 1 and (npert != [1] * MODES
                      or any(z != (float(mu == mode), 0.0) for (mu, mode), z in u.items())):
        raise ValueError("expected Cartesian displacement patterns")
    return npert, u


def bands(directory):
    """Read the bands that ph.x computes at k and k+q with their Fermi energy in Ry."""
    root = document(directory / BANDS).find("output")
    if root is None:
        raise ValueError("missing bands in the PHonon output")
    return crystal.band_blocks(root, True), 2.0 * float(root.findtext("band_structure/fermi_energy"))


def bands_directory(vector, iq):
    """Where prepare_q.f90 keeps the bands of a q point, which has the number `iq` in a list.

    Every point of a list has a directory of its own except the zone center at its start.
    """
    return Path("_ph0", *([f"crystal.q_{iq}"] if iq and (iq > 1 or any(vector)) else []))


def original(work, output, cell, iq=None):
    """Read the observables of unmodified ph.x at one q point: restart files, XML matrix and text.

    `iq` is the position in a grid of q points, whose files carry this number. `output` is the
    text of this point.
    """
    modes = range(1, MODES + 1)
    position = iq or 1
    # io_dyn_mat.f90 writes the geometry, the Cartesian matrix of each q and the frequencies.
    final = document(work / f"dyn{iq or ''}.xml")
    geometry = child(final, "GEOMETRY_INFO")
    if integer(geometry, "NUMBER_OF_ATOMS") != NAT or integer(geometry, "NUMBER_OF_Q") != cell.star:
        raise ValueError(f"expected {cell.star} matrices of a two-atom cell")
    masses = [numbers(geometry, f"MASS.{nt}", 1)[0] for nt in range(1, integer(geometry, "NUMBER_OF_TYPES") + 1)]
    species = [int(child(geometry, f"ATOM.{na}").attrib["INDEX"]) for na in ATOMS]
    star = []
    phi = {}
    for member in range(1, cell.star + 1):
        block = child(final, f"DYNAMICAL_MAT_.{member}")
        star.append(tuple(numbers(block, "Q_POINT", 3)))
        for na, nb in product(ATOMS, ATOMS):
            phi.update(((member, na, nb, *index), z)
                       for index, z in matrix(block, f"PHI.{na}.{nb}", len(AXES)).items())
    tail = child(final, "FREQUENCIES_THZ_CMM1")
    # ph_restart.f90 writes the patterns before and the partial matrices during the run.
    save = work / SAVE
    info = child(document(save / f"patterns.{position}.xml"), "IRREPS_INFO")
    nsymq = integer(info, "QPOINT_GROUP_RANK")
    (minus_q,) = words(info, "MINUS_Q_SYM")
    if integer(info, "QPOINT_NUMBER") != position or nsymq != cell.group or minus_q not in ("true", "false"):
        raise ValueError(f"expected a q point with {cell.group} operations")
    npert, u = displacements(info, cell.crystal)
    field = cell.field
    alpha, rows, shifts = iterations(output, npert, cell.shifted, field)
    points, fermi = bands(work / bands_directory(cell.vector, iq)) if cell.nscf else ([], None)
    return dict(
        bands=points,
        fermi=fermi,
        field=rows[0] if field else [],
        tensors=field_tensors(save / "tensors.xml", cell.tensors) if cell.tensors else {},
        star=star,
        alpha=alpha,
        masses=masses,
        roots=[math.sqrt(masses[nt - 1]) for nt in species],
        nsymq=nsymq,
        minus_q=minus_q == "true",
        npert=npert,
        u=u,
        dyn0=partial_matrix(save / f"dynmat.{position}.0.xml"),
        rec=[partial_matrix(save / f"dynmat.{position}.{irr}.xml") for irr in range(1, len(npert) + 1)],
        phi=phi,
        freq=[tuple(numbers(tail, f"OMEGA.{nu}", 2)) for nu in modes],
        history=rows[field:],
        shifts=shifts[field:],
        names=representation_names(output, npert),
    )


def split_points(lines):
    """Separate the qe-pw records by q point and read the list of all q points that follows them."""
    found = {}
    listed = []
    for line in lines:
        key, *values = line.split()
        if key == "ph_x_q":
            if len(values) != 4 or int(values[0]) != len(listed) + 1:
                raise ValueError("malformed list of q points")
            listed.append(tuple(map(float, values[1:])))
        elif listed:
            raise ValueError("phonon record after the list of q points")
        elif key == "ph_iq":
            (iq,) = map(int, values)
            if iq <= max(found, default=0):
                raise ValueError("repeated or misplaced q point")
            found[iq] = []
        elif not found:
            raise ValueError("phonon record before the first q point")
        else:
            found[iq].append(line)
    if not found or max(found) > len(listed):
        raise ValueError("incomplete list of q points")
    return found, listed


def candidate(lines, tr2_ph, cell):
    """Index every phonon record of qe-pw at one q point and require the complete set of a two-atom cell."""
    found = {key: {} for key in RECORDS}
    names = {}
    listing = []
    states = []
    for line in lines:
        key, *values = line.split()
        if key in ("ph_fermi", "ph_k", "ph_band"):
            states.append(line.removeprefix("ph_"))
            continue
        if key == "ph_name_rap":
            _, irr, name = line.split(" ", 2)
            if int(irr) in names:
                raise ValueError("repeated phonon record " + key)
            names[int(irr)] = name
            continue
        if key == "ph_mode_sym":
            listing.append(line.partition(" ")[2])
            continue
        if key not in RECORDS:
            raise ValueError("unexpected phonon record " + key)
        indices, integers, reals = RECORDS[key]
        index = tuple(map(int, values[:indices]))
        split = indices + integers
        row = (*map(int, values[indices:split]), *map(float, values[split:]))
        if len(values) != split + reals or index in found[key] or not all(map(math.isfinite, row)):
            raise ValueError("malformed, repeated or nonfinite phonon record " + key)
        found[key][index] = row
    modes = range(1, MODES + 1)
    # The dimensions of the representations add up to the number of modes.
    (nirr,) = found["ph_nirr"].get((), (0,))
    irreps = range(1, nirr + 1)
    # Every representation needs a first iteration and an unbroken sequence after it.
    steps = Counter({irr: 1 for irr in irreps})
    steps.update(irr for irr, step in found["ph_iter"] if step > 1)
    required = {
        "ph_xq": [()],
        "ph_ewald_alpha": [()],
        "ph_group": [()],
        "ph_nirr": [()],
        "ph_npert": product(irreps),
        "ph_u": product(modes, modes),
        "ph_dyn0": product(modes, modes),
        "ph_iter": ((irr, step) for irr in irreps for step in range(1, steps[irr] + 1)),
        "ph_rec": product(irreps, modes, modes),
        "ph_star": product(range(1, cell.star + 1)),
        "ph_phi": product(range(1, cell.star + 1), ATOMS, ATOMS, AXES, AXES),
        "ph_w2": product(modes),
        "ph_freq": product(modes),
    }
    if cell.shifted:
        # Read after ph_npert has passed the same check.
        required["ph_def"] = ((irr, step, ipert) for irr in irreps for step in range(1, steps[irr] + 1)
                              for ipert in range(1, found["ph_npert"][irr,][0] + 1))
    elif found["ph_def"]:
        raise ValueError("unexpected Fermi energy shift")
    if cell.field:
        required["ph_iter_e"] = product(range(1, max(1, len(found["ph_iter_e"])) + 1))
    required |= {TENSORS[name].record: TENSORS[name].cells for name in cell.tensors}
    electric = ("ph_iter_e", *(tensor.record for tensor in TENSORS.values()))
    if any(found[key] for key in electric if key not in required):
        raise ValueError("unexpected response to an electric field")
    if bool(states) != cell.nscf:
        raise ValueError("missing or unexpected bands at k and k+q")
    for key, indices in required.items():
        if not oracle.core.case_coverage(indices, found[key])["complete"]:
            raise ValueError("incomplete phonon record " + key)
    npert = [found["ph_npert"][irr,][0] for irr in irreps]
    nsymq, minus_q = found["ph_group"][()]
    if min(npert, default=0) < 1 or sum(npert) != MODES or nsymq < 1 or minus_q not in (0, 1):
        raise ValueError("inconsistent representations of the small group of q")
    history = [[found["ph_iter"][irr, step] for step in range(1, steps[irr] + 1)] for irr in irreps]
    field = [found["ph_iter_e"][step,] for step in range(1, len(found["ph_iter_e"]) + 1)]
    shifts = [[[found["ph_def"][irr, step, ipert] for ipert in range(1, npert[irr - 1] + 1) if cell.shifted]
               for step in range(1, steps[irr] + 1)] for irr in irreps]
    if names or listing:
        if sorted(names) != list(irreps):
            raise ValueError("incomplete names of the representations")
        labels, _ = mode_labels(listing)
        labels += sorted(names[irr] for irr in irreps for _ in range(npert[irr - 1]))
    else:
        labels = []
    # The printed residual decides convergence, so only the last step may pass the threshold.
    if any(not 0.0 <= rows[-1][2] < tr2_ph or any(row[2] < tr2_ph for row in rows[:-1])
           for rows in ([*history, field] if field else history)):
        raise ValueError("DFPT convergence failure or iteration after convergence")
    points, fermi = crystal.candidate("\n".join(states), nscf=True) if cell.nscf else ([], None)
    return dict(
        xq=found["ph_xq"][()],
        bands=points,
        fermi=fermi,
        field=field,
        tensors={name: {index: value for index, (value,) in found[TENSORS[name].record].items()}
                 for name in cell.tensors},
        star=[found["ph_star"][iq,] for iq in range(1, cell.star + 1)],
        alpha=found["ph_ewald_alpha"][()][0],
        nsymq=nsymq,
        minus_q=minus_q == 1,
        npert=npert,
        u=found["ph_u"],
        dyn0=found["ph_dyn0"],
        rec=[{(mu, nu): found["ph_rec"][irr, mu, nu] for nu, mu in product(modes, modes)} for irr in irreps],
        phi=found["ph_phi"],
        w2=[found["ph_w2"][nu,][0] for nu in modes],
        freq=[found["ph_freq"][nu,] for nu in modes],
        history=history,
        shifts=shifts,
        names=labels,
    )


def execute(name, exe, reference, work, files, env):
    """Run the ground state and the response of one input with either program."""
    cell = CASES[name]
    if reference:
        scf, output = original_response(exe, work, cell.sample, env)
        result = original(work, output, cell)
    else:
        scf, found, listed = response(exe, work, env)
        if list(found) != [1] or listed != [cell.vector]:
            raise ValueError("expected one q point")
        result = candidate(found[1], threshold(files[PHONON]), cell)
    (written,) = phonon_files.distribute(work, {1: cell.files()}).values()
    return dict(result, scf=scf, files=written)


def original_response(exe, work, sample, env):
    """Run pw.x and ph.x. Returns the end of the SCF iterations and the text of ph.x."""
    ground = crystal.original(work, oracle.run([exe, "-in", "crystal.in"], work, env=env).stdout, sample)
    return stopping(ground), finished(oracle.run([exe.with_name("ph.x"), "-in", PHONON], work, env=env).stdout)


def response(exe, work, env):
    """Run qe-pw with the phonon input. Returns the end of the SCF iterations and the parts of split_points."""
    lines = oracle.run([exe, "-in", "crystal.in", "--ph", PHONON], work, env=env).stdout.splitlines()
    ground = crystal.candidate("\n".join(line for line in lines if not line.startswith("ph_")))
    return stopping(ground), *split_points(line for line in lines if line.startswith("ph_"))


def finished(output):
    if "JOB DONE." not in output:
        raise ValueError("PHonon did not finish normally")
    return output


def stopping(ground):
    return dict(steps=ground["steps"], dr2=ground["dr2"], etot=ground["energy"]["etot"], bands=ground["bands"])


def joined(bands):
    """Whether two occupied levels of one k point agree within the rule of the energies."""
    occupied = ([e for e, weight in zip(energies, weights, strict=True) if weight > 0.0]
                for *_, energies, weights in bands)
    return any(b - a <= ENERGY for levels in occupied for a, b in pairwise(sorted(levels)))


def printed(check, field, text, value, *, digits=None, allowed=Fraction(0)):
    """Judge a finite binary64 value against a printed decimal in exact rational arithmetic.

    With `digits` the value is first rounded to the decimals of the reference format.
    Binary rounding cannot decide a difference that equals the allowance.
    """
    shown = Fraction(value) if digits is None else Fraction(f"{value:.{digits}f}")
    error = abs(shown - Fraction(text))
    check.record(field, error <= allowed, float(error), text, oracle.hex_word(value))


def blocks(check, field, left, right):
    for index, pair in left.items():
        for a, b in zip(pair, right[index], strict=True):
            check(field, a, b)


def cartesian(u, cells, columns=range(1, MODES + 1)):
    """Take a matrix between the given patterns to the Cartesian displacements, u D u^+."""
    span = range(1, MODES + 1)
    half = {(i, nu): sum(complex(*u[i, mu]) * complex(*cells[mu, nu]) for mu in columns)
            for i, nu in product(span, columns)}
    whole = {(i, j): sum(half[i, nu] * complex(*u[j, nu]).conjugate() for nu in columns)
             for j, i in product(span, span)}
    return {index: (z.real, z.imag) for index, z in whole.items()}


def projector(side, irr):
    """Sum u u^+ over the patterns of one zero-based representation."""
    first = sum(side["npert"][:irr]) + 1
    columns = range(first, first + side["npert"][irr])
    unit = {(mu, nu): (float(mu == nu), 0.0) for mu, nu in product(columns, columns)}
    return cartesian(side["u"], unit, columns)


def compare_history(check, left, right, shifts):
    """Judge the printed iterations of one history with their pairs of Fermi energy shifts."""
    # Unequal lengths fail below. The common steps still locate the divergence.
    for (thresh, mix, dr2, average), row, moved in zip(left, right, shifts):
        for a, b in zip(*moved, strict=True):
            for x, y in zip(a, b, strict=True):
                check("fermi_shift", x, y)
        check("thresh", thresh, row[0])
        printed(check, "alpha_mix", mix, row[1], digits=3)
        check("residual", math.sqrt(dr2), math.sqrt(row[2]))
        printed(check, "averlt", average, row[3], allowed=AVERLT)
    check.record("iterations", len(left) == len(right), abs(len(left) - len(right)), len(left), len(right))


def compare_point(name, cell, ref, got, units):
    """Judge one q point of both programs. Returns its record and whether a value failed."""
    sides = (ref, got)
    limit = MATRIX * MODES / (min(ref["masses"]) * units["amu_ry"])
    check = oracle.Tally(dict(RULES, w2=oracle.core.Rule("absolute_relative", atol=limit, rtol=0.0)))
    crystal.same_stopping(name, ref["scf"], got["scf"])
    if any(abs(x - y) > LIMITS["star"][0] for found in (got["xq"], *(side["star"][0] for side in sides))
           for x, y in zip(cell.vector, found, strict=True)):
        raise ValueError(f"{name}: different q points")
    for key in ("nsymq", "minus_q", "npert"):
        if got[key] != ref[key]:
            raise ValueError(f"{name}: different {key}: {ref[key]} and {got[key]}")
    # Follow the order of the calculation so that the first difference is the earliest one.
    check("etot", ref["scf"]["etot"], got["scf"]["etot"])
    if cell.nscf:
        crystal.compare_bands(check, cell.sample, ref["bands"], got["bands"], "nscf")
        check("nscf_fermi", ref["fermi"], got["fermi"])
    for irr in range(len(ref["npert"])):
        blocks(check, "patterns", projector(ref, irr), projector(got, irr))
    check("ewald_alpha", ref["alpha"], got["alpha"])
    blocks(check, "dyn0", *(cartesian(side["u"], side["dyn0"]) for side in sides))
    if cell.degenerate and not all(joined(side["bands"] if cell.nscf else side["scf"]["bands"]) for side in sides):
        raise ValueError(f"{name}: missing degenerate bands")
    if any(bool(side["names"]) != cell.named for side in sides):
        raise ValueError(f"{name}: missing or unexpected names of the representations")
    for left, right in zip(ref["names"], got["names"], strict=True):
        check.record("names", left == right, float(left != right), left, right)
    if cell.field and not cell.degenerate:
        # No Fermi energy moves in an insulator.
        compare_history(check, ref["field"], got["field"], repeat(((), ())))
    for tensor in cell.tensors:
        for index, value in ref["tensors"][tensor].items():
            check(tensor, value, got["tensors"][tensor][index])
    # A displacement that keeps the symmetry of the cell moves the Fermi energy of a metal.
    if cell.shifted and any(max(abs(x) for rows in side["shifts"] for row in rows for z in row for x in z)
                            < SHIFTED for side in sides):
        raise ValueError(f"{name}: missing Fermi energy shift")
    for irr, (left, right) in enumerate(zip(ref["history"], got["history"], strict=True)):
        if ref["npert"][irr] == 1 and not cell.degenerate:
            compare_history(check, left, right, zip(*(side["shifts"][irr] for side in sides)))
        blocks(check, "rec", *(cartesian(side["u"], side["rec"][irr]) for side in sides))
    for left, right in zip(ref["star"], got["star"], strict=True):
        for x, y in zip(left, right, strict=True):
            check("star", x, y)
    blocks(check, "phi", ref["phi"], got["phi"])
    # write_dyn_mat_tail stores sign(w2) * sqrt(|w2|) in THz.
    squares = [math.copysign((thz / units["ry_to_thz"]) ** 2, thz) for thz, _ in ref["freq"]]
    for left, right in zip(squares, got["w2"], strict=True):
        check("w2", left, right)
    phonon_files.compare(check, ref["files"], got["files"], FILE_RULES, ref["roots"],
                         limit * (units["ry_to_thz"] / float(THZ)) ** 2)
    row = dict(
        case=name,
        errors=check.errors,
        text_lines=check.counts.pop("text"),
        measurements=check.counts,
        first_difference=check.first_difference,
        limits=dict(w2=limit),
        masses=ref["masses"],
        patterns=dict(nsymq=ref["nsymq"], minus_q=ref["minus_q"]),
        star=[side["star"] for side in sides],
        points=[len(side["bands"]) for side in sides],
        fermi=[side["fermi"] for side in sides],
        npert=[side["npert"] for side in sides],
        names=[side["names"] for side in sides],
        iterations=[[len(rows) for rows in side["history"]] for side in sides],
        history=[[[list(map(float, row)) for row in rows] for rows in side["history"]] for side in sides],
        field=[[list(map(float, row)) for row in side["field"]] for side in sides],
        tensors=[{tensor: [cells[index] for index in sorted(cells)]
                  for tensor, cells in side["tensors"].items()} for side in sides],
        fermi_shifts=[side["shifts"] if cell.shifted else [] for side in sides],
        frequencies=[[list(pair) for pair in side["freq"]] for side in sides],
        w2=[squares, got["w2"]],
        steps=[side["scf"]["steps"] for side in sides],
        dr2=[side["scf"]["dr2"] for side in sides],
        etot=[side["scf"]["etot"] for side in sides],
    )
    return row, bool(check.failed)


def compare(cases, expected, actual, units):
    judged = [compare_point(name, CASES[name], ref, got, units)
              for name, ref, got in zip(cases, expected, actual, strict=True)]
    failures = [row["case"] for row, failed in judged if failed]
    return dict(cases=len(cases), failed_cases=len(failures), failures=failures, results=[row for row, _ in judged])


def run_comparison(validator, description, *, inputs, execute, compare, acceptance=ACCEPTANCE, tools=(),
                   phonon=("ph",)):
    """Compare the phonon inputs of a validator with the units of the pinned source."""
    units = {}

    def measured(source, report):
        units.update(constants(source, report))
        report["units"] = dict(units)
        return inputs(source, report)

    return pw_reference.compare_programs(
        validator,
        description,
        tools=("tools/validate_crystal.py", "tools/pw_relax.py", "tools/pw_lsda.py", "tools/validate_upf.py",
               *phonon_files.TOOLS, *tools),
        inputs=measured,
        acceptance=acceptance,
        driver="PHonon/PH/phonon.f90",
        execute=execute,
        compare=partial(compare, units=units),
        phonon=phonon,
    )


def main():
    return run_comparison(__file__, __doc__, inputs=input_files, execute=execute, compare=compare)


if __name__ == "__main__":
    oracle.cli(main, "PHonon")
