#!/usr/bin/env python3
"""Compare the converters of pseudopotential files with the original programs of upflib.

The programs are upfconv.x, virtual_v2.x, casino2upf.x and hgh2qe.x. A fifth pair of programs
calls the readers of the CPMD and FHI formats and writes their result as a UPF file, because no
program of QE 7.6 reaches them. Both sides read the same bytes in separate fresh directories:
public pseudopotentials and, for the formats without a public sample, small files that this tool
computes from simple functions. In some cases a second call reads the file that the first one has
written. The messages on both streams and every output file are compared line by line as
described in phonon_text.

The acceptance below was fixed before the first run.

Exact: the exit status, the names of the output files, all text, all integers and all numbers
that the programs copy or obtain from their input with sums, products, quotients and square
roots, which both sides evaluate in the same order.

For F12.6 tables, compare the positions of overflowing fields exactly as text.
No numerical comparison is assigned to a field printed as twelve asterisks.

The exponential, the logarithm, the sine, the error and gamma functions and powers come from
other libraries. Each has an error of at most 4 units in the last place, 8.9e-16 of its value.
All allowances apply before printing.

Grid: 1.0e-14 of the magnitude. The radii are exponentials, and the weights, the step and the
origin contain a logarithm. Some charges are products with the square of such a radius.

Potentials, their products with wavefunctions and the charge that hgh2qe.x interpolates: 1.0e-13.
They are sums of at most ten terms below 20 Ry with one function each.

Transforms: 1.0e-10. The weights of an integral are at most 4/3, a wave vector is at most 40, and
the absolute values of the other factors add up to at most 1200. Every term has an error of a few
units in the last place.

Gaussians and inverse integrals of projectors: 2.0e-12 of the magnitude and 1.0e-317. A Gaussian
with the exponent x has a relative error of 2.7e-15*x and vanishes above x=745. Below 2.3e-308 it
is a multiple of 4.9e-324, and its other factors are below 1.0e6. The integrals are larger than
0.1, and the errors of their integrands add up to less than 2.0e-13.

Not compared: the day that virtual_v2.x writes into its file, the note of the compiler about
floating-point exceptions before the message of a STOP, and the text of a runtime error, for
which the exit status 2 counts.

Two originals need a compiler option. hgh2qe.x does not define the number of local coefficients
for two of its formats, so uninitialized integers start as four, which is the number that it
reads. The reader of CPMD files takes an empty section of an array without storage when a file
has no wavefunctions, which the check of array bounds refuses.
"""

from functools import partial
import math
from pathlib import PurePosixPath
import re
from typing import NamedTuple

import oracle
import phonon_text
import pw_reference
import standalone


class Step(NamedTuple):
    """One call of a program."""

    program: str
    args: tuple = ()
    command: str = ""  # on the standard input


class Case(NamedTuple):
    """Calls in one directory, which end after the first failure."""

    steps: tuple
    files: dict = {}  # bytes or a path in the sources by the name of the file
    outputs: tuple = ()
    rules: dict = {}  # by the element of UPF data or a part of another line or of its file name
    counts: dict = {}  # of the numbers with a tolerance
    exit: int = 0


# Synthetic files describe one electron with l=0 on a logarithmic grid that ends below 10.
STEP, POINTS = 0.05, 185
RADII = [math.exp(-7 + STEP * i) for i in range(POINTS)]


def waves(radii):
    """Wavefunctions with l=0 and l=1."""
    return [2 * r * math.exp(-r) for r in radii], [r * r * math.exp(-r) for r in radii]


def potentials(radii, unit=1):
    """Potentials for l=0 and l=1 in Hartree, or in Ry with unit=2."""
    return [[unit * (height * math.exp(-r * r) - 1 / math.sqrt(r * r + 1)) for r in radii] for height in (1.0, -0.5)]


def core(radii):
    return [math.exp(-2 * r * r) for r in radii]


def listed(values):
    """Numbers in lines of four."""
    words = [f"{value:.11E}" for value in values]
    return "".join(" ".join(words[start:start + 4]) + "\n" for start in range(0, len(words), 4))


def rows(*columns):
    """One line of at most four numbers for each point."""
    return "".join(map(listed, zip(*columns, strict=True)))


def old_format(numbers, coefficients="", tables=""):
    """The old norm-conserving format. `numbers` are those of the analytical terms and further flags."""
    functions = "".join(f"{label}\n{l} {1 - l}\n{listed(wave)}"
                        for l, (label, wave) in enumerate(zip(("1S", "2P"), waves(RADII), strict=True)))
    return (f"'PZ'\n'H ' 1.0 1 {numbers}\n{coefficients}1.0 -7.0 {STEP} {POINTS} 2\n"
            f"{tables}{functions}").encode()


ANALYTICAL = old_format("2 3 .true. 1 .true.", coefficients="""1.5 0.5 0.75 0.25
0.5 2.0 8.0 0.5 0.2 0.1 0.02 0.01 0.005
0.5 2.0 8.0 -1.0 0.3 0.1 0.05 0.0 0.0
0.2 0.1 2.0
""")
NUMERICAL = old_format("0 0 .true. 1 .false.", tables="".join(
    f"potential\n{listed(values)}" for values in potentials(RADII, unit=2)) + listed(core(RADII)))


def psml():
    """An s projector and its wavefunction in the PSML format."""
    (wave, _), (upper, local) = waves(RADII), potentials(RADII)
    projector = [(a - b) * chi / r for a, b, chi, r in zip(upper, local, wave, RADII, strict=True)]

    def radial(element, values, attributes=""):
        name = element.partition(" ")[0]
        return f"<{element}>\n<radfunc>\n<data npts=\"{POINTS}\">\n{listed(values)}</data>\n</radfunc>\n</{name}>\n"

    return f"""<?xml version="1.0" encoding="UTF-8" ?>
<psml version="1.1" uuid="00000000-0000-0000-0000-000000000000">
<provenance creator="simple functions" date="2026-12-31">
</provenance>
<pseudo-atom-spec atomic-label="H" atomic-number="1.0" relativity="no" core-corrections="yes">
<exchange-correlation>
<libxc-info number-of-functionals="2">
<functional id="1"/>
<functional id="9"/>
</libxc-info>
</exchange-correlation>
<valence-configuration total-valence-charge="1.0">
<shell n="1" l="s" occupation="1.0"/>
</valence-configuration>
</pseudo-atom-spec>
<grid npts="{POINTS}">
<annotation step="{STEP}" scale="1.0" delta="{STEP}"/>
<grid-data>
{listed(RADII)}</grid-data>
</grid>
{radial("valence-charge", [chi * chi for chi in wave])}\
{radial("pseudocore-charge", core(RADII))}\
{radial("local-potential", local)}\
<nonlocal-projectors>
{radial('proj l="s" j="0.0" ekb="2.0"', projector)}\
</nonlocal-projectors>
<pseudo-wave-functions>
{radial('pswf l="s" n="1" energy_level="-0.5"', wave)}\
</pseudo-wave-functions>
</psml>
""".encode()


def casino(radii):
    """The tabulated format of CASINO with the local potential for l=1."""
    channels = "".join(f"r*potential (L={l}) in Ry\n" + rows([r * v for r, v in zip(radii, values, strict=True)])
                       for l, values in enumerate(potentials(radii, unit=2)))
    return f"""DF Pseudopotential in real space for H
Atomic number and pseudo-charge
 1 1.0
Energy units (rydberg/hartree/ev):
rydberg
Angular momentum of local component (0=s,1=p,2=d..)
 1
NLRULE override (1) VMC/DMC (2) config gen (0 ==> input/default VALUE)
 0 0
Number of grid points
 {len(radii)}
R(i) in atomic units
{rows(radii)}{channels}""".encode()


def orbitals(radii, electron, *labels):
    """A file with wavefunctions of CASINO for one electron."""
    def numbers(label):
        return f"{label[0]} {'SP'.index(label[1])}\n"

    tables = "".join(f"Orbital # {index} [{label}]\n 0 {numbers(label)}{rows(waves(radii)['SP'.index(label[1])])}"
                     for index, label in enumerate(labels, 1))
    return f"""Hydrogen
Atomic number
 1
Total number of orbitals
 {len(labels)}
Electronic configuration
Number of up, downspin electrons
 1 0
States
 1 {numbers(electron)}Radial grid (a.u.)
 {len(radii)}
{rows(radii)}{tables}""".encode()


def cpmd(form, potential, *, charges=(1, 1), functional=1134, wavefunction="", core_charge=""):
    """The CPMD format with the sections that have a text."""
    z, zv = charges
    sections = dict(
        ATOM=f" Z  = {z}\n ZV = {zv}\n XC = {functional} .666667\n TYPE = NORMCONSERVING {form}\n",
        INFO=" Simple functions\n", POTENTIAL=potential, WAVEFUNCTION=wavefunction, NLCC=core_charge)
    return "".join(f"&{name}\n{text}&END\n" for name, text in sections.items() if text).encode()


def fhi(header, rest=""):
    """The tables of FHI98PP with a header and the text after them."""
    tables = "".join(
        f"{POINTS} {math.exp(STEP):.15f}\n" + "".join(
            f"{index} {line}" for index, line in enumerate(rows(RADII, *columns).splitlines(True), 1))
        for columns in zip(waves(RADII), potentials(RADII), strict=True))
    unused = 10 * "0.0 0.0 0.0 0.0\n"
    return f"{header}1.0 2\n{unused}{tables}{rest}".encode()


def abinit(code=6):
    return f"Simple functions\n1.0 1.0 20261231\n{code} 11 1 1 {POINTS} 0.0\n0.0 0.0 0.0\n" + 3 * "4--5--6\n"


def mesh(z):
    """The number of points of the grid for a potential without its own grid."""
    return int(1 + (math.log(100 * z) + 7) / 0.0125) // 2 * 2 + 1


# Rules of the numbers in each element. A list has the rules of the first columns and of all others.
GRID = {"PP_MESH": "grid"}  # its attributes
COMPUTED = GRID | {"PP_R": "grid", "PP_RAB": "grid"}
TRANSFORMS = {"v(0) = ": "transforms", "-vofq.dat": ["exact", "transforms"], "-betaq-": ["exact", "transforms"]}
# The endings of the files that each option of upfconv.x writes.
ENDINGS = {"-u": [".UPF2"], "-x": [".xml"], "-c": [".out"], "-e": [".wfc", ".beta", ".pot"],
           "-p": ["-vofr.dat", "-vofq.dat"]}


def named(file):
    """Files by their names, or one file of the sources with its own name."""
    return file if isinstance(file, dict) else {PurePosixPath(file).name: file}


def stem(name):
    return re.split(r"\.UPF|\.upf|\.psml", name)[0]


def messages(*args, command="", files={}, outputs=(), exit=0, program="upfconv"):
    """A call that writes no converted data."""
    return Case((Step(program, args, command),), files, outputs, exit=exit)


def upfconv(option, file, rules={}, *, projectors=0, orbital_labels=(), **counts):
    """A conversion with one option of upfconv.x."""
    files = named(file)
    (name,) = files
    endings = list(ENDINGS[option])
    if option == "-p":
        endings += [f"-beta{space}-{index}.dat" for space in "rq" for index in range(1, projectors + 1)]
        # Two values at q=0, and two columns for 4000 wave vectors in each file.
        rules, counts = TRANSFORMS | rules, counts | dict(transforms=2 + 8000 * (1 + projectors))
    outputs = [stem(name) + ending for ending in endings]
    if orbital_labels:
        outputs += [stem(name) + ending for ending in (*(f"{label}.out" for label in orbital_labels), ".xspectra")]
        # The original also writes to a unit without a name.
        outputs.append("fort.1000")
    return Case((Step("upfconv", (option, name)),), files, tuple(outputs), rules, counts)


def chain(file, rules={}, **counts):
    """A conversion to the format with a schema and from there to version 2."""
    files = named(file)
    (name,) = files
    middle = stem(name) + ".xml"
    steps = Step("upfconv", ("-x", name)), Step("upfconv", ("-u", middle))
    return Case(steps, files, (middle, middle + ".UPF2"), rules, counts)


def virtual(first, second, *answers, exit=0):
    """A virtual atom from two files of the sources."""
    names = [PurePosixPath(path).name for path in (first, second)]
    command = "".join(f"{line}\n" for line in (*names, *answers))
    return messages(command=command, files=named(first) | named(second), program="virtual_v2", exit=exit,
                    outputs=() if exit else ("NewPseudo.UPF",))


def casino2upf(settings, names, files, outputs, rules={}, **counts):
    """The program reads the names of all files before it opens each of them."""
    command = f"&inputpp {settings} /\n{len(names)}\n" + len(names) * (" ".join(names) + "\n")
    return Case((Step("casino2upf", command=command),), files, outputs, rules, counts)


GAUSSIANS = COMPUTED | {"PP_LOCAL": "potentials", "PP_RHOATOM": "potentials", "PP_BETA": "gaussians",
                        "PP_NLCC": "gaussians", "fort.25": ["grid", "exact"]}


def hgh2qe(z, lines, projectors, core_charges=0):
    """The UPF file is the standard output, and a second copy of the charge has its own file."""
    points = mesh(z)
    charge = [4 * r * r * math.exp(-2 * r) for r in (math.exp(-7 + 0.0125 * i) / z for i in range(points))]
    files = {"psppar": f"Simple functions\n{lines}".encode(), "rhoatom.dat": listed(charge).encode()}
    counts = dict(grid=4 + 3 * points, potentials=2 * points,
                  gaussians=projectors * (points + 2) + core_charges * points)
    return Case((Step("hgh2qe"),), files, ("fort.25",), GAUSSIANS, counts)


def reader(name, data, rules={}, *answers, written=True, **counts):
    """A file of the CPMD or FHI format and the answers to the questions about it."""
    command = "".join(f"{line}\n" for line in answers)
    return Case((Step("cpmd-fhi-probe", (name,), command),), {name: data}, (name + ".UPF",) if written else (),
                rules, counts)


B = "EPW/examples/mgb2/pp/B.pz-vbc.UPF"
MG = "EPW/examples/mgb2/pp/Mg.pz-n-vbc.UPF"
C = "pseudo/C.UPF"
H_LINEAR = "CPV/examples/EXX-wf-example/H_HSCV_PBE-1.0.UPF"
RH = "atomic/examples/pseudo-test/RhUSPBEnlcc.RRKJ3.UPF"
SI = "XSpectra/examples/pseudo/Si_PBE_USPP.UPF"
N = "EPW/examples/gan/pp/N_ONCV_LDA-1.0.upf"
F = "EPW/examples/lif_hdf5/pseudos/F.upf"
PB = "pseudo/pb_s.UPF"
AU = "pseudo/Au.pz-rrkjus_aewfc.UPF"
AS = "PP/simple_transport/examples/scf/As.pbe-n-kjpaw_psl.0.2.upf"
H_RRKJ = "pseudo/HUSPBE.RRKJ3"
NI_RRKJ = "atomic/examples/pseudo-test/NiUSPBE.RRKJ3"
H_VANDERBILT = "pseudo/H_US.van"
O_VANDERBILT = "pseudo/O_US.van"

NEEDS = [math.expm1(STEP * i) * 1.0e-3 for i in range(POINTS)]  # a grid of Trail and Needs, from zero on
H_PSML = {"H.psml": psml()}
H_GTH = {"H.gth": b"H GTH-PADE-q1\n"}
OCCUPATIONS = ("1s 1.0", "2p 0.0")
LOCAL_P = ("1", "1 1.5")  # the largest l, the local l and its radius
TABLES = rows(RADII, *potentials(RADII))
ORBITALS = f" {POINTS} {STEP}\n{rows(RADII, *waves(RADII))}"
GOEDECKER = """ GOEDECKER
 2
 0.35
 2 -5.5 0.8
 0.31 2 4.5 -1.2 2.7
 0.23 1 -1.5
"""
SEMILOCAL = GRID | {"PP_LOCAL": "potentials", "PP_VNL": "potentials", "PP_BETA": "potentials", "PP_DIJ": "gaussians"}
DERIVED = GRID | {"PP_RAB": "grid", "PP_DIJ": "gaussians"}
CASES = {
    # Messages, and a file that does not exist, which the original creates.
    "no_arguments": messages(),
    "many_arguments": messages("-u", "a.UPF", "b.UPF"),
    "help": messages("-h"),
    "unknown_option": messages("-z", "a.UPF"),
    "no_file": messages("-u"),
    "absent_file": messages("-x", "absent.UPF", outputs=("absent.UPF",)),
    # Norm-conserving data of version 1 with a logarithmic and a linear grid.
    "c": upfconv("-u", C, GRID, grid=4),
    "c_casino": upfconv("-c", C),
    "c_tables": upfconv("-e", C),
    "c_plot": upfconv("-p", C, projectors=2),
    "mg_chain": chain(MG, GRID, grid=8),
    "h_linear": upfconv("-u", H_LINEAR),
    # Ultrasoft data of version 1.
    "rh": upfconv("-u", RH, GRID, grid=4),
    "rh_chain": chain(RH, GRID, grid=8),
    "rh_plot": upfconv("-p", RH, projectors=3),
    "si_chain": chain(SI, GRID, grid=8),
    "si_tables": upfconv("-e", SI, orbital_labels=("1S", "2S", "2P")),
    # Version 2: norm-conserving, with spin-orbit coupling, ultrasoft and PAW.
    "n": upfconv("-u", N),
    "n_casino": upfconv("-c", N),
    "n_chain": chain(N),
    "f": upfconv("-u", F),
    "f_tables": upfconv("-e", F),
    "pb_chain": chain(PB, GRID, grid=8),
    "au_chain": chain(AU, GRID, grid=8),
    "au_casino": messages("-c", "Au.pz-rrkjus_aewfc.UPF", files=named(AU)),
    "as_chain": chain(AS, GRID, grid=8),
    "as_tables": upfconv("-e", AS, orbital_labels=("1S", "2S", "2P", "3S", "3P", "3D")),
    "as_plot": upfconv("-p", AS, projectors=4),
    # The formats of Vanderbilt and of the atomic code, which computes the grid.
    "h_vanderbilt": upfconv("-u", H_VANDERBILT),
    "h_vanderbilt_plot": upfconv("-p", H_VANDERBILT, projectors=1),
    "h_vanderbilt_casino": messages("-c", "H_US.van", files=named(H_VANDERBILT)),
    "o_vanderbilt_chain": chain(O_VANDERBILT),
    "h_rrkj": upfconv("-u", H_RRKJ, COMPUTED, grid=4 + 2 * 1061),
    "h_rrkj_plot": upfconv("-p", H_RRKJ, {"-vofr.dat": ["grid", "exact", "grid"], "-betar-": ["grid", "exact"]},
                           projectors=2, grid=2 * 1061 + 2 * 629),
    "ni_rrkj": upfconv("-x", NI_RRKJ, COMPUTED | {"PP_NLCC": "grid"}, grid=4 + 3 * 1203),
    "ni_rrkj_tables": upfconv("-e", NI_RRKJ, {".wfc": ["grid", "exact"], ".beta": ["grid", "exact"],
                                              ".pot": ["grid", "exact", "exact", "grid"]}, grid=4 * 1203),
    # Old norm-conserving data, PSML and the format without a reader.
    "analytical_chain": chain({"H.analytical": ANALYTICAL},
                              COMPUTED | {"PP_LOCAL": "potentials", "PP_BETA": "potentials", "PP_DIJ": "gaussians",
                                          "PP_NLCC": "gaussians"},
                              grid=2 * (4 + 2 * POINTS), potentials=2 * (2 * POINTS + 2), gaussians=2 * (1 + POINTS)),
    "numerical": upfconv("-u", {"H.numerical": NUMERICAL}, COMPUTED | {"PP_DIJ": "gaussians"},
                         grid=4 + 2 * POINTS, gaussians=1),
    "psml": upfconv("-u", H_PSML),
    "psml_casino": upfconv("-c", H_PSML),
    "psml_tables": upfconv("-e", H_PSML),
    "psml_chain": chain(H_PSML),
    "gth_tables": upfconv("-e", H_GTH),
    "gth_casino": messages("-c", "H.gth", files=H_GTH),
    # Virtual atoms: another grid and charge, two functionals, a repeated question and spin-orbit coupling.
    "b_mg": virtual(B, MG, "0.25"),
    "n_f": virtual(N, F, "0.5"),
    "c_c": virtual(C, "pseudo/C_3.98148.UPF", "1.5", "0.5"),
    "pb_pb": virtual(PB, PB, "0.3"),
    "virtual_paw": virtual(AS, AS, exit=1),
    "virtual_ultrasoft": virtual(AU, AU, "0.5", exit=2),
    "virtual_absent": messages(command="absent.UPF\n", program="virtual_v2", exit=1),
    "virtual_empty": messages(program="virtual_v2", exit=1),
    # CASINO with both grids and with an orbital of an excited state.
    "casino": casino2upf("dx=0.05, tn_prefac=1.0d-3", ["h.awfn"],
                         {"pp.data": casino(NEEDS), "h.awfn": orbitals(NEEDS, "1S", "1S", "2P")}, ("out.UPF",)),
    "casino_states": casino2upf("pp_data='h.pp', upf_file='h.UPF', tn_grid=.false., xmin=0.0, dx=0.05",
                                ["h1.awfn", "h2.awfn"],
                                {"h.pp": casino(RADII), "h1.awfn": orbitals(RADII, "1S", "1S"),
                                 "h2.awfn": orbitals(RADII, "2P", "1S", "2P")}, ("h.UPF",), GRID, grid=4),
    "casino_absent": messages(command="&inputpp /\n1\nh.awfn\n", program="casino2upf", exit=1,
                              files={"h.awfn": orbitals(NEEDS, "1S", "1S", "2P")}),
    # Gaussian potentials with full matrices, a core charge and the two older formats.
    "hgh_k": hgh2qe(6, "6.0 4.0\n10 11\n0.35 2 -5.5 0.8\n2\n0.31 2 4.5 -1.2\n2.7\n0.23 1 -1.5\n0.0\n", 3),
    "hgh_core": hgh2qe(3, "3.0 1.0\n12 1\n0.4 1 -3.0\n1\n0.5 1 2.0\n0.6 0.3\n", 1, core_charges=1),
    "hgh": hgh2qe(1, "1.0 1.0\n3 1\n0.5 -5.0 1.0 0.5 0.1\n0.3 6.0 1.0 0.0\n0.25 1.5 0.0 0.0\n0.0 0.0 0.0\n"
                  + 2 * "0.0 0.0 0.0 0.0\n0.0 0.0 0.0\n", 3),
    "gth": hgh2qe(1, "1.0 1.0\n2 1\n0.5 -4.0 0.7 0.0 0.0\n0.3 6.0 3.0\n0.25 2.0\n", 3),
    "hgh_absent": messages(program="hgh2qe", outputs=("fort.2",)),
    "hgh_unknown": messages(program="hgh2qe", outputs=("fort.2",), files={"psppar": b"Unknown\n1.0 1.0\n5 1\n"}),
    "hgh_heavy": messages(program="hgh2qe", files={"psppar": b"Heavy\n95.0 1.0\n10 1\n0.25 0\n0\n"}),
    # CPMD tables with and without a grid step, and with an unknown functional.
    "cpmd": reader("H.cpmd", cpmd("NUMERIC", f" {POINTS} {STEP}\n{TABLES}", wavefunction=ORBITALS),
                   GRID, *LOCAL_P, *OCCUPATIONS, grid=4),
    "cpmd_core": reader("H.cpmd", cpmd("NUMERIC", f" {POINTS}\n{TABLES}", functional=1, wavefunction=ORBITALS,
                                       core_charge=f" NUMERIC\n {POINTS}\n{rows(RADII, core(RADII))}"),
                        DERIVED | {"amesh = log": "grid"}, *LOCAL_P, "PBE", *OCCUPATIONS,
                        grid=5 + POINTS, gaussians=1),
    "cpmd_car": reader("H.cpmd", cpmd("CAR", " CAR\n 0.8\n 0.7 2.0 0.5\n 0.7 -1.0 0.0\n", wavefunction=ORBITALS),
                       SEMILOCAL, *LOCAL_P, *OCCUPATIONS, grid=4, potentials=3 * POINTS + 2, gaussians=1),
    "cpmd_goedecker": reader("C.cpmd", cpmd("GOEDECKER", GOEDECKER, charges=(6, 4), functional=900),
                             COMPUTED | {"PP_LOCAL": "potentials", "PP_BETA": "gaussians",
                                         "grid points, rmax=": "grid"},
                             grid=5 + 2 * mesh(6), potentials=mesh(6), gaussians=3 * (mesh(6) + 2)),
    "cpmd_incomplete": reader("H.cpmd", cpmd("NUMERIC", f" {POINTS} {STEP}\n{TABLES}"), written=False),
    # FHI tables after a header of abinit, with other text after them, and without a header.
    "fhi": reader("H.fhi", fhi(abinit()), DERIVED, "1 1", *OCCUPATIONS, grid=4 + POINTS, gaussians=1),
    "fhi_core": reader("H.fhi", fhi(abinit(), rows(RADII, core(RADII), *[[0.0] * POINTS] * 2)),
                       DERIVED, "/", *OCCUPATIONS, grid=4 + POINTS, gaussians=1),
    "fhi_text": reader("H.fhi", fhi(abinit(), "end of the file\n"), DERIVED, "/", *OCCUPATIONS,
                       grid=4 + POINTS, gaussians=1),
    "fhi_unknown": reader("H.fhi", fhi(abinit(code=5)), written=False),
    "cpi": reader("H.cpi", fhi(""), {}, "H", "PBE", "1 1", *OCCUPATIONS, written=False),
}

# Absolute and relative allowances before printing.
NOISE = dict(grid=("0", "1.0e-14"), potentials=("1.0e-13", "0"), transforms=("1.0e-10", "0"),
             gaussians=("1.0e-317", "2.0e-12"))
RULES = dict(exact=phonon_text.same, **{field: phonon_text.linear(*noise) for field, noise in NOISE.items()})
ACCEPTANCE = phonon_text.acceptance(NOISE, "numbers of all other lines")
STREAMS = ("stdout", "stderr")


def input_files(source, report, cases=CASES):
    def contents(name, data):
        if isinstance(data, bytes):
            return data
        folder = PurePosixPath(data).parent
        return phonon_text.pinned(source, report, folder, [name], PurePosixPath())[name]

    return {case: {name: contents(name, data) for name, data in files.items()}
            for case, (_, files, *_) in cases.items()}


def execute(name, exe, _, work, __, env):
    """Join the messages and the files of all calls."""
    joined = dict.fromkeys(STREAMS, "")
    for step in CASES[name].steps:
        found = phonon_text.observe(exe.with_name(step.program), None, work, env, step.command,
                                    args=step.args, errors=True)
        joined = found["files"] | {key: text + found["files"].get(key, "") for key, text in joined.items()}
        if found["exit"]:
            break
    return dict(exit=found["exit"], files=joined)


DATE = re.compile(r'(Generation date: |date=")\d{8}')
NOTE = re.compile(r"Note: The following floating-point exceptions are signalling:.*\n")
# The format of the original has no room for the letter of an exponent with three digits.
EXPONENT = re.compile(r"(?<=\.\d{15})(?=[-+]\d{3}(?!\d))")


def comparable(name, text, status):
    """Replace what is not compared, and complete the exponents."""
    if name == "stderr":
        return "runtime error" if status == 2 else NOTE.sub("", text)
    return EXPONENT.sub("E", DATE.sub(r"\1day", text) if name == "NewPseudo.UPF" else text)


def kind(rules, name, tag, line):
    """The rules of the real numbers in a line of UPF data, or of a table or message without an element."""
    element = tag.partition(".")[0].upper()
    if element:
        return rules.get(element, "exact")
    return next((rule for part, rule in rules.items() if part in name or part in line), "exact")


def judge(check, name, left, right):
    case = CASES[name]
    for filename in left:
        sides = [comparable(filename, side[filename], case.exit) for side in (left, right)]
        if filename.endswith((".wfc", ".beta", ".pot")):
            # WRITE uses F12.6 throughout these tables. Keep the exact line
            # and column, without treating asterisks as either zero or NaN.
            overflow = "*" * 12
            if any(overflow in side for side in sides):
                def positions(text):
                    return [(i, j) for i, line in enumerate(text.splitlines())
                            for j in range(0, len(line), 12) if line[j:j + 12] == overflow]

                phonon_text.exact(check, "overflow", *map(positions, sides))
                sides = [side.replace(overflow, "#" * 12) for side in sides]
        phonon_text.compare_lines(check, filename, *sides, partial(kind, case.rules), RULES)


def programs_for(cases):
    steps = (step.program for case in cases.values() for step in case.steps)
    return tuple(oracle.core.select_targets(oracle.PROBES["upfconv"], steps))


def coverage(report, cases=CASES):
    """Require every program, every output file and every number with a tolerance."""
    expected = {name: (case.exit, dict.fromkeys(NOISE, 0) | case.counts) for name, case in cases.items()}
    return phonon_text.coverage(report, expected, programs_for(cases)) and all(
        item["files"] == sorted((*STREAMS, *CASES[item["case"]].outputs))
        for row in report["comparisons"] for item in row["results"])


# The modules of the makefile that the programs use, in the order of their dependence.
MODULES = (
    "upf_kinds", "upf_const", "upf_io", "upf_params", "upf_parallel_include", "upf_error", "upf_utils",
    "pseudo_types", "upf_invmat", "xmltools", "atomic_number", "simpsn", "splinelib", "read_upf_new", "read_upf_v1",
    "read_uspp", "read_psml", "read_ncpp", "read_ps", "casino_pp", "write_upf_new", "read_cpmd", "read_fhi",
)
HEADER = "include/qe_version.h"
# The reasons are in the description above.
OPTIONS = {"hgh2qe.f90": ["-finit-integer=4"], "read_cpmd.f90": ["-fcheck=no-bounds"]}
# Keep the ordinary flags above. The diagnostic isolates the implied DO
# in interpolate and the uninitialized lmax_rho in the CASINO output.
DIAGNOSTIC_OPTIONS = OPTIONS | {
    "hgh2qe.f90": [*OPTIONS["hgh2qe.f90"], "-fno-frontend-optimize"],
    "casino2upf.f90": ["-finit-derived", "-finit-integer=0"],
}
DRIVER = """program cpmd_fhi_probe
  use pseudo_types, only: pseudo_upf, reset_upf
  use cpmd_module, only: read_cpmd
  use fhi, only: readfhi
  use write_upf_new, only: write_upf
  implicit none
  type(pseudo_upf) :: upf
  character(len=256) :: filein
  integer :: ierr
  call get_command_argument(1, filein)
  open(unit=4, file=trim(filein), status='old', form='formatted')
  call reset_upf(upf)
  ierr = 0
  if (index(filein, '.cpmd') > 0) then
     call read_cpmd(4, upf, ierr)
  else
     call readfhi(4, upf)
  end if
  write(*, '("ierr = ",i3)') ierr
  if (ierr == 0 .and. upf%zmesh > 0) call write_upf(trim(filein)//'.UPF', upf, schema='v2')
end program
"""


def reference(compiler, source, root, env, optimization, report, *, programs=None, options=OPTIONS):
    """Compile the original programs and the driver of the two readers from the pinned sources.

    The makefile of upflib links its modules with every program except hgh2qe.x, which needs none
    of them and which only CMake builds.
    """
    work = root / optimization
    work.mkdir()
    if programs is None:
        programs = programs_for(CASES)
    modules = () if programs == ("hgh2qe",) else MODULES
    mains = [program.replace("-", "_") for program in programs]
    paths = [f"upflib/{name}.f90" for name in (*modules, *mains) if name != "cpmd_fhi_probe"]
    _, *files = oracle.stage_sources(source, work, (HEADER, *paths), report)
    if "cpmd_fhi_probe" in mains:
        files.append("cpmd_fhi_probe.f90")
        (work / files[-1]).write_text(DRIVER)
    flags = ["-" + optimization, *standalone.FLAGS]
    for filename in files:
        oracle.run([compiler, *flags, *options.get(filename, ()), "-c", filename], work, env=env)
    for program, main_name in zip(programs, mains, strict=True):
        objects = [f"{name}.o" for name in (*modules, main_name)]
        oracle.compile_program(compiler, work, [*objects, "-lopenblas"], env, flags, work / program)
    digests = {program: oracle.sha((work / program).read_bytes()) for program in programs}
    used = {f: options[f] for f in files if f in options}
    return work / programs[0], dict(configure=list(standalone.FLAGS), file_options=used, **digests)


def compiler_reference(compiler, source, root, env, optimization, report, exe, record):
    """Build the same selected programs from the same source with file-specific compiler options."""
    programs = tuple(name for name in oracle.PROBES["upfconv"] if name in record)
    if not programs or exe.name != programs[0]:
        raise ValueError("missing original converter build")
    changed = [name for name in programs if (filename := name + ".f90") in DIAGNOSTIC_OPTIONS
               and DIAGNOSTIC_OPTIONS[filename] != OPTIONS.get(filename)]
    if not changed:
        raise ValueError("no selected converter has diagnostic compiler options")
    report["changed_programs"] = changed
    return reference(compiler, source, root, env, optimization, report, programs=programs,
                     options=DIAGNOSTIC_OPTIONS)


def main():
    compare = partial(phonon_text.compare_runs, judge=judge)
    return pw_reference.compare_programs(
        __file__,
        __doc__,
        tools=("tools/phonon_text.py", "tools/standalone.py", "tools/validate_smearing.py",
               "tools/cpmd_fhi_probe.rs"),
        inputs=input_files,
        cases=CASES,
        coverage=coverage,
        programs=programs_for,
        acceptance=ACCEPTANCE,
        driver="upflib/upfconv.f90",
        execute=execute,
        compare=compare,
        builder=reference,
        diagnostics=(pw_reference.Diagnostic(
            "compiler", compiler_reference, execute, compare, lambda extra, report, cases: coverage(extra, cases)
        ),),
    )


if __name__ == "__main__":
    oracle.cli(main, "upfconv")
