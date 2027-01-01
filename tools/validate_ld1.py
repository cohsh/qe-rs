#!/usr/bin/env python3
"""Compare the all-electron results and all files of the original ld1.x and of the Rust program.

Both programs read the same bytes in separate fresh directories: the public all-electron
examples, other public examples as all-electron calculations (iswitch=1), and variants that
reach the options without an example. The messages and every output file are compared line by
line as described in phonon_text.

The acceptance below was fixed before the first run. Energies are in Ry, lengths in bohr.

Exact: the exit status, the names of the output files, all text, all integers with the number of
iterations, and all numbers that the program copies from its input or takes from the grid, such
as occupations, energies of the logarithmic derivatives and the radius of a maximum. The printed
exchange potential is exactly zero without an optimized potential.

Both programs do the same operations in the same order. They differ in the rounding of powers
and of BLAS and LAPACK, and therefore sometimes in the last correction of a level, which the
solvers omit below 1.0e-10. All allowances apply before printing.

Levels with their relativistic terms: 2.0e-9 and 1.0e-10 of the magnitude. An omitted correction
is at most 1.0e-10 Ry or 1.4e-9 eV, and a deep level has rounding errors in its own scale.

Energies: 1.0e-7 and 1.0e-10 of the magnitude. They add the levels of at most 92 electrons.

Error of the potential in the last iteration: the program prints its mean square, which ends
below tr2=1.0e-14. The roots, near 1.0e-7, may differ by 1.0e-8 within their printed digits.

Wavefunctions, overlaps and averages of r: 1.0e-8. A normalized wavefunction changes by at most
50 per Ry of its level. Norms and charges of the two components of a spinor: 1.0e-9 and 1.0e-9 of
the magnitude.

Charge density: 1.0e-7, but at most 1.0e-6 of its magnitude. A change of 2.0e-9 in a level moves
the tail at a distance of 100 by 3e-7 of its magnitude. The solver cuts the tails of wavefunctions
below exp(-80), which allows 1.0e-60 in addition.

Grid: 1.0e-15 of the magnitude, for an exponential function.

Logarithmic derivative L: 1.0e-8*(1+L**2). The factor is the derivative of a tangent.

Optimized potentials (OEP and KLI) come from linear equations that amplify rounding errors. In a
model calculation for carbon and neon with random relative errors of 1.0e-15 in every orbital,
Hartree potential and Green function the levels changed by 9e-9, the energies by 8.3e-8, the
exchange potential by 2.9e-8 and the root of the error by 8e-9. Allowed are 2.0e-7 for levels and
shifts in each unit, 1.0e-8 of the energies, 1.0e-6 for the exchange potential and 3.0e-8 for the
root. The numbers of iterations are exact here too.

Coefficient C6: the original takes the derivative of the exchange-correlation potential from an
array that it never sets, so its results are undefined. It runs without this option, and the
published results of the examples complete its output. An independent solution of the same
equations agrees with them within 4.0e-6 of their magnitude. Allowed are 1.0e-5 of the magnitude
for polarizabilities and C6, and 1.0e-6 for the levels in this part.

Not compared, because the original leaves the values undefined: the energies with the exchange
and correlation of spin-polarized gradient corrections, and the change of the potential before
C6. The second table of polarizabilities, which has no published counterpart, is compared without
its polarizabilities. Dates in files are not compared. The potential of meta-GGA functionals
depends on undefined derivatives, so no case uses them. No input of the program reaches an
external field.
"""

from decimal import Decimal
from functools import partial
import math
from pathlib import PurePosixPath
import re
import shlex
from typing import NamedTuple

import oracle
import phonon_text
import pw_reference


EXAMPLES = PurePosixPath("atomic/examples")


class Case(NamedTuple):
    """One run of ld1.x on an example."""

    file: str  # below EXAMPLES, or an empty input
    changes: dict  # of the settings in the file
    resolved: dict = {}  # settings that the program finds itself
    exit: int = 0
    late: bool = False  # an error after the results
    stdin: bool = False


def example(file, **changes):
    return Case(file, changes)


def stops(file, **changes):
    return Case(file, changes, exit=1)


# Comment lines name what a group of variants adds to the examples.
CASES = {
    **{name.replace(".", "_"): example(f"all-electron/{name}.in")
       for name in ("ar", "c_oep", "cu", "cu1", "f", "fe", "h", "h.oep", "he", "he.oep", "mg", "ne.kli",
                    "ne_oep", "pt", "u", "u1", "w")},
    # Logarithmic derivatives with each of the three equations, and states without electrons.
    "al": example("pseudo-gen/al.in", iswitch=1),
    "ni": example("pseudo-test/ni.in", iswitch=1),
    "as_dirac": example("pseudo-gen/as.in", iswitch=1),
    "al_spin": example("pseudo-gen/al.in", iswitch=1, lsd=1, file_charge="charge.dat"),
    "pt_small": example("pseudo-gen/pt.in", iswitch=1, verbosity="high", lsmall=True, prefix="pt", max_out_wfc=3),
    # Functionals.
    "s": example("pseudo-test/s.in", iswitch=1),
    "s_blyp": example("pseudo-test/s.in", iswitch=1, dft="BLYP"),
    "s_olyp": example("pseudo-test/s.in", iswitch=1, dft="OLYP"),
    "s_pbe0": example("pseudo-test/s.in", iswitch=1, dft="PBE0"),
    "s_vwn": example("pseudo-test/s.in", iswitch=1, dft="SLA-VWN"),
    "s_wigner": example("pseudo-test/s.in", iswitch=1, dft="RXC-WIG"),
    "si": example("pseudo-gen/si_nc.in", iswitch=1),
    "c_kli": example("all-electron/c_oep.in", dft="KLI"),
    # States on separate lines, with and without their spin.
    "o_cards": example("pseudo-gen/o.in", iswitch=1),
    "o_spin": example("pseudo-gen/o.in", iswitch=1, lsd=1, dft="LDA"),
    "o_blyp_spin": example("pseudo-gen/o.in", iswitch=1, lsd=1, dft="BLYP"),
    "o_spin_cards": example("paw_examples/oxygen/spin.in", iswitch=1, prefix="ld1"),
    "mg_stdin": example("all-electron/mg.in")._replace(stdin=True),
    # Relativistic terms of the first order, simple mixing without convergence, and the potential
    # of Latter with two spins.
    "ar_relpert": example("all-electron/ar.in", lsd=0, isic=0, relpert=True, verbosity="high",
                          file_charge="charge.dat"),
    "ar_unconverged": example("all-electron/ar.in", lsd=0, isic=1, relpert=True, beta=0.01),
    "ar_latter": example("all-electron/ar.in", isic=0, latt=1),
    "h_levels": example("all-electron/h.in", noscf=True, isic=0, dft="LDA", relpert=True, verbosity="high", nld=3,
                        config="1s1 2s0 2p0 3s0 3p0 3d0"),
    # The pseudopotential file of a bare nucleus.
    "h_coulomb": example("all-electron/h.in", isic=0, dft="LDA", write_coulomb=True),
    "f_coulomb": example("all-electron/f.in", write_coulomb=True),
    # Units, defaults and occupations.
    "cu_units": example("all-electron/cu.in", rel=1, rytoev_fact=13.6, cau_fact=137.0),
    "fe_average": example("all-electron/fe.in", rel_dist="average"),
    "fe_default": example("all-electron/fe.in", rel=5)._replace(resolved=dict(rel=1)),
    "fe_spins": example("all-electron/fe.in", rel=0, lsd=1, isic=0, dft="LDA", config="[Ar] 3d5 3d1 4s1 4s1"),
    "w_default": example("all-electron/w.in", zed=0.0, atom="W", config="default")._replace(
        resolved=dict(zed=74, config="[Xe] 6s2.0 5d4.0 4f14.0")),
    "u_scalar": example("all-electron/u.in", rel=1, isic=0, max_out_wfc=40),
    # The coefficient C6.
    **{f"c6_{atom}_{functional}": example(f"vdw-in-tfvw/{atom}.sla-{functional}.in")
       for atom, functional in (("ne", "noc"), ("ne", "pz"), ("ar", "pz"), ("ar", "gl"), ("kr", "pz"))},
    # Errors that stop the original.
    "empty": stops(""),
    "unknown_variable": stops("all-electron/ar.in", nonsense=1),
    "unknown_functional": stops("all-electron/ar.in", dft="XYZ"),
    "wrong_charge": stops("all-electron/ar.in", zed=104.0),
    "wrong_symbol": stops("all-electron/ar.in", atom="Al"),
    "wrong_window": stops("all-electron/ar.in", eminld=5.0),
    "too_many_waves": stops("all-electron/ar.in", nld=100),
    "two_corrections": stops("all-electron/ar.in", latt=1),
    "relpert_without_rel": stops("all-electron/ar.in", rel=5, relpert=True),
    "spin_and_spinors": stops("all-electron/ar.in", rel=2),
    "missing_shell": stops("all-electron/ar.in", config="[Ar] 3f1"),
    "wrong_occupations": stops("all-electron/ar.in", config="[Ne] 3s2 3p4 3p2"),
    "wrong_xmin": stops("all-electron/ar.in", xmin=-1),
    "too_many_points": stops("all-electron/ar.in", dx=0.001),
    "hartree_fock": stops("all-electron/ar.in", dft="HF"),
    "nonlocal": stops("all-electron/ar.in", dft="VDW-DF"),
    "relativistic_oep": stops("all-electron/ne_oep.in", rel=1),
    "wrong_radius": stops("all-electron/ar.in", rlderiv=200.0, nld=2)._replace(late=True),
    "spinor_coulomb": stops("all-electron/mg.in", write_coulomb=True)._replace(late=True),
}
# The input of the original for the coefficient C6, and its settings that keep the grid.
WITHOUT_C6 = "without_c6.in"
SAME_GRID = dict(vdw=False, xmin=-7.0, dx=0.0125)
FREQUENCIES = 231
FREQUENCY_VALUES = 2 * FREQUENCIES
TABLES_C6 = ("freq-pol.dat", "freq-pol-dft.dat")
# Functionals of the cases with two spins that have gradient corrections.
GRADIENT = ("PBE", "BLYP")

# Absolute and relative allowances.
NOISE = dict(
    levels=("2.0e-9", "1.0e-10"), energies=("1.0e-7", "1.0e-10"), waves=("1.0e-8", "0"), averages=("1.0e-8", "0"),
    norms=("1.0e-9", "1.0e-9"), grid=("0", "1.0e-15"), c6=("0", "1.0e-5"), c6_levels=("1.0e-6", "0"),
)
OPTIMIZED_NOISE = dict(levels=("2.0e-7", "0"), energies=("0", "1.0e-8"), potential=("1.0e-6", "0"))
ROOT, OPTIMIZED_ROOT = "1.0e-8", "3.0e-8"
CHARGE = dict(absolute="1.0e-7", relative="1.0e-6", cut_tail="1.0e-60")
DERIVATIVE = "1.0e-8"
ACCEPTANCE = dict(
    before_printing=dict(NOISE, charge=CHARGE, derivatives=f"{DERIVATIVE}*(1+L**2)", root_of_scf_error=ROOT),
    optimized_potential=dict(OPTIMIZED_NOISE, root_of_scf_error=OPTIMIZED_ROOT),
    after_printing="one unit of the last digit in addition",
    exact=["exit status", "names of the files", "text and integers", "columns and forms of the numbers",
           "numbers of all other lines", "exchange potential without an optimized potential"],
)


def charge(value):
    limits = {key: Decimal(limit) for key, limit in CHARGE.items()}
    return min(limits["absolute"], limits["relative"] * abs(value)) + limits["cut_tail"]


def roots(noise):
    """Accept mean squares whose roots differ by at most `noise` within their printed digits."""
    def rule(left, right):
        small, large = sorted((left, right))
        return (large.value - large.unit / 2).sqrt() <= (small.value + small.unit / 2).sqrt() + Decimal(noise)

    return rule


RULES = dict(
    {field: phonon_text.linear(*noise) for field, noise in NOISE.items()},
    exact=phonon_text.same,
    potential=phonon_text.same,
    charge=phonon_text.nearby(charge),
    derivatives=phonon_text.nearby(lambda value: Decimal(DERIVATIVE) * (1 + value * value)),
    scf_error=roots(ROOT),
)
OPTIMIZED_RULES = RULES | dict({field: phonon_text.linear(*noise) for field, noise in OPTIMIZED_NOISE.items()},
                               scf_error=roots(OPTIMIZED_ROOT))

SETTING = r"\b{}\s*=\s*('[^']*'|[^\s,']+)"
LAST_LINE = re.compile(r"(?m)^[ \t]*/[ \t]*$")
DEFAULTS = dict(
    rmax=100, dx=0, xmin=0, rel=5, lsd=0, isic=0, dft="LDA", config="", noscf=False, relpert=False, verbosity="low",
    vdw=False, lsmall=False, max_out_wfc=7, file_charge="", write_coulomb=False, nld=0, deld=0.03, eminld=-3, emaxld=3,
)
# The shells that each core adds to the one before.
CORES = dict(He="1s", Ne="2s2p", Ar="3s3p", Kr="4s4p3d", Xe="5s5p4d", Hg="6s5d4f", Rn="6p")


def variant(text, changes):
    """Replace or add settings of the first namelist of an input."""
    for name, value in changes.items():
        value = f"'{value}'" if isinstance(value, str) else f".{value}.".lower() if isinstance(value, bool) else value
        end = LAST_LINE.search(text).start()
        namelist, found = re.subn("(?i)" + SETTING.format(name), f"{name}={value}", text[:end])
        if found > 1:
            raise ValueError(f"repeated setting {name}")
        text = namelist + (f"  {name}={value},\n" if not found else "") + text[end:]
    return text


def settings(text):
    """The settings of the first namelist of an input."""
    found = {}
    for name, value in re.findall(SETTING.format(r"(\w+)"), text[:LAST_LINE.search(text).start()]):
        if value.startswith("'"):
            value = value[1:-1].strip()
        elif value.lower() in (".true.", ".false."):
            value = value.lower() == ".true."
        else:
            value = float(value.lower().replace("d", "e"))
        found[name.lower()] = value
    return found


def shells(config, text):
    """The shells of a configuration or of the lines after the namelist.

    The value of each label tells whether the program calculates the shell without electrons
    and does not print it.
    """
    if not config:
        count, *lines = text[LAST_LINE.search(text).end():].split("\n")[1:]
        rows = [line.split() for line in lines[:int(count)]]
        return {label.lower(): float(occupation) < 0 for label, _, _, occupation, *_ in rows}
    core, terms = re.fullmatch(r"\s*(?:\[(\w\w)\])?(.*)", config).groups()
    names = list(CORES)
    inner = "".join(CORES[name] for name in names[:names.index(core) + 1]) if core else ""
    found = dict.fromkeys(re.findall(r"\d\w", inner), False)
    return found | {label: sign == "-" for label, sign in re.findall(r"(\d[spdf])(-?)", terms)}


def undefined_energies(functional, lsd):
    """Whether the original leaves the energy of the gradient correction undefined."""
    return lsd == 1 and functional in GRADIENT


def counts(case, text):
    """The number of values of each kind that a run has to print, from its input."""
    found = dict.fromkeys(RULES.keys() - {"exact"}, 0)
    if case.exit and not case.late:
        return found
    given = DEFAULTS | settings(text) | case.resolved
    states = shells(given["config"], text)
    printed = [label for label, hidden in states.items() if not hidden]
    spins, dirac, verbose = 1 + int(given["lsd"]), given["rel"] == 2, given["verbosity"] == "high"

    def two_j(label):
        return 1 if label.endswith("s") else 2

    def split(labels):
        """The number of states for two spins or for the values of j."""
        return sum(two_j(label) if dirac else spins for label in labels)

    xmin = given["xmin"] or (-8 if given["rel"] > 0 and not given["vdw"] else -7)
    dx = given["dx"] or (0.0125 if given["vdw"] else 0.008)
    mesh = int((math.log(given["zed"] * given["rmax"]) - xmin) / dx + 1) // 2 * 2 + 1
    # Each file has one column for the radius.
    columns = min(split(states) if dirac else len(states), int(given["max_out_wfc"]))
    wavefiles = 1 + given["lsmall"] if dirac else spins
    densities = spins if given["file_charge"] else 0
    coulomb = given["write_coulomb"] and not case.exit
    found.update(
        levels=3 * (split(printed) + dirac * len(printed) + (given["dft"] == "OEP") * spins),
        scf_error=1,
        energies=3 * (5 + 6 * int(given["isic"])) + coulomb,
        averages=sum(split([f" {letter}"]) * (3 * n + n * (n - 1) // 2)
                     for letter in "spdf" for n in [sum(label.endswith(letter) for label in printed)]),
        norms=3 * (split(printed) + 1) if dirac and verbose else 0,
        waves=mesh * (wavefiles * columns + coulomb * split(states)),
        potential=mesh * spins,
        charge=mesh * (densities + coulomb),
        grid=mesh * (wavefiles + spins + bool(densities) + 2 * coulomb),
    )
    if given["relpert"]:
        found["levels"] += 3 * sum(two_j(label) + verbose * (1 + two_j(label)) for label in printed)
    if given["noscf"]:
        found.update(scf_error=0, energies=0)
    elif undefined_energies(given["dft"], given["lsd"]):
        found["energies"] -= 3 * (2 + 4 * int(given["isic"]))
    if given["nld"] and not case.exit:
        energies = int((given["emaxld"] - given["eminld"]) / given["deld"] + 1)
        found["derivatives"] = energies * int(given["nld"]) * spins
    if given["vdw"]:
        # Three values of each method, and a table of 231 frequencies. The lowest level of krypton
        # does not fit into its format.
        found.update(c6=2 * 3 + FREQUENCY_VALUES, c6_levels=len(printed) - (given["zed"] == 36))
    return found


def input_files(source, report, cases=CASES):
    samples = {}
    report["expected_values"] = {}
    report["undefined_domains"] = []
    for name, case in cases.items():
        folder, _, filename = case.file.rpartition("/")
        text = ""
        if filename:
            (data,) = phonon_text.pinned(source, report, folder, [filename], EXAMPLES).values()
            text = variant(data.decode("ascii"), case.changes)
        samples[name] = {"ld1.in": text.encode()}
        report["expected_values"][name] = counts(case, text)
        if case.exit:
            continue
        given = DEFAULTS | settings(text)
        if given["vdw"]:
            samples[name][WITHOUT_C6] = variant(text, SAME_GRID).encode()
            stem = filename.removesuffix(".in")
            published = [f"reference/{stem}.out", f"reference/{stem}.freq-pol.dat"]
            samples[name] |= phonon_text.pinned(source, report, folder, published, EXAMPLES)
            report["undefined_domains"].append(dict(case=name, values="response of the original for C6"))
        if undefined_energies(given["dft"], given["lsd"]):
            report["undefined_domains"].append(dict(case=name, values="energies with a gradient correction"))
    return samples


DERIVATIVES = "     Computing logarithmic derivative in"
# Words of the published results that the current original writes differently, in their order.
REVISED = (
    (20 * "-" + " Compute C6 from polarizability with", 10 * "-" + " Compute C6 from polarizability with"),
    (" (in angstrom^3)   --->", " (in A^3) --->"),
)
POLARIZABILITY = re.compile(r"\d\.\d{6}E[-+]\d\d")


def completed(files, samples):
    """Add the published results for C6 to the files of the original without this option."""
    output, table = (next(data.decode("ascii") for name, data in samples.items() if name.endswith(suffix))
                     for suffix in (".out", ".freq-pol.dat"))
    results = output.partition(DERIVATIVES)[2].partition("\n")[2]
    for old, new in REVISED:
        results = results.replace(old, new, 1)
    table = table.replace("alpha(angstrong)", "alpha(angstrom)", 1)
    return files | {"stdout": files["stdout"].replace(WITHOUT_C6, "ld1.in", 1) + results,
                    "freq-pol.dat": table, "freq-pol-dft.dat": table}


def execute(name, exe, reference, work, files, env, *, direct_c6=False):
    program, label = (exe.with_name("ld1.x"), "LD1") if reference else (exe, None)
    if CASES[name].stdin:
        return phonon_text.observe(program, label, work, env, files["ld1.in"].decode())
    if not reference or direct_c6 or WITHOUT_C6 not in files:
        return phonon_text.observe(program, label, work, env, "", args=("-in", "ld1.in"))
    found = phonon_text.observe(program, label, work, env, "", args=("-in", WITHOUT_C6))
    return dict(found, files=completed(found["files"], files))


DATE = re.compile(r'(Generation date: |date=")[ \d]\d[A-Z][a-z]{2}\d{4}')
ENERGY = re.compile(r"(?m)^( {5}(?:Etot =|Exc  =|Esicxc=|Esictot=|tot-Exc=|int-Exc=)) +\S+ Ry, +\S+ Ha, +\S+ eV$")
CHANGE = re.compile(r"(?m)^( Vpot-Vnew)[ \d.]+(?:E-\d{3} *)?$")
# Only the modified atomic diagnostic reads a fresh run for C6.
# Its uninitialized second spin can also produce a nonfinite diagnostic.
DIRECT_CHANGE = re.compile(r"(?m)^( Vpot-Vnew) *[+-]?(?:\d+(?:\.\d*)?(?:[ED][+-]?\d+)?|NaN|Infinity) *$")
C6_LEVEL = re.compile(r"(?: [ \d]\d){4} ")
OVERFLOW = re.compile(rf"(?m)^({C6_LEVEL.pattern} *\S+?)\*{{10}}")


def comparable(name, text, undefined, *, direct_c6=False):
    """Replace dates and undefined numbers by their descriptions."""
    if name.endswith(".UPF"):
        return DATE.sub(r"\1date", text)
    if name == "freq-pol-dft.dat" and not direct_c6:
        return POLARIZABILITY.sub("polarizable", text)
    if name != "stdout":
        return text
    change = DIRECT_CHANGE if direct_c6 else CHANGE
    text = OVERFLOW.sub(r"\1 too large", change.sub(r"\1 undefined", text))
    return ENERGY.sub(r"\1 undefined", text) if undefined else text


STATE = re.compile(r" {5}\d \d ")
# Parts of other lines in the messages with the rules of their numbers.
MESSAGES = {" -E_": "levels", "shift :": "levels", "final scf error": "scf_error", " Ry,": "energies",
            "     LC ": "norms", "Static polarizability": "c6", "C6 coefficient": "c6"}
# The first and all other columns of the tables by a part of the name of their file.
TABLES = {".wfc": ("grid", "waves"), ".dlog": ("exact", "derivatives"), "vx.pot": ("grid", "potential"),
          "charge.dat": ("grid", "charge"), "freq-pol": ("exact", "c6")}
SECTIONS = {"PP_R": "grid", "PP_RAB": "grid", "PP_RHOATOM": "charge"}


def kind(name, tag, line):
    """The rules of the real numbers in one line of a file. The last one also holds for all others."""
    if name == "stdout":
        if STATE.match(line):
            # A level has three units. Before it are j, the occupation or both.
            return ["exact"] * (line.count(".") - 3) + ["levels"]
        if C6_LEVEL.match(line):
            return ["exact", "c6_levels"]
        if line.startswith("     s("):
            return ["averages", "averages", "averages", "exact"]
        return next((field for text, field in MESSAGES.items() if text in line), "exact")
    for part, fields in TABLES.items():
        if part in name:
            return fields
    if line.lstrip().startswith("<"):
        return ["exact", "energies", "exact"] if tag == "PP_HEADER" else "exact"
    return "waves" if tag.startswith("PP_CHI.") else SECTIONS.get(tag, "exact")


HEADING = re.compile(r"     dft =(.*?)   lsd =(\d)")


def judge(check, _, left, right, *, direct_c6=False):
    heading = HEADING.search(left["stdout"])
    functional, lsd = (heading[1], int(heading[2])) if heading else ("", 0)
    rules = OPTIMIZED_RULES if functional in ("OEP", "KLI") else RULES
    undefined = undefined_energies(functional, lsd)
    for name in left:
        sides = [comparable(name, side[name], undefined, direct_c6=direct_c6) for side in (left, right)]
        before = check.counts.get("c6", 0)
        phonon_text.compare_lines(check, name, *sides, kind, rules)
        if direct_c6 and name in TABLES_C6:
            measured = check.counts.get("c6", 0) - before
            # Each table has a header, a blank line and one record per frequency.
            phonon_text.exact(check, name, (FREQUENCIES + 2, FREQUENCY_VALUES),
                              (len(sides[0].splitlines()), measured))


def coverage(report, cases=CASES):
    """Require every value that the inputs of all cases ask for, from both references."""
    values = report["expected_values"]
    expected = {name: (case.exit, values.get(name)) for name, case in cases.items()}
    return values.keys() == cases.keys() and phonon_text.coverage(report, expected, ("ld1",))


# Both optional diagnostics link these pinned routines before OpenBLAS.
PINNED_LINEAR_ALGEBRA = (
    *(f"external/lapack/BLAS/SRC/{name}.f" for name in ("ddot", "dscal", "dtrsm", "dgemm", "idamax", "dger")),
    *(f"external/lapack/SRC/{name}.f" for name in ("dgetrf2", "dgetrf", "dgetrs", "dgesv", "dlaswp")),
)


def return_derivative(text):
    """Expose the computed derivative through the explicit optional-argument interface."""
    for before, after in (
        ("only : xclib_set_threshold, xclib_dft_is", "only : xclib_set_threshold, xclib_dft_is, dmxc"),
        ("   deallocate( rho_d, dvxc_d )", "   dvxc(:) = dvxc_d(:,1,1)\n   deallocate( rho_d, dvxc_d )"),
    ):
        if text.count(before) != 1:
            raise ValueError("unexpected dvxc_dn source")
        text = text.replace(before, after)
    return text


def atomic_reference(compiler, source, root, env, opt, report, exe, record, *, direct_c6=False):
    """Verify the original link, then replace lschps.o and optionally repair C6."""
    tree = exe.parent.parent
    obj = tree / "atomic/src"
    work = root / ("atomic-" + opt)
    work.mkdir()
    makefile = "atomic/src/Makefile"
    if (obj / "Makefile").read_bytes() != oracle.pinned_blob(source, makefile):
        raise ValueError("changed atomic Makefile")
    recipe = "objects:\n\t@echo $(LDFLAGS) ld1.o $(LD1OBJS) $(LD1MODS) $(QEMODS) $(QELIBS)\n"
    result = oracle.run(["make", "--no-print-directory", "-s", "-f", "Makefile", "-f", "-", "objects"],
                        obj, recipe, env=env)
    args = shlex.split(result.stdout)
    baseline = work / "original"
    oracle.compile_program(compiler, obj, args, env, (), baseline)
    if oracle.sha(baseline.read_bytes()) != record["ld1"]:
        raise ValueError("atomic objects do not reproduce the prepared ld1.x")
    for unit in ("c6_tfvw.o", "lschps.o"):
        if args.count(unit) != 1:
            raise ValueError(f"unexpected atomic object list for {unit}")

    sources = ("atomic/src/lschps.f90", *PINNED_LINEAR_ALGEBRA)
    if direct_c6:
        sources = ("atomic/src/c6_tfvw.f90", *sources)
    files = oracle.stage_sources(source, work, sources, report)
    flags = ["-" + opt, *oracle.FP_FLAGS, "-cpp", "-ffree-line-length-none"]
    includes = ["-I" + str(tree / path) for path in ("Modules", "UtilXlib", "XClib", "upflib", "atomic/src")]
    lschps_flags = ["-fno-tree-vectorize"]
    build = dict(configure=flags[1:], original=record["ld1"], lschps_flags=lschps_flags,
                 source_modified=direct_c6, pinned_linear_algebra=PINNED_LINEAR_ALGEBRA)
    replacements = {}
    if direct_c6:
        c6, *files = files
        patched = work / "return_derivative.f90"
        patched.write_text(return_derivative((work / c6).read_text()))
        build["modified_c6_sha256"] = oracle.sha(patched.read_bytes())
        replacements["c6_tfvw.o"] = (patched, [])
    solver, *algebra = files
    replacements["lschps.o"] = (work / solver, lschps_flags)
    for unit, (path, options) in replacements.items():
        oracle.run([compiler, *flags, *includes, *options, "-c", path, "-o", unit], work, env=env)
        args[args.index(unit)] = str(work / unit)
    program = work / "ld1.x"
    oracle.compile_program(compiler, obj, [*(work / f for f in algebra), *args], env, flags, program)
    build.update(ld1=oracle.sha(program.read_bytes()), replaced_objects=list(replacements))
    return program, build


def diagnostic_coverage(extra, report, cases=CASES, *, direct_c6=False):
    """Keep the ordinary counts unless the reference computes both C6 tables."""
    values = extra["expected_values"] = {k: v.copy() for k, v in report["expected_values"].items()}
    if direct_c6:
        for name, files in report["inputs"].items():
            if WITHOUT_C6 in files:
                values[name]["c6"] += FREQUENCY_VALUES
                values[name].update(dict.fromkeys(TABLES_C6, 1))
    return coverage(extra, cases)


def main():
    compare = partial(phonon_text.compare_runs, judge=judge)

    def direct(action):
        return partial(action, direct_c6=True)

    return pw_reference.compare_programs(
        __file__,
        __doc__,
        tools=("tools/phonon_text.py",),
        inputs=input_files,
        cases=CASES,
        coverage=coverage,
        acceptance=ACCEPTANCE,
        driver="atomic/src/ld1.f90",
        execute=execute,
        compare=compare,
        atomic=("ld1",),
        diagnostics=(
            pw_reference.Diagnostic("pinned", atomic_reference, execute, compare, diagnostic_coverage),
            pw_reference.Diagnostic("atomic", direct(atomic_reference), direct(execute),
                                    partial(phonon_text.compare_runs, judge=direct(judge)), direct(diagnostic_coverage)),
        ),
    )


if __name__ == "__main__":
    oracle.cli(main, "ld1")
