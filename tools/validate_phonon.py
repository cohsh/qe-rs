#!/usr/bin/env python3
"""Compare Gamma-point phonons from serial pw.x and ph.x with one qe-pw --ph run.

Both sides receive the same PW input, pseudopotential and phonon input bytes in
separate fresh directories. The reference runs unmodified pw.x and then ph.x. The
candidate computes the ground state and the response in one process. The reference
observables come from the restart files, the XML dynamical matrix and the text that
ph.x writes by itself.

The acceptance below was fixed before the first run.

Exact: the q point, one representation with one perturbation for each Cartesian
displacement, the number of DFPT iterations of each representation, alpha_mix at
its three printed decimals and the SCF stopping iteration. Without point symmetry
both programs use the Cartesian displacements as patterns, so every matrix in the
pattern basis is compared element by element. The reference must report that basis.

Dynamical matrices (after dynmat0, after each representation, and the Cartesian
matrix of the q point): each real and imaginary part within 3.0e-6 Ry/bohr^2. They
are first-order quantities of a ground state converged to 1e-12 Ry and follow the
rule of the eigenvalues in the direct PW comparison.

Squared frequencies: within 3.0e-6 * 3 nat / (smallest mass in Ry atomic units),
in Ry^2. An eigenvalue of the mass-scaled Hermitian matrix moves by at most the
norm of its perturbation, which this bound takes from the element tolerance. The
reference value is the signed square of the XML frequency. Frequencies are
reported and not judged, because their error has no bound near zero.

Iteration history: thresh within 1e-3 relative (four printed digits), the residual
norm sqrt(|ddv_scf|^2) within 1.0e-6 + 1.0e-3 times the reference (a first-order
quantity limited by the square root of the SCF threshold and by the printed
digits), the average solver iteration count within 0.05 (one printed decimal) and
the Ewald alpha within 5e-5 (four printed decimals).

Eigenvectors are not compared. Degenerate modes have no unique basis.
"""

from collections import Counter
from fractions import Fraction
from functools import partial
from itertools import product
import math
import re
from xml.etree import ElementTree

import oracle
import pw_reference
import validate_crystal as crystal


# Phonon case and the direct PW input that supplies its ground state. The direct
# comparison checks the complete SCF observables of the same input bytes. Every
# input selects the PZ functional, the scope of the response translated so far.
CASES = {"si": "si", "si_inv": "si-inv", "si_nlcc": "si-nlcc", "mgo_pz": "mgo-pz"}
NAT = 2  # atoms in every input cell
MODES = 3 * NAT
PH_INPUT = "tests/ph/gamma.in"
# ph.x keeps its restart files under outdir/_ph<image>/<prefix>.phsave.
SAVE = "_ph0/crystal.phsave"
MATRIX = 3.0e-6
# Absolute and relative allowance. The reference scales the relative part.
LIMITS = dict(
    dyn0=(MATRIX, 0.0),
    rec=(MATRIX, 0.0),
    phi=(MATRIX, 0.0),
    ewald_alpha=(5.0e-5, 0.0),
    thresh=(0.0, 1.0e-3),
    residual=(1.0e-6, 1.0e-3),
)
AVERLT = Fraction(1, 20)
STEP_FIELDS = ("thresh", "alpha_mix", "residual", "averlt")
RULES = {field: oracle.core.Rule("absolute_relative", atol=a, rtol=r) for field, (a, r) in LIMITS.items()}
RULES["etot"] = crystal.RULES["etot"]
ACCEPTANCE = dict(
    absolute_relative={field: list(pair) for field, pair in LIMITS.items()},
    etot=crystal.LIMITS["etot"],
    w2=dict(matrix=MATRIX, rule="matrix * 3 nat / (smallest mass * AMU_RY), reported for each case"),
    averlt=float(AVERLT),
    exact=["q point", "representations", "perturbations", "DFPT iterations",
           "alpha_mix at three decimals", "SCF steps"],
    reported=["frequencies"],
    not_compared=["eigenvectors"],
)
# Leading one-based indices, integers and binary64 values of each qe-pw phonon record.
RECORDS = {
    "ph_xq": (0, 0, 3),
    "ph_ewald_alpha": (0, 0, 1),
    "ph_nirr": (0, 1, 0),
    "ph_npert": (1, 1, 0),
    "ph_dyn0": (2, 0, 2),
    "ph_iter": (2, 0, 4),
    "ph_rec": (3, 0, 2),
    "ph_phi": (4, 0, 2),
    "ph_w2": (1, 0, 1),
    "ph_freq": (1, 0, 2),
}
# phqscf.f90, dfpt_kernels.f90 and d2ionq.f90 write these lines.
HEADING = re.compile(r"Representation #\s*(\d+) mode #\s*(\d+)$")
ITERATION = re.compile(r"iter #\s*(\d+) total cpu time :\s*\S+ secs\s+av\.it\.:\s*(\S+)$")
RESIDUAL = re.compile(r"thresh=\s*(\S+) alpha_mix =\s*(\S+) \|ddv_scf\|\^2 =\s*(\S+)$")
EWALD = re.compile(r"Alpha used in Ewald sum =\s*(\S+)$")


def expected_counts(steps):
    """Observation counts of one case whose representations took the given iterations."""
    square = 2 * MODES * MODES
    return dict(etot=1, ewald_alpha=1, dyn0=square, rec=MODES * square, phi=square, w2=MODES,
                iterations=MODES, **dict.fromkeys(STEP_FIELDS, sum(steps)))


def coverage(report):
    """Require every case, both phonon references and all fixed observation counts."""
    builds = report["reference_builds"]
    if (report["cases"] != len(CASES) or set(builds) != {"O0", "O3"}
            or any(not isinstance(record.get(pw_reference.OPTIONAL), str) for record in builds.values())):
        return False
    for row in report["comparisons"]:
        results = row["results"]
        if not oracle.core.case_coverage(CASES, (item["case"] for item in results))["complete"]:
            return False
        for item in results:
            steps = item["iterations"][0]
            if (len(steps) != MODES or any(type(n) is not int or n < 1 for n in steps)
                    or item["measurements"] != expected_counts(steps)):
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


def input_files(source, report):
    """Take each PW input and its potentials from the direct comparison and add the phonon input."""
    record = dict(source_sha256={})
    every = crystal.input_files(source, record)
    gamma = (oracle.PROJECT / PH_INPUT).read_bytes()
    samples = {}
    for name, sample in CASES.items():
        files = {"crystal.in": every[sample]["crystal.in"], "gamma.in": gamma}
        for upf, path, _ in crystal.CASES[sample][0]:
            files[upf] = every[sample][upf]
            report["source_sha256"][path] = record["source_sha256"][path]
        samples[name] = files
    return samples


def document(path):
    try:
        return ElementTree.parse(path).getroot()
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


def iterations(output):
    """Read the Ewald parameter and the printed history of every converged representation."""
    alpha = []
    rows = []
    done = []
    average = None
    for line in map(str.strip, output.splitlines()):
        if match := HEADING.match(line):
            if average is not None or len(done) != len(rows) or {len(rows) + 1} != set(map(int, match.groups())):
                raise ValueError("unexpected representation in the PHonon output")
            rows.append([])
        elif match := ITERATION.match(line):
            if average is not None or len(done) == len(rows) or int(match[1]) != len(rows[-1]) + 1:
                raise ValueError("unexpected DFPT iteration in the PHonon output")
            average = match[2]
        elif match := RESIDUAL.match(line):
            if average is None:
                raise ValueError("missing DFPT iteration heading in the PHonon output")
            rows[-1].append((float(match[1]), match[2], float(match[3]), average))
            average = None
        elif line == "Convergence has been achieved":
            if average is not None or len(done) == len(rows) or not rows[-1]:
                raise ValueError("unexpected convergence report in the PHonon output")
            done.append(len(rows))
        elif line == "No convergence has been achieved":
            raise ValueError("unconverged representation in the PHonon output")
        elif match := EWALD.match(line):
            alpha.append(float(match[1]))
    if len(alpha) != 1 or len(done) != MODES or len(rows) != MODES:
        raise ValueError("incomplete PHonon output")
    return alpha[0], rows


def original(work, output):
    """Read the observables of unmodified ph.x: restart files, XML matrix and text."""
    if "JOB DONE." not in output:
        raise ValueError("PHonon did not finish normally")
    atoms, axes, modes = (range(1, size + 1) for size in (NAT, 3, MODES))
    # io_dyn_mat.f90 writes the geometry, the Cartesian matrix of each q and the frequencies.
    final = document(work / "dyn.xml")
    geometry = child(final, "GEOMETRY_INFO")
    if integer(geometry, "NUMBER_OF_ATOMS") != NAT or integer(geometry, "NUMBER_OF_Q") != 1:
        raise ValueError("expected one q point of a two-atom cell")
    masses = [numbers(geometry, f"MASS.{nt}", 1)[0] for nt in range(1, integer(geometry, "NUMBER_OF_TYPES") + 1)]
    block = child(final, "DYNAMICAL_MAT_.1")
    phi = {}
    for na, nb in product(atoms, atoms):
        phi.update(((na, nb, *cell), z) for cell, z in matrix(block, f"PHI.{na}.{nb}", len(axes)).items())
    tail = child(final, "FREQUENCIES_THZ_CMM1")
    # ph_restart.f90 writes the patterns before and the partial matrices during the run.
    save = work / SAVE
    info = child(document(save / "patterns.1.xml"), "IRREPS_INFO")
    nsymq = integer(info, "QPOINT_GROUP_RANK")
    (minus_q,) = words(info, "MINUS_Q_SYM")
    if (integer(info, "QPOINT_NUMBER") != 1 or nsymq != 1 or integer(info, "NUMBER_IRR_REP") != MODES
            or minus_q not in ("true", "false")):
        raise ValueError("expected one representation for each Cartesian displacement")
    for irr in modes:
        representation = child(info, f"REPRESENTION.{irr}")
        pattern = numbers(child(representation, "PERTURBATION.1"), "DISPLACEMENT_PATTERN", 2 * MODES)
        if (integer(representation, "NUMBER_OF_PERTURBATIONS") != 1
                or pattern != [float(slot == 2 * irr - 2) for slot in range(2 * MODES)]):
            raise ValueError("expected Cartesian displacement patterns")
    alpha, rows = iterations(output)
    return dict(
        xq=tuple(numbers(block, "Q_POINT", 3)),
        alpha=alpha,
        masses=masses,
        nsymq=nsymq,
        minus_q=minus_q == "true",
        dyn0=partial_matrix(save / "dynmat.1.0.xml"),
        rec=[partial_matrix(save / f"dynmat.1.{irr}.xml") for irr in modes],
        phi=phi,
        freq=[tuple(numbers(tail, f"OMEGA.{nu}", 2)) for nu in modes],
        history=rows,
    )


def candidate(lines, tr2_ph):
    """Index every phonon record of qe-pw and require the complete set of a two-atom cell."""
    found = {key: {} for key in RECORDS}
    for line in lines:
        key, *values = line.split()
        if key not in RECORDS:
            raise ValueError("unexpected phonon record " + key)
        indices, integers, reals = RECORDS[key]
        index = tuple(map(int, values[:indices]))
        split = indices + integers
        row = (*map(int, values[indices:split]), *map(float, values[split:]))
        if len(values) != split + reals or index in found[key] or not all(map(math.isfinite, row)):
            raise ValueError("malformed, repeated or nonfinite phonon record " + key)
        found[key][index] = row
    atoms, axes, modes = (range(1, size + 1) for size in (NAT, 3, MODES))
    # Every representation needs a first iteration and an unbroken sequence after it.
    steps = Counter({irr: 1 for irr in modes})
    steps.update(irr for irr, step in found["ph_iter"] if step > 1)
    required = {
        "ph_xq": [()],
        "ph_ewald_alpha": [()],
        "ph_nirr": [()],
        "ph_npert": product(modes),
        "ph_dyn0": product(modes, modes),
        "ph_iter": ((irr, step) for irr in modes for step in range(1, steps[irr] + 1)),
        "ph_rec": product(modes, modes, modes),
        "ph_phi": product(atoms, atoms, axes, axes),
        "ph_w2": product(modes),
        "ph_freq": product(modes),
    }
    for key, indices in required.items():
        if not oracle.core.case_coverage(indices, found[key])["complete"]:
            raise ValueError("incomplete phonon record " + key)
    if found["ph_nirr"][()] != (MODES,) or any(found["ph_npert"][irr,] != (1,) for irr in modes):
        raise ValueError("expected one single-mode representation for each Cartesian displacement")
    history = [[found["ph_iter"][irr, step] for step in range(1, steps[irr] + 1)] for irr in modes]
    # The printed residual decides convergence, so only the last step may pass the threshold.
    if any(not 0.0 <= rows[-1][2] < tr2_ph or any(row[2] < tr2_ph for row in rows[:-1]) for rows in history):
        raise ValueError("DFPT convergence failure or iteration after convergence")
    return dict(
        xq=found["ph_xq"][()],
        alpha=found["ph_ewald_alpha"][()][0],
        dyn0=found["ph_dyn0"],
        rec=[{(mu, nu): found["ph_rec"][irr, mu, nu] for mu, nu in product(modes, modes)} for irr in modes],
        phi=found["ph_phi"],
        w2=[found["ph_w2"][nu,][0] for nu in modes],
        freq=[found["ph_freq"][nu,] for nu in modes],
        history=history,
    )


def execute(name, exe, reference, work, files, env):
    """Run the ground state and the response of one input with either program."""
    command = [exe, "-in", "crystal.in"]
    if reference:
        ground = crystal.original(work, oracle.run(command, work, env=env).stdout, CASES[name])
        response = oracle.run([exe.with_name("ph.x"), "-in", "gamma.in"], work, env=env)
        result = original(work, response.stdout)
    else:
        lines = oracle.run([*command, "--ph", "gamma.in"], work, env=env).stdout.splitlines()
        phonon = [line for line in lines if line.startswith("ph_")]
        ground = crystal.candidate("\n".join(line for line in lines if not line.startswith("ph_")))
        result = candidate(phonon, threshold(files["gamma.in"]))
    result["scf"] = dict(steps=ground["steps"], dr2=ground["dr2"], etot=ground["energy"]["etot"])
    return result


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


def compare(cases, expected, actual, units):
    failures = []
    results = []
    for name, ref, got in zip(cases, expected, actual, strict=True):
        limit = MATRIX * MODES / (min(ref["masses"]) * units["amu_ry"])
        check = oracle.Tally(dict(RULES, w2=oracle.core.Rule("absolute_relative", atol=limit, rtol=0.0)))
        crystal.same_stopping(name, ref["scf"], got["scf"])
        if got["xq"] != ref["xq"]:
            raise ValueError(f"{name}: different q point")
        # Follow the order of the calculation so that the first difference is the earliest one.
        check("etot", ref["scf"]["etot"], got["scf"]["etot"])
        check("ewald_alpha", ref["alpha"], got["alpha"])
        blocks(check, "dyn0", ref["dyn0"], got["dyn0"])
        for irr, (left, right) in enumerate(zip(ref["history"], got["history"], strict=True)):
            # Unequal lengths fail below. The common steps still locate the divergence.
            for (thresh, mix, dr2, average), row in zip(left, right):
                check("thresh", thresh, row[0])
                printed(check, "alpha_mix", mix, row[1], digits=3)
                check("residual", math.sqrt(dr2), math.sqrt(row[2]))
                printed(check, "averlt", average, row[3], allowed=AVERLT)
            check.record("iterations", len(left) == len(right), abs(len(left) - len(right)), len(left), len(right))
            blocks(check, "rec", ref["rec"][irr], got["rec"][irr])
        blocks(check, "phi", ref["phi"], got["phi"])
        # write_dyn_mat_tail stores sign(w2) * sqrt(|w2|) in THz.
        squares = [math.copysign((thz / units["ry_to_thz"]) ** 2, thz) for thz, _ in ref["freq"]]
        for left, right in zip(squares, got["w2"], strict=True):
            check("w2", left, right)
        if check.failed:
            failures.append(name)
        sides = (ref, got)
        results.append(
            dict(
                case=name,
                errors=check.errors,
                measurements=check.counts,
                first_difference=check.first_difference,
                limits=dict(w2=limit),
                masses=ref["masses"],
                patterns=dict(basis="Cartesian", nsymq=ref["nsymq"], minus_q=ref["minus_q"]),
                iterations=[[len(rows) for rows in side["history"]] for side in sides],
                history=[[[list(map(float, row)) for row in rows] for rows in side["history"]] for side in sides],
                frequencies=[[list(pair) for pair in side["freq"]] for side in sides],
                w2=[squares, got["w2"]],
                steps=[side["scf"]["steps"] for side in sides],
                dr2=[side["scf"]["dr2"] for side in sides],
                etot=[side["scf"]["etot"] for side in sides],
            )
        )
    return dict(cases=len(cases), failed_cases=len(failures), failures=failures, results=results)


def main():
    units = {}

    def inputs(source, report):
        units.update(constants(source, report))
        report["units"] = dict(units)
        return input_files(source, report)

    return pw_reference.compare_programs(
        __file__,
        __doc__,
        tools=("tools/validate_crystal.py", "tools/pw_relax.py", "tools/pw_lsda.py", "tools/validate_upf.py"),
        inputs=inputs,
        acceptance=ACCEPTANCE,
        driver="PHonon/PH/phonon.f90",
        execute=execute,
        compare=partial(compare, units=units),
        phonon=True,
    )


if __name__ == "__main__":
    oracle.cli(main, "PHonon Gamma")
