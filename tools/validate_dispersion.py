#!/usr/bin/env python3
"""Compare phonons at several q points from serial pw.x and ph.x with one qe-pw --ph run.

Both sides receive the same PW input, pseudopotential and phonon input bytes in
separate fresh directories. The setting ldisp makes both programs reduce a uniform grid by
the symmetry of the crystal. With qplot one input supplies the ends of lines of q points
instead. In an insulator the programs also compute the dielectric tensor and both kinds of
effective charges at the zone center. Its bands are computed once more when it is not the
first point of the lines.

The acceptance below was fixed before the first run. The lines of q points were added later,
before any run with them.

List of q points: as many as the symmetry or the lines leave, in the same order, each component
within 1.0e-13 in units of 2 pi / alat, the rule of the k points in the direct PW comparison.
The original writes the list with 15 decimals to the file that q2r.x reads. The list, the order
of each small group and the size of each star follow from the crystal and are required of
both programs. This file and the file with the frequencies along the lines follow the rules of
phonon_files.

Computed q points: every rule of validate_phonon.py at each of them. One grid requests only a
part of its list. Neither program may compute another point.
"""

import re
from typing import NamedTuple

import oracle
import phonon_files
import validate_phonon as phonon


# The settings that ldisp implies at the zone center of an insulator.
FIELD = "epsil=.true., zue=.true."
LINES = (0, 0, 0)  # the divisions that the original reports for a list from the input


class Grid(NamedTuple):
    """The divisions of one grid and the q points that the symmetry of its crystal leaves.

    The ends of lines replace a grid without divisions.
    """

    divisions: tuple
    cells: tuple  # one phonon.Cell for each point of the list
    computed: tuple  # one-based positions in the list

    @property
    def sample(self):
        return self.cells[0].sample

    @property
    def points(self):
        """The computed cells by their position."""
        return {iq: self.cells[iq - 1] for iq in self.computed}

    @property
    def settings(self):
        """Each q point beyond the first keeps its bands in a directory of its own."""
        if self.divisions == LINES:
            return "ldisp=.true., qplot=.true., q_in_band_form=.true., lqdir=.true."
        nq = ", ".join(f"nq{axis}={size}" for axis, size in enumerate(self.divisions, 1))
        part = f", start_q={self.computed[0]}, last_q={self.computed[-1]}"
        return f"ldisp=.true., {nq}, lqdir=.true." + (part if len(self.computed) != len(self.cells) else "")

    @property
    def ends(self):
        """The part of the input after the namelist. Every line of q points has its two ends only."""
        if self.divisions != LINES:
            return ""
        return "".join(f"{row}\n" for row in (len(self.cells), *(f"{cell.q} 1" for cell in self.cells)))


def grid(sample, divisions, crystal, *rows, computed=None):
    """Each row holds a q point, the order of its small group, the size of its star and whether it has names."""
    computed = tuple(computed or range(1, len(rows) + 1))
    cells = tuple(phonon.Cell(sample, q, crystal, group, star, named,
                              FIELD if q == phonon.GAMMA and sample not in phonon.crystal.METALS else "",
                              redone=q == phonon.GAMMA and iq > 1,
                              listed=len(rows) * (iq == computed[0]),
                              plotted=len(rows) * (iq == computed[0] and divisions == LINES))
                  for iq, (q, group, star, named) in enumerate(rows, 1))
    return Grid(divisions, cells, computed)


CASES = {
    # The nonsymmorphic crystal has no names at the zone boundary.
    "si_sym": grid("si-sym", (2, 2, 2), 48, (phonon.GAMMA, 48, 1, True),
                   ("0.5 -0.5 0.5", 12, 4, False), ("0.0 -1.0 0.0", 16, 3, False)),
    "mgo_sym": grid("mgo-sym", (2, 2, 2), 48, (phonon.GAMMA, 48, 1, True),
                    ("0.5 -0.5 0.5", 12, 4, True), ("0.0 -1.0 0.0", 16, 3, True)),
    # A metal with a fourfold axis along x.
    "al2_sym": grid("al2-sym", (1, 2, 2), 8, (phonon.GAMMA, 8, 1, True),
                    ("0.0 0.0 -0.5", 4, 2, True), ("0.0 -0.5 -0.5", 8, 1, True)),
    # Two q points of a list of six.
    "si_c2h_part": grid("si-c2h", (2, 2, 2), 4, (phonon.GAMMA, 4, 1, True),
                        ("0.5 -0.5 0.5", 2, 2, True), ("-0.5 -0.5 -0.5", 4, 1, True), ("0.0 -1.0 0.0", 2, 2, True),
                        ("0.5 0.5 -0.5", 4, 1, True), ("0.0 0.0 -1.0", 4, 1, True), computed=(2, 3)),
    "si_c2h_path": grid("si-c2h", LINES, 4, ("0.5 0.5 0.5", 4, 1, True), (phonon.GAMMA, 4, 1, True),
                        ("0.0 0.0 1.0", 4, 1, True)),
}
CELLS = {f"{name}/{iq}": cell for name, case in CASES.items() for iq, cell in case.points.items()}
# prepare_q.f90 writes this line before the text of each computed q point.
HEADING = re.compile(r"^     Calculation of q = (.*)$", re.MULTILINE)
ACCEPTANCE = dict(
    phonon.ACCEPTANCE,
    listed=phonon.LIMITS["star"][0],
    exact=["divisions of the grid", "number of q points", "computed q points", *phonon.ACCEPTANCE["exact"]],
)


def coverage(report):
    """Require every computed q point of every grid with its fixed observation counts."""
    return phonon.coverage(report, CELLS, len(CASES))


def input_files(source, report):
    return phonon.with_ground_state(source, report, {
        name: (case.sample, phonon.response_input(case.ends, case.settings, case.cells[0].degenerate))
        for name, case in CASES.items()})


def listed_points(path, divisions):
    """Read the list that q_points.f90 writes."""
    first, count, *rows = path.read_text().splitlines()
    if tuple(map(int, first.split())) != divisions or int(count) != len(rows):
        raise ValueError("unexpected grid in the list of the q points")
    return [tuple(map(float, row.split())) for row in rows]


def original(work, output, case):
    """Read every computed q point of a grid and the list of all of them."""
    _, *parts = HEADING.split(output)
    texts = dict(zip(case.computed, parts[1::2]))
    if len(parts) != 2 * len(case.computed):
        raise ValueError("unexpected q points in the PHonon output")
    for shown, cell in zip(parts[::2], case.points.values(), strict=True):
        if tuple(map(float, shown.split())) != tuple(round(x, 7) for x in cell.vector):
            raise ValueError("unexpected order of the q points in the PHonon output")
    return dict(listed=listed_points(work / "dyn0", case.divisions),
                points={iq: phonon.original(work, texts[iq], cell, iq) for iq, cell in case.points.items()})


def candidate(found, listed, tr2_ph, case):
    """Read the parts of phonon.split_points for a grid."""
    if tuple(found) != case.computed:
        raise ValueError("unexpected q points in the phonon records")
    return dict(listed=listed,
                points={iq: phonon.candidate(found[iq], tr2_ph, cell) for iq, cell in case.points.items()})


def execute(name, exe, reference, work, files, env):
    """Run the ground state and the response of one grid with either program."""
    case = CASES[name]
    if reference:
        scf, output = phonon.original_response(exe, work, case.sample, env)
        result = original(work, output, case)
    else:
        scf, *parts = phonon.response(exe, work, env)
        result = candidate(*parts, phonon.threshold(files[phonon.PHONON]), case)
    return finished(work, result, case, scf)


def finished(work, result, case, scf):
    """Give every point the end of the SCF iterations and its files."""
    written = phonon_files.distribute(work, {iq: cell.files(iq) for iq, cell in case.points.items()})
    for iq, point in result["points"].items():
        point.update(scf=scf, files=written[iq])
    return result


def compare(cases, expected, actual, units):
    judged = []
    failures = []
    for name, *sides in zip(cases, expected, actual, strict=True):
        case = CASES[name]
        for side in sides:
            if len(side["listed"]) != len(case.cells) or any(
                    abs(x - y) > ACCEPTANCE["listed"] for cell, q in zip(case.cells, side["listed"])
                    for x, y in zip(cell.vector, q, strict=True)):
                raise ValueError(f"{name}: different lists of q points")
        for iq, cell in case.points.items():
            row, failed = phonon.compare_point(f"{name}/{iq}", cell, *(side["points"][iq] for side in sides), units)
            judged.append(row)
            if failed:
                failures.append(row["case"])
    return dict(cases=len(cases), failed_cases=len({label.partition("/")[0] for label in failures}),
                failures=failures, results=judged)


def main():
    return phonon.run_comparison(__file__, __doc__, inputs=input_files, execute=execute, compare=compare,
                                 acceptance=ACCEPTANCE, tools=("tools/validate_phonon.py",))


if __name__ == "__main__":
    oracle.cli(main, "Phonon grid")
