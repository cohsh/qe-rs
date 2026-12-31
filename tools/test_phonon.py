"""Reject missing, repeated, malformed and numerically different phonon observations."""

from functools import partial
from itertools import product
import json
import math
from pathlib import Path
import tempfile
import unittest

import oracle
import phonon_files
import validate_phonon as phonon


MODES, ATOMS, AXES = (range(1, size + 1) for size in (phonon.MODES, phonon.NAT, 3))
MASS = 2.0
TR2 = 1.0e-14
RESIDUALS = (1.0e-8, 1.0e-16)
SCF = dict(steps=9, dr2=1.0e-13, etot=-15.5)
UNITS = dict(amu_ry=1.0, ry_to_thz=1.0)
GROUP_NAME = "D_2h (mmm) "
SI, C2H = (phonon.CASES[name] for name in ("si", "si_c2h"))


def species(cell):
    return len(phonon.crystal.CASES[cell.sample][0])


def levels(cell, shift=0.0):
    """Occupied levels, two of which coincide in a cubic crystal."""
    last = phonon.crystal.band_count(cell.sample)
    return [0.25 * max(ibnd, 2 * cell.degenerate) - shift for ibnd in range(1, last + 1)]


def ground(cell=SI):
    """The end of the SCF iterations with the bands of one k point."""
    energies = levels(cell)
    return dict(SCF, bands=[(40, (0.25, 0.25, 0.25), 2.0, energies, [2.0] * len(energies))])


def listing(npert, header=GROUP_NAME):
    """The list of print_mode_sym whose ranges follow the representations."""
    text = [f"     Mode symmetry, {header:11.11} point group:"]
    for irr, size in enumerate(npert, 1):
        last = sum(npert[:irr])
        name = f"R_{irr}  G_{irr}+"
        text.append(f"     freq ({last - size + 1:4d}-{last:4d}) = {16.0 * last:12.1f}  [cm-1]   --> {name:15} R+I")
    return text


def spectrum(cell):
    """The bands of two k points, each followed by its partner away from the zone center."""
    pairs = 2 if cell.q == phonon.GAMMA else 4
    rows = {("ph_fermi",): (0.5, 0.0)}
    for ik in range(1, pairs + 1):
        weight = 0.5 * ik if ik % 2 else 0.0
        rows["ph_k", ik] = (40 + ik, weight, 0.25 * ik, -0.125, 0.0)
        rows.update({("ph_band", ik, ibnd): (level, weight) for ibnd, level in enumerate(levels(cell, 0.5 * ik), 1)})
    return rows


def records(cell=SI, npert=(1,) * phonon.MODES):
    """Complete converged qe-pw records of a two-atom cell with distinct, exactly printed values."""
    irreps = range(1, len(npert) + 1)
    star = {(iq,): tuple(x * (1 - 2 * (iq % 2 == 0)) for x in cell.vector) for iq in range(1, cell.star + 1)}
    found = {
        "ph_xq": {(): cell.vector},
        "ph_ewald_alpha": {(): (2.8,)},
        "ph_group": {(): (cell.group, 0)},
        "ph_nirr": {(): (len(npert),)},
        "ph_npert": {(irr,): (npert[irr - 1],) for irr in irreps},
        "ph_u": {(mu, nu): (float(mu == nu), 0.0) for mu, nu in product(MODES, MODES)},
        "ph_dyn0": {(mu, nu): (0.125 * mu, -0.5 * nu) for mu, nu in product(MODES, MODES)},
        "ph_iter": {(irr, step): (1.0e-2 / step, 0.7, RESIDUALS[step - 1], 11.75)
                    for irr, step in product(irreps, (1, 2))},
        "ph_rec": {(irr, mu, nu): (0.25 * irr + mu, 0.0625 * nu) for irr, mu, nu in product(irreps, MODES, MODES)},
        "ph_star": star,
        "ph_phi": {(iq, *index): (iq - 1 + 0.125 * sum(index), 0.25 * index[2])
                   for (iq,), index in product(star, product(ATOMS, ATOMS, AXES, AXES))},
        "ph_freq": {(nu,): (0.5 * nu - 1.0, 16.0 * nu - 32.0) for nu in MODES},
    }
    found["ph_w2"] = {index: (math.copysign(thz * thz, thz),) for index, (thz, _) in found["ph_freq"].items()}
    if cell.shifted:
        found["ph_def"] = {(irr, step, ipert): (0.125 * irr, 0.25 * step - 0.5 * ipert)
                           for irr, step in product(irreps, (1, 2)) for ipert in range(1, npert[irr - 1] + 1)}
    if cell.field:
        found["ph_iter_e"] = {(step,): (1.0e-2 / step, 0.7, RESIDUALS[step - 1], 9.25) for step in (1, 2)}
    for name in cell.tensors:
        tensor = phonon.TENSORS[name]
        # Every element differs, so that a transposed tensor is noticed.
        found[tensor.record] = {(i, j, *na): (4.0 * i - 0.5 * j + 0.125 * sum(na),) for i, j, *na in tensor.cells}
    if cell.nscf:
        found["bands"] = spectrum(cell)
    if cell.named:
        found["ph_name_rap"] = {(irr,): (f"R_{irr}  G_{irr}+",) for irr in irreps}
        found["ph_mode_sym"] = {(line,): () for line in listing(npert)}
    return found


def word(value):
    return f"{value:.17e}" if isinstance(value, float) else str(value)


def lines(found):
    """Render the records as qe-pw prints them. The records of the bands carry their own names."""
    return [" ".join(map(word, (*([] if key == "bands" else [key]), *index, *values)))
            for key, rows in found.items() for index, values in rows.items()]


def changed(found, key, index, values=None):
    """Replace or add one record, or drop it when no values are given."""
    rows = dict(found[key])
    rows.pop(index, None)
    if values is not None:
        rows[index] = values
    return found | {key: rows}


def another_basis(found, first, second):
    """Mix two patterns by a unitary rotation and express every matrix in the new basis."""
    turn = {(mu, nu): complex(mu == nu) for mu, nu in product(MODES, MODES)}
    turn.update({(first, first): 0.6, (second, second): 0.6, (second, first): 0.8j, (first, second): 0.8j})

    def times(left, right):
        return {(mu, nu): sum(left[mu, k] * right[k, nu] for k in MODES) for mu, nu in product(MODES, MODES)}

    back = {(nu, mu): complex(z).conjugate() for (mu, nu), z in turn.items()}
    out = dict(found)
    out["ph_u"] = times({index: complex(*z) for index, z in found["ph_u"].items()}, turn)
    out["ph_dyn0"] = times(back, times({index: complex(*z) for index, z in found["ph_dyn0"].items()}, turn))
    out["ph_rec"] = {}
    for (irr,) in found["ph_npert"]:
        cells = {(mu, nu): complex(*found["ph_rec"][irr, mu, nu]) for mu, nu in product(MODES, MODES)}
        out["ph_rec"].update(((irr, *index), z) for index, z in times(back, times(cells, turn)).items())
    for key in ("ph_u", "ph_dyn0", "ph_rec"):
        out[key] = {index: (complex(z).real, complex(z).imag) for index, z in out[key].items()}
    return out


def node(name, *parts):
    return "\n".join((f"<{name}>", *map(str, parts), f"</{name}>"))


def reals(name, values, width=1):
    rows = [f"{value:24.15E}" for value in values]
    return node(name, *("".join(rows[first:first + width]) for first in range(0, len(rows), width)))


def stored(cells, order, *prefix):
    """List a complex matrix in Fortran storage order, where the first index runs fastest."""
    span = range(1, order + 1)
    return [part for column in span for row in span for part in cells[(*prefix, row, column)]]


def bands_file(rows):
    """Render the bands as QE does, in Hartree and with the occupations per unit weight."""
    points = {index[1]: values for index, values in rows.items() if index[0] == "ph_k"}
    blocks = []
    for ik, (npw, weight, *k) in points.items():
        states = [values for index, values in rows.items() if index[:2] == ("ph_band", ik)]
        blocks.append(node("ks_energies", node("npw", npw),
                           f'<k_point weight="{weight!r}">{" ".join(map(repr, k))}</k_point>',
                           node("eigenvalues", *(repr(0.5 * e) for e, _ in states)),
                           node("occupations", *(w / weight if weight else 0.0 for _, w in states))))
    return node("Root", node("output", node("band_structure", node("nks", len(points)), node("nbnd", len(states)),
                                            node("fermi_energy", repr(0.5 * rows["ph_fermi",][0])), *blocks)))


def printed_steps(rows, shifts=()):
    """The lines of dfpt_kernel for the steps of one history, after the shifts of each step."""
    text = []
    for step, (thresh, mix, dr2, average) in enumerate(rows, 1):
        text += [f"     Pert. #{ipert:3d}: Fermi energy shift (Ry) ={re:15.4E}{im:15.4E}"
                 for (at, ipert), (re, im) in shifts if at == step]
        text += ["", f"      iter # {step:3d} total cpu time :{0.5:8.1f} secs   av.it.: {average:5.1f}",
                 f"      thresh={thresh:10.3E} alpha_mix = {mix:6.3f} |ddv_scf|^2 = {dr2:10.3E}"]
    return text


def tensors_file(found):
    """Render the restart file of the dielectric tensor and the effective charges."""
    parts = []
    for name, tensor in phonon.TENSORS.items():
        done = tensor.record in found
        parts.append(node(tensor.done, str(done).lower()))
        if done:
            # The first index runs fastest. In zstarue(3,nat,3) the last one is the field.
            order = (lambda i, j, na: (j, na, i)) if name == "zstarue" else (lambda *index: index[::-1])
            cells = sorted(found[tensor.record].items(), key=lambda item: order(*item[0]))
            parts.append(reals(tensor.tag, [value for _, (value,) in cells]))
    # The effective charges from the displacements arrive while the matrix file is open.
    indent = "  " * ("ph_zue" in found)
    return f'{indent}<?xml version="1.0" encoding="UTF-8"?>\n' + node("Root", node("EF_TENSORS", *parts))


def matrix_file(found, types):
    """Render the XML file of one q point. Each mode moves one coordinate."""
    lattice = [float(i == j) for i, j in product(AXES, AXES)]
    atoms = [f'<ATOM.{na} SPECIES="Si " INDEX="{min(na, types)}" TAU="{0.25 * na:.15E} 0.000E+000 -1.000E+000"/>'
             for na in ATOMS]
    geometry = [node("NUMBER_OF_TYPES", types), node("NUMBER_OF_ATOMS", phonon.NAT),
                reals("CELL_DIMENSIONS", [10.5] + [0.0] * 5), reals("AT", lattice, 3), reals("BG", lattice, 3),
                reals("UNIT_CELL_VOLUME_AU", [289.40625]), *(reals(f"MASS.{nt}", [MASS]) for nt in range(1, types + 1)),
                *atoms, node("NUMBER_OF_Q", len(found["ph_star"]))]
    electric = []
    if "ph_epsil" in found and "ph_zeu" in found:
        electric = [reals("EPSILON", stored(found["ph_epsil"], 3), 3),
                    node("ZSTAR", *(reals(f"Z_AT_.{na}", [found["ph_zeu"][i, j, na][0] for j, i in product(AXES, AXES)],
                                          3) for na in ATOMS))]
    matrices = [node(f"DYNAMICAL_MAT_.{member}", reals("Q_POINT", xq, 3),
                     *(reals(f"PHI.{na}.{nb}", stored(found["ph_phi"], 3, member, na, nb), 2)
                       for na, nb in product(ATOMS, ATOMS))) for (member,), xq in found["ph_star"].items()]
    modes = []
    for nu in MODES:
        shift = [part for mu in MODES for part in (float(mu == nu), 0.0)]
        modes += ["    " + reals(f"OMEGA.{nu}", found["ph_freq"][nu,], 2),
                  "    " + reals(f"DISPLACEMENT.{nu}", shift, 2)]
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + node(
        "Root", node("GEOMETRY_INFO", *geometry), node("DIELECTRIC_PROPERTIES", *electric), *matrices,
        node("FREQUENCIES_THZ_CMM1", *modes))


def reference_run(work, found, iq=None, *, types=1):
    """Write the files of a ph.x run with these observables and return its standard output.

    `iq` is the position of the q point in a grid and `types` the number of species.
    """
    save = work / phonon.SAVE
    save.mkdir(parents=True, exist_ok=True)
    at = iq or 1
    if "bands" in found:
        path = work.joinpath("_ph0", *([f"crystal.q_{iq}"] if at > 1 else []), phonon.BANDS)
        path.parent.mkdir(parents=True)
        path.write_text(bands_file(found["bands"]))
    if any(tensor.record in found for tensor in phonon.TENSORS.values()):
        (save / "tensors.xml").write_text(tensors_file(found))
    npert = [size for (size,) in found["ph_npert"].values()]
    irreps = range(1, len(npert) + 1)
    modes = {irr: range(sum(npert[:irr - 1]) + 1, sum(npert[:irr]) + 1) for irr in irreps}
    ((group, minus_q),) = found["ph_group"].values()
    for irr in (0, *irreps):
        cells = stored(found["ph_rec"], phonon.MODES, irr) if irr else stored(found["ph_dyn0"], phonon.MODES)
        (save / f"dynmat.{at}.{irr}.xml").write_text(
            node("Root", node("PM_HEADER", node("DONE_IRR", "true")),
                 node("PARTIAL_MATRIX", reals("PARTIAL_DYN", cells))))
    patterns = []
    for irr in irreps:
        columns = ([part for mu in MODES for part in found["ph_u"][mu, mode]] for mode in modes[irr])
        patterns.append(node(f"REPRESENTION.{irr}", node("NUMBER_OF_PERTURBATIONS", npert[irr - 1]),
                             *(node(f"PERTURBATION.{ipert}", reals("DISPLACEMENT_PATTERN", column))
                               for ipert, column in enumerate(columns, 1))))
    (save / f"patterns.{at}.xml").write_text(
        node("Root", node("IRREPS_INFO", node("QPOINT_NUMBER", at), node("QPOINT_GROUP_RANK", group),
                          node("MINUS_Q_SYM", "true" if minus_q else "false"),
                          node("NUMBER_IRR_REP", len(npert)), *patterns)))
    (work / f"dyn{iq or ''}.xml").write_text(matrix_file(found, types))
    text = [f"     Alpha used in Ewald sum = {found['ph_ewald_alpha'][()][0]:8.4f}"]
    labels = [line for line, in found.get("ph_mode_sym", {})]
    text += ["", *labels[:1]]
    for irr in irreps:
        text += ["", f"     Representation {irr:5d}{npert[irr - 1]:7d} modes -  To be done"]
    if "ph_iter_e" in found:
        begin, end = phonon.FIELD
        text += ["", f"     {begin}", *printed_steps(found["ph_iter_e"].values()), "", f"     {end}"]
    for irr in irreps:
        label = "mode" if npert[irr - 1] == 1 else "modes"
        text += ["", "", f"     Representation #{irr:4d} {label} #" + "".join(f"{mode:4d}" for mode in modes[irr])]
        shifts = [(index, value) for (at, *index), value in found.get("ph_def", {}).items() if at == irr]
        text += printed_steps([found["ph_iter"][irr, step] for step in (1, 2)], shifts)
        text += ["", "     Convergence has been achieved "]
    return "\n".join((*text, "", *labels[:1], "", *labels[1:], "", "     JOB DONE.", ""))


def reference(found, cell):
    """Read a ph.x run with these observables back from a fresh directory."""
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        text = reference_run(work, found, types=species(cell))
        return dict(phonon.original(work, text, cell), scf=ground(cell), files=written(found, cell))


def written(found, cell):
    return {"dyn.xml": matrix_file(found, species(cell))}


def observed(found, cell):
    return dict(phonon.candidate(lines(found), TR2, cell), scf=ground(cell), files=written(found, cell))


def report(cases, row):
    """The report of one comparison with both phonon references."""
    return dict(cases=len(cases), comparisons=[row], reference_builds={opt: {"ph": "digest"} for opt in ("O0", "O3")})


def damaged_files(test, work, changes, read):
    """`read` refuses the run after each change (file name, old text, new text), which is then undone."""
    for name, old, new in changes:
        path = next(work.rglob(name))
        text = path.read_text()
        test.assertIn(old, text)
        path.write_text(text.replace(old, new))
        with test.subTest(name=name, old=old), test.assertRaises(ValueError):
            read()
        path.write_text(text)


def judge(case, ref, found):
    """Compare one candidate transcript with the reference of the same case."""
    return phonon.compare([case], [ref], [observed(found, phonon.CASES[case])], UNITS)["results"][0]


class PhononChecks(unittest.TestCase):
    def setUp(self):
        self.found = records()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.work = Path(folder.name)
        self.text = reference_run(self.work, self.found)
        self.ref = dict(phonon.original(self.work, self.text, SI), scf=ground(), files=written(self.found, SI))

    def judged(self, found, **scf):
        """Compare one candidate transcript with the unchanged reference."""
        got = dict(phonon.candidate(lines(found), TR2, SI), scf=ground() | scf, files=self.ref["files"])
        return phonon.compare(["si"], [self.ref], [got], UNITS)

    def refused(self, *pairs):
        """The reader rejects each set of records under the settings beside it."""
        for found, cell in pairs:
            with self.subTest(settings=cell.settings), self.assertRaises(ValueError):
                phonon.candidate(lines(found), TR2, cell)

    def first_failure(self, key, index, values):
        row = self.judged(changed(self.found, key, index, values))
        difference = row["results"][0]["first_difference"]
        self.assertEqual(row["failed_cases"], int(bool(difference)))
        return difference.get("field")

    def test_reference_files_are_read_by_tag_and_storage_order(self):
        ref, found = self.ref, self.found
        self.assertEqual((ref["star"], ref["alpha"], ref["masses"], ref["nsymq"], ref["minus_q"]),
                         ([(0.0, 0.0, 0.0)], 2.8, [MASS], 1, False))
        self.assertEqual((ref["bands"], ref["fermi"], ref["roots"]), ([], None, [math.sqrt(MASS)] * phonon.NAT))
        self.assertEqual((ref["dyn0"], ref["phi"]), (found["ph_dyn0"], found["ph_phi"]))
        self.assertEqual(ref["rec"][3][2, 5], found["ph_rec"][4, 2, 5])
        self.assertEqual(ref["freq"], list(found["ph_freq"].values()))
        self.assertEqual(ref["history"][5], [(1.0e-2, "0.700", 1.0e-8, "11.8"), (5.0e-3, "0.700", 1.0e-16, "11.8")])
        damaged_files(self, self.work, (
            ("dyn.xml", "<NUMBER_OF_Q>\n1", "<NUMBER_OF_Q>\n2"),
            ("dyn.xml", "OMEGA.6>", "OMEGA.7>"),
            ("dyn.xml", "</Root>", ""),
            ("patterns.1.xml", "<QPOINT_GROUP_RANK>\n1", "<QPOINT_GROUP_RANK>\n2"),
            ("patterns.1.xml", "<NUMBER_OF_PERTURBATIONS>\n1", "<NUMBER_OF_PERTURBATIONS>\n2"),
            ("patterns.1.xml", "1.000000000000000E+00", "5.000000000000000E-01"),
            ("dynmat.1.3.xml", "true", "false"),
            ("dynmat.1.0.xml", "</PARTIAL_DYN>", "0.0\n</PARTIAL_DYN>"),
        ), partial(phonon.original, self.work, self.text, SI))
        with self.assertRaises(ValueError):
            phonon.original(self.work, self.text, C2H)
        with self.assertRaises(ValueError):
            phonon.finished(self.text.replace("JOB DONE.", ""))
        self.assertEqual(phonon.finished(self.text), self.text)
        (self.work / "dyn.xml").unlink()
        with self.assertRaises(OSError):
            phonon.original(self.work, self.text, SI)

    def test_reference_text_must_show_every_converged_representation_in_order(self):
        for old, new in (
            ("Convergence has been achieved", "No convergence has been achieved"),
            ("     Convergence has been achieved \n", ""),
            ("iter #   2", "iter #   3"),
            ("thresh=", "limit="),
            ("mode #   4", "mode #   5"),
            ("Alpha used", "Beta used"),
            ("JOB DONE.", self.text.splitlines()[0]),
        ):
            self.assertIn(old, self.text)
            with self.subTest(old=old), self.assertRaises(ValueError):
                phonon.iterations(self.text.replace(old, new, 1), [1] * phonon.MODES)
        with self.assertRaises(ValueError):
            phonon.iterations(self.text, [1] * (phonon.MODES - 2) + [2])

    def test_candidate_records_must_be_known_complete_unique_finite_and_converged(self):
        found = self.found
        good = lines(found)
        got = phonon.candidate(good, TR2, SI)
        self.assertEqual(got["rec"][3][2, 5], found["ph_rec"][4, 2, 5])
        self.assertEqual(got["history"][1], [found["ph_iter"][2, 1], found["ph_iter"][2, 2]])
        self.assertEqual(got["w2"][:3], [-0.25, 0.0, 0.25])
        for bad in (
            good + ["ph_other 1"],
            good + good[:1],
            good[1:],
            lines(changed(found, "ph_rec", (6, 6, 6))),
            lines(changed(found, "ph_dyn0", (1, 1), (math.nan, 0.0))),
            lines(changed(found, "ph_phi", (1, 1, 1, 1, 1), (math.inf, 0.0))),
            lines(changed(found, "ph_star", (1,))),
            lines(changed(found, "ph_star", (2,), (0.0, 0.0, 0.0))),
            good + lines({"bands": spectrum(SI)}),
            lines(changed(found, "ph_w2", (1,), ())),
            lines(changed(found, "ph_nirr", (), (phonon.MODES - 1,))),
            lines(changed(found, "ph_npert", (2,), (2,))),
            lines(changed(found, "ph_group", (), (0, 0))),
            lines(changed(found, "ph_u", (6, 6))),
            lines(changed(found, "ph_iter", (3, 1))),
            lines(changed(found, "ph_iter", (3, 2), (5.0e-3, 0.7, TR2, 11.75))),
            lines(changed(found, "ph_iter", (3, 1), (1.0e-2, 0.7, 0.5 * TR2, 11.75))),
            lines(changed(found, "ph_iter", (3, 2), (5.0e-3, 0.7, -1.0e-16, 11.75))),
        ):
            with self.subTest(last=bad[-1]), self.assertRaises(ValueError):
                phonon.candidate(bad, TR2, SI)

    def test_fixed_criteria_decide_each_field(self):
        row = self.judged(self.found)
        result = row["results"][0]
        json.dumps(row, sort_keys=True, allow_nan=False)
        self.assertEqual((row["failed_cases"], result["first_difference"]), (0, {}))
        self.assertEqual(result["measurements"],
                         phonon.expected_counts(SI, [1] * phonon.MODES, [2] * phonon.MODES, 0))
        self.assertEqual(result["limits"], dict(w2=phonon.MATRIX * phonon.MODES / MASS))
        for field, key, index, values in (
            ("patterns", "ph_u", (1, 2), (0.0, 2.0e-9)),
            (None, "ph_u", (1, 2), (0.0, 5.0e-10)),
            ("dyn0", "ph_dyn0", (2, 3), (0.25 + 4.0e-6, -1.5)),
            ("rec", "ph_rec", (4, 2, 3), (3.0, 0.1875 - 4.0e-6)),
            ("phi", "ph_phi", (1, 1, 2, 3, 1), (0.875, 0.75 + 4.0e-6)),
            ("ewald_alpha", "ph_ewald_alpha", (), (2.8001,)),
            ("thresh", "ph_iter", (5, 1), (1.002e-2, 0.7, 1.0e-8, 11.75)),
            ("alpha_mix", "ph_iter", (5, 1), (1.0e-2, 0.7006, 1.0e-8, 11.75)),
            ("residual", "ph_iter", (5, 1), (1.0e-2, 0.7, 1.0404e-8, 11.75)),
            ("averlt", "ph_iter", (5, 1), (1.0e-2, 0.7, 1.0e-8, 11.875)),
            ("w2", "ph_w2", (3,), (0.25 + 1.0e-5,)),
            (None, "ph_dyn0", (2, 3), (0.25 + 2.0e-6, -1.5)),
            (None, "ph_ewald_alpha", (), (2.80004,)),
            (None, "ph_iter", (5, 1), (1.0005e-2, 0.7004, 1.0201e-8, 11.8125)),
            (None, "ph_w2", (3,), (0.25 + 8.0e-6,)),
            (None, "ph_freq", (3,), (0.75, 99.0)),
        ):
            with self.subTest(field=field, key=key):
                self.assertEqual(self.first_failure(key, index, values), field)

    def test_ground_state_q_point_and_iteration_counts_must_agree(self):
        energy = self.judged(self.found, etot=SCF["etot"] + 1.0e-8)
        self.assertEqual(energy["results"][0]["first_difference"]["field"], "etot")
        # The second step stays within the residual allowance but has not converged.
        longer = changed(changed(self.found, "ph_iter", (2, 2), (5.0e-3, 0.7, 1.0e-13, 11.75)),
                         "ph_iter", (2, 3), (1.0e-4, 0.7, 1.0e-16, 11.75))
        row = self.judged(longer)
        result = row["results"][0]
        self.assertEqual((row["failures"], result["first_difference"]["field"]), (["si"], "iterations"))
        self.assertEqual(result["iterations"], [[2] * phonon.MODES, [2, 3, 2, 2, 2, 2]])
        for bad in (dict(steps=SCF["steps"] + 1), dict(dr2=phonon.crystal.CONV_THR)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.judged(self.found, **bad)
        for key, values in (("ph_xq", (0.0, 0.0, 0.5)), ("ph_group", (2, 0)), ("ph_group", (1, 1))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.judged(changed(self.found, key, (), values))
        # Coinciding bands of an input without symmetry leave the histories judged.
        joined = ground(SI._replace(crystal=48))["bands"]
        self.assertTrue(phonon.joined(joined) and not phonon.joined(self.ref["scf"]["bands"]))
        self.ref["scf"] = dict(self.ref["scf"], bands=joined)
        row = self.judged(longer, bands=joined)
        self.assertEqual((row["failures"], row["results"][0]["first_difference"]["field"]), (["si"], "iterations"))

    def test_a_degenerate_representation_is_compared_without_its_basis(self):
        npert = [1, 2, 3]
        found = records(C2H, npert)
        ref = reference(found, C2H)
        judged = partial(judge, "si_c2h", ref)
        self.assertEqual(ref["npert"], npert)
        # Another basis of the second or third representation, whose history may differ.
        for pair in ((2, 3), (4, 6)):
            other = changed(another_basis(found, *pair), "ph_iter", (2, 2), (5.0e-3, 0.7, 2.0e-16, 13.5))
            result = judged(other)
            self.assertEqual(result["first_difference"], {})
            self.assertGreater(result["errors"]["dyn0"], 0.0)
            self.assertLess(result["errors"]["dyn0"], 1.0e-14)
            self.assertEqual(result["measurements"], phonon.expected_counts(C2H, npert, [2, 2, 2], 0))
            self.assertEqual(result["measurements"]["thresh"], 2)
        # A pattern taken from another representation changes both projectors.
        self.assertEqual(judged(another_basis(found, 1, 2))["first_difference"]["field"], "patterns")
        # The history of the representation of dimension one is still judged.
        late = changed(found, "ph_iter", (1, 2), (5.0e-3, 0.7, 2.0e-16, 13.5))
        self.assertEqual(judged(late)["first_difference"]["field"], "averlt")
        with self.assertRaises(ValueError):
            judged(records(C2H, [2, 1, 3]))

    def test_names_of_the_representations_and_of_the_modes_are_exact(self):
        npert = [1, 2, 3]
        found = records(C2H, npert)
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            text = reference_run(work, found)
            ref = dict(phonon.original(work, text, C2H), scf=ground(), files=written(found, C2H))
            for old, new in (("--> R_2", "==> R_2"), (GROUP_NAME, "C_2h (2/m) "), ("(   2-   3)", "(   2-   2)"),
                             ("modes -", "modes +"), ("modes -", "modes -R_1"), ("      2 modes", "      1 modes")):
                self.assertIn(old, text)
                with self.subTest(old=old), self.assertRaises(ValueError):
                    phonon.original(work, text.replace(old, new, 1), C2H)
        names = [GROUP_NAME, "1-1 R_1  G_1+       R+I", *["2-3 R_2  G_2+       R+I"] * 2,
                 *["4-6 R_3  G_3+       R+I"] * 3, "R_1  G_1+", *["R_2  G_2+"] * 2, *["R_3  G_3+"] * 3]
        self.assertEqual(ref["names"], names)
        good = lines(found)
        self.assertEqual(phonon.candidate(good, TR2, C2H)["names"], names)
        judged = partial(judge, "si_c2h", ref)
        self.assertEqual(judged(found)["measurements"]["names"], len(names))
        other = listing(npert)
        for bad in (changed(found, "ph_name_rap", (2,), ("R_3  G_3+",)),
                    found | {"ph_mode_sym": {(line.replace("R_3", "R_4"),): () for line in other}},
                    found | {"ph_mode_sym": {(line,): () for line in listing(npert, "O_h (m-3m) ")}},
                    found | {"ph_mode_sym": {(line,): () for line in listing([1, 2, 1, 2])}}):
            self.assertEqual(judged(bad)["first_difference"]["field"], "names")
        # The printed frequencies of the list are not judged.
        moved = found | {"ph_mode_sym": {(line.replace("96.0", "97.0"),): () for line in other}}
        self.assertNotEqual(lines(moved), good)
        self.assertEqual(judged(moved)["first_difference"], {})
        for bad in (good + ["ph_name_rap 2 R_2  G_2+"], lines(changed(found, "ph_name_rap", (2,))),
                    *(lines(found | {key: {}}) for key in ("ph_name_rap", "ph_mode_sym")),
                    *(lines(changed(found, "ph_mode_sym", (line,))) for line in other[:2])):
            with self.assertRaises(ValueError):
                phonon.candidate(bad, TR2, C2H)
        # Without the classification neither program may report a name. The histories of a
        # cubic crystal, whose bands must have a degenerate pair, are not judged.
        cell = phonon.CASES["mgo_pz_sym"]
        plain = records(cell, npert)
        bare, got = reference(plain, cell), observed(plain, cell)
        self.assertEqual((bare["names"], got["names"]), ([], []))
        late = observed(changed(plain, "ph_iter", (1, 2), (5.0e-3, 0.7, 2.0e-16, 13.5)), cell)
        for side in (got, late):
            result = phonon.compare(["mgo_pz_sym"], [bare], [side], UNITS)["results"][0]
            self.assertEqual(result["measurements"], phonon.expected_counts(cell, npert, [2, 2, 2], 0))
            self.assertEqual((result["first_difference"], "thresh" in result["measurements"]), ({}, False))
        with self.assertRaises(ValueError):
            phonon.compare(["mgo_pz_sym"], [bare], [dict(got, scf=ground())], UNITS)
        for case in ("mgo_pz_sym", "si_c2h"):
            named = dict(got, names=names)
            with self.subTest(case=case), self.assertRaises(ValueError):
                phonon.compare([case], [bare], [named], UNITS)

    def test_a_metal_reports_the_fermi_energy_shift_of_every_perturbation(self):
        npert = [1, 2, 3]
        cell = phonon.CASES["al2_sym"]
        insulator = cell._replace(sample=SI.sample)
        found = records(cell, npert)
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            text = reference_run(work, found)
            ref = dict(phonon.original(work, text, cell), scf=ground(cell), files=written(found, cell))
            shown = next(line for line in text.splitlines() if "Fermi energy shift" in line)
            for bad, case in ((text, insulator), (text.replace(shown, "", 1), cell),
                              (text.replace("Pert. #  1", "", 1), cell),
                              (text.replace(shown, shown + "\n" + shown, 1), cell)):
                with self.subTest(sample=case.sample), self.assertRaises(ValueError):
                    phonon.original(work, bad, case)
        self.assertEqual(ref["shifts"][1], [[(0.25, -0.25), (0.25, -0.75)], [(0.25, 0.0), (0.25, -0.5)]])
        good = lines(found)
        self.assertEqual(phonon.candidate(good, TR2, cell)["shifts"], ref["shifts"])
        for bad, case in ((good, insulator), (lines(changed(found, "ph_def", (3, 2, 3))), cell),
                          (lines(changed(found, "ph_def", (3, 3, 1), (0.0, 0.0))), cell)):
            with self.subTest(sample=case.sample, records=len(bad)), self.assertRaises(ValueError):
                phonon.candidate(bad, TR2, case)
        judged = partial(judge, "al2_sym", ref)
        result = judged(found)
        json.dumps(result, sort_keys=True, allow_nan=False)
        self.assertEqual(result["first_difference"], {})
        self.assertEqual(result["measurements"], phonon.expected_counts(cell, npert, [2, 2, 2], 0))
        self.assertEqual(result["measurements"]["fermi_shift"], 4)
        other = judged(changed(found, "ph_def", (1, 2, 1), (0.1252, 0.0)))
        self.assertEqual(other["first_difference"]["field"], "fermi_shift")
        self.assertEqual(judged(changed(found, "ph_def", (1, 2, 1), (0.1251, 0.0)))["first_difference"], {})
        # Only the representations of dimension one are judged.
        self.assertEqual(judged(changed(found, "ph_def", (3, 2, 1), (9.0, 0.0)))["first_difference"], {})
        with self.assertRaises(ValueError):
            judged(found | {"ph_def": {index: (1.0e-5, 0.0) for index in found["ph_def"]}})

    def test_the_electric_field_precedes_the_displacements(self):
        case, plain = "mgo_pz_field", "si_sym_grid_field"
        cell = phonon.CASES[case]
        found = records(cell)
        begin, end = phonon.FIELD
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            text = reference_run(work, found, types=species(cell))
            ref = dict(phonon.original(work, text, cell), scf=ground(cell), files=written(found, cell))
            for old, new in ((begin, ""), (end, ""), (end, "Convergence has been achieved"), (end, f"{end}\n{begin}"),
                             ("Convergence has been achieved", end), ("iter #   2", "iter #   3")):
                self.assertIn(old, text)
                with self.subTest(old=old, new=new), self.assertRaises(ValueError):
                    phonon.original(work, text.replace(old, new, 1), cell)
            for other in (SI, phonon.CASES[plain], cell._replace(settings="epsil=.true., zeu=.false.")):
                with self.subTest(settings=other.settings), self.assertRaises(ValueError):
                    phonon.original(work, text, other)
            path = next(work.rglob("tensors.xml"))
            path.write_text(path.read_text().replace("EFFECTIVE_CHARGES_EU", "EFFECTIVE_CHARGES_UE"))
            with self.assertRaises(ValueError):
                phonon.original(work, text, cell)
        self.assertEqual(ref["field"], [(1.0e-2, "0.700", 1.0e-8, "9.2"), (5.0e-3, "0.700", 1.0e-16, "9.2")])
        self.assertEqual((len(ref["history"]), len(ref["shifts"])), (phonon.MODES, phonon.MODES))
        self.assertEqual(ref["tensors"]["epsilon"][1, 2], found["ph_epsil"][1, 2][0])
        self.assertEqual(ref["tensors"]["zstareu"][3, 1, 2], found["ph_zeu"][3, 1, 2][0])
        self.refused((found, SI), (records(), cell), (found, cell._replace(settings="epsil=.true., zeu=.false.")),
                     (changed(found, "ph_iter_e", (1,)), cell), (changed(found, "ph_iter_e", (2,)), cell),
                     (changed(found, "ph_epsil", (3, 3)), cell), (changed(found, "ph_zeu", (1, 1, 3), (0.0,)), cell))
        judged = partial(judge, case, ref)
        result = judged(found)
        json.dumps(result, sort_keys=True, allow_nan=False)
        steps = [2] * phonon.MODES
        self.assertEqual((result["first_difference"], result["measurements"]),
                         ({}, phonon.expected_counts(cell, [1] * phonon.MODES, steps, 0, 2)))
        self.assertEqual((result["measurements"]["epsilon"], result["measurements"]["zstareu"]), (9, 18))
        self.assertEqual(result["measurements"]["thresh"], 2 + sum(steps))
        for field, key, index, values in (
            ("epsilon", "ph_epsil", (1, 2), (3.0 + 1.1e-5,)),
            (None, "ph_epsil", (1, 2), (3.0 + 0.9e-5,)),
            ("zstareu", "ph_zeu", (2, 3, 1), (6.625 - 1.1e-5,)),
            ("averlt", "ph_iter_e", (1,), (1.0e-2, 0.7, 1.0e-8, 9.5)),
            ("iterations", "ph_iter_e", (3,), (1.0e-4, 0.7, 1.0e-16, 9.25)),
        ):
            other = changed(found, key, index, values)
            if field == "iterations":
                other = changed(other, key, (2,), (5.0e-3, 0.7, 1.0e-13, 9.25))
            with self.subTest(field=field):
                self.assertEqual(judged(other)["first_difference"].get("field"), field)
        # Without the effective charges only the dielectric tensor remains.
        cell = phonon.CASES[plain]
        found = records(cell)
        self.assertEqual(list(reference(found, cell)["tensors"]), ["epsilon"])
        self.assertEqual(list(observed(found, cell)["tensors"]), ["epsilon"])

    def test_effective_charges_from_the_displacements_need_no_field(self):
        case = "mgo_pz_zue"
        cell = phonon.CASES[case]
        both = phonon.CASES["si_c2h_charges"]
        self.assertEqual((cell.field, cell.tensors), (False, ("zstarue",)))
        self.assertEqual((both.field, both.tensors), (True, tuple(phonon.TENSORS)))
        found = records(cell)
        ref = reference(found, cell)
        self.assertEqual(ref["tensors"]["zstarue"][3, 1, 2], found["ph_zue"][3, 1, 2][0])
        self.refused((found, SI), (records(), cell), (found, both), (changed(found, "ph_zue", (3, 3, 2)), cell))
        judged = partial(judge, case, ref)
        result = judged(found)
        json.dumps(result, sort_keys=True, allow_nan=False)
        self.assertEqual((result["first_difference"], result["measurements"]["zstarue"]), ({}, 18))
        self.assertEqual(result["measurements"],
                         phonon.expected_counts(cell, [1] * phonon.MODES, [2] * phonon.MODES, 0))
        other = judged(changed(found, "ph_zue", (2, 3, 1), (6.625 - 1.1e-5,)))
        self.assertEqual(other["first_difference"]["field"], "zstarue")

    def test_written_files_follow_their_own_rules(self):
        cell = phonon.CASES["mgo_pz_field"]
        found = records(cell)
        ref, got = reference(found, cell), observed(found, cell)
        text = got["files"]["dyn.xml"]

        def first_failure(tag, row, *values):
            """Replace the numbers of one line after a tag of the file."""
            rows = text.split("\n")
            at = next(at for at, line in enumerate(rows) if line.strip() == f"<{tag}>") + row
            rows[at] = "".join(f"{value:24.15E}" for value in values)
            other = dict(got, files={"dyn.xml": "\n".join(rows)})
            result = phonon.compare(["mgo_pz_field"], [ref], [other], UNITS)["results"][0]
            return result["first_difference"].get("field")

        angle = 1.0e-3
        for field, tag, row, values in (
            ("file_geometry", "AT", 1, (1.0 + 2.0e-13, 0.0, 0.0)),
            (None, "AT", 1, (1.0 + 5.0e-14, 0.0, 0.0)),
            ("file_geometry", "UNIT_CELL_VOLUME_AU", 1, (289.40625 + 5.0e-11,)),
            (None, "UNIT_CELL_VOLUME_AU", 1, (289.40625 + 2.0e-11,)),
            ("file_geometry", "Q_POINT", 1, (0.0, 0.0, 2.0e-13)),
            ("file_matrices", "PHI.2.1", 3, (0.875, 0.75 + 4.0e-6)),
            (None, "PHI.2.1", 3, (0.875, 0.75 + 2.0e-6)),
            ("file_tensors", "EPSILON", 1, (3.625 + 1.1e-5, 7.625, 11.625)),
            ("file_tensors", "Z_AT_.2", 1, (3.75 + 1.1e-5, 7.75, 11.75)),
            ("file_w2", "OMEGA.3", 1, (0.5 + 1.0e-5, 16.0)),
            (None, "OMEGA.3", 1, (0.5 + 8.0e-6, 16.0)),
            ("file_w2", "OMEGA.3", 1, (0.5, 16.0 + 4.0e-4)),
            ("lengths", "DISPLACEMENT.4", 4, (1.0 + 1.0e-11, 0.0)),
            ("vectors", "DISPLACEMENT.4", 4, (math.cos(angle), math.sin(angle))),
            ("text", "DISPLACEMENT.4", 4, (1.0,)),
            ("text", "NUMBER_OF_Q", 1, ()),
        ):
            with self.subTest(field=field, tag=tag):
                if field == "vectors":
                    # The phase of a mode is arbitrary, a component along another mode is not.
                    self.assertEqual(first_failure(tag, row, *values), None)
                    self.assertEqual(first_failure(tag, 1, values[1], 0.0), "lengths")
                else:
                    self.assertEqual(first_failure(tag, row, *values), field)
        other = dict(got, files={"dyn.xml": text + "\n"})
        row = phonon.compare(["mgo_pz_field"], [ref], [other], UNITS)["results"][0]
        self.assertEqual(row["first_difference"]["field"], "lines")

    def test_written_modes_are_compared_as_groups(self):
        turn = 1.0e-2

        def failure(frequencies, angle=turn):
            """Rotate the third and the fourth mode into each other."""
            sides = []
            for a, b in ((1.0, 0.0), (math.cos(angle), math.sin(angle))):
                vectors = [[float(mu == nu) for mu in MODES] for nu in MODES]
                vectors[2:4] = [0.0, 0.0, a, b, 0.0, 0.0], [0.0, 0.0, -b, a, 0.0, 0.0]
                rows = [line for omega, vector in zip(frequencies, vectors) for line in (
                    "    <OMEGA.1>", f"{0.0299792458 * omega:24.15E}{omega:24.15E}", "    <DISPLACEMENT.1>",
                    *(f"{part:24.15E}{0.0:24.15E}" for part in vector))]
                sides.append({"dyn.xml": "\n".join(rows)})
            check = oracle.Tally({})
            phonon_files.compare(check, *sides, phonon.FILE_RULES, [1.0] * phonon.NAT, 1.0)
            self.assertEqual(check.counts["vectors"], phonon.MODES)
            return check.first_difference.get("field")

        self.assertIsNone(failure([0.0, 0.0, 100.0, 100.0, 300.0, 300.0]))
        self.assertIsNone(failure([0.0, 0.0, 100.0, 100.4, 300.0, 300.0]))
        self.assertEqual(failure([0.0, 0.0, 100.0, 110.0, 300.0, 300.0]), "vectors")
        # The gap of 2100 allows 4 / 2100.
        self.assertIsNone(failure([0.0, 0.0, 100.0, 110.0, 300.0, 300.0], 1.8e-3))
        self.assertEqual(failure([0.0, 0.0, 100.0, 110.0, 300.0, 300.0], 2.0e-3), "vectors")

    def test_headings_and_tags_select_the_rule_of_a_number(self):
        text = [("     Dynamical  Matrix in cartesian axes", ""), ("", ""),
                ("     q = (    0.000000000   0.000000000   0.500000000 ) ", "file_geometry"), ("    1    1", ""),
                ("  0.21175593  0.00000000   0.00000000  0.00000000   0.00000000  0.00000000", "file_matrices"),
                ("     Dielectric Tensor:", ""), ("         13.744216098      0.000000000", "file_tensors"),
                ("     Effective Charges E-U: Z_{alpha}{s,beta}", ""), ("     atom #    1", ""),
                ("          1.882645104     -0.000000000", "file_tensors"),
                ("     Diagonalizing the dynamical matrix", ""),
                ("     q = (    0.000000000   0.000000000   0.500000000 ) ", "file_geometry"),
                ("    <PHI.1.2 type=\"complex\">", ""), (" 1.000E-001 2.000E-001", "file_matrices"),
                ("  <DYNAMICAL_MAT_.2>", ""), ("    <Q_POINT>", ""), (" 1.000E-001 2.000E-001", "file_geometry")]
        shown = [line for line, _ in text]
        for at, (line, field) in enumerate(text):
            if field:
                other = [*shown[:at], line.replace("0", "9"), *shown[at + 1:]]
                check = oracle.Tally({})
                phonon_files.compare(check, *({"dyn": "\n".join(rows)} for rows in (shown, other)),
                                     phonon.FILE_RULES, [1.0], 1.0)
                with self.subTest(line=line):
                    self.assertEqual(check.first_difference.get("field"), field)

    def test_files_are_distributed_to_their_q_points(self):
        cells = {2: SI._replace(listed=6), 3: SI}
        wanted = {iq: cell.files(iq) for iq, cell in cells.items()}
        self.assertEqual(wanted, {2: ["dyn2.xml", "dyn0"], 3: ["dyn3.xml"]})
        self.assertEqual(SI._replace(listed=3, plotted=3).files(1), ["dyn1.xml", "dyn0", "dyn.freq"])
        with tempfile.TemporaryDirectory() as folder:
            work = Path(folder)
            for name in ("dyn2.xml", "dyn0", "dyn3.xml", "crystal.in"):
                (work / name).write_text(name)
            self.assertEqual(phonon_files.distribute(work, wanted),
                             {2: {"dyn2.xml": "dyn2.xml", "dyn0": "dyn0"}, 3: {"dyn3.xml": "dyn3.xml"}})
            for name in ("dyn1.xml", "dyn.freq"):
                (work / name).write_text("")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    phonon_files.distribute(work, wanted)
                (work / name).unlink()
            (work / "dyn0").unlink()
            with self.assertRaises(ValueError):
                phonon_files.distribute(work, wanted)

    def test_records_are_separated_by_q_point(self):
        block = lines(self.found)
        listed = ["ph_x_q 1 0.0 0.0 0.0", "ph_x_q 2 0.0 -0.5 0.25"]
        points, found = phonon.split_points(["ph_iq 1", *block, "ph_iq 2", *block[:1], *listed])
        self.assertEqual((points, found), ({1: block, 2: block[:1]}, [(0.0, 0.0, 0.0), (0.0, -0.5, 0.25)]))
        # A run may skip the first points of the list.
        self.assertEqual(list(phonon.split_points(["ph_iq 2", *block, *listed])[0]), [2])
        for bad in (block, listed, ["ph_iq 1", *block], ["ph_iq 3", *block, *listed],
                    ["ph_iq 1", *block, "ph_iq 1", *block, *listed], ["ph_iq 1", *listed, *block],
                    ["ph_iq 1", *block, *listed[::-1]], [*block, "ph_iq 1", *listed],
                    ["ph_iq 1", *block, "ph_x_q 1 0.0 0.0"]):
            with self.subTest(first=bad[0], last=bad[-1]), self.assertRaises(ValueError):
                phonon.split_points(bad)

    def test_another_wave_vector_has_a_star_and_bands_at_k_and_k_plus_q(self):
        for case in ("si_q", "al2_mv_q"):
            cell = phonon.CASES[case]
            found = records(cell)
            ref = reference(found, cell)
            self.assertEqual(ref["star"], [cell.vector, tuple(-x for x in cell.vector)])
            self.assertEqual((len(ref["bands"]), ref["bands"][2][:3]), (4, (43, (0.75, -0.125, 0.0), 1.5)))
            self.assertEqual(ref["fermi"], 0.5)
            judged = partial(judge, case, ref)
            result = judged(found)
            json.dumps(result, sort_keys=True, allow_nan=False)
            self.assertEqual((result["first_difference"], result["points"]), ({}, [4, 4]))
            self.assertEqual(result["measurements"],
                             phonon.expected_counts(cell, [1] * phonon.MODES, [2] * phonon.MODES, 4))
            occupation, small, large = (("fractional", 2.0e-4, 2.4e-4) if cell.metal
                                        else ("occupation", 5.0e-15, 1.0e-13))
            (energy, weight), (_, _, *point) = found["bands"]["ph_band", 3, 2], found["bands"]["ph_k", 3]
            for field, key, index, values in (
                ("star", "ph_star", (2,), (-cell.vector[0], -cell.vector[1], 1.0e-12 - cell.vector[2])),
                ("phi", "ph_phi", (2, 1, 2, 3, 1), (1.875, 0.75 + 4.0e-6)),
                ("nscf", "bands", ("ph_band", 3, 2), (energy + 4.0e-6, weight)),
                (None, "bands", ("ph_band", 3, 2), (energy + 2.0e-6, weight + small)),
                (occupation, "bands", ("ph_band", 3, 2), (energy, weight + large)),
                ("weight", "bands", ("ph_k", 3), (43, 1.5 + 1.0e-13, *point)),
                ("k", "bands", ("ph_k", 3), (43, 1.5, point[0] + 1.0e-12, *point[1:])),
                ("nscf_fermi", "bands", ("ph_fermi",), (0.5 + 4.0e-6, 0.0)),
            ):
                other = found | {key: found[key] | {index: values}}
                with self.subTest(case=case, field=field):
                    self.assertEqual(judged(other)["first_difference"].get("field"), field)
            for key, index, values in (
                ("ph_xq", (), (0.0, 0.0, 0.0)),
                ("ph_star", (1,), (0.0, 0.0, 0.0)),
                ("bands", ("ph_k", 3), (44, 1.5, *point)),
            ):
                with self.subTest(case=case, key=key), self.assertRaises(ValueError):
                    judged(found | {key: found[key] | {index: values}})
            rows = found["bands"]
            for bad in (found | {"bands": {}}, changed(found, "ph_star", (2,)),
                        changed(found, "ph_phi", (2, 2, 2, 3, 3)),
                        found | {"bands": dict(list(rows.items())[:-1])},
                        found | {"bands": dict(list(rows.items())[1:])}):
                with self.subTest(case=case), self.assertRaises(ValueError):
                    judged(bad)
            with self.assertRaises(ValueError):
                reference(found, cell._replace(star=1))
            with self.assertRaises(OSError):
                reference({key: rows for key, rows in found.items() if key != "bands"}, cell)

    def test_complete_report_meets_the_registered_counts(self):
        cases = phonon.CASES
        found = [records(cell) for cell in cases.values()]
        ref, got = ([read(*pair) for pair in zip(found, cases.values(), strict=True)]
                    for read in (reference, observed))
        row = phonon.compare(cases, ref, got, UNITS)
        self.assertEqual(row["failures"], [])
        covered = partial(phonon.coverage, report(cases, row))
        self.assertTrue(covered())
        self.assertFalse(covered(count=len(cases) - 1))
        self.assertFalse(covered(cells={"si": SI}, count=len(cases)))
        first, pair, field = (row["results"][list(cases).index(case)] for case in ("si", "al2_sym_y", "si_c2h_field"))
        for item, key, bad in ((pair["patterns"], "nsymq", 1), (first["measurements"], "w2", 5),
                               (pair["measurements"], "star", 3), (pair, "points", [3, 3]),
                               (first, "points", [2, 2]), (field["measurements"], "epsilon", 8),
                               (field, "field", [[], []]), (first, "field", field["field"])):
            good = item[key]
            item[key] = bad
            with self.subTest(key=key):
                self.assertFalse(covered())
            item[key] = good
        self.assertTrue(covered())

    def test_threshold_comes_from_the_shared_input(self):
        text = (oracle.PROJECT / phonon.PH_INPUT).read_bytes()
        self.assertEqual(phonon.threshold(text), TR2)
        self.assertEqual([phonon.threshold(phonon.response_input("", "", cubic)) for cubic in (False, True)],
                         [TR2, 1.0e-18])
        for bad in (text.replace(b"tr2_ph", b"tr2"), text + text):
            with self.assertRaises(ValueError):
                phonon.threshold(bad)
