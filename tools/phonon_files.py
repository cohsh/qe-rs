"""Compare the files that ph.x writes for the programs after it.

They hold the crystal, the tensors of the electric field, the matrices of the star and the modes
of one q point, the list of all q points and the frequencies along lines. The text is compared
line by line as described in phonon_text. The rules below apply to the values before printing.
They were fixed before the first run.

Geometry, which includes the masses and the q points: 1.0e-13 times the larger of one and the
value. The numbers come from the same input through a few operations.

Matrices and tensors: the rules of the caller for the same quantities in memory.

Error E of the squared frequencies: the rule of the caller for the values in memory, which is a
bound for the change of the matrix that has them as eigenvalues. The signed squares of the
written frequencies follow it.

Displacements: each one is multiplied by the square roots of the masses and normalized, which
recovers the eigenvector e. Modes are one group if no gap between their squared frequencies
exceeds 100 E. The elements of the sum of e e^+ over a group differ at most by 4 E / gap, a bound
for the rotation of the eigenvectors, where gap is the distance to the next group. The length of
every displacement is one. Both rules allow 1.0e-12 in addition for the binary rounding of the
comparison.
"""

from decimal import Decimal
from fractions import Fraction
import re

from phonon_modes import compare_frequencies, compare_vectors, degenerate_groups, read
import phonon_text


GEOMETRY = "1.0e-13"
WIDTH = 100
# The tags of the XML files without their numbers and the headings of the text files.
KINDS = {
    "PHI": "file_matrices",
    "Dynamical  Matrix": "file_matrices",
    **dict.fromkeys(("EPSILON", "Z_AT_", "Dielectric Tensor", "Effective Charges"), "file_tensors"),
}
SECTION = re.compile(r" *<(\w[\w.]*)| {5}(Dynamical  Matrix|Dielectric Tensor|Effective Charges|Diagonalizing)")
Q_POINT = "     q = ("
NAMES = "dyn*"
TOOLS = ("tools/phonon_files.py", "tools/phonon_modes.py", "tools/phonon_text.py")
ACCEPTANCE = dict(geometry=f"{GEOMETRY} * max(1, |value|)",
                  displacements=f"projector within 4 E / gap for groups with gaps above {WIDTH} E")


def names(iq=None, *, listed=False, plotted=False):
    """The files of the q point with the number `iq` in a list or of a single one."""
    return [f"dyn{iq or ''}.xml", *["dyn0"] * bool(listed), *["dyn.freq"] * bool(plotted)]


def distribute(work, wanted):
    """Read the files that `wanted` lists for each q point and refuse any other one."""
    found = {path.name: path.read_text() for path in work.glob(NAMES)}
    if sorted(found) != sorted(name for group in wanted.values() for name in group):
        raise ValueError(f"unexpected files {sorted(found)}")
    return {iq: {name: found[name] for name in group} for iq, group in wanted.items()}


def rules(matrix, tensors):
    def geometry(left, right):
        return phonon_text.nearby(Decimal(GEOMETRY) * max(1, abs(left.value)))(left, right)

    return dict(file_geometry=geometry, file_matrices=phonon_text.nearby(matrix),
                file_tensors=phonon_text.nearby(tensors))


def kind(name, tag, line):
    """The rule of the real numbers in one line outside the modes."""
    return "file_geometry" if line.startswith(Q_POINT) else KINDS.get(tag.partition(".")[0], "file_geometry")


def compare(check, left, right, limits, roots, error):
    """Compare the files of one q point.

    `limits` are the rules above, `roots` the square roots of the masses of all atoms and `error`
    the error E in 1/cm^2.
    """
    weights = [root for root in roots for _ in range(3)]
    for name, text in left.items():
        (text, modes), (other, found) = map(read, (text, right[name]))
        if not phonon_text.compare_lines(check, name, text, other, kind, limits, tags=SECTION):
            continue
        compare_frequencies(check, "file_w2", modes, found, error)
        if modes["vectors"]:
            shown = [Fraction(number.value) for number in modes["cmm1"]]
            groups = degenerate_groups([x * abs(x) for x in shown], Fraction(error), WIDTH)
            compare_vectors(check, modes["vectors"], found["vectors"], groups, weights, False)


def expected_counts(nat, species, star, *, tensors=False, listed=0, plotted=0):
    """The number of judged values in the XML file of one q point and in the files of `names`.

    `star` is the number of matrices, `listed` and `plotted` the numbers of q points in the list
    and along the lines.
    """
    modes = 3 * nat
    counts = dict(
        lines=1 + bool(listed) + bool(plotted),
        # The version, the parameters, vectors and volume of the cell, the atoms and the q points.
        file_geometry=1 + 6 + 18 + 1 + species + 3 * (nat + star + listed + plotted),
        file_matrices=2 * modes**2 * star,
        file_w2=modes * (2 + plotted),
        lengths=modes,
        vectors=modes,
    )
    return counts | (dict(file_tensors=9 * (1 + nat)) if tensors else {})
