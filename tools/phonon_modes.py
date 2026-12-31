"""Read the normal modes that the PHonon programs print and compare their invariants.

Degenerate modes have no unique basis. The functions group the modes whose squared frequencies
rounding errors may exchange and compare quantities that do not depend on the basis of a group.
The numbers are read from the text files of the programs and from their XML matrix files.
"""

from dataclasses import dataclass
from fractions import Fraction
import math
import re
from typing import NamedTuple

import phonon_text


WIDTH = 10**7  # largest gap in a group in units of the error of printed input
BINARY = 1.0e-12  # above the binary rounding of a vector and of this comparison
THZ = Fraction("0.0299792458")  # one 1/cm in THz
# The headings of numbers that depend on the eigenvectors, the kind of these numbers and how many
# of them end each of the following lines.
FREQUENCY = "     freq ("
HEADINGS = {
    FREQUENCY: ("vectors", 6),
    "    <OMEGA.": ("frequencies", 2),
    "    <DISPLACEMENT.": ("vectors", 2),
    " &plot": ("lines", None),
    " vibration": ("vectors", 3),
    "PRIMCOORD": ("vectors", 3),
    "[FREQ]": ("cmm1", 1),
    "# mode   [cm-1]": ("activities", None),
    "#        [cm^-1]": ("charges", None),
}
ENDS = (" ****", "[FR-")
LAST = re.compile(r" *(?:[-+]?\d*\.\d+|([-+]?Infinity|NaN|\*+))$")


@dataclass(frozen=True)
class Span:
    """An interval that contains a value before printing."""

    low: Fraction
    high: Fraction

    @classmethod
    def of(cls, number):
        value, half = Fraction(number.value), Fraction(number.unit) / 2
        return cls(value - half, value + half)

    @classmethod
    def total(cls, spans):
        spans = list(spans)
        return cls(sum(x.low for x in spans), sum(x.high for x in spans))

    def __mul__(self, other):
        ends = [x * y for x in (self.low, self.high) for y in (other.low, other.high)]
        return Span(min(ends), max(ends))

    def square(self):
        """The square with the sign of the value."""
        return Span(self.low * abs(self.low), self.high * abs(self.high))


def meet(check, field, left, right, slack, modes=1):
    """Judge two values, once for each of the modes that they are the sums of."""
    passed = left.low <= right.high + slack and right.low <= left.high + slack
    error = abs(left.low + left.high - right.low - right.high) / 2
    shown = [[float(x.low), float(x.high)] for x in (left, right)]
    for _ in range(modes):
        check.record(field, passed, float(error), *shown)


def split(line):
    """Separate the numbers of a line from it. The forms differ from those of the other numbers."""
    form, numbers = phonon_text.split(line)
    return form.replace("<", "{"), numbers


def take(line, count):
    """Replace the last numbers of a line by their columns and forms."""
    numbers = list(phonon_text.NUMBER.finditer(line))[-count:]
    if not numbers:
        return line, []
    start = numbers[0].start()
    form, numbers = split(" " * start + line[start:])
    return line[:start] + form, numbers


def table_row(line):
    """Replace all numbers of a line. The last of at least five is None if it is undefined."""
    last = LAST.search(line)
    if not last:
        return line, []
    form, numbers = split(line[:last.start()])
    if last[1] and len(numbers) < 4:
        return line, []
    numbers.append(None if last[1] else split(last[0])[1][0])
    return f"{form}|{len(line)}", numbers


def read(text):
    """Separate the numbers that depend on the eigenvectors from a text.

    Returns the text with their columns and forms and the lists of the numbers by mode.
    """
    modes = {kind: [] for kind in ("thz", "cmm1", "vectors", "activities", "charges")}
    lines = []
    kind = count = None

    def frequencies(line):
        line, numbers = take(line, 2)
        for unit, number in zip(("thz", "cmm1"), numbers):
            modes[unit].append(number)
        return line

    for line in text.split("\n"):
        heading = next(filter(line.startswith, HEADINGS), None)
        if heading:
            kind, count = HEADINGS[heading]
            if kind == "vectors":
                modes[kind].append([])
            if heading == FREQUENCY:
                line = frequencies(line)
        elif not line.strip() or line.startswith(ENDS):
            kind = None
        elif kind in ("activities", "charges"):
            line, numbers = table_row(line)
            modes[kind].append(numbers)
        elif kind == "frequencies":
            line = frequencies(line)
        elif kind == "lines":
            # The rows of the q points begin with blanks.
            if not line.startswith(10 * " "):
                line, numbers = split(line)
                modes["cmm1"].extend(numbers)
        elif kind:
            line, numbers = take(line, count)
            (modes[kind][-1] if kind == "vectors" else modes[kind]).extend(numbers)
        lines.append(line)
    return "\n".join(lines), modes


class Group(NamedTuple):
    """Neighboring modes with a common subspace."""

    modes: range
    rotation: Fraction  # bound for the change of the projector on the subspace
    lowest: Fraction  # smallest |w2|
    soft: bool


def compare_frequencies(check, field, left, right, error):
    """Judge the signed squares of the frequencies. `error` is their error in 1/cm^2 before printing."""
    for unit, scale in (("thz", THZ), ("cmm1", 1)):
        for pair in zip(left[unit], right[unit], strict=True):
            meet(check, field, *(Span.of(number).square() for number in pair), Fraction(error) * scale**2)


def degenerate_groups(spectrum, error, width=WIDTH):
    """Split the ascending squared frequencies at all gaps that exceed the error `width` times."""
    size = len(spectrum)
    gaps = {nu: spectrum[nu] - spectrum[nu - 1] for nu in range(1, size)}
    if any(gap < -width * error for gap in gaps.values()):
        raise ValueError("the frequencies of the reference are not sorted")
    starts = [0, *(nu for nu, gap in gaps.items() if gap > width * error), size]
    groups = []
    for first, last in zip(starts, starts[1:]):
        gap = min((gaps[nu] for nu in (first, last) if nu in gaps), default=None)
        lowest = min(map(abs, spectrum[first:last]))
        groups.append(Group(range(first, last), 4 * error / gap if gap else Fraction(0), lowest,
                            lowest <= width * error))
    return groups


def eigenvector(numbers, roots):
    """Return the length of a printed vector, its error, the normalized eigenvector and the errors of its elements.

    A vector has one or two real numbers for each element. The roots of the masses turn a
    displacement into the eigenvector.
    """
    values = [float(number.value) for number in numbers]
    radius = float(max(number.unit for number in numbers)) / 2  # a zero may have no unit
    if len(values) == 2 * len(roots):
        values = [complex(*pair) for pair in zip(values[::2], values[1::2])]
        radius *= math.sqrt(2)
    length = math.hypot(*map(abs, values))
    values = [root * value for root, value in zip(roots, values, strict=True)]
    norm = math.hypot(*map(abs, values))
    change = radius * math.hypot(*roots)
    errors = [(root * radius + abs(value) / norm * change) / (norm - change) for root, value in zip(roots, values)]
    return length, radius * math.sqrt(len(roots)), [value / norm for value in values], errors


def compare_vectors(check, left, right, groups, roots, diagonal):
    """Compare the lengths of all vectors and the projector on the subspace of each group."""
    sides = [[eigenvector(numbers, roots) for numbers in side] for side in (left, right)]
    order = range(len(roots))
    cells = [(i, j) for i in order for j in (range(i, i + 1) if diagonal else range(i + 1))]
    # xcrysden receives a tenth of the displacements.
    unit = 0.1 if sides[0][0][0] < 0.5 else 1.0

    def projector(side, modes, i, j):
        vectors = [side[nu][2:] for nu in modes]
        value = sum(e[i] * complex(e[j]).conjugate() for e, _ in vectors)
        return value, sum(abs(e[i]) * d[j] + d[i] * (abs(e[j]) + d[j]) for e, d in vectors)

    for modes, rotation, *_ in groups:
        for nu in modes:
            lengths = [side[nu][:2] for side in sides]
            check.record("lengths", all(abs(length - unit) <= error + BINARY for length, error in lengths),
                         max(abs(length - unit) for length, _ in lengths), *(length for length, _ in lengths))
        worst = (-math.inf, 0.0, None, None)
        for cell in cells:
            (a, first), (b, second) = (projector(side, modes, *cell) for side in sides)
            excess = abs(a - b) - (first + second + float(rotation) + BINARY)
            worst = max(worst, (excess, abs(a - b), [*cell, a.real, a.imag], [*cell, b.real, b.imag]))
        for _ in modes:
            check.record("vectors", worst[0] <= 0, *worst[1:])
