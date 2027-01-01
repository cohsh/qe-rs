"""Observe programs that read and write text files and compare their output.

The original programs print messages at their start and at their end that the translation
does not have. The text between them is compared. Both programs must finish with the same
status and write the same files with the same lines. Everything outside the real numbers is
exact. The last column, the number of decimals and the form of each real number are exact
too. The sign of a zero is not compared.

A list-directed number has one of two forms, which its magnitude selects. Each program has to
print the form that belongs to its own number. The two forms were compared as text until the
first run refused the components of degenerate modes, which have no unique magnitude.

Each printed value is the nearest decimal number. Two of them differ at most by one unit of
the last digit plus the difference of the values before printing. A comparison therefore
states for every kind of number only how far rounding errors may move the latter.
"""

from decimal import Decimal
from itertools import chain, repeat
import math
from pathlib import PurePosixPath
import re
from typing import NamedTuple

import oracle


EXAMPLES = PurePosixPath("PHonon/examples")
# environment.f90 encloses the messages of a serial program in these texts.
HEADER = "MiB available memory on the printing compute node when the environment starts\n\n"
RULER = "=" + 78 * "-" + "=\n"
FOOTER = f"   JOB DONE.\n{RULER}"
# An unsigned number does not continue a word such as the name of a file.
START = r" *(?:(?<![\w.])|(?=[-+]))"
REAL = r"([-+]?\d*\.\d+(?:[ED][-+]?\d+)?)"
NUMBER = re.compile(START + REAL)
# gfortran writes list-directed numbers with 17 digits. Magnitudes below 0.1 have an exponent and
# the others, like zero, leave its five columns blank.
SMALL = re.compile(r"[-+]?[1-9]\.\d{16}E-(?!00[01])\d{3}")
LARGE = r"([-+]?(?:0\.0{16}|0\.[1-9]\d{16}|(?=[\d.]{18} )[1-9]\d*\.\d+)) {5}"
FIELD = re.compile(f"{START}(?:{LARGE}|{REAL})")
TAG = re.compile(r" *<(\w[\w.]*)")
# Longer lines of asterisks separate the sections of a file.
UNDEFINED = re.compile(r"NaN|Infinity|(?<!\*)\*{4,40}(?!\*)")


class Printed(NamedTuple):
    """A printed real number with one unit of its last digit."""

    value: Decimal
    unit: Decimal

    @classmethod
    def read(cls, text):
        value = Decimal(text)
        # Only a zero has no digits in the exponential form.
        exact = "E" in text and not value
        return cls(value, Decimal(0) if exact else Decimal(1).scaleb(value.as_tuple().exponent))


def pinned(source, report, folder, names, examples=EXAMPLES):
    """Read files of the examples and record their digests."""
    files = {}
    for name in names:
        path = str(examples / folder / name)
        data = oracle.pinned_blob(source, path)
        report["source_sha256"][path] = oracle.sha(data)
        files[PurePosixPath(name).name] = data
    return files


def messages(stdout, label):
    """The text that an original program prints between the messages of environment.f90.

    `label` is its name there. errore stops a program before the last of these messages.
    """
    _, found, text = stdout.partition(HEADER)
    if not found:
        raise ValueError(f"{label} did not start")
    end = text.rfind(f"\n     {label:12} : ")
    if end < 0:
        return text
    rest = text.index(FOOTER, end) + len(FOOTER)
    return text[:end] + text[rest:]


def observe(program, label, work, env, command, *, args=(), errors=False):
    """Run a program in its directory on the text `command` of its standard input.

    Returns its exit status and its text files by name. The key "stdout" holds the messages and,
    with `errors`, the key "stderr" those on the other stream. An original program with the
    messages of environment.f90 has a `label`. Others and the translation have none.
    """
    before = {path for path in work.rglob("*") if path.is_file()}
    process = oracle.run([program, *args], work, command, env=env, check=False)
    streams = {"stdout": messages(process.stdout, label) if label else process.stdout}
    if errors:
        streams["stderr"] = process.stderr
    files = {path.relative_to(work).as_posix(): path.read_bytes().decode("ascii")
             for path in sorted(work.rglob("*")) if path.is_file() and path not in before}
    return dict(exit=process.returncode, files=streams | files)


def split(line):
    """Replace the real numbers of a line by their last columns and forms, and return them too."""
    numbers = []

    def mark(found):
        text = (found[1] or found[2]).replace("D", "E")
        numbers.append(Printed.read(text))
        if found[1] or SMALL.fullmatch(text):
            return f"<{found.end()}:listed>"
        mantissa, _, exponent = text.partition("E")
        return f"<{found.end()}:{len(mantissa.partition('.')[2])}:{len(exponent)}>"

    return FIELD.sub(mark, line), numbers


def nearby(noise):
    """Accept values that differ by at most `noise` before printing.

    The noise is a number or a function of the value from the reference.
    """
    def rule(left, right):
        limit = noise(left.value) if callable(noise) else Decimal(noise)
        return abs(left.value - right.value) <= limit + max(left.unit, right.unit)

    return rule


def linear(absolute, relative):
    """Accept values that differ by at most a constant and a part of their magnitude before printing."""
    absolute, relative = Decimal(absolute), Decimal(relative)
    return nearby(lambda value: absolute + relative * abs(value))


def same(left, right):
    return left.value == right.value


def acceptance(noise, *exact, **others):
    """State the rules of a comparison line by line for its record.

    `noise` holds the allowances before printing for the kinds of numbers. `exact` names further
    observations without an allowance and `others` further rules.
    """
    return dict(before_printing=noise, after_printing="one unit of the last digit in addition", **others,
                exact=["exit status", "names of the files", "text and integers",
                       "columns and forms of the numbers", *exact])


def exact(check, field, left, right):
    """Judge two observations without a numerical error."""
    check.record(field, left == right, 0.0 if left == right else math.inf, left, right)


def compare_lines(check, name, left, right, kind, rules, *, skip=lambda line: False, tags=TAG):
    """Compare two versions of a file line by line.

    `kind(name, tag, line)` returns the rule of the real numbers in a line from the last XML tag,
    or from the last heading that `tags` finds, and the line itself. A list has the rules of the
    first numbers and, at its end, the rule of all others. The lines that `skip` selects in both
    files are left out. Returns whether all lines and their text agree.
    """
    if UNDEFINED.search(left):
        raise ValueError(f"undefined numbers in the reference {name}")
    rows = [text.split("\n") for text in (left, right)]
    exact(check, "lines", *map(len, rows))
    agreed = len(rows[0]) == len(rows[1])
    tag = ""
    for pair in zip(*rows):
        if all(map(skip, pair)):
            continue
        opened = tags.match(pair[0])
        tag = opened[opened.lastindex] if opened else tag
        (text, numbers), (other, found) = map(split, pair)
        exact(check, "text", text, other)
        agreed = agreed and text == other
        if text == other:
            fields = kind(name, tag, pair[0])
            *first, rest = [fields] if isinstance(fields, str) else fields
            for field, (a, b) in zip(chain(first, repeat(rest)), zip(numbers, found, strict=True)):
                error = float(abs(a.value - b.value))
                check.record(field, rules[field](a, b), error, str(a.value), str(b.value))
    return agreed


def compare_runs(cases, expected, actual, judge):
    """Judge every case with `judge(check, name, expected files, actual files)`.

    The exit status and the names of the files are exact. A case without a common set of
    files fails without a comparison of their contents.
    """
    results = []
    for name, left, right in zip(cases, expected, actual, strict=True):
        check = oracle.Tally({})
        exact(check, "exit", left["exit"], right["exit"])
        exact(check, "files", *(sorted(side["files"]) for side in (left, right)))
        if not check.failed:
            judge(check, name, left["files"], right["files"])
        results.append(dict(case=name, failed=check.failed, exit=left["exit"], files=sorted(left["files"]),
                            measurements=check.counts, errors=check.errors,
                            first_difference=check.first_difference))
    failures = [row["case"] for row in results if row["failed"]]
    return dict(cases=len(results), failed_cases=len(failures), failures=failures, results=results)


def coverage(report, expected, programs):
    """Require both references of every program and the given counts of each case.

    `expected` holds the exit status and the number of values of each kind by the name of the
    case. The numbers of lines and the values of other kinds depend on the files.
    """
    builds = report["reference_builds"]
    if (report["cases"] != len(expected) or set(builds) != {"O0", "O3"}
            or any(not isinstance(record.get(key), str) for record in builds.values() for key in programs)):
        return False
    for row in report["comparisons"]:
        if not oracle.core.case_coverage(expected, (item["case"] for item in row["results"]))["complete"]:
            return False
        for item in row["results"]:
            status, counts = expected[item["case"]]
            found = item["measurements"]
            if (item["exit"] != status or found.get("lines") != len(item["files"]) or not found.get("text")
                    or any(found.get(field, 0) != count for field, count in counts.items())):
                return False
    return True
