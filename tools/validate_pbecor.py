#!/usr/bin/env python3
"""Compare gcor2, corpbe and corpbespin with the pinned XClib C source."""

from collections import Counter
from dataclasses import dataclass
import math
import re
import struct
import sys

import oracle as harness


RUST_FILES = ("src/xc/pbecor.rs", "src/xc/pbecor_probe_access.rs", "tools/beef_pbecor_probe.rs")
# The spin derivatives combine fractional powers, exp/log and differences of
# nearby energies. Use a fixed binary64 allowance only for computed cells.
TOL = 128 * sys.float_info.epsilon
SEEDS = (0x7FF8000000000001, 0x7FF8000000000002, 0x8000000000000000,
         0x7FF8000000000004, 0x0000000000000001, 0x7FF8000000000006, 0x7FF8000000000007)

# Include the original translation unit once so its static helper is callable.
DRIVER = r"""#include <fenv.h>
#include <float.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pbecor.c"

static void read_words(double *v, int n) {
    for (int i = 0; i < n; ++i) {
        uint64_t word;
        if (scanf("%" SCNx64, &word) != 1) exit(2);
        memcpy(v+i, &word, sizeof word);
    }
}

static void emit(const char *label, int step, int lgga, int lpot, const double *v, int n) {
    printf("@@%s %d", label, step);
    if (!strcmp(label,"BEFORE") || !strcmp(label,"AFTER"))
        printf(" %0*X %0*X", 8, (unsigned)lgga, 8, (unsigned)lpot);
    printf(" %d", n);
    for (int i = 0; i < n; ++i) {
        uint64_t word;
        memcpy(&word, v+i, sizeof word);
        printf(" %0*" PRIX64, 16, word);
    }
    putchar('\n');
}

int main(void) {
    _Static_assert(sizeof(double) == sizeof(uint64_t) && DBL_MANT_DIG == 53, "binary64 required");
    int count, extent = 0;
    double cells[7];
    if (fegetround() != FE_TONEAREST || scanf("%d", &count) != 1) return 2;
    printf("@@CONFIG C_PBECOR %zu %zu %zu %zu\n", 8*sizeof(double), 8*sizeof(int),
           8*sizeof(unsigned), 8*sizeof(size_t));
    for (int s = 0; s < count; ++s) {
        char header[128], id[sizeof header], name[sizeof header], mode[sizeof header];
        int bank, nr, np, nc, lgga, lpot;
        double x[7], *p[7];
        // Bound the entire record before splitting it into header-sized fields.
        scanf(" ");
        if (!fgets(header, sizeof header, stdin) || !strchr(header, '\n') ||
            sscanf(header, "%s %s %d %s %d %d %d %d %d", id, name, &bank, mode,
                  &nr, &np, &nc, &lgga, &lpot) != 9 || bank || nc < 1 || nc > 7 ||
            nr < 1 || nr > 7 || np < 1 || np > 7) return 2;
        read_words(x,nr);
        printf("@@CALL %d %s %s %d %s %d %d %d %d %d\n", s,id,name,bank,mode,nr,np,nc,lgga,lpot);
        emit("BEFORE",s,lgga,lpot,x,nr);
        printf("@@ALIAS %d %d",s,np);
        for (int i = 0; i < np; ++i) {
            int k;
            if (scanf("%d",&k) != 1 || k < 0 || k >= nc) return 2;
            p[i] = cells+k;
            printf(" %d",k);
        }
        putchar('\n');
        if (!strcmp(mode,"SET")) {
            read_words(cells,nc);
            extent = nc;
        } else {
            char marker;
            if (strcmp(mode,"KEEP") || extent != nc || scanf(" %c",&marker) != 1 || marker != '-') return 2;
        }
        emit("CELLS_BEFORE",s,lgga,lpot,cells,nc);
        if (!strcmp(name,"gcor2") && nr == 7 && np == 2)
            gcor2(x[0],x[1],x[2],x[3],x[4],x[5],x[6],p[0],p[1]);
        else if (!strcmp(name,"corpbe") && nr == 2 && np == 5)
            corpbe(x[0],x[1],lgga,lpot,p[0],p[1],p[2],p[3],p[4]);
        else if (!strcmp(name,"corpbespin") && nr == 3 && np == 7)
            corpbespin(x[0],x[1],x[2],lgga,lpot,p[0],p[1],p[2],p[3],p[4],p[5],p[6]);
        else return 2;
        emit("AFTER",s,lgga,lpot,x,nr);
        emit("RESULT",s,lgga,lpot,cells,nc);
        printf("@@OK %d\n@@RETURNED %d\n",s,s);
    }
    char extra;
    if (scanf(" %c",&extra) != EOF || ferror(stdin)) return 2;
    printf("@@COMPLETE BEEF_PBECOR %d\n",count);
    return 0;
}
"""


def hex_words(values):
    return " ".join(f"{word:016X}" for word in values)


@dataclass(frozen=True)
class Case:
    routine: str
    args: tuple
    aliases: tuple
    mode: str
    lgga: int
    lpot: int
    stores: int

    @property
    def extent(self):
        return max(self.aliases) + 1

    def records(self, step):
        header = (f"C{step:020x} {self.routine} 0 {self.mode} {len(self.args)} "
                  f"{len(self.aliases)} {self.extent} {self.lgga} {self.lpot}")
        return (header, hex_words(map(harness.float_bits, self.args)),
                " ".join(map(str, self.aliases)),
                hex_words(SEEDS[:self.extent]) if self.mode == "SET" else "-")


def corpus():
    for rs in (0.125, 1.0, 2.5, 12.0):
        for aliases in ((0, 1), (0, 0)):
            args = (0.025, 0.2, 7.0, 3.0, 1.0, 0.45, math.sqrt(rs))
            yield Case("gcor2", args, aliases, "SET", 0, 0, 2)
        for t in (0.01, 0.5, 1.5):
            for zet in (None, -0.6, 0.0, 0.4):
                if zet is None:
                    name, args, shared = "corpbe", (rs, t), (0, 1, 1, 2, 3)
                else:
                    name, args, shared = "corpbespin", (rs, t, zet), (0, 1, 2, 3, 3, 4, 5)
                # Share vc/h__ or h__/dvcup so a later load can see an earlier store.
                for aliases in (tuple(range(len(shared))), shared):
                    local = len(args)  # ec and one or two local potentials
                    for mode, lgga, lpot, stores in (
                        ("SET", 0, 1, local), ("KEEP", 1, 0, local + 1),
                        ("KEEP", -2, -3, len(aliases)), ("KEEP", 1, 1, len(aliases)),
                        ("KEEP", 0, -1, local),
                    ):
                        yield Case(name, args, aliases, mode, lgga, lpot, stores)


def parse_output(text, cases):
    lines = iter(text.split("\n"))

    def expect(record):
        if next(lines, None) != record:
            raise RuntimeError(f"missing or changed probe record {record}")

    def words(prefix, count):
        line = next(lines, "")
        if not re.fullmatch(prefix + rf"(?: [0-9A-F]{{16}}){{{count}}}", line):
            raise RuntimeError(f"invalid words for {prefix}")
        return tuple(int(word, 16) for word in line[len(prefix):].split())

    config = next(lines)
    widths = f"64 32 32 {8 * struct.calcsize('P')}"
    rust = config == f"@@CONFIG BEEF_PBECOR {widths}"
    if rust:
        expect("@@FP_RUST BEEF_PBECOR 1 0 0")
        fp = words("@@FP_WORDS BEEF_PBECOR", 11)
        if (fp[:8] != (0x3FF0000000000000, 0x3FF0000000000002, 0xBFF0000000000000, 0xBFF0000000000002,
                       0x0010000000000000, 0x8010000000000000, 0x0008000000000000, 0x8008000000000000)
                or not harness.is_nan_bits(fp[8]) or fp[9:] != (0x7FF0000000000000,) * 2):
            raise RuntimeError("unexpected Rust arithmetic calibration")
    elif config != f"@@CONFIG C_PBECOR {widths}":
        raise RuntimeError("unexpected pbecor configuration")
    records, previous = [], ()
    for step, case in enumerate(cases):
        header, args, aliases, _ = case.records(step)
        flags = f"{case.lgga & 0xffffffff:08X} {case.lpot & 0xffffffff:08X}"
        values = f"{step} {flags} {len(case.args)} {args}"
        before = SEEDS[:case.extent] if case.mode == "SET" else previous
        expect(f"@@CALL {step} {header}")
        expect(f"@@BEFORE {values}")
        expect(f"@@ALIAS {step} {len(case.aliases)} {aliases}")
        expect(f"@@CELLS_BEFORE {step} {case.extent} {hex_words(before)}")
        expect(f"@@AFTER {values}")
        previous = words(f"@@RESULT {step} {case.extent}", case.extent)
        expect(f"@@OK {step}")
        expect(f"@@RETURNED {step}")
        records.append((before, previous))
    expect(f"@@COMPLETE BEEF_PBECOR {len(cases)}")
    expect("")
    if next(lines, None) is not None:
        raise RuntimeError("trailing pbecor records")
    return rust, records


def compare(cases, expected, actual):
    if expected[0] or not actual[0]:
        raise RuntimeError("expected separate C and Rust records")
    failures = exact = retained = total = 0
    maximum, examples = 0.0, []
    batches = zip(cases, expected[1], actual[1], strict=True)
    for step, (case, (c_seed, ref), (rs_seed, got)) in enumerate(batches):
        active = set(case.aliases[:case.stores])
        bad = False
        for i, (left, right) in enumerate(zip(ref, got, strict=True)):
            total += 1
            exact += left == right
            if i in active:
                ok, error = harness.finite_match(left, right, TOL, exact_zero=True)
                if math.isfinite(error):
                    maximum = max(maximum, error)
            else:
                # KEEP carries each implementation's own previous result.
                retained += 1
                ok = left == c_seed[i] and right == rs_seed[i]
            if not ok:
                bad = True
                if len(examples) < 8:
                    examples.append(dict(step=step, routine=case.routine, cell=i, active=i in active,
                                         c=f"{left:016X}", rust=f"{right:016X}"))
        failures += bad
    return dict(cases=len(cases), failed_cases=failures, retained_values=retained, output_values=total,
                exact_bit_matches=exact, maximum_finite_absolute_error=maximum, failure_examples=examples)


def main():
    parser = harness.comparison_parser(__doc__, language="c")
    args, source, compiler, env = harness.prepare(parser, serial=True)
    cases = list(corpus())
    inputs = f"{len(cases)}\n" + "".join("\n".join(c.records(i)) + "\n" for i, c in enumerate(cases))
    report = dict(harness.metadata(compiler, env, __file__, RUST_FILES, language="c"),
                  cases=len(cases), cases_by_routine=dict(Counter(c.routine for c in cases)),
                  oracle_driver_sha256=harness.sha(DRIVER.encode()), corpus_sha256=harness.sha(inputs.encode()),
                  scope="Serial CPU, finite scalar arguments, initialized non-null cells and selected aliases",
                  acceptance={"active": "finite, absolute error <= tol * (1 + abs(reference))", "tol": TOL,
                              "zero": "exact bits", "inactive": "exact pre-call bits"}, comparisons=[])
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=("XClib/pbecor.c",), driver=DRIVER, flags=("-std=c11", *harness.FP_FLAGS),
                            language="c", cases=cases, inputs=inputs, parse_output=parse_output, compare=compare)
    return harness.finish(args, report, values="output_values")


if __name__ == "__main__":
    harness.cli(main, "PBE correlation")
