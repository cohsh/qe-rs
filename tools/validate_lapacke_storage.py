#!/usr/bin/env python3
"""Exercise LAPACKE matrix storage conversion and NaN scans in all four precisions."""

from itertools import product
import random

import lapacke
import oracle

FORMATS = {
    "ge": "m,n",
    "gb": "m,n,kl,ku",
    "hs": "n",
    "pb": "uplo,n,kd",
    "tb": "uplo,diag,n,kd",
    "tf": "transr,uplo,diag,n",
    "tp": "uplo,diag,n",
    "tr": "uplo,diag,n",
}
CHECKS = ("", "gt", "pt", "pp", *FORMATS)
ROUTINES = [p + key + "_nancheck" for p in lapacke.PREFIXES for key in CHECKS]
ROUTINES += [p + key + "_trans" for p in lapacke.PREFIXES for key in FORMATS]

CONTROLS = """
    int layout=v[0], m=v[1], n=v[2], kl=v[3], ku=v[4], kd=v[5], incx=v[6];
    char uplo=v[7], diag=v[8], transr=v[9];
"""


def observe(p):
    checks = ["_nancheck(n,x,incx)", "gt_nancheck(n,x,x+6,x+12)", "pt_nancheck(n,d,x+6)", "pp_nancheck(n,x)"]
    transfers = []
    for key, args in FORMATS.items():
        head = f"(layout,{args},x"
        check, transfer = ("", ",out") if key in ("tp", "tf") else (",7", ",7,out,8")
        checks.append(f"{key}_nancheck{head}{check})")
        transfers.append(f"""
    for (int i=0;i<49;++i) out[i]=-17;
    LAPACKE_{p}{key}_trans{head}{transfer});
    SAVE(out,49);""")
    return """
    scalar x[49], out[49];
    real d[6];
    LOAD(x,10,49);
    for(int i=0;i<6;++i) d[i]=v[10+2*i];
""" + "".join(f"    put(LAPACKE_{p}{call});\n" for call in checks) + "".join(transfers)


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def row(label, index, layout, m, n, kl, ku, kd, incx, uplo, diag, transr, where):
        data = [rng.uniform(-50., 50.) for _ in range(98)]
        data[0:2] = [0., -0.]
        if where is not None:
            data[where] = float("nan")
        controls = (layout, m, n, kl, ku, kd, incx, ord(uplo), ord(diag), ord(transr))
        return f"{label}-{index}", label, tuple(map(oracle.float_bits, (*controls, *data)))

    # Sweep every component of a padded matrix, including the implicit
    # diagonals and the subdiagonal of a Hessenberg matrix.
    for i, (layout, where) in enumerate(product((101, 102), range(98))):
        yield row("sweep", i, layout, 5, 5, 2, 1, 2, -2, "U", "u", "N", where)
    for i, spec in enumerate(product((101, 102), range(6), "uL", "nU", "nTc")):
        layout, n, uplo, diag, transr = spec
        yield row("structure", i, layout, 5-n, n, 1, 2, n//2, 0, uplo, diag, transr, i % 23)
    for i in range(random_cases):
        yield row("general", i, rng.choice([101, 102]), rng.randrange(6), rng.randrange(6),
                  rng.randrange(3), rng.randrange(3), rng.randrange(4), rng.randrange(-3, 4),
                  rng.choice("uL"), rng.choice("nU"), rng.choice("nTc"), rng.randrange(60))
    for i, spec in enumerate(((0, "U", "n", "N"), (101, "?", "U", "T"),
                              (102, "l", "?", "N"), (101, "l", "n", "?"))):
        layout, uplo, diag, transr = spec
        yield row("flag", i, layout, 3, 4, 1, 2, 2, 1, uplo, diag, transr, 2)


def main():
    return lapacke.check(__doc__, __file__, 0x53544F, ROUTINES, corpus, 108, CONTROLS, observe, utils=ROUTINES)


if __name__ == "__main__":
    oracle.cli(main, "LAPACKE storage")
