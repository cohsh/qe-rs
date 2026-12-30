#!/usr/bin/env python3
"""Compare jdos_gaus standard streams and files byte for byte."""
import oracle as harness
from standalone import Session, check


def corpus():
    cases = []
    for nkpts, vb, cb, wmax in ((1, 1, 1, 2.), (4, 2, 3, 6.), (8, 3, 4, 8.), (2, 1, 2, 0.1)):
        text = (f"&LIST_NAME steps=49, wmin=0, wmax={wmax}, prefix='levels', vb={vb}, cb={cb}, "
                f"smearing=0.45, nkpts={nkpts}, OUTPUT_1='spectrum.dat' /\n")
        levels = "".join(f"{(b - vb + k * 0.1) / 15}\n" for k in range(nkpts) for b in range(vb + cb))
        cases.append((f"grid-{nkpts}", Session(text.encode("ascii"), (("levels", levels.encode("ascii")),),
                                              outputs=("spectrum.dat",))))
    return cases


def main():
    return check(__doc__, __file__, ("EPW/ZG/src/local/JDOS_Gaus.f90",),
                 ("src/tools/jdos_gaus.rs", "src/pw/read_namelists_module.rs"), corpus(),
                 "ZG pair spectra with full, truncated and empty transition lists")


if __name__ == "__main__":
    harness.cli(main, "jdos_gaus")
