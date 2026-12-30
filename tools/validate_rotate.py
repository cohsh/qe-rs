#!/usr/bin/env python3
"""Compare rotate standard streams and files byte for byte."""
import oracle as harness
from standalone import Session, check


def corpus():
    rows = b"0 0 1 0\n1 1 -2 3\n-0.25 0 12 4\n4 1 0 -4\n0.1 0.2 0.3 -0.4\n"
    return [(f"fold-{sym}",
             Session(f"{sym}\n5\n".encode("ascii"), (("structure_factor_all-phonon.dat", rows),),
                     outputs=("structure_factor_all-phonon_rot.dat",)))
            for sym in (1, 2, 3, 4, 6, 8, 12)]


def main():
    return check(__doc__, __file__, ("EPW/ZG/src/local/rotate.f90",),
                 ("src/tools/rotate.rs", ), corpus(),
                 "Sector selection and all Cartesian rotations of real structure-factor records")


if __name__ == "__main__":
    harness.cli(main, "rotate")
