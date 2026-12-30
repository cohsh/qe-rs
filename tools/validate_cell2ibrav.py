#!/usr/bin/env python3
"""Check cell classification, parameter recovery and regenerated vectors against cell2ibrav."""
import oracle as harness
from standalone import DIAGNOSTICS, Session, check
from validate_cell import SOURCE_FILES


SOURCES = (*SOURCE_FILES, *DIAGNOSTICS, "PW/tools/cell2ibrav.f90")
FILES = ("src/cell/cell2ibrav.rs", "src/cell/wrappers.rs", "src/cell/generation.rs", "src/cell/volume.rs",
         "src/cell/conversions.rs", "src/cell/bravais.rs", "src/cell/mod.rs", "src/constants.rs", "src/xc/error.rs")


def corpus():
    vectors = {
        "cubic": "1 0 0\n0 1 0\n0 0 1",
        "face-centered": "-0.5 0 0.5\n0 0.5 0.5\n-0.5 0.5 0",
        "body-centered": "-1 1 1\n1 -1 1\n1 1 -1",
        "tetragonal": "1 0 0\n0 1 0\n0 0 2",
        "orthorhombic": "1 0 0\n0 2 0\n0 0 3",
        "monoclinic": "1 0 0\n1 2 0\n0 0 3",
        "triclinic": "1 0 0\n1 2 0\n1 1 3",
        "split": "1\n2*0.0\n0,1,0\n0 0 1",
    }
    return [(name+"-"+tag, Session(f"{text}\n{scale}".encode("ascii")))
            for name, text in vectors.items()
            for tag, scale in (("bohr", "x\n"), ("alat", "3.75d0\n"), ("eof", ""))]


def main():
    return check(__doc__, __file__, SOURCES, FILES, corpus(),
                 "Unmodified cell2ibrav with explicit, skipped and absent lattice scales",
                 helpers=("tools/validate_cell.py",))


if __name__ == "__main__":
    harness.cli(main, "Bravais cell conversion")
