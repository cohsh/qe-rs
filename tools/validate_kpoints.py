#!/usr/bin/env python3
"""Compare special_points messages, coordinates, weights and folding records byte for byte."""

from itertools import product

import oracle
from standalone import Session, check
from validate_cell import BRAVAIS, SHAPE
from validate_cell2ibrav import FILES


def mesh(ibrav, dimensions, shift, answer="", filename=""):
    """Supply independent records in the order of the interactive questions."""
    lattice = abs(ibrav)
    fields = [str(ibrav), filename]
    if lattice == 4 or lattice > 5:
        fields.append(str(SHAPE[2]))
    if lattice >= 8:
        fields.append(str(SHAPE[1]))
    if lattice == 5 or 12 <= lattice <= 14:
        fields.append(str(SHAPE[3]))
    if lattice == 14:
        fields.extend(map(str, SHAPE[4:]))
    fields.extend((dimensions, shift, answer))
    return Session(("\n".join(fields) + "\n").encode("ascii"), outputs=(filename or "mesh_k", "info"))


def corpus():
    # The unique-b settings require celldm(5), which the program never
    # reads for those lattices. The free cell has no input vectors.
    cases = [(f"lattice-{i}", mesh(i, "4 4 4", "0 0 0"))
             for i in BRAVAIS if i not in (0, -12, -13)]
    for index, shifts in enumerate(product("01", repeat=3)):
        cases.append((f"anisotropic-{index}", mesh(2, "5 3 2", " ".join(shifts), "Y", "points.dat")))
    for index, answer in enumerate(("t", "T", "y", "1", "f", "N")):
        cases.append((f"folding-{index}", mesh(4, "6 6 3", "1 1 0", answer)))
    cases.extend((
        ("gamma", mesh(1, "3*1", "/")),
        ("mixed-defaults", mesh(3, "2,3,4", "1,,1", "T")),
        ("mesh-limit", Session(b"1\n\n100 20 11\n", exit_code=1, outputs=("mesh_k", "info", "CRASH"))),
    ))
    return cases


def main():
    files = ("src/tools/kpoints.rs", "src/pw/symm_base.rs", "src/lattice.rs", "src/upf/read_ps.rs",
             "src/epw/kfold.rs", *FILES[1:])
    return check(__doc__, __file__, ("PW/tools/kpoints.f90",), files, corpus(),
                 "Bravais meshes, all eight shift combinations, full and folded output and the point limit",
                 linked=True, helpers=("tools/validate_cell.py", "tools/validate_cell2ibrav.py"))


if __name__ == "__main__":
    oracle.cli(main, "Special k points")
