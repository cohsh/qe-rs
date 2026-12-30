#!/usr/bin/env python3
"""Compare unmodified ibrav2cell for indexed SYSTEM input and Cartesian rotations."""
import oracle as harness
from standalone import Session, check
from validate_cell import BRAVAIS, SHAPE
from validate_cell2ibrav import FILES, SOURCES


def namelist(ibrav, celldm, angle):
    lines = [f"&system ibrav={ibrav},"]
    for name, values in (("celldm", celldm), ("angle", angle)):
        lines.extend(f"{name}({i})={x}," for i, x in enumerate(values, 1))
    return ("\n".join(lines)+"\n/\n").encode("ascii")


def corpus():
    data = [(f"lattice-{i}", Session(namelist(i, SHAPE, (0,0,0)))) for i in BRAVAIS if i]
    data.extend((f"rotation-{j}", Session(namelist(1, SHAPE, angles))) for j, angles in enumerate(
        ((0,0,90),(90,0,0),(0,-90,0),(18,-53,7),(32,21,-64))))
    data.append(("negative-scale", Session(namelist(1, (-1, *SHAPE[1:]), (0,0,0)),
                                            exit_code=1, outputs=("CRASH",))))
    return data


def main():
    files = ("src/cell/ibrav2cell.rs", "src/pw/read_namelists_module.rs", *FILES[1:])
    return check(__doc__, __file__, (*SOURCES[:-1], "PW/tools/ibrav2cell.f90"), files, corpus(),
                 "Explicit indexed SYSTEM entries with three defined angles and ibrav different from zero",
                 helpers=("tools/validate_cell.py", "tools/validate_cell2ibrav.py"))


if __name__ == "__main__":
    harness.cli(main, "Primitive cell generation")
