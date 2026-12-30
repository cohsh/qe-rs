#!/usr/bin/env python3
"""Compare create_qlist standard streams and files byte for byte."""
import oracle as harness
from standalone import Session, check


def corpus():
    return [(f"mesh-{i}-{j}-{k}",
             Session(f"{i} {j} {k}\n".encode("ascii"), outputs=("qlist_AB.txt",)))
            for i, j, k in ((1, 1, 1), (2, 2, 2), (3, 1, 5), (6, 4, 3), (7, 5, 9))]


def main():
    return check(__doc__, __file__, ("EPW/ZG/src/local/create_qlist.f90",),
                 ("src/tools/create_qlist.rs", "src/epw/bzgrid.rs", "src/epw/kfold.rs"), corpus(),
                 "Time-reversal pairs and self-inverse points on anisotropic even and odd meshes")


if __name__ == "__main__":
    harness.cli(main, "create_qlist")
