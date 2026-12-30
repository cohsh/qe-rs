#!/usr/bin/env python3
"""Compare kpoints_band_str_unfold standard streams and files byte for byte."""
import oracle as harness
from standalone import Session, check


def corpus():
    points = b"4\n0 0 0\n0.125 0.75 0\n-0.5 0.375 0\n0.5 0.25 0.375\n"
    return [(f"route-{i}-{mode}", Session(points + path + b"3 2 1\n" + mode.encode("ascii") + b"\n"))
            for i, path in enumerate((b"0\n0.3\n0.7\n1.5\n", b"0.5\n0.125\n0.125\n2\n"))
            for mode in ("0", "1")]


def main():
    return check(__doc__, __file__, ("EPW/ZG/src/local/kpoints_band_str_unfold.f90",),
                 ("src/tools/kpoints_band_str_unfold.rs", ), corpus(),
                 "Anisotropic supercells, path lengths, repeated and reversed knots and both output modes")


if __name__ == "__main__":
    harness.cli(main, "kpoints_band_str_unfold")
