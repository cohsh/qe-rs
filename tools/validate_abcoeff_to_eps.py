#!/usr/bin/env python3
"""Compare abcoeff_to_eps standard streams and files byte for byte."""
import oracle as harness
from standalone import Session, check


def corpus():
    outputs = tuple(f"lanczos.eps{part}{axis}.dat" for axis in "xyz" for part in (1, 2))
    cases = []
    for steps, used in ((2, 2), (4, 3), (12, 12), (20, 16)):
        text = f"{steps}\n{used}\n0.0\n8.5\n0.18\n42\n270.25\n4\n2\n0.125\n"
        rows = ["0.375 0.8125 1.0625"]
        for first in (0.125, 0.25):
            for i in range(3):
                for j in range(steps - 1):
                    rows.append(f"{i + 1} {j + 1} {first + (i * 2 + j) / 64}")
        files = (("ab_coeff.dat", ("\n".join(rows)+"\n").encode("ascii")),)
        cases.append((f"steps-{steps}-{used}", Session(text.encode("ascii"), files, outputs=outputs)))
    return cases


def main():
    return check(__doc__, __file__, ("GWW/util/abcoeff_to_eps.f90",),
                 ("src/tools/abcoeff_to_eps.rs", "src/precision.rs", "src/upf/xml.rs"), corpus(),
                 "Lanczos spectra in all Cartesian directions with complete and truncated recursions")


if __name__ == "__main__":
    harness.cli(main, "abcoeff_to_eps")
