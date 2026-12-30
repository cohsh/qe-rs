#!/usr/bin/env python3
"""Compare the complete projected DOS summation program, including its command-line diagnostics."""
import oracle as harness
from standalone import Session, check


SOURCES = ("PP/src/sumpdos.f90",)
FILES = ("src/sumpdos.rs", "src/upf/read_ps.rs")


def spectrum(nspin, nk, scale):
    rows = []
    header = "ldos(E) pdos(E)" if nspin == 1 else "ldosup(E) ldosdw(E)"
    rows.append("# " + ("ik " if nk > 1 else "") + "E (eV) " + header)
    for k in range(1, nk+1):
        if k > 1:
            rows.append("")
        for i, value in enumerate((0., 1., 0.000007, 2.718281828, -0.5, 1.e8)):
            spin = " ".join(str(scale * (k + s) * value) for s in range(nspin))
            rows.append((f"{k} " if nk > 1 else "") + f"{i-3.125} {spin} 1.0")
    return ("\n".join(rows)+"\n").encode("ascii")


def corpus():
    cases = []
    for spin in (1, 2):
        for nk in (1, 3):
            prefix = f"{spin}spin-{nk}k-"
            data = tuple((name, spectrum(spin, nk, scale)) for name, scale in
                         (("a.dat", 1.), ("b.dat", -0.75), ("c.dat", 0.125)))
            cases.append((prefix+"direct", Session(files=data, args=("a.dat", "b.dat", "c.dat"))))
            cases.append((prefix+"fermi", Session(files=data, args=("-Ef", "1.25D0", "a.dat"))))
            files = (*data, ("files", b"b.dat\n\n'a.dat'\n"))
            cases.append((prefix+"list", Session(files=files, args=("-f", "files", "-ef", "-0.125"))))
    cases.extend([
        ("help", Session(args=("-h",))),
        ("no-files", Session()),
        ("mixed", Session(args=("-f", "files", "a.dat"))),
        ("missing-file", Session(args=("missing.dat",))),
        ("empty-list", Session(args=("-f", "empty"), files=(("empty", b"\n"),))),
        ("bad-header", Session(args=("a.dat",), files=(("a.dat", b"# E (eV) unknown fields\n"),))),
        ("missing-list-name", Session(args=("-f",))),
        ("bad-shift", Session(args=("-EF", "wrong", "a.dat"))),
    ])
    return cases


def main():
    return check(__doc__, __file__, SOURCES, FILES, corpus(),
                 "Binary32 PDOS, spin and k blocks, Fermi shifts, file lists and errors",
                 flags=(*harness.FORTRAN_FLAGS, "-fcheck=bounds"))


if __name__ == "__main__":
    harness.cli(main, "Projected DOS sum")
