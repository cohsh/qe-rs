#!/usr/bin/env python3
"""Compare plotproj standard streams and files byte for byte."""
import oracle as harness
from standalone import Session, check


def files(nbnd):
    points = [(0.125, 0., 0.), (0.375, 0.25, 0.), (-0.125, 0.375, 0.25)]
    nks, natomwfc = len(points), 3
    bands = [f"{nbnd} {nks}"]
    for n, point in enumerate(points):
        bands.extend(("", " " * 13 + "".join(f"{x:7.4f}" for x in point), ""))
        for start in range(0, nbnd, 8):
            bands.append("  " + "".join(f"{(b-n)*0.125:9.4f}" for b in range(start, min(start+8, nbnd))))
    proj = ["", f"{1:8d}" * 8, "", "", "", "", f"{natomwfc:8d}{nks:8d}{nbnd:8d}", ""]
    for w in range(natomwfc):
        proj.append(f"orbital {w+1}")
        proj.extend(f"{n+1:8d}{i+1:8d}{(i+n-w)/16:20.10f}" for n in range(nks) for i in range(nbnd))
    return tuple((name, ("\n".join(rows)+"\n").encode("ascii"))
                 for name, rows in (("energies", bands), ("projection", proj)))


def corpus():
    cases = []
    for n in (1, 2, 9, 17):
        for count, ranges in enumerate((b"1\n2 2\n", b"2\n1 2\n2 3\n", b"1\n1 4\n")):
            data = b"\nabsent\nenergies\nprojection\nresult\n0.125\n" + ranges
            cases.append((f"orbitals-{n}-{count}", Session(data, files(n), outputs=("result",))))
    cases.append(("skip", Session(b"energies\nprojection\n\n", files(3))))
    cases.append(("bad-header", Session(files=(("empty", b"0 0\n"),), args=("-inp", "empty"))))
    return cases


def main():
    return check(__doc__, __file__, ("Modules/io_global.f90", "upflib/upf_utils.f90", "Modules/open_close_input_file.f90", "Modules/inpfile.f90", "PP/src/plotproj.f90",),
                 ("src/tools/plotproj.rs", "src/tools/inpfile.rs", "src/tools/open_close_input_file.rs", "src/upf/read_ps.rs", "src/w90_ws_distance.rs", "src/cell/mod.rs"), corpus(),
                 "Scalar projections, inclusive thresholds on orbital indices, repeated bands, paths and interactive prompts")


if __name__ == "__main__":
    harness.cli(main, "plotproj")
