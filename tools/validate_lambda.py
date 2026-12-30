#!/usr/bin/env python3
"""Compare complete lambda, log-frequency, transition temperature and spectral data files."""
import oracle as harness
from standalone import DIAGNOSTICS, Session, check


SOURCES = ("Modules/kind.f90", "Modules/constants.f90", *DIAGNOSTICS,
           "Modules/w0gauss.f90", "PHonon/PH/lambda.f90")
FILES = ("src/ph/lambda.rs", "src/ph/mod.rs", "src/constants.rs", "src/smearing.rs", "src/math.rs",
         "src/upf/read_ps.rs")


def sample(nq, nsig, ngaussq, mu):
    files = []
    lines = [f"5.25 0.125 {ngaussq}", str(nq)]
    for ik in range(nq):
        lines.append(f"{ik*0.25} 0 0 {1+ik}")
    for ik in range(nq):
        name = f"phonons {ik}.dat"
        lines.append(name + " ! q point")
        rows = [f"{ik*0.25} 0 0 {nsig} 3", "1.0D-8 1.0D-7 1.0D-6"]
        for ng in range(nsig):
            rows.extend((f"{'':26}{(ng+1)*0.01:7.3f}{'':12}{0:4d}",
                         f"{'':10}{1.125+ng*0.25:10.6f}{'':32}{0.5:10.6f}"))
            for mode in range(1, 4):
                coupling = 0.25 + ik*0.125 + mode*0.01 + ng*0.005
                rows.append(f"{'':12}{mode:5d}  {coupling:8.4f}{'':9}{mode*1.25:8.2f}")
        files.append((name, ("\n".join(rows)+"\n").encode("ascii")))
    lines.append(str(mu))
    return Session(("\n".join(lines)+"\n").encode("ascii"), tuple(files),
                   outputs=("lambda.dat", "alpha2F.dat"))


def corpus():
    cases = [(f"q{nq}-s{nsig}-g{order}", sample(nq, nsig, order, 0.1 if nq > 1 else 0.))
             for nq, nsig, order in ((1, 1, 0), (2, 2, 0), (3, 3, 1), (1, 11, 0))]
    cases.append(("limit", Session(b"5 0.125 0\n201\n", exit_code=1, outputs=("CRASH",))))
    return cases


def main():
    return check(__doc__, __file__, SOURCES, FILES, corpus(),
                 "Weighted q points, Gaussian and Methfessel-Paxton, format reversion and a serial STOP")


if __name__ == "__main__":
    harness.cli(main, "Electron-phonon coupling")
