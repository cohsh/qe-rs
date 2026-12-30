#!/usr/bin/env python3
"""Run both complete fqha programs from standard input and compare their output files."""

import oracle as harness
import standalone


SOURCE = "PHonon/PH/fqha.f90"
FILES = ("src/ph/fqha.rs", "src/ph/mod.rs", "src/upf/read_ps.rs", "src/upf/xml.rs", "src/blas/vector.rs")


def corpus():
    regular = b"0 0\n25 0.0125\n50 0.025\n75 0.03\n100 0.0525\n"
    limit = b"".join(f"{i} 0.0003\n".encode("ascii") for i in range(10000))
    return [
        ("default",regular,b"\n0\n150\n300\n600\n-1\n"),
        ("named",regular,b"free energy.dat\n25.0\n1.5d2\n300\n"),
        ("blank-name",regular,b"   \n-0.0\n300\n/\n-2\n"),
        ("single",b"1.25 0.125\n",b"out.dat\n0\n50\n-1\n"),
        ("last-spacing",b"2*0.0\n10 0.01\n25 0.125\n27 0.5\n",b"out.dat\n0\n100\n-1\n"),
        ("clipped",b"-1.0 0.25\n-0.125 0.125\n25.0 0.5\n",b"\n0\n273.15\n-1\n"),
        ("split-records",b"0\n\n1.0\n1.5,0.25\n3.0 0.125 9\n",b"out.dat\n\n0\n200\n-1\n"),
        ("bad-grid",b"0 1\n-1.25 1\n",b""),
        ("bad-row",b"0 0\n25 invalid\n",b""),
        ("bad-temperature",regular,b"free.dat\n300\nbad\n"),
        ("no-temperature",regular,b"out.dat\n-1\n"),
        ("exact-limit",limit,b"\n0\n-1\n"),
        ("over-limit",limit+b"10000 0.5\n",b"out.dat\n0\n-1\n"),
    ]


def session(case):
    _, dos, answers = case
    filename = "phonon dos.dat"
    outputs = ()
    if answers:
        outputs = (answers.split(b"\n", 1)[0].strip().decode("ascii") or "fqha.out",)
    return standalone.Session(filename.encode("ascii")+b"\n"+answers, ((filename, dos),), outputs=outputs)


def compare(cases, expected, actual):
    result = standalone.compare(cases, expected, actual)
    result["free_energy_rows"] = result.pop("output_rows")
    if not result["free_energy_rows"] or not result["output_files"]:
        raise RuntimeError("missing reference free-energy files")
    return result


def main():
    return standalone.check(__doc__, __file__, [SOURCE], FILES, corpus(),
                            "Unmodified fqha program with regular DOS files and scripted temperatures",
                            session=session, contract=compare, flags=(*harness.FORTRAN_FLAGS, "-fcheck=bounds"),
                            old_digest=True)


if __name__ == "__main__":
    harness.cli(main, "Phonon free energies")
