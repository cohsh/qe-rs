#!/usr/bin/env python3
"""Compare memory_pw4gww standard streams and files byte for byte."""
import oracle as harness
from standalone import Session, check


def corpus():
    return [(f"memory-{i}", Session("".join(f"{n}\n" for n in fields).encode("ascii")))
            for i, fields in enumerate(((1, 1, 1, 1, 1), (1024, 11, 5, 3, 7), (4096, 621, 12, 207, 32),
                                        (6000, 8192, 33, 1024, 19), (2048, 3600, 29, 140, 1)))]


def main():
    return check(__doc__, __file__, ("GWW/util/memory_pw4gww.f90",),
                 ("src/tools/memory_pw4gww.rs", ), corpus(),
                 "Default REAL memory estimates with serial and distributed integer partitions")


if __name__ == "__main__":
    harness.cli(main, "memory_pw4gww")
