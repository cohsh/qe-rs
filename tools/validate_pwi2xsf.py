#!/usr/bin/env python3
"""Compare preprocessed explicit-cell PW and path inputs against the unmodified XSF converter."""
import oracle as harness
from standalone import Session, check
from validate_cell2ibrav import FILES as CELL_FILES, SOURCES as CELL_SOURCES


# The nonzero ibrav branch calls an obsolete latgen interface with extra
# arguments. Keep it outside the measured domain. All cases supply pv.
SOURCES = (*CELL_SOURCES[:-1], "Modules/cryst_to_car.f90", "PW/tools/pwi2xsf.f90")
FILES = ("src/cell/ibrav2cell.rs", "src/cell/pwi2xsf.rs", *CELL_FILES[1:],
         "src/pw/read_namelists_module.rs", "src/pw/geometry.rs", "src/pw/gk_sort.rs",
         "src/upf/utils.rs", "src/fortran/array.rs")


def corpus():
    cases = []
    for cell in ("ALAT","BOHR","ANGSTROM"):
        for position in ("BOHR","ALAT","ANGSTROM","CRYSTAL"):
            text = f"""&system ibrav=0, nat=2, celldm(1)=6.2 /
  CELL_PARAMETERS ({cell})
1 0 0
0.125 1 0
0.25 0.25 1
ATOMIC_POSITIONS {{{position}}}
C   0 0 0
Si  0.5 -0.125 0.3 1 1 1
"""
            cases.append((cell+"-"+position,Session(text.encode("ascii"))))
    for name, count in (("NEB",7),("SMD",4)):
        text = f"""&SYSTEM calculation='{name}', nat=1, a=4.125, num_of_images={count} /
CELL_PARAMETERS ANGSTROM
4 0 0
0 4 0
0 0 4
ATOMIC_POSITIONS ANGSTROM
Na  0 0 0

INTERMEDIATE_IMAGE
ATOMIC_POSITIONS ANGSTROM
Na  1 0 0
LAST_IMAGE
ATOMIC_POSITIONS ANGSTROM
Na  1 3 0
"""
        cases.append((name,Session(text.encode("ascii"))))
    cases.append(("no-atoms",Session(b"&system ibrav=0,nat=0 /\n")))
    return cases


def main():
    return check(__doc__, __file__, SOURCES, FILES, corpus(),
                 "Preprocessed SYSTEM input with explicit CELL_PARAMETERS, one frame and NEB/SMD image sequences",
                 helpers=("tools/validate_cell.py", "tools/validate_cell2ibrav.py"))


if __name__ == "__main__":
    harness.cli(main, "PW to XSF")
