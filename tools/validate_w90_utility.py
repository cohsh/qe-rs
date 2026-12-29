#!/usr/bin/env python3
"""Compare Cartesian, fractional and home-cell vectors with pinned Wannier90."""
import math
import random

import oracle as harness

SOURCES = tuple("external/wannier90/src/" + name + ".F90" for name in ("constants", "io", "utility"))
DRIVER = """program home_cell
  use iso_fortran_env, only: int64, input_unit, output_unit, iostat_end
  use w90_constants, only: dp
  use w90_utility, only: utility_cart_to_frac, utility_frac_to_cart, utility_translate_home
  implicit none
  integer :: status
  integer(int64) :: bits(21)
  real(dp) :: values(21), real_lat(3,3), recip_lat(3,3), vec(3), cart(3), frac(3)
  do
    read(input_unit, '(21(Z16,1X))', iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid record'
    values = transfer(bits, values)
    real_lat = transpose(reshape(values(1:9), [3,3]))
    recip_lat = transpose(reshape(values(10:18), [3,3]))
    vec = values(19:21)
    call utility_cart_to_frac(vec, frac, recip_lat)
    call utility_frac_to_cart(frac, cart, real_lat)
    call utility_translate_home(vec, real_lat, recip_lat)
    write(output_unit, '(9(Z16.16,1X))') transfer([frac, cart, vec], bits, 9)
  end do
end program home_cell
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    identity = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    cells = [("cubic", identity, identity),
             ("skew-left", (1, 2, 0, 0, 1, 0, 0, 0, -2), (1, 0, 0, -2, 1, 0, 0, 0, -0.5))]
    for label, lattice, dual in cells:
        vectors = [(0, -0.0, 1), (-1, 1, 2), (-0.75, 2.25, 0.5),
                   (math.nextafter(1, 0), 1, math.nextafter(1, 2))]
        vectors.extend(tuple(rng.uniform(-16, 16) for _ in range(3)) for _ in range(random_cases))
        for i, vec in enumerate(vectors):
            values = (*lattice, *(math.tau * a for a in dual), *vec)
            yield f"{label}-{i}", label, tuple(map(harness.float_bits, values))


def main():
    parser = harness.comparison_parser(__doc__, seed=0x573930, random_cases=128)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    cases = list(corpus(args.seed, args.random_cases))
    files = ("src/w90_utility.rs", "src/cell/mod.rs", "src/constants.rs", "src/fortran/mod.rs",
             "tools/w90_utility_probe.rs")
    report = harness.metadata(compiler, env, __file__, files)
    report.update(wannier90_commit=harness.pinned_commits()["external/wannier90"],
                  acceptance="Exact binary64 words for three vectors, including signed zeros",
                  scope="Serial coordinate conversion and translation for finite representable shifts")
    return harness.vector_batch(args, source, compiler, env, report, name="w90-utility-probe",
                                sources=SOURCES, driver=DRIVER, cases=cases, nan_policy="bitwise",
                                flags=("-ffree-line-length-none", *harness.FP_FLAGS, *harness.SECTION_FLAGS))


if __name__ == "__main__":
    harness.cli(main, "Wannier90 coordinates")
