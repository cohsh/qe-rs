#!/usr/bin/env python3
"""Compare lattice geometry and coordinate transformations with pinned Wannier90."""
import math
import random

import oracle as harness

SOURCES = tuple("external/wannier90/src/" + name + ".F90" for name in ("constants", "io", "utility"))
WIDTH = harness.VECTOR_WIDTHS["w90_utility"]
DRIVER = f"""program home_cell
  use iso_fortran_env, only: int64, input_unit, output_unit, iostat_end
  use w90_constants, only: dp
  use w90_utility, only: utility_cart_to_frac, utility_frac_to_cart, utility_translate_home, &
                         utility_det3, utility_recip_lattice, utility_metric
  implicit none
  integer :: status
  integer(int64) :: bits(21)
  real(dp) :: values(21), real_lat(3,3), recip_lat(3,3), vec(3), cart(3), frac(3)
  real(dp) :: det, volume, computed(3,3), real_metric(3,3), recip_metric(3,3)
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
    det = utility_det3(real_lat)
    call utility_recip_lattice(real_lat, computed, volume)
    call utility_metric(real_lat, computed, real_metric, recip_metric)
    write(output_unit, '({WIDTH}(Z16.16,1X))') transfer([frac, cart, vec, det, volume, transpose(computed), &
                                                   transpose(real_metric), transpose(recip_metric)], bits, {WIDTH})
  end do
end program home_cell
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    identity = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    cells = [("cubic", identity, identity),
             ("skew-left", (1, 2, 0, 0, 1, 0, 0, 0, -2), (1, 0, 0, -2, 1, 0, 0, 0, -0.5))]
    def case(label, i, lattice, dual, vec):
        values = (*lattice, *(math.tau * a for a in dual), *vec)
        return f"{label}-{i}", label, tuple(map(harness.float_bits, values))

    for label, lattice, dual in cells:
        vectors = [(0, -0.0, 1), (-1, 1, 2), (-0.75, 2.25, 0.5),
                   (math.nextafter(1, 0), 1, math.nextafter(1, 2))]
        vectors.extend(tuple(rng.uniform(-16, 16) for _ in range(3)) for _ in range(random_cases))
        for i, vec in enumerate(vectors):
            yield case(label, i, lattice, dual, vec)

    # A unimodular cell and its known dual. Independent row scales exercise
    # cancellation in the first-row expansion and both signs of the volume.
    lattice = (1, 2, 3, 0, 1, 4, 5, 6, 0)
    dual = (-24, 20, -5, 18, -15, 4, 5, -4, 1)
    vec = (0.25, -0.5, 0.0)
    yield case("oblique", 0, lattice, dual, vec)
    yield case("cutoff", 0, (*identity[:-1], 1e-5), (*identity[:-1], 1e5), vec)
    for i in range(random_cases):
        scales = [rng.uniform(0.1, 2) for _ in range(3)]
        if i % 2:
            scales[2] = -scales[2]
        direct = tuple(a * scales[j // 3] for j, a in enumerate(lattice))
        reciprocal = tuple(a / scales[j // 3] for j, a in enumerate(dual))
        yield case("scaled", i, direct, reciprocal, vec)


def check_utility(description, validator, seed, random_cases, generate, driver, files, acceptance, scope,
                  *, lapack=(), diagnose_vectorization=False):
    parser = harness.comparison_parser(description, seed=seed, random_cases=random_cases)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    common = ("src/w90_utility.rs", "src/cell/mod.rs", "src/constants.rs", "src/fortran/mod.rs")
    report = harness.metadata(compiler, env, validator, (*common, *files))
    if validator != __file__:
        report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_w90_utility.py",)))
    report.update(wannier90_commit=harness.pinned_commits()["external/wannier90"],
                  acceptance=acceptance, scope=scope)
    sources = SOURCES
    if lapack:
        report.update(lapack_commit=harness.LAPACK_COMMIT)
        sources += tuple("external/lapack/" + path for path in lapack)
    return harness.vector_batch(args, source, compiler, env, report, validator=validator, sources=sources,
                                driver=driver, cases=list(generate(args.seed, args.random_cases)),
                                diagnose_vectorization=diagnose_vectorization,
                                flags=("-ffree-line-length-none", *harness.FP_FLAGS, *harness.SECTION_FLAGS))


def main():
    return check_utility(__doc__, __file__, 0x573930, 128, corpus, DRIVER, ("tools/w90_utility_probe.rs",),
                         "Exact binary64 words for coordinates, determinant, volume, dual and metrics, including signed zeros",
                         "Serial lattice geometry and coordinate conversion for finite representable shifts")


if __name__ == "__main__":
    harness.cli(main, "Wannier90 coordinates")
