"""Compare PHonon site classes, symmetry rotations and pattern transformations."""
from collections import Counter
from functools import partial
import math
import random
import sys

import oracle as harness
from validate_smearing import selected

SOURCE = "PHonon/PH/find_mode_sym.f90"
SOURCES = ("Modules/kind.f90", "Modules/constants.f90",
           "PHonon/PH/find_equiv_sites.f90", "PHonon/PH/rotate_pattern_add.f90",
           "PHonon/PH/rotate_and_add_dyn.f90", "PHonon/PH/trntnsc.f90",
           *("external/lapack/BLAS/SRC/" + name + ".f" for name in ("zcopy", "lsame", "xerbla", "zgemm")))
RUST = ("src/ph/geometry.rs", "src/precision.rs", "src/constants.rs", "src/cell/mod.rs",
        "src/fortran/mod.rs", "src/blas/access.rs", "src/blas/complex_update.rs",
        "src/blas/complex_dot.rs", "src/blas/complex_matrix.rs", "src/blas/matrix.rs",
        "tools/ph_geometry_probe.rs")
# Two complex matrix products with a reduction dimension of nine, plus
# an optional matrix addition. Keep discrete decisions and transfers exact.
TOL = 128 * sys.float_info.epsilon
HEADER = 17
MATRIX = 2 * 9 * 9
COLUMN = 2 * 9
WIDTH = HEADER + 6 * MATRIX + 3 * COLUMN
EXACT = (set(range(HEADER)) | set(range(HEADER + MATRIX, HEADER + 3 * MATRIX))
         | set(range(HEADER + 5 * MATRIX + COLUMN, HEADER + 5 * MATRIX + 2 * COLUMN)))

# rotate_mod imports cell_base.bg but never references it.
PRELUDE = """module cell_base
  use kinds, only: DP
  implicit none
  real(DP) :: bg(3,3)
end module cell_base
"""
DRIVER = f"""program phonon_geometry
  use kinds, only: DP, i8b
  use iso_fortran_env, only: iostat_end, input_unit, output_unit
  implicit none
  logical, external :: is_linear
  integer, parameter :: nat=3, m=3*nat
  integer :: linear_nat, nsym, iflg, status, irt(48,nat), invs(48), s(3,3,48)
  integer :: has_equivalent(nat), n_diff_sites, n_equiv_atoms(nat), equiv_atoms(nat,nat)
  integer(i8b) :: words({WIDTH})
  real(DP) :: v(543), tau(3,nat), sr(3,3), at(3,3), bg(3,3), xq(3), rtau(3,48,nat)
  complex(DP) :: u(m,m), dyn(m,m), dynwrk(m,m), rmode(m,m), compact(m,m), added(m,m)
  complex(DP) :: phi(3,3,nat,nat), blocks(3,3,nat,nat), cart(3,3,nat,nat), rotated(3,3,nat,nat)
  complex(DP) :: epf(3,1,nat,1), packed(m,1), tensor(3,3)
  do
    read(input_unit, *, iostat=status) linear_nat, nsym, iflg
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid geometry header'
    read(input_unit, '(543(Z16,1X))') words(1:543)
    v = transfer(words(1:543),v)
    tau = reshape(v(1:9),shape(tau))
    sr = reshape(v(10:18),shape(sr))
    at = reshape(v(19:27),shape(at))
    bg = reshape(v(28:36),shape(bg))
    xq = v(37:39)
    rtau = 0.0_DP
    rtau(:,2,:) = reshape(v(40:48),[3,nat])
    irt = 0
    irt(1:3,:) = reshape(nint(v(49:57)),[3,nat])
    invs = 0
    invs(2) = 3
    s = 0
    s(:,:,3) = nint(sr)
    u = reshape(transfer(v(58:219),u),shape(u))
    dyn = reshape(transfer(v(220:381),dyn),shape(dyn))
    dynwrk = reshape(transfer(v(382:543),dynwrk),shape(dynwrk))
    has_equivalent = -1
    n_equiv_atoms = -1
    equiv_atoms = -1
    call find_equiv_sites(nat,nsym,irt,has_equivalent,n_diff_sites,n_equiv_atoms,equiv_atoms)
    words(1:{HEADER}) = transfer(real([merge(1,0,is_linear(linear_nat,tau)),has_equivalent, &
                                      n_diff_sites,n_equiv_atoms,equiv_atoms],DP),words)
    call rotate_mod(u,rmode,sr,irt,rtau,xq,nat,2)
    phi = reshape(dyn,shape(phi))
    call compact_dyn(nat,compact,phi)
    call scompact_dyn(nat,dynwrk,blocks)
    added = dyn
    call rotate_pattern_add(nat,u,added,dynwrk)
    call dyn_pattern_to_cart(nat,u,dyn,cart)
    call epf_pattern_to_cart(nat,u,dyn(:,1:1),epf)
    call compact_epf(nat,packed,reshape(dynwrk(:,1),shape(epf)))
    tensor = reshape(dynwrk(:,1),shape(tensor))
    call trntnsc(tensor,at,bg,iflg)
    rotated = reshape(dynwrk,shape(rotated))
    call rotate_and_add_dyn(phi,rotated,nat,2,s,invs,irt,rtau,xq)
    words({HEADER+1}:) = transfer([rmode,compact,blocks,added,cart,epf,packed,tensor,rotated], words)
    write(output_unit, '({WIDTH}(Z16.16,1X))') words
  end do
end program phonon_geometry
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    # The first three operations contain the identity, an exchange or cycle
    # and its inverse. Unused symmetry slots are deliberately invalid.
    images = [(1, (1, 1, 1, 2, 2, 2, 3, 3, 3)),
              (2, (1, 3, 3, 2, 2, 2, 3, 1, 1)),
              (3, (1, 2, 3, 2, 3, 1, 3, 1, 2))]
    rotations = ((1, 0, 0, 0, 1, 0, 0, 0, 1),
                 (-1, 0, 0, 0, 1, 0, 0, 0, -1),
                 (0, 1, 0, 0, 0, 1, 1, 0, 0))
    at = (1, 1, 0, 0, 1, 0, 0, 0, 2)
    bg = (1, 0, 0, -1, 1, 0, 0, 0, 0.5)
    fixed = [(1, (0, 0, 0)), (2, (0, 0, 0)), (3, (1, 0, 0)), (3, (-1, 0, 0)),
             (3, (1, 0.014, 0)), (3, (1, 0.015, 0)), (3, (0, 0, 1))]
    for i in range(len(fixed) + random_cases):
        if i < len(fixed):
            linear_nat, last = fixed[i]
            tau = (0, 0, 0, 1, 0, 0, *last)
        else:
            linear_nat = 3
            tau = tuple(rng.uniform(-1.0, 1.0) for _ in range(9))
        for which, (nsym, irt) in enumerate(images):
            iflg = (-1, 1, 0)[(i + which) % 3]
            xq = (0.0, 0.0, 0.0) if i == 0 else (0.25, -0.125, 0.0625)
            shifts = [rng.randint(-2, 2) for _ in range(9)]
            matrices = [rng.randint(-16, 16) / 32 for _ in range(3 * MATRIX)]
            # Keep every original sample and add a signed-zero transfer
            # through compact_dyn, scompact_dyn and compact_epf.
            for signed in ((False, True) if i == which == 0 else (False,)):
                if signed:
                    matrices[MATRIX] = matrices[2*MATRIX] = -0.0
                data = (*tau, *rotations[which], *at, *bg, *xq, *shifts, *irt, *matrices)
                yield linear_nat, nsym, iflg, tuple(harness.float_bits(float(x)) for x in data)


def compare(cases, expected, actual):
    failures = exact = 0
    examples = []
    maximum = 0.0
    for index, (ref, got) in enumerate(zip(expected, actual, strict=True)):
        failed = False
        for field, (left, right) in enumerate(zip(ref, got, strict=True)):
            exact += left == right
            if field in EXACT:
                ok = left == right
            else:
                ok, error = harness.finite_match(left, right, TOL)
                if math.isfinite(error):
                    maximum = max(maximum, error)
            if not ok:
                failed = True
                if len(examples) < 8:
                    examples.append(dict(case=index, field=field, reference=f"{left:016x}", rust=f"{right:016x}"))
        failures += failed
    return dict(cases=len(cases), failed_cases=failures, output_values=len(cases)*WIDTH,
                exact_bit_matches=exact, maximum_absolute_error=maximum, failure_examples=examples)


def main():
    parser = harness.comparison_parser(__doc__, seed=0x50484745, random_cases=16)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    cases = list(corpus(args.seed, args.random_cases))
    inputs = "".join(f"{n} {nsym} {iflg}\n" + " ".join(f"{w:016x}" for w in words) + "\n"
                     for n, nsym, iflg, words in cases)
    report = harness.metadata(compiler, env, __file__, RUST)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    driver = PRELUDE + selected(source, report, SOURCE, "mode_lines", "rotate_mod", "is_linear") + DRIVER
    report.update(seed=args.seed, cases=len(cases), comparisons=[], lapack_commit=harness.LAPACK_COMMIT,
                  corpus_sha256=harness.sha(inputs.encode()), oracle_driver_sha256=harness.sha(driver.encode()),
                  symmetry_counts=dict(Counter(nsym for _, nsym, _, _ in cases)),
                  acceptance={"exact": "linear, site classes and storage permutations including gaps",
                              "other": "finite absolute error <= tol * (1 + abs(reference))", "tol": TOL},
                  scope="Serial CPU, three atoms with finite coordinates and complex dynamical matrices")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=SOURCES, driver=driver, cases=cases, inputs=inputs,
                            parse_output=partial(harness.parse_hex_records, width=WIDTH), compare=compare,
                            flags=("-ffree-line-length-none", *harness.FP_FLAGS, *harness.SECTION_FLAGS))
    return harness.finish(args, report, values="output_values")


if __name__ == "__main__":
    harness.cli(main, "PHonon geometry")
