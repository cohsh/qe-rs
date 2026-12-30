#!/usr/bin/env python3
"""Compare EPW guiding orbitals and spinors with PP symmetry stars."""
from collections import Counter
from functools import partial
import random
import sys

import oracle as harness
from validate_pw_action import compare_stages
from validate_smearing import ERROR_DRIVER, selected


MODULES = {
    "EPW/src/utilities/low_lvl.f90": ("s", "px", "py", "p_z", "dz2", "dxz", "dyz", "dx2my2", "dxy",
                                     "fz3", "fxz2", "fyz2", "fzx2my2", "fxyz", "fxx2m3y2", "fy3x2my2"),
    "EPW/src/pw2wan.f90": ("set_u_matrix", "ylm_wannier", "orient_gf_spinor"),
    "PP/src/fouriermod.f90": ("applyOp", "star_function", "sqrt_rho"),
}
ROUTINES = tuple(name for group in MODULES.values() for name in group)
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "EPW/src/ep_constants.f90")
RUST = ("src/epw/mod.rs", "src/epw/low_lvl.rs", "src/epw/pw2wan.rs", "src/fouriermod.rs",
        "src/ph/geometry.rs", "src/precision.rs", "src/cell/mod.rs", "src/constants.rs",
        "src/fortran/mod.rs", "src/fortran/array.rs", "tools/wannier_projection_probe.rs")
SIZES = dict(axes=9, orbitals=36, spinor=16, rotation=3, star=2, roughness=1)
TOL = 512*sys.float_info.epsilon

STATE = """
module wvfct
  integer, parameter :: npwx=4
end module
module wann_common
  use kinds, only: dp
  use wvfct, only: npwx
  integer, parameter :: n_proj=1
  complex(dp) :: gf(npwx,n_proj),gf_spinor(2*npwx,n_proj)
  real(dp) :: spin_qaxis(3,n_proj)
  integer :: spin_eig(n_proj)
end module
"""
FOURIER = """
  use kinds, only: dp
  use iso_fortran_env, only: stdout=>output_unit
  implicit none
  real(dp), parameter :: eps=0.000010d0,zero=0.0d0,one=1.0d0,two=2.0d0,four=4.0d0,pi=four*atan(one)
  integer, parameter :: RoughN=3
  real(dp), parameter :: RoughC(3)=[1.0_dp,0.5_dp,0.125_dp]
"""
DRIVER = """
program projections
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use wann_common
  use pw2wan
  use fouriermod, only: applyOp,star_function,sqrt_rho
  implicit none
  integer :: status,l,mr,i
  integer(i8b) :: bits(27)
  real(dp) :: v(27),u(3,3),r(3,1),ylm(36),op(3,3,3),rot(3),rho
  complex(dp) :: star
  do
    read(input_unit,'(27(Z16,1X))',iostat=status) bits
    if(status==iostat_end) exit
    if(status/=0) error stop 'invalid projection record'
    v=transfer(bits,v)
    call set_u_matrix(v(1:3),v(4:6),u)
    r(:,1)=v(7:9)
    i=0
    do l=-5,3
      do mr=1,merge(2*l+1,1-l,l>=0)
        i=i+1
        call ylm_wannier(ylm(i),l,mr,r,1)
      enddo
    enddo
    spin_qaxis(:,1)=v(16:18)
    spin_eig(1)=int(v(19))
    gf(:,1)=transfer(v(20:27),gf)
    call orient_gf_spinor(3)
    op(:,:,1)=u
    op(:,:,2)=-u
    op(:,:,3)=u
    call applyOp(1,u,v(13:15),rot)
    star=star_function(0,v(10:12),v(13:15),3,op)
    rho=sqrt_rho(v(13:15))
    write(output_unit,'(*(Z16.16,1X))') transfer([u,ylm],bits),transfer(gf_spinor,bits), &
        transfer([rot,real(star,dp),aimag(star),rho],bits)
  enddo
end program

subroutine MatPrt(label,m,n,a)
  use kinds, only: dp
  implicit none
  character(*) :: label
  integer :: m,n
  real(dp) :: a(m,n)
  error stop 'invalid operation in symmetry star'
end subroutine
"""


def original_module(source, report, path, module, names, state="  implicit none\n"):
    routines = selected(source, report, path, module + "_lines", *names)
    return f"module {module}\n{state}contains\n{routines}end module {module}\n"


def reference(source, report):
    parts = [STATE]
    for path, names in MODULES.items():
        module = path.split("/")[-1].split(".")[0]
        state = FOURIER if module == "fouriermod" else "  implicit none\n"
        parts.append(original_module(source, report, path, module, names, state))
    return "".join(parts) + DRIVER + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    axes = [(1., 0., 0., 0., 0., 2.), (0., -2., 0., 3., 0., 0.), (1., 1., 0., 0., 0., 2.)]
    directions = [(1., 0., 0.), (-1., 0.5, -1.), (0., -0., 1.), (1e-8, 1., 0.), (-1e-8, -1., 0.)]
    spin = [(0., 0., 1.), (0., 0., -1.), (0., 1., 0.), (0.6, 0., 0.8), (0., 0.8, -0.6)]
    for i in range(30 + random_cases):
        def vector():
            return tuple(rng.uniform(-1., 1.) for _ in range(3))
        r = directions[i % len(directions)] if i < 30 else vector()
        vec = (0., 0., 0.) if i % 7 == 0 else vector()
        values = (*axes[i % 3], *r, *vector(), *vec, *spin[i % len(spin)], (-1)**i,
                  *(rng.uniform(-1., 1.) for _ in range(8)))
        yield "axis" if i < 30 else "random", tuple(map(harness.float_bits, values))


def check_batch(description, file, seed, generate, files, sources, routines, reference, sizes,
                tolerance, scope, *, exact=(), padded=(), layout=(0, 0), build=harness.compile_program,
                provenance=None, options=(), required_references=None, diagnostics=None):
    """Run fixed-width operator batches with an independent original and named output sections."""
    parser = harness.comparison_parser(description, seed=seed, random_cases=96)
    if diagnostics:
        parser.add_argument("--diagnose-providers", action="store_true",
                            help="also compare each optional numerical provider separately")
    args, source, compiler, env = harness.prepare(parser, serial=True)
    required = dict(required_references or {})
    variants = dict(required)
    if diagnostics and args.diagnose_providers:
        if required.keys() & diagnostics.keys():
            raise ValueError("diagnostic label conflicts with a required reference")
        variants.update(diagnostics)
    report = harness.metadata(compiler, env, file, files)
    helpers = ["tools/validate_smearing.py", "tools/validate_pw_action.py"]
    if file != __file__:
        helpers.append("tools/validate_wannier_projection.py")
    report["comparison_tools_sha256"].update(harness.source_hashes(helpers))
    cases = list(generate(args.seed, args.random_cases))
    inputs = "".join(" ".join(f"{v:016x}" for v in row) + "\n" for _, row in cases)
    driver = reference(source, report)
    report.update(seed=args.seed, cases=len(cases), comparisons=[], routines=routines,
                  case_categories=dict(Counter(group for group, _ in cases)), scope=scope,
                  corpus_sha256=harness.sha(inputs.encode()), oracle_driver_sha256=harness.sha(driver.encode()),
                  acceptance=dict(scaled=tolerance, exact=list(exact), exact_padding=list(padded)), **(provenance or {}))
    compare = partial(compare_stages, tol=tolerance, exact_stages=exact, padded=padded,
                      layout_for=lambda case, ref, got: (sizes, ref, got, *layout))
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(file),
                            sources=sources, driver=driver, cases=cases, inputs=inputs, build=build,
                            parse_output=partial(harness.parse_hex_records, width=sum(sizes.values())),
                            compare=compare, flags=(*options, "-ffree-line-length-none", *harness.FP_FLAGS, *harness.SECTION_FLAGS),
                            reference_variants=variants)
    for label, variant in report.get("reference_variants", {}).items():
        rows = variant["comparisons"]
        variant["required"] = label in required
        variant["passed"] = (len(rows) == 2 * len(args.profiles)
                             and all(row["cases"] == len(cases) and row["failed_cases"] == 0 for row in rows))
    passed = all(report["reference_variants"][label]["passed"] for label in required)
    return harness.finish(args, report, values="output_values", diagnostics=passed)


def main():
    return check_batch(__doc__, __file__, 0x50524F4A, corpus, RUST, SOURCES, ROUTINES, reference,
                       SIZES, TOL, "EPW guiding orbitals and nonprinting PP symmetry stars",
                       padded=("spinor",), layout=(3, 4))


if __name__ == "__main__":
    harness.cli(main, "Wannier projections")
