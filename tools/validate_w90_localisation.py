#!/usr/bin/env python3
"""Compare serial localisation with both system and QE-pinned BLAS.

Use --diagnose-providers to additionally link the pinned ZGEMM or ZDOTC
one at a time. The two regular builds are always required. The extra
records compare each replacement with both Rust and the unchanged system
build, using the same input bytes and thresholds throughout.
"""
import cmath
import math
import random
import sys

import oracle as harness
from validate_smearing import selected
from validate_w90_interpolation import LIBS, SOURCES, build
from validate_wannier_projection import check_batch

WANN = "external/wannier90/src/wannierise.F90"
ROUTINES = ("wann_main", "internal_search_direction", "internal_new_u_and_m", "internal_optimal_step",
            "internal_test_convergence", "wann_omega", "wann_domega", "wann_check_unitarity")
FILES = ("tools/w90_localisation_probe.rs", "tools/wannier_input.rs", "src/w90_wannierise.rs", "src/w90_operations.rs",
         "src/w90_postw90_common.rs", "src/w90_matrix.rs", "src/precision.rs", "src/pw/nonlocal.rs",
         "src/fortran/array.rs", "src/fortran/mod.rs", "src/cell/mod.rs", "src/blas/complex_dot.rs",
         "src/blas/rotations.rs", "src/blas/complex_matrix.rs", "src/lapack/hermitian.rs",
         "src/lapack/reduction_q.rs", "src/lapack/orthogonal.rs")
SIZES = dict(termination=2, spreads=3, centres=6, individual=2, gauge=24, overlaps=144)
# Several products and small Hermitian eigenproblems per iteration.
# Compare the final gauge directly since input overlaps fix the initial gauge.
TOL = 16384 * sys.float_info.epsilon
PARAMETERS = """
module w90_parameters
  use w90_constants, only: dp
  implicit none
  integer, parameter :: num_wann=2,num_kpts=3,nntot=6,iprint=1,num_print_cycles=1,num_dump_cycles=1000
  integer, parameter :: num_guide_cycles=1,num_no_guide_iter=0,timing_level=0,num_proj=2,conv_noise_num=0,optimisation=1,slwf_num=2
  integer :: nnlist(num_kpts,nntot),num_iter,num_cg_steps,conv_window
  real(dp) :: wb(nntot),wbtot,omega_invariant,omega_total,omega_tilde,fixed_step,trial_step,conv_tol
  real(dp) :: bk(3,nntot,num_kpts),wannier_centres(3,num_wann),wannier_spreads(num_wann)
  real(dp) :: proj_site(3,num_proj),real_lattice(3,3),ccentres_cart(num_wann,3),kpt_latt(3,num_kpts)
  real(dp), parameter :: lenconfac=1._dp,conv_noise_amp=0._dp,slwf_lambda=0._dp
  complex(dp) :: u_matrix(num_wann,num_wann,num_kpts),m_matrix(num_wann,num_wann,nntot,num_kpts)
  character(*), parameter :: length_unit='ang'
  logical :: lfixstep
  logical, parameter :: precond=.false.,guiding_centres=.false.,spinors=.false.,write_xyz=.false.
  logical, parameter :: write_proj=.false.,have_disentangled=.false.,write_vdw_data=.false.,write_r2mn=.false.
  logical, parameter :: write_hr_diag=.false.,selective_loc=.false.,slwf_constrain=.false.,lsitesymmetry=.false.
contains
  subroutine param_write_chkpt(level)
    character(*) :: level
    error stop 'unexpected checkpoint'
  end subroutine
end module

module w90_sitesym
  use w90_constants, only: dp
  integer :: ik2ir(3),ir2ik(3)
contains
  subroutine sitesym_symmetrize_gradient(mode,g)
    integer :: mode
    complex(dp) :: g(:,:,:)
    error stop 'unexpected constrained gradient'
  end subroutine
  subroutine sitesym_symmetrize_rotation(g)
    complex(dp) :: g(:,:,:)
    error stop 'unexpected constrained rotation'
  end subroutine
end module

module w90_hamiltonian
  use w90_constants, only: dp
  integer :: rpt_origin,irvec(3,1),nrpts,ndegen(1)
  complex(dp) :: ham_r(2,2,1)
contains
  subroutine hamiltonian_setup()
    error stop 'unexpected preconditioning'
  end subroutine
  subroutine hamiltonian_get_hr()
    error stop 'unexpected Hamiltonian'
  end subroutine
end module
"""
DRIVER = """
program localisation
  use iso_fortran_env, only: int64,input_unit,output_unit,iostat_end
  use w90_parameters
  use w90_io, only: stdout
  use w90_comms, only: comms_setup_vars
  use w90_wannierise, only: wann_main
  implicit none
  integer(int64) :: bits(150)
  real(dp) :: v(150)
  integer :: status,k,j,cycles,done
  character(256) :: line
  call comms_setup_vars()
  wb=0.5_dp
  wbtot=sum(wb)
  bk=0
  do k=1,3
    nnlist(k,:)=[mod(k,3)+1,mod(k+1,3)+1,k,k,k,k]
    do j=1,3
      bk(j,2*j-1,k)=1
      bk(j,2*j,k)=-1
    enddo
  enddo
  do
    read(input_unit,'(150(Z16,1X))',iostat=status) bits
    if(status==iostat_end)exit
    if(status/=0)error stop 'invalid localisation input'
    v=transfer(bits,v)
    lfixstep=v(1)/=0
    fixed_step=v(2)
    trial_step=v(2)
    num_iter=int(v(3))
    num_cg_steps=int(v(4))
    conv_window=int(v(5))
    conv_tol=v(6)
    u_matrix=0
    u_matrix(1,1,:)=1
    u_matrix(2,2,:)=1
    m_matrix=reshape(cmplx(v(7:149:2),v(8:150:2),kind=dp),shape(m_matrix))
    open(newunit=stdout,status='scratch',action='readwrite')
    call wann_main()
    rewind(stdout)
    cycles=0
    done=0
    do
      read(stdout,'(a)',iostat=status)line
      if(status==iostat_end)exit
      if(status/=0)error stop 'iteration report unavailable'
      if(index(line,'Cycle:')>0)cycles=cycles+1
      if(index(line,'Wannierisation convergence criteria satisfied')>0)done=1
    enddo
    close(stdout)
    write(output_unit,'(*(Z16.16,1X))') transfer([real(cycles,dp),real(done,dp),omega_total,omega_invariant,omega_tilde, &
      wannier_centres,wannier_spreads],bits), transfer([u_matrix,m_matrix],bits)
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/validate_w90_interpolation.py", "tools/validate_davidson.py", "tools/validate_w90_utility.py")))
    text = harness.pinned_blob(source, WANN).decode("utf-8")
    # Keep the original module declarations and all contained functions
    # of wann_main together, including convergence and line-search branches.
    end = "  end subroutine wann_main\n"
    head, marker, _ = text.partition(end)
    if not marker:
        raise ValueError("incomplete localisation driver")
    report["wann_main_lines"] = [1, head.count("\n")+1]
    helpers = selected(source, report, WANN, "localisation_lines", "wann_omega", "wann_domega",
                       "wann_spread_copy", "wann_check_unitarity")
    disabled = ("wann_main_gamma", "wann_calc_projection", "wann_write_xyz",
                "wann_write_vdw_data", "wann_svd_omega_i", "wann_write_r2mn")
    guards = "".join(f"subroutine {name}()\n error stop 'unexpected {name}'\nend subroutine\n"
                     for name in disabled)
    guards += """subroutine wann_phases(c,s,r,i)
      complex(dp) :: c(:,:,:)
      real(dp) :: s(:,:,:),r(:,:)
      integer :: i
      error stop 'unexpected guiding centres'
    end subroutine
"""
    return PARAMETERS + head + marker + helpers + guards + "end module w90_wannierise\n" + DRIVER


def overlaps(angles, phases):
    # A ring of three k points. Positive links connect rotated bases
    # through diagonal contractions. Negative links are their adjoints.
    def link(k, target, axis):
        c, s = math.cos(angles[k]), math.sin(angles[k])
        d, t = math.cos(angles[target]), math.sin(angles[target])
        a = 0.94 * cmath.exp(1j * phases[axis])
        b = 0.76 * cmath.exp(1j * phases[axis+3])
        return (c*a*d + s*b*t, -s*a*d + c*b*t, -c*a*t + s*b*d, s*a*t + c*b*d)
    for k in range(3):
        for axis in range(3):
            shift = int(axis == 0)
            yield from link(k, (k+shift) % 3, axis)
            a, b, c, d = link((k-shift) % 3, k, axis)
            yield from (a.conjugate(), c.conjugate(), b.conjugate(), d.conjugate())


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(10 + random_cases):
        angles = [rng.uniform(-0.35, 0.35) for _ in range(3)]
        phases = [rng.uniform(-0.5, 0.5) for _ in range(6)]
        fixed = int(i % 3 != 2)
        steps = (0, 1, 2, 4, 6)[i % 5] if fixed else 2
        if i == 1:
            angles = [0.0] * 3
            steps = 7
        values = [fixed, 0.35, steps, i % 3, 3, 1.e-11]
        for z in overlaps(angles, phases):
            values.extend((z.real, z.imag))
        yield "fixed" if fixed else "parabolic", tuple(map(harness.float_bits, values))


BLAS = {name: f"external/lapack/BLAS/SRC/{name}.f" for name in
        ("zgemm", "zdotc", "zhemv", "zher2", "zaxpy", "zdscal", "zswap", "dscal", "zscal", "dznrm2")}
REQUIRED = {"pinned_blas": tuple(BLAS.values())}
DIAGNOSTICS = {f"only_{name}": (BLAS[name],) for name in ("zgemm", "zdotc")}


def coverage(report):
    """Require complete system and pinned rows even when one provider fails."""
    variants = report.get("reference_variants", {})
    if variants.keys() not in (REQUIRED.keys(), REQUIRED.keys() | DIAGNOSTICS.keys()):
        return False
    flags = ("-O0", "-O3")
    pairs = [(profile, flag) for profile in ("debug", "release") for flag in flags]
    expected = {key: n * report["cases"] for key, n in SIZES.items()}
    for label, item in variants.items():
        paths = REQUIRED.get(label) or DIAGNOSTICS[label]
        rows = item["comparisons"]
        observed = [(r["rust_profile"], r["fortran_flags"][0]) for r in rows]
        vs = item["versus_default"]
        if (tuple(item["added_sources"]) != paths or item["required"] != (label in REQUIRED)
                or not all(report["source_sha256"].get(p) for p in paths)
                or not harness.core.case_coverage(pairs, observed)["complete"]
                or not harness.core.case_coverage(flags, vs)["complete"]
                or any(r["stage_values"] != expected or r["cases"] != report["cases"]
                       or r["output_values"] != sum(expected.values()) for r in (*rows, *vs.values()))
                or item["passed"] != all(r["failed_cases"] == 0 for r in rows)
                or (item["required"] and not item["passed"] and report["passed"])):
            return False
    return True


def main():
    sources = (*SOURCES, "external/wannier90/src/comms.F90")
    return check_batch(__doc__, __file__, 0x4C4F4341, corpus, FILES, sources, ROUTINES, reference, SIZES, TOL,
                       "Serial isolated two-band localisation with fixed and parabolic steps",
                       exact=("termination",), options=("-cpp",), build=build,
                       required_references=REQUIRED, diagnostics=DIAGNOSTICS,
                       provenance=dict(wannier90_commit=harness.pinned_commits()["external/wannier90"],
                                       libraries=LIBS))


if __name__ == "__main__":
    harness.cli(main, "Wannier localisation")
