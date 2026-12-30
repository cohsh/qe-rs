#!/usr/bin/env python3
"""Compare a Wannier90 localisation followed by serial EPW rotation-file I/O and Fourier sums."""
import random

import oracle as harness
import validate_w90_localisation as wann
from validate_pw_action import CLOCKS
from validate_smearing import ERROR_DRIVER, POOL_SOURCES
from validate_wannier_projection import check_batch, original_module


UNITS = {
    "utilities/parallelism": ("fkbounds",),
    "utilities/kfold": ("backtoBZ", "createkmap2"),
    "pw2wan": ("write_filukk",),
    "io/io": ("loadumat",),
    "bloch2wannier": ("hambloch2wan", "dmebloch2wan"),
}
ROUTINES = ("wann_main", *(name for group in UNITS.values() for name in group))
SOURCES = (*wann.SOURCES, "external/wannier90/src/comms.F90", "Modules/kind.f90", "Modules/constants.f90",
           "Modules/io_global.f90", *POOL_SOURCES, "Modules/cryst_to_car.f90", "EPW/src/ep_constants.f90")
FILES = (*wann.FILES[1:], "tools/epw_bridge_probe.rs", "src/epw/kfold.rs", "src/epw/io.rs", "src/epw/pw2wan.rs",
         "src/epw/interpolation.rs", "src/epw/bloch2wannier.rs", "src/w90_get_oper.rs", "src/ph/geometry.rs",
         "src/ph/symmetry.rs", "src/constants.rs", "src/fortran/format.rs", "src/fortran/stream.rs",
         "src/fortran/list_read.rs", "src/fortran/formatted_write.rs", "src/upf/xml.rs")
SIZES = dict(labels=4, combined=72, masks=22, centres=6, transfer=12,
             hamiltonian=24, dipole=72, restored=9)
STATE = """
module cell_base
  use kinds,only:dp
  real(dp) :: at(3,3),bg(3,3)
  real(dp),parameter :: alat=4.5_dp
end module
module input
  use kinds,only:dp
  integer,parameter :: nkc1=3,nkc2=1,nkc3=1
  integer :: kmap(3)
  real(dp) :: xk_all(3,3)
  character(4) :: lsda
  character(*),parameter :: filukk='rotations.dat'
end module
module io_var
  integer,parameter :: iunukk=43,iudecayH=44,iudecayP=45
end module
module wvfct
  integer,parameter :: nbnd=4
end module
module pwcom
  use wvfct,only:nbnd
end module
module global_var
  use kinds,only:dp
  integer,parameter :: nkpts=3,nbndep=3,ibndkept(3)=[1,3,4]
  integer :: nbndskip
  real(dp) :: xkq(3,3)
end module
module wann_common
  use w90_parameters,only: u_mat=>u_matrix, wann_centers=>wannier_centres, n_wannier=>num_wann, iknum=>num_kpts
  use kinds,only:dp
  integer,parameter :: num_bands=3
  logical :: lwindow(3,3),excluded_band(4)
  complex(dp) :: u_mat_opt(3,2,3)
end module
module mp_global
  integer,parameter :: my_pool_id=0,npool=1,inter_pool_comm=0
end module
module mp_world
  integer,parameter :: world_comm=0,mpime=0
end module
"""
USES = """
  use pw2wan, only:write_filukk
  use io, only:loadumat
  use input, only:lsda,xk_all,kmap
  use global_var,only:nbndskip,xkq
  use wann_common,only:u_mat_opt,lwindow,excluded_band
  use bloch2wannier,only:hambloch2wan,dmebloch2wan
  use cell_base,only:at,bg
"""
DECLARATIONS = """
  real(dp) :: xxq(3),et(4,3),wslen(3)
  integer :: irvec(3,3),i
  complex(dp) :: cu(3,2,3),cuq(3,2,3),chw(2,2,3),dmec(3,3,3,3),cdmew(3,2,2,3)
  real(dp) :: centers(3,2)
  logical :: lwin(3,3),lwinq(3,3),exband(4)
  at=reshape([1,0,0,0,1,0,0,0,1],[3,3])
  bg=at
  irvec=reshape([0,0,0,1,0,0,-1,0,0],[3,3])
  wslen=[0,1,1]
  excluded_band=[.false.,.true.,.false.,.false.]
  lwindow=.true.
  lwindow(1,2)=.false.
  lwindow(3,3)=.false.
  u_mat_opt=0
  u_mat_opt(1,1,:)=1
  u_mat_opt(2,2,:)=1
  u_mat_opt(1,1,1)=0.8_dp
  u_mat_opt(3,1,1)=(0._dp,0.6_dp)
  et=reshape([(real(i,dp)/16-0.25_dp,i=1,12)],[4,3])
  dmec=reshape([(cmplx(real(mod(i,9),dp)/32,real(mod(i,5),dp)/64,kind=dp),i=1,81)],shape(dmec))
"""
OBSERVE = """
    nbndskip=1
    lsda=merge('up  ','none',v(4)>0)
    xxq=[(v(4)-1._dp)/3,0._dp,0._dp]
    xk_all=0
    xk_all(1,:)=[2._dp/3,0._dp,1._dp/3]
    call write_filukk()
    call loadumat(3,2,3,3,xxq,cu,cuq,lwin,lwinq,exband,centers)
    call hambloch2wan(4,2,3,3,et,xk_all,cu,lwin,exband,3,irvec,wslen,chw)
    call dmebloch2wan(4,2,3,3,dmec,xk_all,cu,3,irvec,wslen,lwin,exband,cdmew)
    write(output_unit,'(*(Z16.16,1X))')transfer(real([nbndskip,kmap],dp),bits), transfer([cu,cuq],bits), &
      transfer([merge(1._dp,0._dp,[lwin,lwinq,exband]),centers,xxq,xkq],bits), &
      transfer([chw,cdmew],bits), transfer(xk_all,bits)
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_w90_localisation.py",)))
    # Share the same three-point Wannier90 fixture and its unmodified
    # minimisation. Only the caller's additional EPW data and outputs vary.
    base = wann.reference(source, report)
    if not base.endswith(wann.DRIVER):
        raise ValueError("unexpected Wannier90 fixture")
    parts = [base.removesuffix(wann.DRIVER), STATE]
    for name, routines in UNITS.items():
        parts.append(original_module(source, report, f"EPW/src/{name}.f90", name.split("/")[-1], routines))
    setup, end, _ = wann.DRIVER.partition("    close(stdout)\n")
    if not end:
        raise ValueError("missing localisation step")
    setup = setup.replace("  implicit none", USES + "  implicit none", 1)
    setup = setup.replace("  call comms_setup_vars()", DECLARATIONS + "  call comms_setup_vars()", 1)
    return "\n".join(parts) + setup + end + OBSERVE + CLOCKS + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(9 + random_cases):
        angles = [rng.uniform(-0.25, 0.25) for _ in range(3)]
        phases = [rng.uniform(-0.4, 0.4) for _ in range(6)]
        # Use two fixed CG steps. The separate localisation comparison
        # also covers the parabolic step and convergence criterion.
        row = [1., 0.3, 2., i % 3, 3., 1.e-11]
        for z in wann.overlaps(angles, phases):
            row.extend((z.real, z.imag))
        yield f"shift-{i % 3 - 1}", tuple(map(harness.float_bits, row))


def main():
    return check_batch(__doc__, __file__, 0x45505742, corpus, FILES, SOURCES, ROUTINES, reference,
                       SIZES, wann.TOL, "Serial nearest-neighbour overlaps to EPW Hamiltonian and dipoles",
                       exact=("labels", "masks", "transfer", "restored"), options=("-cpp", "-std=legacy"),
                       build=wann.build, provenance=dict(wannier90_commit=harness.pinned_commits()["external/wannier90"],
                                                        libraries=wann.LIBS))


if __name__ == "__main__":
    harness.cli(main, "EPW bridge")
