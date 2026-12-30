#!/usr/bin/env python3
"""Check EPW and Wannier90 cells, minimum images and postw90 Fourier derivatives."""
import random
import sys

import oracle as harness
from validate_pw_action import CLOCKS
from validate_smearing import ERROR_DRIVER
from validate_w90_utility import SOURCES as W90_SOURCES
from validate_wannier_projection import check_batch, original_module

ROOT = "external/wannier90/src/"
MODULES = {
    "EPW/src/wigner.f90": ("wigner_seitzkq", "wigner_seitzg", "wigner_seitz_wrap"),
    ROOT + "hamiltonian.F90": ("hamiltonian_wigner_seitz",),
    ROOT + "ws_distance.F90": ("R_wz_sc", "ws_translate_dist", "clean_ws_translate"),
    ROOT + "postw90/postw90_common.F90": ("wigner_seitz", "pw90common_fourier_R_to_k",
                                          "pw90common_fourier_R_to_k_new", "pw90common_fourier_R_to_k_new_second_d"),
}
ROUTINES = tuple(name for group in MODULES.values() for name in group)
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "EPW/src/ep_constants.f90",
           "Modules/cryst_to_car.f90", "Modules/sort.f90", *W90_SOURCES)
RUST = ("tools/wigner_cells_probe.rs", "src/cell/mod.rs", "src/cell/ws.rs",
        "src/epw/wigner.rs", "src/epw/kfold.rs", "src/epw/interpolation.rs",
        "src/w90_postw90_common.rs", "src/w90_hamiltonian.rs", "src/w90_ws_distance.rs",
        "src/w90_utility.rs", "src/w90_operations.rs", "src/w90_matrix.rs", "src/sort.rs",
        "src/constants.rs", "src/precision.rs", "src/fortran/mod.rs", "src/fortran/array.rs",
        "src/blas/rotations.rs", "src/pw/geometry.rs", "src/pw/gk_sort.rs", "src/ph/geometry.rs")
SIZES = dict(epw=900, lengths=128, lattice=198, shifts=25, nearest=24, images=300,
             cartesian=288, separate=32, combined=32, second=104)
TOL = 512*sys.float_info.epsilon

PARAMETERS = """
module cell_base
  use kinds, only: dp
  real(dp) :: at(3,3),bg(3,3)
end module
module w90_parameters
  use w90_constants, only: dp
  implicit none
  integer, parameter :: num_wann=2,mp_grid(3)=[2,2,1],num_kpts=1,ws_search_size(3)=[1,1,1]
  integer, parameter :: iprint=0,timing_level=0
  logical, parameter :: use_ws_distance=.true.
  real(dp), parameter :: ws_distance_tol=1.e-5_dp
  real(dp) :: real_lattice(3,3),recip_lattice(3,3),real_metric(3,3),wannier_centres(3,2),kpt_latt(3,1)
end module
"""
GRID = """
  use w90_constants, only: dp
  implicit none
  logical, parameter :: on_root=.true.
  integer :: nrpts,rpt_origin,irvec(3,75),ndegen(75)
"""
STATE = {
    "wigner": """
  use kinds, only: dp
  implicit none
  integer, parameter :: NSEARCH=3
  real(dp), parameter :: WS_DIST_TOL=1.e-6_dp
""",
    "w90_hamiltonian": GRID,
    "w90_postw90_common": GRID + "  real(dp) :: crvec(3,75)\n",
    "w90_ws_distance": """
  use w90_parameters, only: dp,ws_search_size,ws_distance_tol
  implicit none
  integer, parameter :: ndegenx=8
  logical :: done_ws_distance=.false.
  integer, allocatable :: irdist_ws(:,:,:,:,:),wdist_ndeg(:,:,:)
  real(dp), allocatable :: crdist_ws(:,:,:,:,:)
""",
}

DRIVER = """
program cells
  use iso_fortran_env, only: int64,input_unit,output_unit,iostat_end
  use cell_base, only: at,bg
  use wigner, only: wigner_seitz_wrap,wigner_seitzg
  use w90_constants, only: twopi
  use w90_parameters
  use w90_utility, only: utility_recip_lattice,utility_metric,utility_frac_to_cart
  use w90_hamiltonian, only: hamiltonian_wigner_seitz,hr=>nrpts,ho=>rpt_origin,hvec=>irvec,hdeg=>ndegen
  use w90_postw90_common
  use w90_ws_distance, only: R_wz_sc,ws_translate_dist,clean_ws_translate,irdist_ws,crdist_ws,wdist_ndeg
  implicit none
  integer(int64) :: bits(54)
  real(dp) :: v(54),centres(3,2),tau(3,2),volume,recip_metric(3,3),rout(3,8),lengths(128),lu(80)
  integer :: status,i,hnum,pnum,shifts(3,8),ndeg,points(198),epw(900),nu,ru(3,80),du(80,2,2),n
  integer, allocatable :: rk(:,:),rq(:,:),rg(:,:),dk(:,:,:),dq(:,:,:),dg(:,:,:)
  real(dp), allocatable :: lk(:),lq(:),lg(:)
  complex(dp) :: op(2,2,3),separate(2,2,0:3),combined(2,2,4),value(2,2),first(2,2,3),second(2,2,3,3)
  do
    read(input_unit,'(54(Z16,1X))',iostat=status) bits
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid cell record'
    v=transfer(bits,v)
    at=reshape(v(1:9),[3,3])
    real_lattice=transpose(at)
    call utility_recip_lattice(real_lattice,recip_lattice,volume)
    call utility_metric(real_lattice,recip_lattice,real_metric,recip_metric)
    bg=transpose(recip_lattice)/twopi
    wannier_centres=reshape(v(10:15),[3,2])
    centres=wannier_centres
    tau=reshape(v(16:21),[3,2])
    call wigner_seitz_wrap(2,2,1,2,2,1,rk,rq,rg,dk,dq,dg,lk,lq,lg,centres,2,tau,2)
    call wigner_seitzg(2,2,1,ru,du,lu,nu,centres,tau,2,2,.false.)
    n=size(lk)+size(lq)+size(lg)+nu
    if (n>size(lengths)) error stop 'cell record too short'
    epw=0
    epw(1:4+7*n)=[size(lk),size(lq),size(lg),nu,rk,dk,rq,dq,rg,dg,ru(:,1:nu),du(1:nu,:,:)]
    lengths=0
    lengths(1:n)=[lk,lq,lg,lu(1:nu)]
    deallocate(rk,rq,rg,dk,dq,dg,lk,lq,lg)
    hvec=0
    hdeg=0
    irvec=0
    ndegen=0
    call hamiltonian_wigner_seitz(.true.)
    hnum=hr
    call hamiltonian_wigner_seitz(.false.)
    call wigner_seitz(.true.)
    pnum=nrpts
    call wigner_seitz(.false.)
    if (max(hr,nrpts)>24) error stop 'point record too short'
    points=[hnum,hr,ho,hvec(:,:24),hdeg(:24),pnum,nrpts,rpt_origin,irvec(:,:24),ndegen(:24)]
    call R_wz_sc(v(22:24),v(25:27),ndeg,rout,shifts)
    nrpts=3
    irvec(:,:3)=reshape([0,0,0,1,0,0,-1,1,0],[3,3])
    ndegen(:3)=[1,2,2]
    do i=1,nrpts
      call utility_frac_to_cart(real(irvec(:,i),dp),crvec(:,i),real_lattice)
    enddo
    call ws_translate_dist(nrpts,irvec,.true.)
    op=reshape(transfer(v(31:54),op),shape(op))
    do i=0,3
      call pw90common_fourier_R_to_k(v(28:30),op,separate(:,:,i),i)
    enddo
    call pw90common_fourier_R_to_k_new(v(28:30),op,combined(:,:,1),combined(:,:,2),combined(:,:,3),combined(:,:,4))
    call pw90common_fourier_R_to_k_new_second_d(v(28:30),op,value,first,second)
    write(output_unit,'(*(Z16.16,1X))') transfer(real(epw,dp),bits),transfer(lengths,bits), &
       transfer(real([points,ndeg,shifts],dp),bits),transfer(rout,bits), &
       transfer(real([wdist_ndeg,irdist_ws],dp),bits),transfer(crdist_ws,bits), &
       transfer([separate,combined,value,first,second],bits)
    call clean_ws_translate()
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_w90_utility.py",)))
    parts = [PARAMETERS]
    for path, names in MODULES.items():
        module = path.split("/")[-1].split(".")[0]
        if path.startswith(ROOT):
            module = "w90_" + module
        parts.append(original_module(source, report, path, module, names, STATE[module]))
    return "".join(parts) + DRIVER + CLOCKS + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    lattices = [(1, 0, 0, 0, 1, 0, 0, 0, 1), (1, 0, 0, 0.25, 1, 0, 0, 0.25, 1),
                (2, 0, 0, 0, 1, 0, 0, 0, -0.5)]
    boundary = [(0, 0, 0), (1, 1, 0.5), (1, 0, 0), (3, -1, 0.5), (1+1.e-6, 0, 0), (1+1.e-5, 0, 0)]

    def sample(n):
        return tuple(rng.uniform(-0.5, 0.5) for _ in range(n))

    for i in range(18 + random_cases):
        lattice = lattices[i % len(lattices)]
        if i < 18:
            label = "boundary"
            positions = (0, 0, 0, 0.5, 0.5, 0.25, 0, 0, 0, -0.5, 0, 0.5)
            pair = (*boundary[i // 3], 0, 0, 0)
        else:
            label = "random"
            positions, pair = sample(12), sample(6)
        yield label, tuple(map(harness.float_bits, (*lattice, *positions, *pair, *sample(27))))


def main():
    return check_batch(__doc__, __file__, 0x575343, corpus, RUST, SOURCES, ROUTINES, reference,
                       SIZES, TOL, "EPW sorted and unsorted cells and Wannier90 pair-dependent interpolation",
                       exact=("epw", "lattice", "shifts", "images"),
                       provenance=dict(wannier90_commit=harness.pinned_commits()["external/wannier90"]))


if __name__ == "__main__":
    harness.cli(main, "Wigner-Seitz cells")
