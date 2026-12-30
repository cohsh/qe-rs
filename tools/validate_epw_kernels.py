#!/usr/bin/env python3
"""Compare EPW frequency sums, Coulomb kernels, fractional translations and Bloch overlaps."""
import random
import sys

import oracle as harness
from validate_smearing import ERROR_DRIVER
from validate_w90_interpolation import LIBS, build
from validate_wannier_projection import check_batch, original_module


UNITS = {
    "supercond": ("gen_freqgrid_raxis", "gamma_acont", "crit_temp_solver"),
    "supercond_iso": ("kernel_iso_iaxis", "lambdar_iso", "kernel_iso_analytic_cont",
                      "lambdai_iso", "kernel_raxis"),
    "longrange": ("find_min_qG", "find_gmin", "kernel_2d", "compute_umn_f"),
    "utilities/low_lvl": ("find_minimum", "create_interval", "fractrasl"),
}
ROUTINES = tuple(proc for group in UNITS.values() for proc in group)
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "Modules/io_global.f90",
           "Modules/cryst_to_car.f90", "Modules/w0gauss.f90", "EPW/src/ep_constants.f90")
FILES = ("tools/epw_kernels_probe.rs", "src/epw/mod.rs", "src/epw/interpolation.rs",
         "src/epw/supercond.rs", "src/epw/supercond_iso.rs", "src/epw/longrange.rs",
         "src/epw/low_lvl.rs", "src/epw/wannier2bloch.rs", "src/constants.rs", "src/math.rs",
         "src/smearing.rs", "src/precision.rs", "src/cell/mod.rs", "src/cell/ws.rs",
         "src/ph/geometry.rs", "src/ph/symmetry.rs", "src/w90_matrix.rs", "src/blas/complex_matrix.rs",
         "src/fortran/mod.rs", "src/fortran/array.rs")
SIZES = dict(grid=5, matsubara=8, continuation=10, kernels=100, gamma=50, eigen=1, iterations=1,
             images=6, cutoff=1, layer=4, overlap=8, shifted=32, intervals=9)
# The complex propagators and power iteration use positive widths and
# a well separated dominant eigenvalue. The iteration count is exact.
TOL = 1024 * sys.float_info.epsilon
STATE = """
module input
  use kinds,only:dp
  integer,parameter :: nqstep=6,nsiter=100
  character(len=*),parameter :: tc_linear_solver='power'
  real(dp),parameter :: conv_thr_iaxis=1.0e-10_dp
  real(dp) :: muc
end module
module supercond_common
  use kinds,only:dp
  integer,parameter :: nsw=5,nsiw(1)=[4],wsn(4)=[0,1,2,3]
  real(dp) :: dwsph,a2f_tmp(6),wsph(6),wsi(4),deltai(4),bewph(6),fdwp(5)
  real(dp),allocatable :: ws(:),keri(:),dsumi(:),zsumi(:)
end module
module global_var
  use kinds,only:dp
  real(dp) :: gtemp(1),thickn_2d,epsi_2d,tz_ref,alph
  integer,parameter :: ngxxf=4
end module
module cell_base
  use kinds,only:dp
  real(dp) :: at(3,3),alat,bg(3,3)
end module
module wvfct
  integer,parameter :: npwx=4
end module
module noncollin_module
  logical :: noncolin
  integer :: npol
end module
"""
LONG = """
  use kinds,only:dp
  implicit none
  integer :: igmin(3)
  real(dp) :: qqcut
"""
PROGRAM = f"""
program kernels
  use kinds,only:dp,i8b
  use iso_fortran_env,only:input_unit,output_unit,iostat_end
  use supercond
  use supercond_iso
  use supercond_common
  use low_lvl
  use global_var
  use input
  use cell_base
  use longrange
  use noncollin_module
  implicit none
  integer :: i,j,p,status,ig(3),niter,grid(9),iv(4),ip(4),pos,n
  integer(i8b) :: bits(101)
  real(dp) :: v(101),result({sum(SIZES.values())}),gammas(50),eigen,q(3),a(3,3)
  complex(dp) :: pairs(50),layer(2),bmatf(2,2),kk(2,2),kq(2,2),eigv1(4),eig0v,evc(16)
  at=reshape([1._dp,0._dp,0._dp,0.25_dp,1._dp,0._dp,0._dp,0._dp,2._dp],[3,3])
  bg=transpose(at)
  bg(2,1)=-0.25_dp
  bg(3,3)=0.5_dp
  alat=4._dp
  grid=[1,3,4,6,18,90,170,191,210]
  do
    read(input_unit,'(101(Z16,1X))',iostat=status)bits
    if(status==iostat_end)exit
    if(status/=0)error stop 'invalid EPW kernel input'
    v=transfer(bits,v)
    dwsph=v(1)
    gtemp=v(2)
    muc=v(3)
    thickn_2d=v(4)
    epsi_2d=v(5)
    tz_ref=v(6)
    alph=v(7)
    q=v(8:10)
    a2f_tmp=v(11:16)
    wsi=v(17:20)
    deltai=v(21:24)
    bewph=v(25:30)
    fdwp=v(31:35)
    a=reshape(v(36:44),[3,3])
    kk=reshape(transfer(v(45:52),evc,4),[2,2])
    kq=reshape(transfer(v(53:60),evc,4),[2,2])
    evc=transfer(v(61:92),evc)
    eigv1=transfer(v(93:100),eigv1)
    eig0v=cmplx(0.5_dp,0.125_dp,kind=dp)
    npol=int(v(101))
    noncolin=npol==2
    do i=1,nqstep
      wsph(i)=real(i,dp)*dwsph
    enddo
    call gen_freqgrid_raxis()
    call kernel_iso_iaxis(1)
    call kernel_iso_analytic_cont(1)
    p=1
    do i=1,nsw
      do j=1,nsw
        call kernel_raxis(i,j,pairs(p),pairs(p+1))
        call gamma_acont(ws(i),ws(j),gtemp(1),gammas(p),gammas(p+1))
        p=p+2
      enddo
    enddo
    call crit_temp_solver(3,a,eigen,niter)
    call find_min_qG(q,ig)
    call find_gmin(q)
    call kernel_2d(q,v(20),layer(1),layer(2))
    call compute_umn_f(2,kk,kq,bmatf)
    call fractrasl(2,3,[3,2,4],evc,eigv1,eig0v)
    pos=find_minimum(a2f_tmp,6)
    n=7+npol
    call create_interval(n,grid,4,iv,ip)
    result=[ws,keri,dsumi,zsumi,transfer(pairs,v,100),gammas,eigen,real(niter,dp),real([ig,igmin],dp),qqcut, &
            transfer([layer,bmatf,evc],v,44),real([pos,iv,ip],dp)]
    deallocate(ws,keri,dsumi,zsumi)
    write(output_unit,'(*(Z16.16,1X))')transfer(result,bits,size(result))
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/validate_davidson.py", "tools/validate_w90_interpolation.py")))
    parts = [STATE]
    for unit, routines in UNITS.items():
        name = unit.split("/")[-1]
        state = LONG if name == "longrange" else "  implicit none\n"
        parts.append(original_module(source, report, f"EPW/src/{unit}.f90", name, routines, state))
    return "".join(parts) + PROGRAM + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(12 + random_cases):
        dwsph = (0.025, 0.0625, 0.125)[i % 3]
        q = [rng.uniform(-1., 1.) for _ in range(3)] if i % 4 else [0., 0., 0.25]
        if i == 1:
            q = [0.5, 0., 1.25]
        inputs = [dwsph, 0.075, 0.1, 1.25, 1. + 0.25*(i % 7), 0.125, 0.9, *q]
        inputs.extend(rng.uniform(0.01, 0.5) for _ in range(6))
        inputs.extend((0.125, 0.375, 0.625, 0.875))
        inputs.extend(rng.uniform(0.01, 0.125) for _ in range(4))
        inputs.extend(rng.random() for _ in range(11))
        inputs.extend((1. + rng.uniform(0., 0.025), 0.125, 0.25, 0.125, 0.0625, 0., 0.25, 0., 0.25))
        inputs.extend(rng.uniform(-1., 1.) for _ in range(56))
        inputs.append(i % 2 + 1)
        yield str(i % 4), tuple(map(harness.float_bits, inputs))


def main():
    return check_batch(__doc__, __file__, 0x4550574B, corpus, FILES, SOURCES, ROUTINES, reference, SIZES, TOL,
                       "Isotropic Eliashberg kernels, power iteration and planar Coulomb coupling",
                       exact=("iterations", "images", "intervals"), options=("-fcheck=bounds",), build=build,
                       provenance=dict(libraries=LIBS))


if __name__ == "__main__":
    harness.cli(main, "EPW kernels")
