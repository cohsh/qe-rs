#!/usr/bin/env python3
"""Compare CP cell forces, motion, thermostat and atom-centred box phases."""
import random
import sys

import oracle as harness
from standalone import DIAGNOSTICS
from validate_pw_action import FFT
from validate_smearing import selected
from validate_w90_interpolation import LIBS, build
from validate_wannier_projection import check_batch, original_module

CELL = ("pbc", "cell_init_ht", "cell_init_a", "r_to_s1", "r_to_s1b", "r_to_s3", "s_to_r1", "s_to_r1b",
        "s_to_r3", "gethinv", "get_volume", "get_cell_param", "set_h_ainv", "cell_hmove", "cell_steepest",
        "cell_verlet", "cell_force", "cell_move", "cell_gamma", "cell_update_vel", "cell_kinene")
NOSE = ("cell_nose_init", "cell_nosezero", "cell_nosevel", "cell_noseupd", "cell_nose_nrg", "cell_nose_shiftvar")
ROUTINES = (*CELL, *NOSE, "small_box_set", "smallbox_grid_init", "fft_box_allocate",
            "fft_box_deallocate", "fft_box_set", "initbox", "phbox")
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "Modules/io_global.f90", "Modules/recips.f90",
           "Modules/invmat.f90", "CPV/src/smallbox.f90", *DIAGNOSTICS,
           *(f"FFTXlib/src/{name}.f90" for name in FFT[:3]))
FILES = ("tools/cp_cell_probe.rs", "src/cpv/mod.rs", "src/cpv/cell_base.rs", "src/cpv/cell_nose.rs",
         "src/cpv/small_box.rs", "src/cpv/smallbox_grid_dim.rs", "src/cpv/smallbox_lib.rs",
         "src/cpv/fft_smallbox_type.rs", "src/cpv/phasefactor.rs", "src/cell/mod.rs",
         "src/w90_utility.rs", "src/upf/invmat.rs", "src/pw/geometry.rs", "src/pw/nonlocal.rs",
         "src/ph/symmetry.rs", "src/fortran/array.rs", "src/precision.rs", "src/constants.rs",
         "src/lattice.rs", "src/pw/fft_support.rs", "src/lapack/lu.rs", "src/lapack/inverse.rs")
SIZES = dict(cell=53, coordinates=27, force=18, motion=18, velocities=37, thermostat=29,
             box=21, grid=7, indices=30, atoms=9, phases=18)
# Several matrix operations and centered differences in units of 1/dt.
TOL = 2048 * sys.float_info.epsilon
STATE = """
module control_flags
  integer, parameter :: iverbosity=0
  logical :: tnoseh
end module
module fft_types
  type fft_type_descriptor
    integer :: nr1=48,nr2=36,nr3=40,my_i0r2p=0,my_i0r3p=0,my_nr2p=36,my_nr3p=40
  end type
end module
module ions_base
  integer, parameter :: nat=3,nsp=2,ityp(3)=[1,2,1],na(2)=[2,1]
end module
module uspp_param
  type potential
    logical :: tvanp
  end type
  type(potential) :: upf(2)
end module
module mp_global
  integer, parameter :: nproc_bgrp=1,me_bgrp=0,intra_bgrp_comm=0,my_bgrp_id=0,nbgrp=1
end module
module smallbox_gvec
  integer, parameter :: ngb=3,mill_b(3,ngb)=reshape([0,0,0,2,-1,3,-3,1,0],[3,ngb])
end module
"""
GRID = """
module fft_base
  use fft_types, only: fft_type_descriptor
  use fft_smallbox_type, only: fft_box_descriptor
  type(fft_type_descriptor) :: dfftp
  type(fft_box_descriptor) :: dfftb
end module
module cp_interfaces
  use phasefactor, only: phfacs=>phfacs_x
end module
"""
PROGRAM = f"""
program cell_driver
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use cell_base
  use cell_nose
  use small_box
  use fft_base
  use fft_smallbox_type, only: fft_box_allocate,fft_box_deallocate
  use smallbox_grid_dim
  use uspp_param
  implicit none
  integer :: status,irb(3,3),iabox(3),nabox
  integer(i8b) :: bits(70)
  real(dp) :: v(70),result({sum(SIZES.values())}),taub(3,3),tau0(3,3),scaled(3,3),cart(3,3),r(3),t(3)
  real(dp) :: fcell(3,3),direct(3,3),stress(3,3),delt,v0(3,3),cell(3),ang(3)
  real(dp) :: hgamma(3,3),temphh(3,3),ekinh,vstep(3,3),energy
  complex(dp) :: eigrb(3,3)
  type(boxdimensions) :: ht0,htp,htm
  iforceh=reshape([1,0,1,0,1,0,1,1,1],[3,3])
  upf%tvanp=[.true.,.false.]
  do
    read(input_unit,'(70(Z16,1X))',iostat=status) bits
    if(status==iostat_end)exit
    if(status/=0)error stop 'invalid cell record'
    v=transfer(bits,v)
    isotropic=v(1)/=0
    alat=v(4)
    delt=v(5)
    press=v(6)
    wmass=v(7)
    frich=v(8)
    at=reshape(v(11:19),[3,3])
    stress=reshape(v(20:28),[3,3])
    v0=reshape(v(29:37),[3,3])
    tau0=reshape(v(38:46),[3,3])
    call recips(at(:,1),at(:,2),at(:,3),bg(:,1),bg(:,2),bg(:,3))
    call set_h_ainv()
    call cell_init_a(alat,at,ht0)
    omega=ht0%omega
    call get_cell_param(ht0,cell,ang)
    call r_to_s3(tau0,scaled,3,ht0%hinv)
    call s_to_r3(scaled,cart,3,ht0%hmat)
    call r_to_s1(tau0(:,1),t,ht0)
    call s_to_r1(t,r,ht0)
    call r_to_s1b(r,t,ht0%hinv)
    call s_to_r1b(t,r,ht0%hmat)
    call cell_force(fcell,ainv,stress,omega,press,wmass)
    call cell_force(direct,ainv,stress,omega,press)
    call cell_hmove(hold,h,delt,iforceh,fcell)
    call cell_move(hnew,h,hold,delt,iforceh,fcell,frich,v(3)/=0,v0,v0,v(2)/=0)
    call cell_init_ht('T',htm,transpose(hold))
    call cell_init_ht('h',htp,hnew)
    call cell_update_vel(htp,ht0,htm,delt,velh)
    call cell_gamma(hgamma,ainv,h,velh)
    call cell_kinene(ekinh,temphh,velh)
    call cell_nose_init(v(9),v(10))
    call cell_nosezero(vnhh,xnhh0,xnhhm)
    xnhh0=reshape(v(47:55),[3,3])
    xnhhm=reshape(v(56:64),[3,3])
    call cell_noseupd(xnhhp,xnhh0,xnhhm,delt,qnh,temphh,temph,vnhh)
    energy=cell_nose_nrg(qnh,xnhh0,vnhh,temph,iforceh)
    vstep=vnhh
    call cell_nose_shiftvar(xnhhp,xnhh0,xnhhm)
    call cell_nosevel(vnhh,xnhh0,xnhhm,delt)
    call small_box_set(alat,omega,at,v(65),v(66),v(67),.false.)
    call fft_box_allocate(dfftb,0,0,1,0,3)
    dfftb%nr1=int(v(68))
    dfftb%nr2=int(v(69))
    dfftb%nr3=int(v(70))
    call smallbox_grid_init(dfftp,dfftb)
    call initbox(tau0,alat,at,ainv,taub,irb,iabox,nabox)
    call phbox(taub,0,eigrb)
    if(nabox/=2)error stop 'wrong atom selection'
    result=[h,ainv,bg,ht0%m1,ht0%g,omega,get_volume(h),cell,ang,scaled,cart,r,t,pbc(tau0(:,2)), &
      fcell,direct,hold,hnew,velh,htp%gvel,hgamma,temphh,ekinh,qnh,energy,xnhhp,vstep,vnhh, &
      alatb,tpibab,omegab,atb,bgb,real([dfftb%nr1,dfftb%nr2,dfftb%nr3,dfftb%nr1x,dfftb%nr2x,dfftb%nr3x,dfftb%nnr, &
      dfftb%irb,dfftb%imin2,dfftb%imax2,dfftb%np2,dfftb%imin3,dfftb%imax3,dfftb%np3,nabox,iabox(:nabox)],dp), &
      taub,transfer(eigrb,v,18)]
    call fft_box_deallocate(dfftb)
    if(allocated(dfftb%irb))error stop 'box storage retained'
    write(output_unit,'(*(Z16.16,1X))')transfer(result,bits,size(result))
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/standalone.py", "tools/validate_davidson.py", "tools/validate_w90_interpolation.py")))

    def unit(path):
        raw = harness.pinned_blob(source, path)
        report["source_sha256"][path] = harness.sha(raw)
        return raw.decode("utf-8")

    cell = "Modules/cell_base.f90"
    head, marker, _ = unit(cell).partition("  CONTAINS\n")
    if not marker:
        raise ValueError("missing cell interface")
    bodies = selected(source, report, cell, "cell_routines", *CELL)
    parts = [STATE, head, marker, bodies, "end module cell_base", unit("Modules/cell_nose.f90"),
             unit("FFTXlib/src/fft_smallbox_type.f90"), unit("CPV/src/smallbox_grid.f90"),
             original_module(source, report, "CPV/src/phasefactor.f90", "phasefactor", ("phfacs_x",)),
             GRID, unit("CPV/src/smallbox_lib.f90"), PROGRAM]
    return "\n".join(parts)


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(8 + random_cases):
        controls = [i % 2, (i//2) % 2, (i//4) % 2, 5.25, 0.125, 0.0001, 21., 0.015, 300., 2.]
        at = [1., 0., 0., 0.25, 1., 0., 0.125, 0., 1.25]
        data = [rng.uniform(-0.01, 0.01) for _ in range(18)]
        tau = [rng.uniform(-8., 8.) for _ in range(9)]
        state = [rng.uniform(-0.005, 0.005) for _ in range(18)]
        grid = [7, 5, 9] if i % 2 else [5, 6, 8]
        yield str(i % 8), tuple(map(harness.float_bits, controls + at + data + tau + state + [0.25, 0.5, 0.2] + grid))


def main():
    return check_batch(__doc__, __file__, 0x435043, corpus, FILES, SOURCES, ROUTINES, reference, SIZES, TOL,
                       "CP cell dynamics with serial nonprinting augmentation boxes and translated ions",
                       exact=("grid", "indices"), options=("-cpp", "-fcheck=bounds"), build=build,
                       provenance=dict(libraries=LIBS))


if __name__ == "__main__":
    harness.cli(main, "CP cell")
