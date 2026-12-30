#!/usr/bin/env python3
"""Compare CP ionic motion, temperatures, thermostat chains, Berry forces and NEB image transfer."""
import random
import sys

import oracle as harness
from validate_smearing import ERROR_DRIVER, selected
from validate_wannier_projection import check_batch, original_module

BASE = ("ions_vel", "ions_cofmass", "randpos", "ions_kinene", "ions_temp", "ions_thermal_stress",
        "randvel", "ions_vrescal", "ions_reference_positions", "ions_displacement", "ions_cofmsub",
        "compute_eextfor")
NOSE = ("set_atmnhp", "ions_nosevel", "ions_noseupd", "ions_nose_nrg", "ions_nose_shiftvar")
NEB = ("engine_to_path_alat", "engine_to_path_nat", "engine_to_path_tot_charge", "engine_to_path_pos")
ROUTINES = (*BASE, *NOSE, "set_velocities", "ions_hmove", "ions_move", "g_mes", "enberry",
            "berryion", "cofcharge", "noforce", "bforceion", "allocate_path_input_ions",
            "deallocate_path_input_ions", *NEB)
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "Modules/io_global.f90", "Modules/random_numbers.f90",
           "Modules/cryst_to_car.f90", "CPV/src/ions_positions.f90", "NEB/src/path_input_parameters_module.f90")
FILES = ("tools/cp_ions_probe.rs", "src/constants.rs", "src/precision.rs", "src/fortran/array.rs",
         "src/pw/geometry.rs", "src/pw/nonlocal.rs", "src/pw/random_numbers.rs", "src/ph/geometry.rs",
         "src/ph/symmetry.rs", "src/cell/mod.rs", "src/w90_ws_distance.rs", "src/w90_matrix.rs",
         "src/neb/engine.rs", "src/neb/path_input_parameters_module.rs",
         *(f"src/cpv/{name}.rs" for name in
           ("cell_base", "cell_nose", "ions_base", "ions_positions", "ions_nose", "berryion")))
SIZES = dict(initial=27, dynamics=27, drift=26, energy=24, assignment=5, thermal=34, random=28,
             phase=6, forces=27, images=25)
# Kinetic and stress reductions, seeded Gaussian motion and complex phases.
TOL = 512 * sys.float_info.epsilon
STATE = """
module input_parameters
  integer, parameter :: nat=3
end module
module klist
  use kinds, only:dp
  real(dp) :: tot_charge
end module
module path_io_units_module
  integer, parameter :: iunpath=91
end module
module uspp
  integer, parameter :: nkb=5,ofsbeta(3)=[0,2,3]
end module
module uspp_param
  type potential
    logical :: tvanp
  end type
  type(potential) :: upf(2)
  integer, parameter :: nh(2)=[2,1],nhm=2
end module
module electrons_base
  integer, parameter :: nbsp=2,nbspx=2,nspin=1,nbspx_bgrp=2
end module
module mp_global
  integer, parameter :: nbgrp=1
end module
"""
ION_STATE = """
  use kinds,only: dp
  implicit none
  integer,parameter :: nat=3,nsp=2,nax=3,ityp(3)=[1,2,1],na(2)=[2,1]
  real(dp),parameter :: amass(2)=[2._dp,5._dp],zv(2)=[2._dp,3._dp]
  real(dp) :: tau(3,nat),taui(3,nat),cdmi(3),extfor(3,nat)
"""
CELL_STATE = """
  use kinds,only: dp
  implicit none
  real(dp) :: at(3,3),bg(3,3),alat
  interface r_to_s
    module procedure r_to_s1b
  end interface
"""
DRIVER = f"""
program ions_driver
  use kinds,only: dp,i8b
  use iso_fortran_env,only: input_unit,output_unit,iostat_end
  use io_global,only: stdout
  use random_numbers, only:randy
  use ions_base
  use ions_nose
  use ions_positions,only: ions_hmove,ions_move,set_velocities
  use cell_base
  use uspp_param
  use klist
  use path_input_parameters_module,only: pnat=>nat,palat=>alat,pos,typ,charges=>tot_charge,minimum_image, &
      input_images,allocate_path_input_ions,deallocate_path_input_ions
  implicit none
  integer :: status,i,ipol,mode,nhgrp(2),atm(3),dim,beg,flags(3,3),nhpend
  integer(i8b) :: bits(175)
  real(dp) :: result({sum(SIZES.values())}),v(175),delt,vels(3,3),velsm(3,3),fion(3,3),hgamma(3,3),initial(3,3),ainv(3,3)
  real(dp) :: previous(3,3),vstart(3,3),half(3,3),tausp(3,3),velsp(3,3),fionm(3,3),velocity(3,3),dis(2),shifted(3,3)
  real(dp) :: ekinp,tempp,temps(2),ekinpr,kin(3),stress(3,3),nstress(3,3),ext,com(3)
  real(dp) :: x0(6),xm(6),xp(6),vn(6),vstep(6),qnp(6),kbt,gk(3),en,randomized(3,3),taum(3,3),scaled(3,3),draw
  real(dp) :: ef,cdz(3),enbi,gmes,berry,forces(3,3,3),bec0(5,2),becdr(5,2,3)
  complex(dp) :: qmatinv(2,2),gqq(2,2,3,2),detq
  real(dp),external :: g_mes,enberry
  logical :: tfor
  open(newunit=stdout,status='scratch')
  flags=reshape([1,0,1,0,1,1,1,1,1],shape(flags))
  at=reshape([1._dp,0._dp,0._dp,0.25_dp,1._dp,0._dp,0._dp,0._dp,1._dp],[3,3])
  bg=transpose(at)
  bg(2,1)=-0.25_dp
  ainv=transpose(bg)
  alat=5.25_dp
  upf%tvanp=[.true.,.false.]
  do
    read(input_unit,'(175(Z16,1X))',iostat=status)bits
    if(status==iostat_end)exit
    if(status/=0)error stop 'invalid ion input'
    v=transfer(bits,v)
    mode=int(v(1))
    nhpend=int(v(2))
    nhgrp=[int(v(3)),5]
    ipol=int(v(4))
    tfor=v(5)>0
    delt=v(7)
    ef=v(8)
    initial=reshape(v(9:17),[3,3])
    vels=reshape(v(18:26),[3,3])
    fion=reshape(v(27:35),[3,3])
    velsm=reshape(v(36:44),[3,3])
    hgamma=reshape(v(45:53),[3,3])
    x0=v(54:59)
    xm=v(60:65)
    vn=v(66:71)
    qnp=v(72:77)
    qmatinv=reshape(transfer(v(78:85),[detq],4),[2,2])
    bec0=reshape(v(86:95),[5,2])
    becdr=reshape(v(96:125),[5,2,3])
    gqq=reshape(transfer(v(126:173),[detq],24),shape(gqq))
    detq=transfer(v(174:175),detq)
    call set_atmnhp(nhgrp,atm,dim,beg)
    if(dim>3)error stop 'thermostat count'
    vstart=initial
    call set_velocities(previous,vstart,vels,flags,nat,delt)
    call ions_hmove(half,previous,flags,amass,fion,ainv,delt,ityp,nat)
    fionm=-41
    call ions_move(tausp,vstart,previous,flags,amass,fion,ainv,delt,ityp,nat,0.02_dp,hgamma,vels, &
        mode==1,mode==2,fionm,vn,velsp,velsm,2,3,atm)
    if(mode==1)velsp=-17
    call ions_vel(velocity,tausp,previous,delt)
    call ions_reference_positions(initial)
    call ions_displacement(dis,tausp,nsp,nat,ityp)
    call ions_cofmass(tausp,amass,nat,ityp,com)
    shifted=tausp
    call ions_cofmsub(shifted,flags,nat,com,cdmi)
    call ions_kinene(ekinp,vels,nat,ityp,at,amass)
    call ions_temp(tempp,temps,ekinpr,vels,nsp,na,nat,ityp,at,amass,6,3,atm,kin)
    stress=hgamma
    call ions_thermal_stress(stress,nstress,amass,9._dp,at,vels,nat,ityp)
    extfor=fion
    ext=compute_eextfor(tausp)
    kbt=0.125_dp
    gk=[0.25_dp,0.125_dp,0.375_dp]
    call ions_noseupd(xp,x0,xm,delt,qnp,kin,gk,vn,kbt,2,3,beg,nhpend)
    vstep=vn
    en=ions_nose_nrg(x0,vn,qnp,gk,kbt,2,3)
    call ions_nose_shiftvar(xp,x0,xm)
    call ions_nosevel(vn,x0,xm,delt,2,3)
    draw=randy(int(v(6)))
    randomized=initial
    call randpos(randomized,nat,ityp,[.true.,.false.],[0.5_dp,0.25_dp],ainv,flags)
    call randvel(300._dp,initial,taum,nat,ityp,flags,amass,delt)
    scaled=tausp
    call ions_vrescal(tfor,300._dp,tempp,scaled,initial,taum,nat,ityp,fion,flags,amass,delt)
    call cofcharge(initial,cdz)
    gmes=g_mes(ipol,at,alat)
    berry=enberry(detq,ipol)
    call berryion(initial,fion,tfor,ipol,ef,enbi)
    forces(:,:,1)=fion
    call bforceion(fion,tfor,ipol,qmatinv,bec0,becdr,gqq,ef)
    forces(:,:,2)=fion
    call noforce(fion,ipol)
    forces(:,:,3)=fion
    input_images=2
    minimum_image=.true.
    call engine_to_path_nat()
    call engine_to_path_alat()
    call allocate_path_input_ions(2)
    do i=1,input_images
      tot_charge=v(i+8)
      tau=merge(initial,tausp,i==1)
      call engine_to_path_tot_charge(i)
      call engine_to_path_pos(i)
    enddo
    result=[previous,vstart,half,tausp,velsp,fionm,dis,velocity,com,shifted,cdmi,ekinp,tempp,temps,ekinpr,stress,nstress,ext, &
       real([atm,dim,beg],dp),xp,vstep,en,x0,xm,vn,kin,draw,randomized,taum,scaled,cdz,gmes,berry,enbi,forces, &
       real(pnat,dp),palat,charges,pos,real(typ,dp)]
    call deallocate_path_input_ions()
    if(allocated(pos).or.allocated(charges).or.allocated(typ))error stop 'retained path input'
    write(output_unit,'(*(Z16.16,1X))') transfer(result,bits,size(result))
  enddo
  close(stdout)
end program
"""


def reference(source, report):
    parts = [STATE, original_module(source, report, "Modules/cell_base.f90", "cell_base", ("r_to_s1b",), CELL_STATE),
             original_module(source, report, "Modules/ions_base.f90", "ions_base", BASE, ION_STATE),
             original_module(source, report, "Modules/ions_nose.f90", "ions_nose", NOSE, "  use kinds, only:dp\n  implicit none\n"),
             selected(source, report, "CPV/src/dforceb.f90", "berry", "g_mes", "enberry")]
    for path in ["CPV/src/berryion.f90", "CPV/src/bforceion.f90", *(f"NEB/src/{name}.f90" for name in NEB)]:
        raw = harness.pinned_blob(source, path)
        report["source_sha256"][path] = harness.sha(raw)
        parts.append(raw.decode("utf-8"))
    return "\n".join(parts) + DRIVER + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(18 + random_cases):
        controls = (i % 3, (i//3) % 2, (-1, 0, 2)[(i//6) % 3], i % 3 + 1, i % 2, 83+i, 0.1, 0.01)
        data = [rng.uniform(-0.25, 0.25) for _ in range(167)]
        data[63:69] = [rng.uniform(0.5, 1.5) for _ in range(6)]
        yield str(controls[:3]), tuple(map(harness.float_bits, (*controls, *data)))


def main():
    return check_batch(__doc__, __file__, 0x49504D, corpus, FILES, SOURCES, ROUTINES, reference, SIZES, TOL,
                       "Repeated constrained CP ion steps, Berry electric field and path transfer",
                       exact=("assignment",), options=("-cpp", "-fcheck=bounds"))


if __name__ == "__main__":
    harness.cli(main, "Ionic dynamics")
