#!/usr/bin/env python3
"""Compare CP mass preconditioning, wave moves, electronic temperature and structure factors."""
import random
import sys

import oracle as harness
from validate_pw_action import CLOCKS
from validate_smearing import ERROR_DRIVER
from validate_wannier_projection import check_batch, original_module


SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "CPV/src/entropy.f90")
UNITS = {
    "cp_emass": ("emass_precond",),
    "wave_base": ("wave_steepest", "wave_verlet", "wave_speed2"),
    "electrons_nose": ("electrons_nose_init", "electrons_nose_nrg", "electrons_nose_shiftvar",
                       "electrons_nosevel", "electrons_noseupd"),
    "phasefactor": ("phfacs_x", "strucf_x"),
}
ROUTINES = ("entropy", "entropy_s", *(name for group in UNITS.values() for name in group))
FILES = ("tools/cp_dynamics_probe.rs", "src/constants.rs", "src/precision.rs", "src/pw/nonlocal.rs",
         "src/w90_matrix.rs", "src/fortran/mod.rs", "src/cpv/cell_nose.rs",
         *(f"src/cpv/{name}.rs" for name in ("mod", "entropy", "cp_electronic_mass", "wave_base",
                                             "electrons_nose", "phasefactor")))
SIZES = dict(entropy=2, mass=5, steepest=10, verlet=10, speed=1, thermostat=15,
             phases=126, products=36, structure=24)
# Roundoff in complex recurrences, trigonometry and logarithms on the selected finite input domain.
TOL = 128*sys.float_info.epsilon
STATE = """
module control_flags
  integer,parameter :: iverbosity=0
end module
module ions_base
  integer,parameter :: nat=3,nsp=2,ityp(3)=[1,2,1],na(2)=[2,1]
end module
module fft_base
  type fft_grid
    integer :: nr1=3,nr2=3,nr3=3
  end type
  type(fft_grid) :: dfftp
end module
"""
NOSE = """
  use kinds, only: dp
  implicit none
  real(dp) :: qne,fnosee,ekincw,xnhe0,xnhep,xnhem,vnhe
"""
PROGRAM = f"""
program cp_steps
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use cp_electronic_mass
  use wave_base
  use electrons_nose
  use phasefactor
  implicit none
  integer(i8b) :: bits(84)
  integer :: status,idx,i,j,mill(3,6)
  real(dp) :: v(84),ent,spin,ema0bg(5),speed,thermal(15),result({sum(SIZES.values())})
  complex(dp) :: c0(5),cm(5),cp(5),grad(15),ei1(-3:3,3),ei2(-3:3,3),ei3(-3:3,3),eigr(6,3),sfac(6,2)
  mill=reshape([0,0,0,1,2,3,-1,-2,-3,-3,1,0,2,-3,1,3,0,-1],[3,6])
  do
    read(input_unit,'(84(Z16,1X))',iostat=status) bits
    if(status==iostat_end) exit
    if(status/=0) error stop 'invalid CP input'
    v=transfer(bits,v)
    call entropy(v(11:15),v(1),5,ent)
    call entropy_s(v(11:15),v(1),5,spin)
    call emass_precond(ema0bg,v(16:20),5,v(2),v(3))
    c0=transfer(v(26:35),c0)
    cm=transfer(v(36:45),cm)
    grad=transfer(v(46:75),grad)
    idx=int(v(10))
    if(idx==0)then
      call wave_steepest(cp,c0,ema0bg,grad(1:5))
      call wave_verlet(cm,c0,v(8),v(9),ema0bg,grad(1:5))
    else
      call wave_steepest(cp,c0,ema0bg,grad,5,idx)
      call wave_verlet(cm,c0,v(8),v(9),ema0bg,grad,5,idx)
    endif
    speed=wave_speed2(cp,cm,v(21:25),v(7))
    call electrons_nose_init(v(4),v(5))
    thermal(1)=qne
    do i=1,2
      j=2+(i-1)*7
      call electrons_noseupd(xnhep,xnhe0,xnhem,v(6),qne,speed/i,ekincw,vnhe)
      thermal(j:j+2)=[xnhep,vnhe,electrons_nose_nrg(xnhe0,vnhe,qne,ekincw)]
      call electrons_nose_shiftvar(xnhep,xnhe0,xnhem)
      call electrons_nosevel(vnhe,xnhe0,xnhem,v(6))
      thermal(j+3:j+6)=[xnhe0,xnhem,vnhe,electrons_nose_nrg(xnhe0,vnhe,qne,ekincw)]
    enddo
    call phfacs_x(ei1,ei2,ei3,eigr,mill,reshape(v(76:84),[3,3]),3,3,3,3)
    call strucf_x(sfac,ei1,ei2,ei3,mill,6)
    result=[ent,spin,ema0bg,transfer([cp,cm],v,20),speed,thermal,transfer([ei1,ei2,ei3,eigr,sfac],v,186)]
    write(output_unit,'(*(Z16.16,1X))') transfer(result,bits,size(result))
  enddo
end program
"""


def reference(source, report):
    parts = [STATE]
    for file, names in UNITS.items():
        owner = "cp_electronic_mass" if file == "cp_emass" else file
        state = NOSE if file == "electrons_nose" else "  use kinds,only: dp\n  implicit none\n"
        parts.append(original_module(source, report, f"CPV/src/{file}.f90", owner, names, state))
    return "".join(parts) + PROGRAM + CLOCKS + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(8 + random_cases):
        idx = i % 4
        control = (0.02, 2., 4., .25, 120., 2., (.5 if i % 2 else 1.), 1.75, -.75, idx)
        f = (0., .25, 1., 1.75, 2.) if i < 8 else [rng.uniform(0., 2.) for _ in range(5)]
        g = (0., .5, 2., 3., 4.)
        masses = [rng.uniform(.75, 2.) for _ in range(5)]
        data = [rng.randint(-16, 16)/16 for _ in range(50)]
        tau = [0.]*9 if i == 0 else [rng.uniform(-.5, .5) for _ in range(9)]
        yield str(idx), tuple(map(harness.float_bits, (*control, *f, *g, *masses, *data, *tau)))


def main():
    return check_batch(__doc__, __file__, 0x435056, corpus, FILES, SOURCES, ROUTINES, reference,
                       SIZES, TOL, "CP wave updates and electronic Nose steps with three translated atoms",
                       exact=("mass", "steepest", "verlet"))


if __name__ == "__main__":
    harness.cli(main, "CP dynamics")
