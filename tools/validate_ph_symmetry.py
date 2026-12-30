#!/usr/bin/env python3
"""Compare reciprocal shifts, q stars, dynamical symmetries and Born charges with QE."""
import random

import oracle as harness
from validate_ph_geometry import TOL
from validate_ph_dynamics import IMAGES, LATTICE
from validate_pw_action import compare_stages
from validate_smearing import ERROR_DRIVER, selected

WIDTH = harness.VECTOR_WIDTHS["ph_symmetry"]
UNITS = {
    "LR_Modules/star_q.f90": ("star_q1","star_q"),
    "LR_Modules/check_q_points_sym.f90": ("check_q_points_sym",),
    "LR_Modules/smallgq.f90": ("set_giq",),
    "LR_Modules/sym_def.f90": ("sym_def",),
    "PHonon/PH/symmorphic_or_nzb.f90": ("symmorphic_or_nzb",),
    "PHonon/PH/set_irr_nosym.f90": ("set_irr_nosym_new",),
    "PHonon/PH/set_asr_c.f90": ("set_asr_c",),
    "PHonon/PH/symm.f90": ("symm",),
    "PHonon/PH/symdynph_gq.f90": ("symdynph_gq_new",),
    "PHonon/PH/symdyn_munu.f90": ("symdyn_munu_new",),
    "PHonon/PH/generate_effective_charges_c.f90": ("generate_effective_charges_c",),
    "PHonon/Gamma/generate_effective_charges.f90": ("generate_effective_charges",),
}
ROUTINES = tuple(name for names in UNITS.values() for name in names)
SOURCES = ("Modules/kind.f90","Modules/constants.f90","Modules/cryst_to_car.f90",
           "PW/src/eqvect.f90","PHonon/PH/find_equiv_sites.f90","PHonon/PH/rotate_pattern_add.f90",
           "PHonon/PH/trntnsc.f90",*(f"external/lapack/BLAS/SRC/{name}.f"
             for name in ("zgemm","zcopy","lsame","xerbla")))
FILES = ("src/ph/symmetry.rs","src/ph/geometry.rs","src/ph/dynamics.rs","src/pw/geometry.rs",
         "src/fortran/mod.rs","src/fortran/array.rs","src/fortran/chars.rs","src/precision.rs",
         "src/constants.rs","src/cell/mod.rs","src/blas/access.rs","src/blas/complex_update.rs",
         "src/blas/complex_matrix.rs","src/blas/matrix.rs","tools/ph_probe_data.rs","tools/ph_symmetry_probe.rs")

STATE = """module io_global
  use iso_fortran_env,only: stdout=>output_unit
end module
module ions_base
  integer,parameter :: nat=2
end module
module modes
  integer :: num_rap_mode(6)
  character(15) :: name_rap_mode(6)
end module
module control_ph
  logical :: search_sym
end module
module fft_base
  integer :: dfftp
end module
module control_lr
  logical :: lgamma,lgamma_gamma
end module
module cell_base
  use kinds,only: dp
  real(dp) :: at(3,3),bg(3,3)
end module
module symm_base
  use kinds,only: dp
  integer :: t_rev(48)
  real(dp) :: ft(3,48)
end module
module lr_symm_base
  use kinds,only: dp
  integer,parameter :: lr_npert=2
  logical :: minus_q
  integer :: nsymq
  real(dp) :: gi(3,48)
  complex(dp) :: upert(2,2,48),upert_mq(2,2)
end module
module symme
  use cell_base, only: at,bg
  use kinds, only: dp
  implicit none
contains
"""

DRIVER = f"""
program phonon_symmetry
  use kinds,only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use ions_base
  use modes
  use control_ph
  use control_lr
  use cell_base
  use symm_base
  use lr_symm_base
  implicit none
  integer(i8b) :: bits(254)
  integer :: status,nsym,irotmq,s(3,3,48),invs(48),irt(48,2),nasr,nr,nq,isq(48),imq
  integer :: npert(6),nirr,i,j,offset,sites,flags(2),counts(2),equiv_atoms(2,2)
  real(dp) :: v(254),out({WIDTH}),xq(3),rtau(3,48,2),sxq(3,48),gimq(3)
  real(dp) :: gamma(3,3,2),full(3,3,2)
  complex(dp) :: def(2),u(6,6),identity(6,6),d(6,6),acoustic(6,6),rotated(6,6),phi(3,3,2,2)
  logical,external :: check_q_points_sym,symmorphic_or_nzb
  logical :: accepted,nzb
{LATTICE}
  s=0
  s(1,1,:4)=[1,1,-1,-1]
  s(2,2,:4)=[1,-1,1,-1]
  s(3,3,:4)=[1,-1,-1,1]
{IMAGES}
  do
    read(input_unit,'(254(Z16,1X))',iostat=status) bits
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid phonon symmetry record'
    v=transfer(bits,v)
    nsym=int(v(1))
    nsymq=int(v(2))
    minus_q=v(3)/=0
    lgamma=v(4)/=0
    t_rev=0
    t_rev(3:4)=int(v(5))
    search_sym=v(6)/=0
    nasr=int(v(7))
    nr=int(v(8))
    lgamma_gamma=v(9)/=0
    xq=v(10:12)
    ft(:,:4)=reshape(v(13:24),[3,4])
    rtau(:,:4,:)=reshape(v(25:48),[3,4,2])
    upert(:,:,:4)=reshape(transfer(v(49:80),def),[2,2,4])
    upert_mq=reshape(transfer(v(81:88),def),[2,2])
    def=transfer(v(89:92),def)
    u=reshape(transfer(v(93:164),u),shape(u))
    d=reshape(transfer(v(165:236),d),shape(d))
    gamma=reshape(v(237:254),shape(gamma))
    full=gamma
    out=0.0_dp
    do i=0,1
      if (i==0) then
        call star_q(xq,at,bg,nsym,s,invs,nq,sxq,isq,imq,.false.)
      else
        call star_q1(xq,at,bg,nsym,s,invs,nq,sxq,isq,imq,.false.,t_rev)
      endif
      offset=i*65
      out(offset+1:offset+50)=real([nq,imq,isq],dp)
      out(offset+51:offset+50+3*nq)=reshape(sxq(:,1:nq),[3*nq])
      out(offset+63:offset+65)=sxq(:,48)
    end do
    accepted=check_q_points_sym(1,xq,at,bg,nsym,s,invs,nr,2,2)
    call set_giq(xq,s,nsymq,nsym,irotmq,minus_q,gi,gimq)
    nzb=symmorphic_or_nzb()
    out(131:280)=[gi,gimq,real([irotmq,merge(1,0,accepted),merge(1,0,nzb)],dp)]
    name_rap_mode='?'
    num_rap_mode=-1
    call set_irr_nosym_new(identity,npert,nirr)
    out(281:293)=real([nirr,npert,num_rap_mode],dp)
    out(294:383)=real([((iachar(name_rap_mode(i)(j:j)),j=1,15),i=1,6)],dp)
    out(384:455)=transfer(identity,v,72)
    call sym_def(2,def)
    acoustic=d
    call set_asr_c(nat,nasr,acoustic)
    rotated=d
    call symm(rotated,u,xq,s,min(nsym,2),rtau,irt,at,bg,nat)
    phi=reshape(d,shape(phi))
    call symdynph_gq_new(xq,phi,s,invs,rtau,irt,nsymq,nat,irotmq,minus_q)
    call symdyn_munu_new(d,u,xq,s,invs,rtau,irt,at,bg,nsymq,nat,irotmq,minus_q)
    out(456:747)=transfer([def,acoustic,rotated,phi,d],v,292)
    call find_equiv_sites(nat,nsym,irt,flags,sites,counts,equiv_atoms)
    call generate_effective_charges(nat,nsym,s,invs,irt,at,bg,sites,equiv_atoms,flags,gamma)
    call generate_effective_charges_c(nat,nsym,s,invs,irt,at,bg,sites,equiv_atoms,flags, &
       nasr>0,nasr,[2.0_dp],[1,1],1,['Ar '],full)
    out(748:)=[gamma,full]
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer(out,bits,{WIDTH})
  end do
end program
"""


def reference_driver(source, report):
    tensors = selected(source,report,"PW/src/symme.f90","tensor_lines","cart_to_crys","crys_to_cart")
    units = [STATE, tensors, "end module symme\n"]
    with harness.pinned_blobs(source) as read:
        for name in UNITS:
            raw = read(name)
            report["source_sha256"][name]=harness.sha(raw)
            units.append(raw.decode("utf-8")+"\n")
    return "".join(units)+DRIVER+ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    # The last two rotations reverse the x coordinate. Time reversal can
    # bring them into the little group for an interior wave vector.
    settings = [(1,1,0,0.0,0),(2,2,0,0.25,0),(4,2,1,0.25,0),(4,4,1,0.5,0),
                (4,4,0,0.25,1),(4,4,1,0.0,1),(4,2,1,0.125,0),(4,4,1,0.5,1)]
    for index in range(3*len(settings)+random_cases):
        nsym,nsymq,minus,x,reverse = settings[index%len(settings)]
        which = index//len(settings)
        controls = (nsym,nsymq,minus,int(x==0),reverse,which%2,which%3,(2,4,8)[which%3],int(x==0 and which%2))
        shifts = [0.0]*12
        shifts[3] = (0,0.5,1e-8)[which%3]
        rtau = [rng.randint(-1,1) for _ in range(24)]
        numbers = [rng.randint(-24,24)/32 for _ in range(206)]
        row = (*controls,x,0,0,*shifts,*rtau,*numbers)
        yield f"symmetry-{index}", f"group-{nsymq}-minus-{minus}", tuple(map(harness.float_bits,row))


def layout_for(case, ref, got):
    sizes = dict(stars_and_modes=455,deflection=4,acoustic=72,single=72,little_group=72,patterns=72,charges=36)
    return sizes,ref,got,0,1


def compare(cases, expected, actual):
    row = compare_stages(cases,expected,actual,layout_for=layout_for,tol=TOL,
                         exact_stages={"stars_and_modes","acoustic","charges"},padded=set())
    row["failures"]=row["failed_cases"]
    return row


def main():
    args,source,compiler,env=harness.prepare(harness.comparison_parser(__doc__,seed=0x50485359,random_cases=32),
                                             serial=True)
    report=harness.metadata(compiler,env,__file__,FILES)
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/validate_smearing.py","tools/validate_ph_geometry.py","tools/validate_ph_dynamics.py","tools/validate_pw_action.py")))
    report.update(lapack_commit=harness.LAPACK_COMMIT,routines=ROUTINES,
                  acceptance={"discrete_modes_charges_and_acoustic":"bitwise",
                              "complex_reductions":"finite error <= tol * (1 + abs(reference))","tol":TOL},
                  scope="Two atoms, one to four point-group operations, ordered star and little-group transformations")
    return harness.vector_batch(args,source,compiler,env,report,validator=__file__,sources=SOURCES,
                                driver=reference_driver(source,report),cases=list(corpus(args.seed,args.random_cases)),
                                compare=compare,flags=("-ffree-line-length-none",*harness.FP_FLAGS,"-fcheck=bounds"))


if __name__=="__main__":
    harness.cli(main,"PHonon symmetry")
