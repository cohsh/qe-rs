#!/usr/bin/env python3
"""Check PHonon mode selection, dynamical matrices, force constants and projected phonon DOS."""

import math
import random

import oracle as harness
from validate_smearing import ERROR_DRIVER, selected

WIDTH = harness.VECTOR_WIDTHS["ph_dynamics"]
SELECTION = ("check_if_partial_dyn", "set_ifat", "set_local_atomo")
RIGID = ("nonanal", "nonanal_ifc", "remove_dyn_interaction")
MATDYN = ("sp_zeu", "sp1", "sp2", "sp3", "dos_broad")
ROUTINES = (*SELECTION, *RIGID, *MATDYN, "trasl", "generate_dynamical_matrix")
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "Modules/w0gauss.f90",
           "PHonon/PH/find_equiv_sites.f90", "PHonon/PH/generate_dynamical_matrix_c.f90",
           "PHonon/PH/trntnsc.f90", "external/lapack/BLAS/SRC/zcopy.f")
FILES = ("src/ph/geometry.rs", "src/ph/dynamics.rs", "src/ph/rigid.rs", "src/cell/mod.rs", "src/fortran/mod.rs",
         "src/fortran/array.rs", "src/constants.rs", "src/precision.rs", "src/smearing.rs",
         "src/blas/access.rs", "src/blas/complex_update.rs", "tools/ph_dynamics_probe.rs")

# Only the module data read by check_if_partial_dyn are needed. The original
# routines are compiled together to give set_local_atomo an explicit interface.
STATE = """module ions_base
  integer, parameter :: nat=2
end module
module symm_base
  use ions_base, only: nat
  integer :: irt(48,nat)
end module
module partial
  integer :: nat_todo,atomo(2)
end module
module control_ph
  integer :: start_irr,last_irr
  logical :: ldiag
end module
module control_flags
  integer :: modenum
end module
module lr_symm_base
  integer :: nsymq
end module
module partial_calls
contains
"""

IMAGES = """  irt=0
  irt(:4,1)=[1,2,1,2]
  irt(:4,2)=[2,1,2,1]"""
LATTICE = """  invs=0
  invs(1:4)=[1,2,3,4]
  at=reshape([1,1,0,0,1,0,0,0,2],[3,3])
  bg=reshape([1,0,0,-1,1,0,0,0,0],[3,3])
  bg(3,3)=0.5_dp"""
DRIVER = f"""program phonon_dynamics
  use kinds, only: dp, i8b
  use iso_fortran_env, only: input_unit, output_unit, iostat_end
  use ions_base, only: nat
  use symm_base, only: irt
  use partial
  use control_ph
  use control_flags
  use lr_symm_base
  use partial_calls
  use rigid
  implicit none
  integer(i8b) :: bits(787)
  integer :: status,nat_l,ifat(2),padded(2),npert(6),nq,m1,m2,m3,i,na,ind_v(2,7)
  integer :: s(3,3,48),invs(48),has_equivalent(2),n_diff_sites,n_equiv_atoms(2),equiv_atoms(2,2)
  integer, allocatable :: atomo_l(:)
  logical :: comp_irr(0:6)
  real(dp) :: v(787),out({WIDTH}),at(3,3),bg(3,3),q(3),epsil(3,3),zeu(3,3,2),zev(3,3,2)
  real(dp) :: u(2,2,2,3,3,2,2),w(2,2,2,3,3,2,2),et(6,2),zq(2,6,6)
  real(dp), external :: dos_broad
  complex(dp) :: modes(6,6),generated(6,6),d(3,3,2,2),split(3,3,2,2),unchanged(3,3,2,2)
  complex(dp) :: f_of_q(3,3,2,2),removed(3,3,2,2),phiq(3,3,2,2,48),phid(2,2,2,3,3,2,2)
{IMAGES}
  s=0
  s(:,:,1)=reshape([1,0,0,0,1,0,0,0,1],[3,3])
  s(:,:,2)=reshape([0,1,0,1,0,0,0,0,-1],[3,3])
  s(:,:,3)=reshape([-1,0,0,0,-1,0,0,0,1],[3,3])
  s(:,:,4)=matmul(s(:,:,2),s(:,:,3))
{LATTICE}
  npert=[2,1,3,0,0,0]
  ind_v=reshape([1,2,2,1,1,2,1,3,3,2,2,1,1,2],[2,7])
  do
    read(input_unit,'(787(Z16,1X))',iostat=status) bits
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid phonon record'
    v=transfer(bits,v)
    nsymq=int(v(1))
    nat_todo=int(v(2))
    atomo=int(v(3:4))
    start_irr=int(v(5))
    last_irr=int(v(6))
    ldiag=v(7)/=0
    modenum=int(v(8))
    nq=int(v(9))
    m1=int(v(10))
    m2=int(v(11))
    m3=int(v(12))
    i=int(v(13))
    na=int(v(14))
    q=v(15:17)
    epsil=reshape(v(18:26),shape(epsil))
    zeu=reshape(v(27:44),shape(zeu))
    zev=reshape(v(45:62),shape(zev))
    modes=reshape(transfer(v(64:135),modes),shape(modes))
    d=reshape(transfer(v(136:207),d),shape(d))
    u=reshape(v(208:495),shape(u))
    w=reshape(v(496:783),shape(w))
    et=reshape(v(45:56),shape(et))
    zq=reshape(v(208:279),shape(zq))
    call check_if_partial_dyn(modes,3,npert,comp_irr)
    call set_ifat(nat,nat_todo,atomo,nsymq,irt,ifat)
    call set_local_atomo(nat,nat_todo,atomo,nsymq,irt,nat_l,atomo_l)
    padded=-1
    padded(:nat_l)=atomo_l
    out(1:12)=real([merge(1,0,comp_irr),ifat,nat_l,padded],dp)
    call sp_zeu(zeu,zev,nat,out(13))
    call sp1(u,w,2,2,2,nat,out(14))
    call sp2(u,[0.75_dp,-0.5_dp],ind_v,2,2,2,nat,out(15))
    call sp3(u,w,i,na,2,2,2,nat,out(16))
    out(17)=dos_broad(na,6,2,et,zq,v(784:785),v(786),v(787))
    call find_equiv_sites(nat,nsymq,irt,has_equivalent,n_diff_sites,n_equiv_atoms,equiv_atoms)
    generated=reshape(d,shape(generated))
    call generate_dynamical_matrix(nat,nsymq,s,invs,irt,at,bg,n_diff_sites,equiv_atoms,has_equivalent,generated)
    split=d
    unchanged=d
    f_of_q=d
    call nonanal(nat,nat,[2,1],epsil,q,zeu,v(63),split)
    call nonanal_ifc(nat,nat,[2,1],epsil,q,zeu,v(63),unchanged,2,2,2,f_of_q)
    removed=d
    call remove_dyn_interaction(removed,nat)
    phiq(:,:,:,:,1)=d
    phiq(:,:,:,:,2)=reshape(modes,shape(d))
    call trasl(phid,phiq,nq,2,2,2,nat,m1,m2,m3)
    out(18:)=transfer([generated,split,unchanged,f_of_q,removed,phid(m1,m2,m3,:,:,:,:)],v,432)
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer(out,bits,{WIDTH})
  end do
end program phonon_dynamics
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    edges = (math.nextafter(1e-6, 0), 1e-6, math.nextafter(1e-6, math.inf))
    for index in range(36 + random_cases):
        nsymq = (1, 2, 4)[index % 3]
        nat_todo = index // 3 % 3
        label = "selection" if index < 36 else "random"
        # For the first cases the threshold lies on a single component.
        modes = [0.0] * 72
        for mode in range(6):
            modes[14*mode] = edges[(mode+index//9) % 3]
        if index >= 36:
            modes = [rng.uniform(-2, 2) for _ in modes]
        d = [rng.uniform(-2, 2) for _ in range(72)]
        if index % 4 != 3:
            offset = 54 * (index % 2)
            d[offset:offset+18] = [0.0] * 18
            d[offset+7] = (0.0, 0.75e-4, 1e-4)[index % 4]
        # Mirror the control fields read by the PHonon caller.
        atomo = (1 + index % 2, 2 - index % 2)
        start_irr, last_irr = index // 9 % 4, index % 6 - 1
        ldiag = (index // 2) % 2
        modenum = 2 if index % 11 == 0 else 0
        nq = 1 + index % 2
        cell = tuple(1 + (index >> bit) % 2 for bit in range(3))
        controls = (nsymq, nat_todo, *atomo, start_irr, last_irr, ldiag, modenum,
                    nq, *cell, 1 + index % 3, 1 + index // 3 % 2)
        q = (0.25, rng.uniform(-1, 1), -0.125)
        epsil = (2, 0.25, 0, 0.25, 3, -0.5, 0, -0.5, 4)
        charges = [rng.uniform(-1, 1) for _ in range(36)]
        forces = [rng.uniform(-3, 3) for _ in range(576)]
        values = (*controls, *q, *epsil, *charges, 2.5, *modes, *d, *forces, 0.125, 0.875, 0.25, 0.5)
        yield f"{label}-{index}", label, tuple(map(harness.float_bits, values))


def main():
    parser = harness.comparison_parser(__doc__, seed=0x50484459, random_cases=64)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    report = harness.metadata(compiler, env, __file__, (*FILES,"tools/ph_probe_data.rs"))
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))

    def bodies(file, *names):
        return selected(source, report, f"PHonon/PH/{file}.f90", file + "_lines", *names)

    driver = (STATE + bodies("check_if_partial_dyn", *SELECTION) + "end module partial_calls\n"
              + "module rigid\ncontains\n" + bodies("rigid", *RIGID) + "end module rigid\n"
              + bodies("matdyn", *MATDYN) + bodies("do_q2r", "trasl") + DRIVER + ERROR_DRIVER)
    report.update(routines=ROUTINES, lapack_commit=harness.LAPACK_COMMIT,
                  acceptance="Exact flags, scalar products, DOS and all defined complex output words",
                  scope="Two atoms, one to four symmetry operations, finite q and a 2 by 2 by 2 grid")
    return harness.vector_batch(args, source, compiler, env, report, validator=__file__, sources=SOURCES,
                                driver=driver, cases=list(corpus(args.seed, args.random_cases)),
                                flags=("-ffree-line-length-none", *harness.FP_FLAGS, "-fcheck=bounds"))


if __name__ == "__main__":
    harness.cli(main, "PHonon dynamical matrix operations")
