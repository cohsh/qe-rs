#!/usr/bin/env python3
"""Compare Bravais and site operations, cubic k orbits, force rotations and density shells."""

import random
import sys

import oracle as harness
from standalone import DIAGNOSTICS
from validate_projectors import original
from validate_smearing import selected
from validate_w90_interpolation import build, LIBS
from validate_wannier_projection import check_batch


SOURCES = (
    "Modules/kind.f90",
    "Modules/constants.f90",
    "Modules/io_global.f90",
    "Modules/parameters.f90",
    "Modules/noncol.f90",
    "Modules/cryst_to_car.f90",
    "Modules/int_to_char.f90",
    "Modules/invmat.f90",
    "Modules/sort.f90",
    *DIAGNOSTICS,
    "PW/src/eqvect.f90",
    "PW/src/multable.f90",
    "PW/src/irreducible_BZ.f90",
)
RUST = (
    "tools/cubic_symmetry_probe.rs",
    "src/cell/mod.rs",
    "src/ph/symmetry.rs",
    "src/fortran/mod.rs",
    "src/fortran/array.rs",
    "src/precision.rs",
    "src/sort.rs",
    *(
        f"src/pw/{name}.rs"
        for name in (
            "symm_base",
            "symme",
            "geometry",
            "electrons",
            "klist",
            "gk_sort",
            "recvec_subs",
            "fft_ggen",
            "fft_types",
            "hamiltonian",
        )
    ),
)
ROUTINES = (
    "set_sym_bl",
    "inverse_s",
    "sgam_at",
    "checksym",
    "find_sym",
    "check_grid_sym",
    "multable",
    "irreducible_BZ",
    "are_k_equivalent",
    "sym_rho_init",
    "sym_rho_init_shells",
    "sym_rho",
    "sym_rho_serial",
    "symvector",
)
SIZES = dict(
    counts=2, operations=432, inverse=48, sites=192, representatives=30, weights=10, force=12, density=54
)
# Last-place roundoff in the weight renormalization and 48-term averages.
TOL = 64 * sys.float_info.epsilon
STATE = """
module cell_base
  use kinds,only: dp
  real(dp) :: at(3,3),bg(3,3)
end module
module ions_base
  character(3) :: atm(1)=['Ar ']
end module
module gvect
  use kinds,only: dp
  integer,parameter :: ngm=27
  real(dp) :: g(3,ngm)
end module
module mp_bands
  integer,parameter :: nproc_bgrp=1,me_bgrp=0,intra_bgrp_comm=0
end module
"""
PROGRAM = f"""
program cubic
  use kinds,only: dp,i8b
  use iso_fortran_env,only: input_unit,output_unit,iostat_end
  use cell_base
  use noncollin_module,only: colin_mag
  use symm_base,only:s,nrot,nsym,t_rev,invs,irt,set_sym_bl,find_sym,nofrac,check_grid_sym
  use symme,only:sym_rho_init,sym_rho,sym_rho_deallocate,symvector
  use gvect
  implicit none
  integer(i8b) :: bits(82)
  integer :: status,mesh,shift,nat,ik,nks,ityp(4),sites(48,4),i,j,k,ig
  logical :: minus_q
  real(dp) :: v(82),xk(3,125),wk(125),tau(3,4),vect(3,4),mag(3,4),coords(3,10),weights(10)
  real(dp) :: values({sum(SIZES.values())})
  complex(dp) :: rhog(27,1)
  at=reshape([1,0,0,0,1,0,0,0,1],[3,3])
  bg=at
  colin_mag=0
  nofrac=.true.
  mag=0
  ityp=1
  ig=0
  do k=-1,1
    do j=-1,1
      do i=-1,1
        ig=ig+1
        g(:,ig)=[i,j,k]
      enddo
    enddo
  enddo
  do
    read(input_unit,'(82(Z16,1X))',iostat=status)bits
    if(status==iostat_end)exit
    if(status/=0)error stop 'invalid cubic input'
    v=transfer(bits,v)
    mesh=int(v(1))
    shift=int(v(2))
    minus_q=v(3)==0
    nat=int(v(4))
    tau=reshape(v(5:16),shape(tau))
    vect=reshape(v(17:28),shape(vect))
    rhog(:,1)=transfer(v(29:82),rhog,27)
    call set_sym_bl()
    call kpoint_grid(nrot,minus_q,.false.,s,t_rev,bg,125,shift,shift,shift,mesh,mesh,mesh,nks,xk,wk)
    call find_sym(nat,tau(:,1:nat),ityp(1:nat),.false.,mag(:,1:nat))
    if(.not.check_grid_sym(4,4,4))error stop 'incompatible mesh'
    call irreducible_BZ(nrot,s,nsym,minus_q,.false.,at,bg,125,nks,xk,wk,t_rev)
    call symvector(nat,vect(:,1:nat))
    call sym_rho_init(.false.)
    call sym_rho(1,rhog)
    sites=0
    sites(:,1:nat)=irt
    if(nks>10)error stop 'too many k representatives'
    coords=0
    weights=0
    coords(:,:nks)=xk(:,:nks)
    weights(:nks)=wk(:nks)
    values=[real([nsym,nks,s,invs,sites],dp),coords,weights,vect,transfer(rhog,v,54)]
    write(output_unit,'(*(Z16.16,1X))') transfer(values,bits,size(values))
    call sym_rho_deallocate()
    deallocate(irt)
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(
        harness.source_hashes(
            (
                "tools/standalone.py",
                "tools/validate_projectors.py",
                "tools/validate_w90_interpolation.py",
                "tools/validate_davidson.py",
            )
        )
    )
    return (
        STATE
        + original(source, report, "PW/src/symm_base.f90")
        + original(source, report, "PW/src/symme.f90")
        + selected(source, report, "PW/src/kpoint_grid.f90", "grid_lines", "kpoint_grid")
        + PROGRAM
    )


def corpus(seed, random_cases):
    rng = random.Random(seed)
    sites = (
        (0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.5, 0.5, 0.5),
        (0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.0, 0.5, 0.5, 0.5, 0.0),
    )
    for i in range(60 + random_cases):
        tau = sites[i % 3]
        controls = (i // 3 % 5 + 1, i // 15 % 2, i // 30 % 2, len(tau) // 3)
        data = [rng.randint(-2048, 2048) / 1024 for _ in range(66)]
        yield (
            str(len(tau) // 3),
            tuple(map(harness.float_bits, (*controls, *tau, *([0.0] * (12 - len(tau))), *data))),
        )


def main():
    return check_batch(
        __doc__,
        __file__,
        0x435542,
        corpus,
        RUST,
        SOURCES,
        ROUTINES,
        reference,
        SIZES,
        TOL,
        "Serial complex cubic symmetry, no fractional translations",
        exact=("counts", "operations", "inverse", "sites"),
        options=("-cpp",),
        build=build,
        provenance=dict(libraries=LIBS),
    )


if __name__ == "__main__":
    harness.cli(main, "Cubic crystal symmetry")
