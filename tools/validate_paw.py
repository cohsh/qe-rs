#!/usr/bin/env python3
"""Compare the one-center terms of the PAW method with the pinned routines of PW.

The reference is one serial program around the unchanged sources. It reads the
PAW data sets of Ga and As of the pinned tree and prepares them as PW does. The
records use PBE with one or two spin channels for two crystals on the sites of
zinc blende: GaAs with 24 operations, and As on both sites, where half of the
48 operations exchange the atoms. They contain changes of the occupations,
matrices and translations as random numbers.

The limits were fixed before the first run. A value passes if it differs from
the reference by at most a + r * |reference|, with a = r unless stated
otherwise and eps = 2**-52.

counts, operations, deeq: equal values, that is integers and single additions.
grid: 512 eps. The weights, the angles and the harmonics up to l = 14 follow
    from recurrences with a few roundings per step.
slopes: 512 eps * 1e6. The original differentiates the harmonics by centered
    differences with a relative step of 1e-6.
matrices: 4096 eps. They contain the inverse of the harmonics at random points.
    The seeds of this tool keep its condition number below 50.
occupations, symmetrized, ddd, field, patterns, time_reversal: 16384 eps. Sums
    over up to 48 operations multiply two elements of these matrices.
coefficients: 1e-8. The slopes carry a roundoff of about 1e-10 into the angular
    parts of the gradient and of the divergence in the potential.
energies: 5e-9 Ry, absolute. PW prints energies with eight decimals.
overlap: 1e-10. Hartree energies of two densities contain no gradients.
int3: 1e-7. The original differentiates the gradient corrections by centered
    differences with steps of at most 1e-4, while the densities exceed 1e4 at
    the nuclei.
"""
from collections import Counter
from pathlib import Path
import random
import sys
import tempfile

import oracle as harness
import validate_projectors as projectors
from validate_pw_action import CLOCKS
from validate_upf import FIXTURES
from validate_w90_interpolation import LIBS, build


def files(directory, names):
    return tuple(f"{directory}/{name}.f90" for name in names.split())


SOURCES = (
    *projectors.SOURCES,
    *files("Modules", "parameters io_global noncol mp_images random_numbers radial_gradients invmat cryst_to_car "
                      "int_to_char"),
    "LAXlib/distools.f90",
    *files("PW/src", "starting_scf_mod eqvect"),
    *files("upflib", "dylmr2 atom upf_params upf_spinorb upf_invmat uspp paw_variables qrad_mod qvan2 sph_ind spinor "
                     "init_us_1"),
    *files("XClib", "xclib_utils_and_para xclib_error qe_kind qe_constants dft_setting_params qe_dft_list "
                    "dft_setting_routines qe_funct_corr_lda_lsda qe_funct_exch_lda_lsda qe_funct_corr_gga "
                    "qe_funct_exch_gga xc_beef_interface qe_drivers_lda_lsda qe_drivers_d_lda_lsda qe_drivers_gga "
                    "qe_drivers_d_gga xc_wrapper_lda_lsda xc_wrapper_gga xc_wrapper_d_lda_lsda xc_wrapper_d_gga "
                    "xc_lib"),
)
# These follow the modules of the calling program, which hold the crystal and the occupations.
UNITS = files("PW/src", "symm_base d_matrix paw_symmetry paw_init paw_onecenter add_paw_to_deeq")
RUST = (
    *(f"src/pw/{name}.rs" for name in (
        "paw_variables", "paw_init", "paw_onecenter", "paw_symmetry", "d_matrix", "add_paw_to_deeq", "uspp",
        "compute_becsum", "addusdens", "nonlocal", "read_pseudo_mod", "symm_base", "random_numbers")),
    *(f"src/upf/{name}.rs" for name in (
        "radial_gradients", "radial", "quadrature", "spherical", "invmat", "internal", "types", "read_ps", "read_new",
        "xml", "utils", "storage", "upf_const", "uspp_param")),
    *(f"src/xc/{name}.rs" for name in (
        "settings", "params", "dft_list", "wrapper_lda", "wrapper_gga", "wrapper_d_lda", "wrapper_d_gga",
        "qe_drivers_gga", "qe_drivers_d_gga", "drivers_lda", "derivatives_lda", "exch_lda", "corr_lda", "exch_gga",
        "corr_gga", "corr_gga_spin")),
    *(f"src/ph/{name}.rs" for name in ("irreps", "symmetry", "geometry")),
    *(f"src/{name}.rs" for name in (
        "precision", "constants", "diagnostics", "blas", "blas/matrix", "blas/vector", "lapack/lu", "lapack/inverse",
        "cell/mod", "cell/wrappers", "fortran/mod", "fortran/array", "fortran/chars", "fortran/pointer")),
    "tools/paw_probe.rs",
)
TOOLS = tuple(f"tools/validate_{name}.py" for name in (
    "davidson", "projectors", "pw_action", "smearing", "upf", "w90_interpolation"))
ROUTINES = (
    "PAW_init_onecenter", "PAW_rad_init", "gauss_weights", "deallocate_paw_internals", "PAW_atomic_becsum",
    "PAW_potential", "PAW_ddot", "PAW_xc_potential", "PAW_gcxc_potential", "PAW_divergence", "PAW_gradient",
    "PAW_h_potential", "PAW_rho_lm", "PAW_lm2rad", "PAW_rad2lm", "PAW_rad2lm3",
    "PAW_dpotential", "PAW_dxc_potential", "PAW_dgcxc_potential",
    "PAW_symmetrize", "PAW_symmetrize_ddd", "PAW_desymmetrize", "PAW_dusymmetrize", "PAW_dumqsymmetrize",
    "d_matrix", "add_paw_to_deeq",
)
DATA = {
    "Ga.upf": ("PP/simple_transport/examples/scf/Ga.pbe-dn-kjpaw_psl.0.2.upf",
               "a5700b34aebd7a412ff87c9635f8695dc5f03fec"),
    "As.upf": next(row[1:3] for row in FIXTURES if row[0] == "As.pbe-n-kjpaw_psl.0.2.upf"),
}

EPS = sys.float_info.epsilon
LIMITS = {
    **dict.fromkeys(("counts", "operations", "deeq"), (0.0, 0.0)),
    "grid": (512*EPS, 512*EPS),
    "slopes": (512*EPS*1e6, 512*EPS*1e6),
    "matrices": (4096*EPS, 4096*EPS),
    **dict.fromkeys(("occupations", "symmetrized", "ddd", "field", "patterns", "time_reversal"),
                    (16384*EPS, 16384*EPS)),
    "coefficients": (1e-8, 1e-8),
    "energies": (5e-9, 0.0),
    "overlap": (1e-10, 1e-10),
    "int3": (1e-7, 1e-7),
}
RULES = {stage: harness.core.Rule("absolute_relative", atol=a, rtol=r) for stage, (a, r) in LIMITS.items()}

NAT, NPERTX, MODES = 2, 3, 6
# Projectors of Ga and As, operations of both crystals, and pairs of the larger number of projectors.
SPECIES = (18, 8)
NSYM = (24, 48)
NHM = max(SPECIES)
PAIRS = NHM*(NHM + 1)//2
OCCUPATIONS = 2*NAT*PAIRS
# Seeds of the random points in d_matrix with well-conditioned harmonics for l = 1, 2 and 3.
SEEDS = (0, 4, 6, 8, 13, 17, 18, 20, 22)
# The words of a record. Complex arrays count twice and arrays of spin channels always have two.
INPUT = dict(header=14, change=OCCUPATIONS, other=OCCUPATIONS, dbecsum=2*NPERTX*OCCUPATIONS,
             t=2*NPERTX*NPERTX*48, tmq=2*NPERTX*NPERTX, rtau=3*48*NAT)
WORDS = sum(INPUT.values())
TASKS = ("setup", "state", "response")
CRYSTALS = ("GaAs", "As2")


def setup_stages(*grids):
    """Dimensions, operations with their matrices, and the grids with the given directions and harmonics."""
    return dict(counts=2*8 + 2 + 48*NAT, operations=10*48, matrices=(3*3 + 5*5 + 7*7)*48,
                grid=sum(nx*(6 + 2*lm_max) for nx, lm_max in grids),
                slopes=sum(2*nx*lm_max for nx, lm_max in grids))


STATE = dict(occupations=OCCUPATIONS, coefficients=2*OCCUPATIONS, energies=1 + 2*(1 + 4*NAT), overlap=2,
             symmetrized=OCCUPATIONS, ddd=OCCUPATIONS, deeq=2*NAT*NHM*NHM)
RESPONSE = dict(int3=2*2*2*NAT*NHM*NHM,
                **dict.fromkeys(("field", "patterns", "time_reversal"), 2*NPERTX*OCCUPATIONS))
# The output arrays of each category of records, in order.
STAGES = {
    "setup-GaAs": setup_stages((120, 225), (45, 81)),
    "setup-As2": setup_stages((45, 81)),
    **{f"state-{nspin}": STATE for nspin in (1, 2)},
    **{f"response-{nspin}": RESPONSE for nspin in (1, 2)},
}

MODULES = """
module cell_base
  use kinds, only: dp
  real(dp) :: at(3,3),bg(3,3)
end module cell_base
module ions_base
  integer,parameter :: nat=2,nsp=2
  integer :: ityp(nat)
  character(3) :: atm(nsp)=['Ga ','As ']
end module ions_base
module lsda_mod
  use kinds, only: dp
  integer :: nspin
  real(dp) :: starting_magnetization(2)
end module lsda_mod
module scf
  use kinds, only: dp
  type scf_type
    real(dp),allocatable :: bec(:,:,:)
  end type scf_type
  type(scf_type) :: rho
end module scf
"""

PROGRAM = """
program paw_terms
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use cell_base, only: at,bg
  use ions_base, only: nat,nsp,ityp
  use pseudo_types, only: reset_upf
  use read_upf_new_module, only: read_upf_new
  use upf_to_internal, only: add_upf_grid,set_upf_q
  use atom, only: rgrid
  use uspp_param, only: upf,nh,nhm,species=>nsp,init_uspp_dims
  use uspp, only: okvan,allocate_uspp
  use lsda_mod, only: nspin,starting_magnetization
  use noncollin_module, only: noncolin,domag,lspinorb,colin_mag,nspin_mag,nspin_lsda,nspin_gga
  use starting_scf, only: starting_wfc
  use scf, only: rho
  use symm_base, only: s,invs,nsym,irt,d1,d2,d3,set_sym_bl,find_sym
  use random_numbers, only: randy
  use xc_lib, only: xclib_set_dft_from_name,xclib_set_auxiliary_flags,xclib_set_threshold
  use paw_variables, only: okpaw,rad,ddd_paw,total_core_energy
  use paw_init, only: paw_init_onecenter,paw_atomic_becsum,allocate_paw_internals,deallocate_paw_internals
  use paw_onecenter, only: paw_potential,paw_ddot,paw_dpotential
  use paw_symmetry, only: paw_symmetrize,paw_symmetrize_ddd,paw_desymmetrize,paw_dusymmetrize,paw_dumqsymmetrize
  implicit none
  integer,parameter :: pairs=@pairs@,npertx=@npertx@
  character(6),parameter :: names(nsp)=['Ga.upf','As.upf']
  character(13),parameter :: starts(0:2)=['atomic       ','atomic+random','random       ']
  character(4096) :: directory
  integer(i8b) :: bits(@words@)
  integer :: header(9),npe,irr,nsymq,isymq,nt,status
  real(dp) :: v(size(bits)),tau(3,nat),magnetization(3,nat),xq(3),rtau(3,48,nat),first
  real(dp) :: change(pairs,nat,2),other(pairs,nat,2)
  complex(dp) :: dbecsum(pairs,nat,2,npertx),t(npertx,npertx,48,3*nat),tmq(npertx,npertx,3*nat)
  real(dp),allocatable :: values(:)

  call get_environment_variable('QE_RS_PAW_INPUT',directory,status=status)
  if (status/=0) error stop 'missing PAW input'
  noncolin=.false.
  domag=.false.
  lspinorb=.false.
  colin_mag=0
  at=reshape([-1,0,1,0,1,1,-1,1,0],[3,3])/2.0_dp
  bg=reshape([-1,-1,1,1,1,1,-1,1,-1],[3,3])
  tau(:,1)=0.0_dp
  tau(:,2)=0.25_dp
  magnetization=0.0_dp

  species=nsp
  allocate(upf(nsp),rgrid(nsp))
  do nt=1,nsp
    call reset_upf(upf(nt))
    call read_upf_new(trim(directory)//'/'//names(nt),upf(nt),status)
    if (status/=-2) error stop 'unexpected status of a PAW data set'
    call set_upf_q(upf(nt))
    call add_upf_grid(upf(nt),rgrid(nt))
  end do
  okpaw=any(upf%tpawp)
  okvan=any(upf%tvanp)
  call init_uspp_dims()
  if (.not.okpaw.or.nhm*(nhm+1)/2/=pairs) error stop 'unexpected PAW projectors'
  call allocate_uspp(.false.,.false.,.false.,.false.,nhm,nsp,nat,2)
  allocate(rho%bec(pairs,nat,2))
  ! The volume and the largest wave vector only enter the table of the augmentation functions.
  call init_us_1(nat,[1,2],300.0_dp,0.04_dp,0)
  call xclib_set_dft_from_name('PBE')
  call xclib_set_auxiliary_flags(.false.)

  do
    read(input_unit,'(@words@(Z16,1X))',iostat=status) bits
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid PAW record'
    v=transfer(bits,v)
    header=int(v(1:9))
    nspin=header(3)
    nspin_mag=nspin
    nspin_lsda=nspin
    nspin_gga=nspin
    starting_wfc=starts(header(4))
    npe=header(6)
    irr=header(7)
    nsymq=header(8)
    isymq=header(9)
    starting_magnetization=v(10:11)
    xq=v(12:14)
    change=reshape(@change@,shape(change))
    other=reshape(@other@,shape(other))
    dbecsum=reshape(transfer(@dbecsum@,dbecsum),shape(dbecsum))
    t=(0.0_dp,0.0_dp)
    t(:,:,:,irr)=reshape(transfer(@t@,t),[npertx,npertx,48])
    tmq=(0.0_dp,0.0_dp)
    tmq(:,:,irr)=reshape(transfer(@tmq@,tmq),[npertx,npertx])
    rtau=reshape(@rtau@,shape(rtau))

    ! The response with two spin channels changes the thresholds for all later calls.
    call xclib_set_threshold('gga',1.0e-6_dp,1.0e-10_dp)
    ityp=[merge(1,2,header(2)==0),2]
    call deallocate_paw_internals()
    call paw_init_onecenter()
    call set_sym_bl()
    call find_sym(nat,tau,ityp,.false.,magnetization)
    ! Retain nothing of the operations that are not symmetries of the crystal.
    s(:,:,nsym+1:)=0
    invs(nsym+1:)=0
    irt(nsym+1:,:)=0
    d1=0.0_dp
    d2=0.0_dp
    d3=0.0_dp
    first=randy(header(5))
    call d_matrix(d1,d2,d3)

    values=[real(dp) ::]
    select case(header(1))
    case(0)
      call setup()
    case(1)
      call state()
    case(2)
      call response()
    case default
      error stop 'unknown PAW task'
    end select
    write(output_unit,'(*(Z16.16,1X))') transfer(values,bits,size(values))
  end do
contains
  subroutine append(n,part)
    integer,intent(in) :: n
    real(dp),intent(in) :: part(n)
    values=[values,part]
  end subroutine append

  subroutine append_complex(n,part)
    integer,intent(in) :: n
    complex(dp),intent(in) :: part(n)
    values=[values,transfer(part,[0.0_dp],2*n)]
  end subroutine append_complex

  ! Dimensions, operations with their D matrices, and directions.
  subroutine setup()
    integer :: angular(4)
    do nt=1,nsp
      angular=0
      if (any(ityp==nt)) angular=[rad(nt)%lmax,rad(nt)%ladd,rad(nt)%lm_max,rad(nt)%nx]
      call append(8,real([nh(nt),upf(nt)%lmax_rho,upf(nt)%kkbeta,upf(nt)%mesh,angular],dp))
    end do
    call append(2,real([nhm,nsym],dp))
    call append(size(irt),real(irt,dp))
    call append(size(s),real(s,dp))
    call append(size(invs),real(invs,dp))
    call append(size(d1),d1)
    call append(size(d2),d2)
    call append(size(d3),d3)
    do nt=1,nsp
      if (.not.any(ityp==nt)) cycle
      call append(size(rad(nt)%ww),rad(nt)%ww)
      call append(size(rad(nt)%ylm),rad(nt)%ylm)
      call append(size(rad(nt)%wwylm),rad(nt)%wwylm)
      call append(size(rad(nt)%cos_phi),rad(nt)%cos_phi)
      call append(size(rad(nt)%sin_phi),rad(nt)%sin_phi)
      call append(size(rad(nt)%cos_th),rad(nt)%cos_th)
      call append(size(rad(nt)%sin_th),rad(nt)%sin_th)
      call append(size(rad(nt)%cotg_th),rad(nt)%cotg_th)
    end do
    do nt=1,nsp
      if (.not.any(ityp==nt)) cycle
      call append(size(rad(nt)%dylmt),rad(nt)%dylmt)
      call append(size(rad(nt)%dylmp),rad(nt)%dylmp)
    end do
  end subroutine setup

  ! Potentials and energies of the atomic occupations and of the changed
  ! ones, scalar products, and symmetrizations.
  subroutine state()
    real(dp) :: atomic(pairs,nat,2),density(pairs,nat,2),d(pairs,nat,2),coefficients(pairs,nat,2,2)
    real(dp) :: energies(9,2),e_cmp(nat,2,2),overlap(2),deeq(nhm,nhm,nat,2)
    integer :: ih,jh,na,is
    call paw_atomic_becsum()
    atomic=rho%bec
    density=atomic+change
    d=0.0_dp
    call paw_potential(atomic,d,energies(1,1),e_cmp)
    energies(2:9,1)=reshape(e_cmp,[8])
    coefficients(:,:,:,1)=d
    d=0.0_dp
    call paw_potential(density,d,energies(1,2),e_cmp)
    energies(2:9,2)=reshape(e_cmp,[8])
    coefficients(:,:,:,2)=d
    overlap(1)=paw_ddot(atomic,density)
    overlap(2)=paw_ddot(other,density)
    call append(size(atomic),atomic)
    call append(size(coefficients),coefficients)
    call append(1,[total_core_energy])
    call append(size(energies),energies)
    call append(size(overlap),overlap)
    call paw_symmetrize(density)
    call append(size(density),density)
    d=other
    call paw_symmetrize_ddd(d)
    call append(size(d),d)
    call allocate_paw_internals()
    ddd_paw=other(:,:,:nspin)
    deeq=0.0_dp
    do is=1,nspin
      do na=1,nat
        do jh=1,nhm
          do ih=1,nhm
            deeq(ih,jh,na,is)=ih*jh+0.5_dp*na+0.25_dp*is
          end do
        end do
      end do
    end do
    call add_paw_to_deeq(deeq)
    call append(size(deeq),deeq)
  end subroutine state

  ! The change of the coefficients D, and the symmetrizations of a change of
  ! the occupations.
  subroutine response()
    real(dp) :: density(pairs,nat,2)
    complex(dp) :: int3(nhm,nhm,nat,2,2)
    complex(dp),allocatable :: part(:,:,:,:),coefficients(:,:,:,:,:)
    integer :: n
    call paw_atomic_becsum()
    density=rho%bec+change
    n=min(npe,2)
    part=dbecsum(:,:,:nspin,:n)
    allocate(coefficients(nhm,nhm,nat,nspin,n))
    call paw_dpotential(part,density,coefficients,n)
    int3=(0.0_dp,0.0_dp)
    int3(:,:,:,:nspin,:n)=coefficients
    call append_complex(size(int3),int3)
    part=dbecsum(:,:,:nspin,:)
    call paw_desymmetrize(part)
    call append_channels(part)
    part=dbecsum(:,:,:nspin,:npe)
    call paw_dusymmetrize(part,npe,irr,npertx,nsymq,rtau,xq,t)
    call append_channels(part)
    part=dbecsum(:,:,:nspin,:npe)
    call paw_dumqsymmetrize(part,npe,irr,npertx,isymq,rtau,xq,tmq)
    call append_channels(part)
  end subroutine response

  ! Extend the spin channels and perturbations in use by zeros.
  subroutine append_channels(part)
    complex(dp),intent(in) :: part(:,:,:,:)
    complex(dp) :: full(pairs,nat,2,npertx)
    full=(0.0_dp,0.0_dp)
    full(:,:,:size(part,3),:size(part,4))=part
    call append_complex(size(full),full)
  end subroutine append_channels
end program paw_terms
"""

MESSAGES = """
subroutine errore(routine,message,code)
  use iso_fortran_env, only: error_unit
  implicit none
  character(*),intent(in) :: routine,message
  integer,intent(in) :: code
  if (code<=0) return
  ! PAW_ddot always reports here that all processes have to call it.
  if (routine=='PAW_ddot'.and.index(message,'Please check')==1) return
  write(error_unit,*) routine,': ',message,code
  error stop 'unexpected QE diagnostic'
end subroutine errore
subroutine infomsg(routine,message)
  use iso_fortran_env, only: error_unit
  implicit none
  character(*),intent(in) :: routine,message
  write(error_unit,*) routine,': ',message
  error stop 'unexpected QE message'
end subroutine infomsg
"""


def program():
    """Fill in the dimensions and the place of every array in a record."""
    text = PROGRAM
    end = 0
    for name, size in INPUT.items():
        text = text.replace(f"@{name}@", f"v({end + 1}:{end + size})")
        end += size
    for name, value in dict(pairs=PAIRS, npertx=NPERTX, words=WORDS).items():
        text = text.replace(f"@{name}@", str(value))
    return text


def reference_driver(source, report):
    units = "".join(projectors.original(source, report, path) for path in UNITS)
    return MODULES + units + program() + CLOCKS + MESSAGES


def records(rng, random_cases):
    """Task, crystal, spin channels and starting_wfc of each record.

    PAW_atomic_becsum of the original keeps its noise from one call to the next. The records
    that start from the occupations of the atoms therefore precede those with noise.
    """
    yield from ((0, crystal, 1, 0) for crystal in (0, 1))
    yield from ((task, crystal, nspin, 0) for task in (1, 2) for crystal in (0, 1) for nspin in (1, 2))
    yield from ((1, 0, 1, 1), (1, 1, 2, 1), (1, 1, 1, 2), (1, 0, 2, 2))
    for index in range(random_cases):
        yield 2 - index % 2, rng.randrange(2), rng.randint(1, 2), rng.randint(1, 2)


def occupations(rng, nh):
    """Add three bands to the pairs of nh projectors, with both orders of two different ones in one value."""
    bands = [[rng.uniform(-0.3, 0.3) for _ in range(nh)] for _ in range(3)]
    pairs = [(1 if i == j else 2)*sum(band[i]*band[j] for band in bands) for i in range(nh) for j in range(i, nh)]
    return pairs + [0.0]*(PAIRS - len(pairs))


def corpus(seed, random_cases):
    rng = random.Random(seed)

    def uniform(size, limit):
        return [rng.uniform(-limit, limit) for _ in range(size)]

    for index, (task, crystal, nspin, start) in enumerate(records(rng, random_cases)):
        nsym = NSYM[crystal]
        # The small group of q consists of the first operations. Its order is free in this comparison.
        nsymq = rng.choice((1, 2, 4, 8, nsym)) if start else nsym
        magnetization = uniform(2, 0.5) if start else (0.3, -0.2)
        header = (task, crystal, nspin, start, SEEDS[index % len(SEEDS)], 1 + index % NPERTX,
                  rng.randint(1, MODES), nsymq, rng.randint(1, nsym), *magnetization, *uniform(3, 0.5))
        sites = (SPECIES[crystal], SPECIES[1])
        channels = (2 - nspin)*NAT*PAIRS
        change = [value for _ in range(nspin) for nh in sites for value in occupations(rng, nh)] + [0.0]*channels
        # These also fill pairs that the smaller species does not have.
        other = uniform(nspin*NAT*PAIRS, 0.5) + [0.0]*channels
        row = (*header, *change, *other, *uniform(INPUT["dbecsum"], 0.1), *uniform(INPUT["t"], 1.0),
               *uniform(INPUT["tmq"], 1.0), *uniform(INPUT["rtau"], 0.5))
        name = f"{index}-{TASKS[task]}-{CRYSTALS[crystal]}-{nspin}"
        category = f"{TASKS[task]}-{CRYSTALS[crystal] if task == 0 else nspin}"
        yield name, category, tuple(map(harness.float_bits, row))


def parse_output(output, cases):
    """Require the complete arrays of the category of every record."""
    return [harness.parse_hex_records(line, [case], width=sum(STAGES[case[1]].values()))[0]
            for line, case in zip(output.splitlines(), cases, strict=True)]


def compare(cases, expected, actual):
    exact = failed = 0
    counts, maxima, examples = Counter(), {}, []
    for (name, category, _), reference, candidate in zip(cases, expected, actual, strict=True):
        check = harness.Tally(RULES)
        stages = (stage for stage, size in STAGES[category].items() for _ in range(size))
        for stage, left, right in zip(stages, reference, candidate, strict=True):
            check(stage, harness.bits_float(left), harness.bits_float(right))
            exact += left == right
        counts.update(check.counts)
        for stage, error in check.errors.items():
            maxima[stage] = max(maxima.get(stage, 0.0), error)
        if check.failed:
            failed += 1
            examples.append(dict(case=name, **check.first_difference))
    return dict(cases=len(cases), failed_cases=failed, failures=failed, exact_bit_matches=exact,
                output_values=sum(counts.values()), stage_values=dict(counts), maximum_absolute_errors=maxima,
                failure_examples=examples[:8])


def coverage(report):
    """Require every category of records and all their output arrays in each comparison."""
    categories = report["case_categories"]
    if (not harness.core.case_coverage(STAGES, categories)["complete"]
            or min(categories.values()) < 1 or sum(categories.values()) != report["cases"]):
        return False
    counts = Counter()
    for category, cases in categories.items():
        counts.update({stage: cases*size for stage, size in STAGES[category].items()})
    return all(row["stage_values"] == dict(counts) and row["output_values"] == sum(counts.values())
               for row in report["comparisons"])


def prepare_input(source, report, env, directory):
    for name, (path, blob) in DATA.items():
        data = harness.pinned_blob(source, path, expected=blob)
        (directory / name).write_bytes(data)
        report["source_sha256"][path] = harness.sha(data)
    env["QE_RS_PAW_INPUT"] = str(directory)


def main():
    parser = harness.comparison_parser(__doc__, seed=0x504157, random_cases=4)
    args, source, compiler, env = harness.prepare(parser, serial=True, c_locale=True)
    report = harness.metadata(compiler, env, __file__, RUST)
    report["comparison_tools_sha256"].update(harness.source_hashes(TOOLS))
    driver = reference_driver(source, report)
    cases = list(corpus(args.seed, args.random_cases))
    report.update(lapack_commit=harness.LAPACK_COMMIT, libraries=LIBS, routines=ROUTINES,
                  acceptance=dict(absolute_relative=LIMITS),
                  scope="PBE, the PAW species Ga and As on the sites of zinc blende, one or two collinear spin channels "
                        "without operations that exchange them")
    with tempfile.TemporaryDirectory(prefix="qe-rs-paw-input-") as directory:
        prepare_input(source, report, env, Path(directory))
        return harness.vector_batch(
            args, source, compiler, env, report, validator=__file__, sources=SOURCES, driver=driver, cases=cases,
            compare=compare, parse_output=parse_output, build=build,
            flags=("-cpp", "-D__NOBEEF", "-ffree-line-length-none", "-fallow-argument-mismatch", "-fcheck=bounds",
                   "-DMYDGEMM=DGEMM", "-DMYDGEMV=DGEMV", "-DMYZGEMM=ZGEMM", "-DMYZGEMV=ZGEMV",
                   *harness.FP_FLAGS, *harness.SECTION_FLAGS))


if __name__ == "__main__":
    harness.cli(main, "PAW one-center terms")
