#!/usr/bin/env python3
"""Compare EPW phonon linewidths, screening and magnetotransport kernels."""
import random
import sys

import oracle as harness
from validate_fermi import SOURCES as FERMI_SOURCES
from validate_pw_action import CLOCKS
from validate_smearing import ELPHON, ERROR_DRIVER, selected
from validate_wannier_projection import check_batch, original_module

MODULES = {
    "utilities/low_lvl": ("degen_sort", "eqvect_strict", "rotate_cart", "s_crystocart"),
    "utilities/utilities": ("compute_dos", "broadening", "broadening_imp", "fermi_dirac"),
    "utilities/screening": ("H_eps", "rpa_epsilon", "tf_epsilon", "calc_qtf2_therm", "calc_epstf_therm"),
    "selfen": ("get_eps_mahan", "get_vbm_cbm", "omega_dyn_sc", "selfen_phon_q"),
    "transport_mag": ("select_k", "unfold_k", "create_all", "unfold_all", "k_derivative_cart", "k_derivative_crys"),
}
ROUTINES = tuple(name for names in MODULES.values() for name in names)
SOURCES = (*FERMI_SOURCES, "EPW/src/ep_constants.f90", "Modules/cryst_to_car.f90",
           *(f"external/lapack/BLAS/SRC/{name}.f" for name in ("lsame", "xerbla", "ddot", "dgemv")))
RUST = ("tools/epw_transport_probe.rs", "src/constants.rs", "src/precision.rs", "src/math.rs",
        "src/diagnostics.rs", "src/smearing.rs", "src/fortran/mod.rs", "src/fortran/array.rs",
        "src/pw/geometry.rs", "src/pw/gk_sort.rs", "src/ph/mod.rs", "src/ph/symmetry.rs",
        "src/w90_matrix.rs", "src/cell/mod.rs", "src/cell/ws.rs", "src/basic_algebra_routines.rs",
        "src/epw/mod.rs", "src/epw/interpolation.rs", "src/epw/kfold.rs", "src/epw/wannier2bloch.rs",
        *(f"src/epw/{path.split('/')[-1]}.rs" for path in MODULES),
        "src/blas.rs", "src/dense.rs", "src/blas/access.rs", "src/blas/vector.rs",
        "src/blas/matrix.rs", "src/blas/rotations.rs", "src/lapack/complex_division.rs")
SIZES = dict(groups=14, rotations=12, scalar=5, widths=8, screening=24,
             linewidth=30, spectral=36, mapping=34, direct=66, expanded=132, derivatives=288)
TOL = 2048*sys.float_info.epsilon

STATE = """
module mp_global
  use mp_pools, only: inter_pool_comm
end module
module modes
  integer, parameter :: nmodes=3
end module
module control_flags
  integer, parameter :: iverbosity=0
end module
module input
  use kinds, only: dp
  implicit none
  integer, parameter :: nstemp=2,nbndsub=3,nsmear=1,nw_specfun=3
  integer, parameter :: nkf1=3,nkf2=2,nkf3=1,nqf1=4,nqf2=3,nqf3=2
  integer :: ngaussw,isk_dummy(4)=1
  real(dp), parameter :: fermi_energy=0._dp,eps_acoustic=1.e-6_dp,delta_smear=0._dp
  real(dp), parameter :: wmin_specfun=0._dp,wmax_specfun=0.125_dp
  real(dp), parameter :: meff=0.75_dp,nel=2._dp,fermi_diff=0.875_dp,smear_rpa=0.125_dp
  real(dp) :: fsthick,degaussw
  logical, parameter :: specfun_ph=.true.,phonselfen=.true.,efermi_read=.true.,lsda=.false.,vme=.true.
  logical :: shortrange,delta_approx,lfast_kmesh,mp_mesh_k
  character(3) :: system_2d
end module
module cell_base
  use kinds, only: dp
  implicit none
  real(dp), parameter :: alat=4._dp,omega=64._dp
  real(dp) :: at(3,3),bg(3,3)
end module
module pwcom
  use kinds, only: dp
  real(dp), parameter :: nelec=2._dp,ef=0._dp
end module
module klist
  use kinds, only: dp
  real(dp), parameter :: degauss=0.0625_dp
  integer :: ngauss
end module
module symmetry
  integer, parameter :: nsym_k=2
  integer :: s_k(3,3,nsym_k)
end module
module global_var
  use kinds, only: dp
  implicit none
  integer, parameter :: nkqf=4,nkf=2,nktotf=3,ibndmin=2,nbndfst=2,nkpt_bzfst=6
  real(dp), parameter :: gtemp(2)=[0.0078125_dp,0.03125_dp],spin_fac=2._dp,efnew=0._dp
  logical, parameter :: adapt_smearing=.false.
  real(dp) :: etf(3,4),wkf(4),xqf(3,1),wqf(1),wf(3,1),evbm,ecbm
  complex(dp) :: vmef(3,3,3,4),epf17(2,2,3,2)
  real(dp) :: epsi_s(3,3),qtf2_therm(2),epstf_therm(2),pi_0(3)
  real(dp) :: lambda_all(3,1,1,2),lambda_v_all(3,1,1,2),gamma_all(3,1,1,2),gamma_v_all(3,1,1,2)
  real(dp) :: pir_all(3,3,2,1),gammai_all(3,3,2,1)
  integer :: nkpt_bztau_max,s_bztoibz(6)=[1,2,1,2,1,2]
  integer, allocatable :: nkpt_ibztau(:),kpt_ibztau2ibz(:,:),kpt_ibztau2bz(:,:,:),kpt_bz2bztau(:,:),kpt_bztau2bz(:,:)
  real(dp), allocatable :: etf_all_b(:,:,:),vkk_all_b(:,:,:,:),inv_tau_b(:,:,:),wkf_all_b(:)
  real(dp), allocatable :: f_serta_b(:,:,:,:),f_in_b(:,:,:,:),f_out_b(:,:,:,:),df_in_b(:,:,:,:,:)
end module
"""

DRIVER = """
program transport
  use iso_fortran_env, only: int64,input_unit,output_unit,error_unit,iostat_end
  use io_global, only: stdout
  use input
  use cell_base
  use global_var
  use klist
  use symmetry
  use low_lvl
  use utilities
  use screening
  use selfen
  use transport_mag
  implicit none
  integer(int64) :: bits(153)
  integer :: status,i,j,p,repeat_list(12),bztoibz_mat(2,3),map_neigh(6,4,2)
  logical :: repeated,same
  real(dp) :: v(153),q(3),w(3),sr(3,3),sx(3),dos(2),ef0(2),efcb(2),eps0,eta(3,2,2),imp(2,2),sc(3)
  real(dp) :: inv_tau(2,3,2),etf_all(2,3),vkk_all(3,2,3),f_serta(3,2,3,2),direct(66),expanded(132)
  real(dp) :: dc(3,3,2,4,2),dr(3,3,2,4,2)
  complex(dp) :: vmefp(3,3,3),rpa(3),tf(3),h
  stdout=error_unit
  at=reshape([1._dp,0._dp,0._dp,0.25_dp,1._dp,0._dp,0._dp,0._dp,1._dp],[3,3])
  bg=transpose(at)
  bg(2,1)=-0.25_dp
  s_k(:,:,1)=reshape([1,0,0,0,1,0,0,0,1],[3,3])
  s_k(:,:,2)=reshape([0,1,0,-1,0,0,0,0,1],[3,3])
  bztoibz_mat=reshape([1,2,3,4,5,6],[2,3])
  inv_tau=reshape([1,2,0,0,3,4,5,6,7,8,0,0],[2,3,2])
  wkf=[0.5_dp,0._dp,0.5_dp,0._dp]
  wqf=1
  ef0=0
  efcb=0.03125_dp
  epsi_s=0
  do i=1,3
    epsi_s(i,i)=5-i
  enddo
  do
    read(input_unit,'(153(Z16,1X))',iostat=status) bits
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid transport record'
    v=transfer(bits,v)
    shortrange=v(1)>0
    delta_approx=v(2)>0
    mp_mesh_k=v(3)>0
    lfast_kmesh=mp_mesh_k
    system_2d=merge('yes','no ',v(4)>0)
    fsthick=v(5)
    ngauss=int(v(6))
    ngaussw=ngauss
    q=v(7:9)
    xqf(:,1)=q
    w=v(10:12)
    wf(:,1)=w
    etf=reshape(v(13:24),shape(etf))
    vmef=0
    vmefp=0
    do i=1,4
      do j=1,3
        p=25+9*(i-1)+3*(j-1)
        vmef(:,j,j,i)=v(p:p+2)
        if (i==1) vmefp(:,j,j)=v(p+36:p+38)
      enddo
    enddo
    epf17=reshape(transfer(v(70:117),epf17),shape(epf17))
    call degen_sort(v(13:24),12,repeated,repeat_list)
    same=eqvect_strict(q,[0._dp,0._dp,0._dp],1.e-5_dp)
    call rotate_cart(q,s_k(:,:,2),sx)
    call s_crystocart(s_k(:,:,2),sr,at,bg)
    degaussw=0
    call compute_dos(1,ef0,dos,wkf,etf,3)
    degaussw=0.03125_dp
    call compute_dos(2,ef0,dos,wkf,etf,3)
    call get_vbm_cbm(ef0(1))
    call get_eps_mahan(q(1),0.75_dp,1.25_dp,eps0)
    call broadening(2,3,4,w,vmefp,eta)
    call broadening_imp(2,3,4,imp)
    qtf2_therm=0
    do i=1,2
      call calc_qtf2_therm(i,gtemp(i),ef0,efcb,-1)
      call calc_qtf2_therm(i,gtemp(i),ef0,efcb,1)
    enddo
    call calc_epstf_therm(q,2,epsi_s)
    call tf_epsilon(q,3,epsi_s,tf)
    call rpa_epsilon(q,w,3,epsi_s,rpa)
    h=H_eps(cmplx(q(1),0.125_dp,dp))
    call selfen_phon_q(1,1,1,3,wkf,etf)
    do i=1,3
      call omega_dyn_sc(1,1,i,degaussw,gtemp(2),pi_0(i),0._dp,0._dp,wf(i,1),sc(i))
    enddo
    etf_all=reshape(v(13:18),shape(etf_all))
    vkk_all=reshape(v(25:42),shape(vkk_all))
    f_serta=reshape(v(118:153),shape(f_serta))
    call select_k(inv_tau)
    call create_all(etf_all,vkk_all,inv_tau,f_serta)
    direct=[etf_all_b,vkk_all_b,inv_tau_b,f_serta_b,wkf_all_b]
    call release_fields()
    call unfold_k(bztoibz_mat)
    call unfold_all(etf_all,vkk_all,inv_tau,f_serta)
    expanded=[etf_all_b,vkk_all_b,inv_tau_b,f_serta_b,wkf_all_b]
    do i=1,4
      do j=1,2
        if(mp_mesh_k) then
          map_neigh(:,i,j)=[i,i+1,i+2,0,6,i]
        else
          map_neigh(:,i,j)=[i,mod(i,4)+1,mod(i+1,4)+1,0,4,i]
        endif
      enddo
    enddo
    call k_derivative_cart(map_neigh,f_serta_b,[0.25_dp,0.5_dp,0.125_dp],dc)
    call k_derivative_crys(map_neigh,f_serta_b,dr)
    write(output_unit,'(*(Z16.16,1X))') transfer(real([merge(1,0,repeated),repeat_list,merge(1,0,same)],dp),bits), &
      transfer([sx,sr,dos,evbm,ecbm,eps0,eta(:,:,2),imp(:,2),qtf2_therm,epstf_therm],bits), &
      transfer([tf,rpa,h],bits),transfer([q,w,lambda_all,lambda_v_all,gamma_all,gamma_v_all,pi_0,sc,pir_all,gammai_all],bits), &
      transfer(real([nkpt_ibztau,kpt_ibztau2ibz,kpt_ibztau2bz,kpt_bz2bztau,kpt_bztau2bz],dp),bits), &
      transfer([direct,expanded,dc,dr],bits)
    call release_fields()
    deallocate(nkpt_ibztau,kpt_ibztau2ibz,kpt_ibztau2bz,kpt_bz2bztau,kpt_bztau2bz)
  enddo
contains
  subroutine release_fields()
    deallocate(etf_all_b,vkk_all_b,inv_tau_b,f_serta_b,wkf_all_b,f_in_b,f_out_b,df_in_b)
  end subroutine
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_fermi.py",)))
    parts = [STATE]
    for path, names in MODULES.items():
        module = path.split("/")[-1]
        state = "  implicit none\n"
        if module == "screening":
            state = "  use kinds, only: dp\n" + state
        parts.append(original_module(source, report, f"EPW/src/{path}.f90", module, names, state))
    parts.append(selected(source, report, ELPHON, "dos_lines", "dos_ef"))
    return "".join(parts) + DRIVER + CLOCKS + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    qpoints = [(0., 0., 0.), (0.125, -0.25, 0.0625), (-0.25, 0.5, 0.)]
    for i in range(24 + random_cases):
        def values(n, bound):
            return [rng.uniform(-bound, bound) for _ in range(n)]
        flags = [int(bool(i & mask)) for mask in (1, 2, 4, 8)]
        q = qpoints[i % 3] if i < 24 else values(3, 0.5)
        w = (1.e-8, 0.03125, 0.03125 if i % 3 else 0.0625)
        # Keep a genuine partially occupied state at the first k point.
        et = [-0.25, 0., 0.03125, -0.25, -0.0078125, 0.03125, -0.25, -0.125,
              -0.125 if i % 2 else 0.125, -0.25, 0.03125, 0.0625]
        if i >= 24:
            et[6:] = values(6, 0.125)
        velocities = values(45, 1.)
        if i % 7 == 0:
            velocities[21:27] = [0.]*6
            velocities[30:36] = [0.]*6
        row = (*flags, (0.05, 0.5)[i % 2], (0, -99)[(i // 2) % 2], *q, *w,
               *et, *velocities, *values(48, 0.001), *values(36, 0.25))
        yield "boundary" if i < 24 else "random", tuple(map(harness.float_bits, row))


def main():
    return check_batch(__doc__, __file__, 0x45505754, corpus, RUST, SOURCES, ROUTINES, reference,
                       SIZES, TOL, "Serial fixed-Ef phonon self-energy, carrier screening and transport fields",
                       exact=("groups", "mapping", "direct"),
                       provenance=dict(lapack_commit=harness.LAPACK_COMMIT), options=("-cpp", "-std=legacy"))


if __name__ == "__main__":
    harness.cli(main, "EPW transport")
