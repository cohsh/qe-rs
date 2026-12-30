#!/usr/bin/env python3
"""Compare Wannier90 mesh, operator, band, spin and BoltzWann calculations."""
import math
import random
import sys

import oracle as harness
from validate_davidson import LIBS
from validate_w90_utility import SOURCES
from validate_wannier_projection import check_batch, original_module


MODULES = {
    "kmesh": ("internal_maxloc", "kmesh_supercell_sort", "kmesh_get_bvectors"),
    "postw90/postw90_common": ("pw90common_get_occ", "kmesh_spacing_singleinteger", "kmesh_spacing_mesh",
                                "pw90common_fourier_R_to_k", "pw90common_fourier_R_to_k_new",
                                "pw90common_fourier_R_to_k_new_second_d"),
    "postw90/get_oper": ("fourier_q_to_R", "get_win_min", "get_gauge_overlap_matrix"),
    "postw90/wan_ham": ("wham_get_D_h_a", "wham_get_D_h", "wham_get_D_h_P_value",
                         "wham_get_deleig_a", "wham_get_eig_deleig"),
    "postw90/spin": ("spin_get_S", "spin_get_nk"),
    "postw90/dos": ("dos_get_levelspacing", "dos_get_k"),
    "postw90/boltzwann": ("MinusFermiDerivative", "TDF_kpt"),
}
ROUTINES = ("utility_diagonalize", *(name for names in MODULES.values() for name in names))
RUST = ("src/cell/ws.rs", "src/w90_ws_distance.rs", "src/w90_hamiltonian.rs",
        "tools/w90_interpolation_probe.rs", "src/precision.rs", "src/fortran/mod.rs", "src/fortran/array.rs",
        "src/cell/mod.rs", "src/ph/geometry.rs", "src/constants.rs", "src/smearing.rs",
        "src/w90_utility.rs", "src/w90_matrix.rs", "src/w90_operations.rs",
        *(f"src/w90_{path.split('/')[-1]}.rs" for path in MODULES),
        "src/lapack.rs", "src/blas.rs", "src/dense.rs",
        *(f"src/lapack/{name}.rs" for name in ("hermitian", "linear", "orthogonal", "reflector", "triangle_solve", "norms", "aux_matrix",
                                              "storage_norms", "other_norms", "selected_eigen", "tridiagonal",
                                              "lu", "complex_division", "block_reflector", "unitary", "reduction_q")),
        *(f"src/blas/{name}.rs" for name in ("access", "vector", "matrix", "symmetric_mv", "rotations", "complex_dot",
                                            "complex_matrix", "complex_mv", "complex_rank1", "complex_update",
                                            "complex_vector", "complex_hermitian_packed_mv",
                                            "complex_hermitian_packed_rank", "complex_hermitian_rank")))
SIZES = dict(grid=43, spacing=4, operator=24, hamiltonian=8, gradient=24, combined=32,
             second=104, gauge=16, bands=8, connections=56, spin=8, fermi=2,
             fixed_dos=51, adaptive_dos=51, distribution=306)
# Well-separated bands. Compare phase-independent eigenvalue derivatives
# and spin components. The three connection formulas use a supplied gauge.
TOL = 8192*sys.float_info.epsilon
PARAMETERS = """
module w90_parameters
  use w90_constants, only: dp
  implicit none
  integer, parameter :: num_wann=2,num_bands=3,num_kpts=3,timing_level=0
  real(dp), parameter :: kmesh_tol=1.e-6_dp,sc_eta=0.125_dp,degen_thr=1.e-7_dp
  integer, parameter :: boltz_TDF_smr_index=0,num_elec_per_state=1
  real(dp), parameter :: boltz_relax_time=3.0_dp
  real(dp) :: recip_lattice(3,3),kpt_latt(3,num_kpts),kpt_cart(3,num_kpts),eigval(3,num_kpts)
  real(dp) :: spin_axis_polar,spin_axis_azimuth,boltz_TDF_smr_fixed_en_width
  logical, parameter :: use_ws_distance=.false.
  logical :: have_disentangled,use_degen_pert,spin_decomp,lwindow(3,num_kpts)
  integer :: num_dos_project,dos_project(2)
end module
module w90_ws_distance
  use w90_constants, only: dp
  implicit none
  integer :: irdist_ws(3,1,2,2,3),wdist_ndeg(2,2,3)
  real(dp) :: crdist_ws(3,1,2,2,3)
contains
  subroutine ws_translate_dist(n,r)
    integer :: n,r(3,n)
    error stop 'unexpected distance correction'
  end subroutine
end module
"""
COMMON = """
  use w90_constants, only: dp
  implicit none
"""
STATE = {
    "kmesh": """
  use w90_parameters
  implicit none
  integer, parameter :: nsupcell=5
  integer :: lmn(3,(2*nsupcell+1)**3)
""",
    "postw90_common": COMMON + """
  integer, parameter :: nrpts=3
  integer :: irvec(3,3),ndegen(3)
  real(dp) :: crvec(3,3)
  complex(dp) :: v_matrix(2,2,3)
  interface pw90common_kmesh_spacing
    module procedure kmesh_spacing_singleinteger,kmesh_spacing_mesh
  end interface
""",
    "get_oper": COMMON + """
  complex(dp), allocatable :: HH_R(:,:,:)
  complex(dp) :: SS_R(2,2,3,3)
""",
    "boltzwann": COMMON + "  integer, parameter :: XX=1,XY=2,YY=3,XZ=4,YZ=5,ZZ=6\n",
}

# get_HH_R immediately returns for an already allocated Hamiltonian in this
# configuration. The driver supplies it through the original q-to-R transform.
LOADED = """
subroutine get_HH_R
  if (.not.allocated(HH_R)) error stop 'missing real-space Hamiltonian'
end subroutine
"""

DRIVER = """
program interpolate
  use iso_fortran_env, only: int64,input_unit,output_unit,iostat_end
  use w90_parameters
  use w90_kmesh, only: kmesh_supercell_sort,kmesh_get_bvectors,lmn
  use w90_postw90_common
  use w90_get_oper
  use w90_wan_ham
  use w90_spin
  use w90_dos
  use w90_boltzwann, only: MinusFermiDerivative,TDF_kpt
  implicit none
  integer(int64) :: bits(79)
  integer :: i,status,win(2),mesh(3)
  real(dp) :: v(79),kpt(3),bv(3,6),ef,kt,energy(17),eig(2),del_eig(2,3),occ(2),spacing(2)
  real(dp) :: spin(2,3),projection(2),dos(17,3),adaptive(17,3),tdf(6,17,3),fermi(2)
  complex(dp) :: op_q(2,2,3),S_o(3,3),S(2,2),H(2,2),HH(2,2),delHH(2,2,3),UU(2,2)
  complex(dp) :: combo(2,2,4),value(2,2),first(2,2,3),second(2,2,3,3)
  complex(dp) :: Da(2,2),D(2,2,3),PV(2,2,3)
  allocate(HH_R(2,2,3))
  recip_lattice=0
  kpt_latt=0
  lwindow=.true.
  lwindow(1,1)=.false.
  lwindow(3,2)=.false.
  eigval=0
  do i=1,3
    recip_lattice(i,i)=1
    kpt_latt(1,i)=real(i-1,dp)/3.0_dp
    eigval(:,i)=[-2.0_dp,-0.5_dp,1.5_dp]
  enddo
  kpt_cart=kpt_latt
  call kmesh_supercell_sort
  call kmesh_get_bvectors(6,1,1.0_dp,bv)
  irvec(:,1)=0
  irvec(:,2)=[1,-1,1]
  irvec(:,3)=-irvec(:,2)
  crvec(:,1)=0
  crvec(:,2)=[1.2_dp,-1.0_dp,0.8_dp]
  crvec(:,3)=-crvec(:,2)
  v_matrix=0
  v_matrix(1,1,1)=1
  v_matrix(2,2,1)=(0.0_dp,1.0_dp)
  v_matrix(1,2,2)=-1
  v_matrix(2,1,2)=1
  mesh=[4,5,6]
  dos_project=[2,1]
  do i=1,17
    energy(i)=-2.0_dp+real(i-1,dp)*0.25_dp
  enddo
  do
    read(input_unit,'(79(Z16,1X))',iostat=status) bits
    if(status==iostat_end) exit
    if(status/=0) error stop 'invalid interpolation case'
    v=transfer(bits,v)
    kpt=v(:3)
    spin_axis_polar=v(4)
    spin_axis_azimuth=v(5)
    ef=v(6)
    kt=v(7)
    boltz_TDF_smr_fixed_en_width=v(8)
    use_degen_pert=v(9)/=0
    spin_decomp=v(10)/=0
    num_dos_project=int(v(11))
    have_disentangled=v(12)/=0
    ndegen=[1,int(v(13)),int(v(13))]
    op_q=reshape(transfer(v(14:37),op_q),shape(op_q))
    SS_R=0
    SS_R(:,:,1,:)=reshape(transfer(v(38:61),op_q),[2,2,3])
    S_o=reshape(transfer(v(62:79),S_o),[3,3])
    call fourier_q_to_R(op_q,HH_R)
    call wham_get_eig_deleig(kpt,eig,del_eig,HH,delHH,UU)
    call pw90common_get_occ(eig,occ,ef)
    call pw90common_fourier_R_to_k_new(kpt,HH_R,combo(:,:,1),combo(:,:,2),combo(:,:,3),combo(:,:,4))
    call pw90common_fourier_R_to_k_new_second_d(kpt,HH_R,value,first,second)
    call get_win_min(1,win(1))
    call get_win_min(2,win(2))
    call get_gauge_overlap_matrix(1,2,2,2,S_o,S,H)
    call wham_get_D_h_a(delHH(:,:,1),v_matrix(:,:,1),eig,ef,Da)
    call wham_get_D_h(delHH,v_matrix(:,:,1),eig,D)
    call wham_get_D_h_P_value(delHH,v_matrix(:,:,1),eig,PV)
    call spin_get_S(kpt,spin)
    call spin_get_nk(kpt,projection)
    call dos_get_levelspacing(del_eig,mesh,spacing)
    do i=1,2
      fermi(i)=MinusFermiDerivative(eig(i),ef,kt)
    enddo
    call dos_get_k(kpt,energy,eig,dos,0,smr_fixed_en_width=boltz_TDF_smr_fixed_en_width,UU=UU)
    call dos_get_k(kpt,energy,eig,adaptive,0,adpt_smr_fac=16.0_dp,adpt_smr_max=0.75_dp,levelspacing_k=spacing,UU=UU)
    call TDF_kpt(kpt,energy,eig,del_eig,tdf)
    write(output_unit,'(*(Z16.16,1X))') transfer([real(lmn(:,1:7),dp),bv,real(win,dp),occ, &
        kmesh_spacing_singleinteger(7),kmesh_spacing_mesh(mesh),spacing],bits), &
        transfer([HH_R,HH,delHH,combo,value,first,second,S,H],bits),transfer([eig,del_eig],bits), &
        transfer([Da,D,PV],bits),transfer([spin,projection,fermi,dos,adaptive,tdf],bits)
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/validate_davidson.py", "tools/validate_w90_utility.py")))
    parts = [PARAMETERS]
    for path, names in MODULES.items():
        name = path.split("/")[-1]
        mod = "w90_" + name
        block = original_module(source, report, f"external/wannier90/src/{path}.F90", mod, names,
                                STATE.get(name, COMMON))
        if name == "get_oper":
            block = block.replace("contains\n", "contains\n" + LOADED, 1)
        parts.append(block)
    return "".join(parts) + DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(32+random_cases):
        k = [rng.uniform(-0.5, 0.5) for _ in range(3)] if i >= 32 else [0.25, 0.0, 0.125]
        header = [*k, 45.0+i%90, 32.0, (0.0, -1.5, 1.5)[i%3], (0.01, 0.125)[i%2],
                  (0.125, 0.5, 0.625)[i%3], i%2, (i//2)%2, 1+(i//4)%2, (i//8)%2, 1+(i//16)%2]
        data = []
        for _ in range(3):
            x, y = rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2)
            data.extend([rng.uniform(-0.8, -0.6), 0., x, y, x, -y, rng.uniform(0.75, 0.95), 0.])
        for _ in range(3):
            x, y = rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5)
            data.extend([0.5, 0., x, y, x, -y, -0.5, 0.])
        data.extend(rng.uniform(-1., 1.) for _ in range(18))
        yield "dense" if i >= 32 else "grid", tuple(map(harness.float_bits, header+data))


def build(compiler, work, files, env, options, executable):
    harness.compile_program(compiler, work, [*files, *LIBS], env, options, executable)


def main():
    return check_batch(__doc__, __file__, 0x57393049, corpus, RUST, SOURCES, ROUTINES, reference,
                       SIZES, TOL, "Serial two-band interpolation, preloaded operators, no WS distance correction",
                       exact=("grid",), build=build,
                       provenance=dict(wannier90_commit=harness.pinned_commits()["external/wannier90"],
                                       lapack_commit=harness.LAPACK_COMMIT, libraries=LIBS))


if __name__ == "__main__":
    harness.cli(main, "Wannier90 interpolation")
