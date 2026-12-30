#!/usr/bin/env python3
"""Compare scalar k-point projectors and nonlocal actions with the pinned PW and UPF routines."""

import math
import random
import sys

import oracle as harness
from validate_pw_action import CLOCKS, REALUS, compare_stages
from validate_smearing import ERROR_DRIVER, POOL_SOURCES, selected
from validate_upf import FIXTURES, SOURCE_FILES


BEC = "Modules/becmod.f90"
ACTION_BLAS = tuple(f"external/lapack/BLAS/SRC/{name}.f"
                    for name in ("lsame", "xerbla", "zgemm", "zgemv", "dgemm"))
SPECIES = """module uspp_param
  integer :: nh(1),nhm
end module uspp_param
"""
STATE = """module ions_base
  use kinds, only: dp
  integer, parameter :: nat=1,nsp=1,ityp(1)=[1]
  real(dp) :: tau(3,1)
end module ions_base
module uspp
  use kinds, only: dp
  integer :: nkb=0,ofsbeta(1)=0
  logical, parameter :: okvan=.false.
  complex(dp),allocatable :: vkb(:,:),deeq_nc(:,:,:,:),dvan_so(:,:,:,:),qq_so(:,:,:,:)
  real(dp),allocatable :: deeq(:,:,:,:),dvan(:,:,:),qq_at(:,:,:),qq_nt(:,:,:)
  integer,allocatable :: nhtol(:,:),nhtolm(:,:),indv(:,:),ijtoh(:,:,:)
  real(dp),allocatable :: nhtoj(:,:),ap(:,:,:)
  external aainit
end module uspp
module becmod
  use kinds, only: dp,offload_kind_cpu
  use noncollin_module, only: npol,noncolin
  use control_flags, only: gamma_only
  implicit none
  logical,parameter :: smallmem=.false.
"""


def original(source, report, path):
    data = harness.pinned_blob(source, path)
    report["source_sha256"][path] = harness.sha(data)
    return data.decode("utf-8") + "\n"


def action_source(source, report, *, setup=False):
    """Use the unchanged CPU calbec chain and add_vuspsi in both PW checks."""
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    report["lapack_commit"] = harness.LAPACK_COMMIT
    declarations = original(source, report, BEC).splitlines(keepends=True)
    body = selected(source, report, BEC, "bec_lines", "calbec_bec_type_cpu", "calbec_bec_type",
                    "calbec_k", "is_allocated_bec_type", "allocate_bec_type", "deallocate_bec_type")
    # Only the general complex k-point dispatch is exercised here.
    module = f"""{''.join(declarations[24:35])}
  interface calbec
    module procedure calbec_bec_type_cpu,calbec_bec_type,calbec_k
  end interface
contains
{body}
end module becmod
subroutine calbec_gamma()
  error stop 'unexpected Gamma dispatch'
end subroutine
subroutine calbec_nc()
  error stop 'unexpected spinor dispatch'
end subroutine
"""
    return (("" if setup else SPECIES) + STATE + module
            + original(source, report, "PW/src/add_vuspsi.f90"))


SOURCES = (
    "Modules/kind.f90", "Modules/constants.f90", *POOL_SOURCES,
    "UtilXlib/divide.f90", "UtilXlib/thread_util.f90",
    *(path for path in SOURCE_FILES if not path.endswith(("read_upf_v1.f90", "write_upf_new.f90"))),
    *(f"upflib/{name}.f90" for name in ("upf_const", "uspp_param", "radial_grids", "upf_to_internal",
                                        "sph_bes", "simpsn", "ylmr2")),
    *ACTION_BLAS, "external/lapack/BLAS/SRC/dgemv.f",
)
RUST = ("src/pw/nonlocal.rs", "src/pw/beta_mod.rs", "src/pw/becmod.rs", "src/pw/vloc_mod.rs",
        "src/pw/dfunct.rs", "src/pw/uspp_init.rs",
        "src/pw/gk_sort.rs", "src/precision.rs", "src/blas.rs", "src/cell/mod.rs", "src/math.rs",
        *(f"src/blas/{name}.rs" for name in ("access", "matrix", "complex_matrix", "complex_mv")),
        *(f"src/fortran/{name}.rs" for name in ("mod", "array", "chars", "pointer", "list_read")),
        *(f"src/upf/{name}.rs" for name in ("read_new", "types", "xml", "utils", "storage", "upf_const",
                                            "internal", "uspp_param", "radial", "quadrature", "spherical",
                                            "spherical_bessel")), "tools/projectors_probe.rs")
ROUTINES = ("init_uspp_dims", "init_us_1", "newd_nous", "init_tab_beta", "scale_tab_beta",
            "interp_beta", "interp_dbeta", "deallocate_tab_beta", "init_tab_vloc", "vloc_of_g",
            "struc_fact", "init_us_2", "init_us_2_acc", "calbec_bec_type", "calbec_k",
            "allocate_bec_type", "deallocate_bec_type", "is_allocated_bec_type", "add_vuspsi",
            "add_vuspsi_k", "s_psi", "s_psi_")
WIDTH = harness.VECTOR_WIDTHS["projectors"]
# Bound the roundoff of the radial reductions and elementary functions
# for this input. All storage, copy, padding and integer checks stay exact.
TOL = 512 * sys.float_info.epsilon

PRELUDE = """
module control_flags
  use kinds, only: offload_kind_cpu
  type(offload_kind_cpu) :: offload_type
  logical,parameter :: gamma_only=.false.
end module
module noncollin_module
  integer,parameter :: npol=1,nspin_mag=1
  logical,parameter :: noncolin=.false.,lspinorb=.false.,domag=.false.
end module
module lsda_mod
  integer,parameter :: current_spin=1,nspin=1
end module
module mp_bands
  integer,parameter :: intra_bgrp_comm=0,inter_bgrp_comm=0
  logical,parameter :: use_bgrp_in_hpsi=.false.
end module
module atom
  use radial_grids, only: radial_grid_type
  type(radial_grid_type),allocatable :: rgrid(:)
  integer,allocatable :: msh(:)
end module
module upf_spinorb
  use kinds,only: dp
  logical,parameter :: is_spinorbit=.false.
  integer,parameter :: lmaxx=1
  complex(dp),allocatable :: rot_ylm(:,:),fcoef(:,:,:,:,:)
  external transform_qq_so
end module
module paw_variables
  logical,parameter :: okpaw=.false.
end module
module m_gth
  external mk_ffnl_gth,vloc_gth,dvloc_gth
end module
module qrad_mod
  external init_tab_qrad
end module
module gvect
  use kinds, only: dp
  integer,parameter :: ngm=50
  integer :: mill(3,ngm)
  real(dp) :: g(3,ngm)
  complex(dp) :: eigts1(-4:4,1),eigts2(-4:4,1),eigts3(-4:4,1)
end module
module cell_base
  use kinds, only: dp
  use constants, only: tpi
  real(dp),parameter :: tpiba=tpi/8.0_dp, omega=512.0_dp
end module
module wvfct
  integer,parameter :: npwx=53
end module
module fft_base
  type grid
    integer :: nr1=4,nr2=4,nr3=4,nnr=0
  end type
  type(grid) :: dffts,dfftp
end module
module wavefunctions
  use kinds, only: dp
  complex(dp),allocatable :: psic(:)
end module
module realus
  logical,parameter :: real_space=.false.
  external invfft_orbital_gamma,calbec_rs_gamma,s_psir_gamma,invfft_orbital_k,calbec_rs_k,s_psir_k
contains
@REALUS@
end module
module xc_lib
contains
  logical function exx_is_active()
    exx_is_active=.false.
  end function
end module
"""

DRIVER = f"""
program projector_action
  use kinds, only: dp,i8b
  use iso_fortran_env,only: input_unit,output_unit,iostat_end
  use cell_base,only: omega,tpiba
  use control_flags,only: offload_type
  use ions_base,only: ityp,tau,nat
  use pseudo_types,only: reset_upf
  use read_upf_new_module,only: read_upf_new
  use upf_to_internal,only: add_upf_grid
  use atom,only: rgrid,msh
  use uspp_param
  use uspp
  use gvect
  use wvfct
  use becmod,only: becp,allocate_bec_type,deallocate_bec_type,is_allocated_bec_type,calbec
  use beta_mod,only: init_tab_beta,interp_beta,interp_dbeta,scale_tab_beta,deallocate_tab_beta
  use vloc_mod,only: init_tab_vloc,vloc_of_g
  use uspp_init,only: init_us_2
  implicit none
  integer,parameter :: ntyp=1,m=3,lda=npwx
  character(4096) :: filename
  integer :: ierr,status,n,nt,ir,igk(ngm)
  integer(i8b) :: bits(923)
  real(dp) :: v(923),out({WIDTH}),q(3),bg(3,3),gl(8),vloc(8),qg(8)
  real(dp) :: vq(8,4),dvq(8,4),scaled(8,4)
  complex(dp) :: psi(lda,m),hpsi(lda,m),h1(lda,1),spsi(lda,m),other(lda,m)
  complex(dp) :: strf(ngm,1),single(8)
  @RCUT@
  call get_environment_variable('QE_RS_PROJECTOR_INPUT',filename,status=status)
  if (status/=0) error stop 'missing projector input'
  nsp=ntyp
  allocate(upf(nsp))
  call reset_upf(upf(1))
  call read_upf_new(trim(filename),upf(1),ierr)
  if (ierr/=-2) error stop 'unexpected Ar UPF status'
  @RADIAL@
  end do
  call init_uspp_dims()
  nkb=nh(1)
  if (nkb/=8.or.nbetam/=4) error stop 'unexpected Ar channels'
  allocate(ap(1,1,1),nhtol(nkb,1),nhtolm(nkb,1),indv(nkb,1),ijtoh(nkb,nkb,1))
  allocate(dvan(nkb,nkb,1),qq_at(nkb,nkb,1),qq_nt(nkb,nkb,1))
  allocate(vkb(lda,nkb),deeq(nkb,nkb,1,1))
  call init_us_1(nat,ityp,omega,3.0_dp,0)
  call newd_nous()
  call init_tab_beta(1.0_dp,omega,0,ierr)
  if (ierr/=0) error stop 'initial radial table'
  call init_tab_beta(0.5_dp,omega,0,ierr)
  if (ierr/=-2) error stop 'radial table reuse'
  call init_tab_beta(2.0_dp,omega,0,ierr)
  if (ierr/=-1) error stop 'radial table extension'
  call init_tab_vloc(3.0_dp,.false.,omega,0,ierr)
  if (ierr/=0) error stop 'local table'
  bg=reshape([1,0,0,0,1,0,0,0,1],[3,3])
  call allocate_bec_type(nkb,m,becp)
  if (.not.is_allocated_bec_type(becp)) error stop 'missing overlaps'
  do
    read(input_unit,'(923(Z16,1X))',iostat=status) bits
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid projector record'
    v=transfer(bits,v)
    n=int(v(1))
    q=v(2:4)
    tau(:,1)=v(5:7)
    mill=reshape(int(v(8:157)),shape(mill))
    g=real(mill,dp)
    igk=int(v(158:207))
    qg=v(208:215)
    gl=v(216:223)
    psi=reshape(transfer(v(224:541),psi),shape(psi))
    hpsi=reshape(transfer(v(542:859),hpsi),shape(hpsi))
    other=hpsi
    h1=hpsi(:,1:1)
    call interp_beta(1,8,qg,vq)
    call interp_dbeta(1,8,qg,dvq)
    call scale_tab_beta(4.0_dp)
    call interp_beta(1,8,qg,scaled)
    call scale_tab_beta(0.25_dp)
    call vloc_of_g(1,8,gl,tpiba**2,.false.,omega,vloc)
    call struc_fact(nat,tau,ntyp,ityp,ngm,g,bg,4,4,4,strf,eigts1,eigts2,eigts3)
    call init_us_2(n,igk(:n),q,vkb)
    call calbec(offload_type,n,vkb,psi,becp,1)
    single=becp%k(:,1)
    call add_vuspsi(lda,n,1,h1)
    call calbec(offload_type,n,vkb,psi,becp,m)
    call add_vuspsi(lda,n,m,hpsi)
    call s_psi(lda,n,m,psi,spsi)
    out(1:94)=real([upf(1)%mesh,nkb,nhm,nbetam,lmaxkb,upf(1)%kkbeta,nhtol,nhtolm,indv,ijtoh],dp)
    out(95:262)=[deeq,vq,dvq,scaled,vloc]
    deeq(:,:,1,1)=reshape(v(860:923),[nkb,nkb])
    call add_vuspsi(lda,n,m,other)
    call newd_nous()
    out(263:)=transfer([strf,vkb,single,h1,becp%k,hpsi,spsi,other],v,2072)
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer(out,bits,{WIDTH})
  end do
  call deallocate_bec_type(becp)
  if (is_allocated_bec_type(becp)) error stop 'retained overlaps'
  call deallocate_tab_beta()
end program projector_action
"""


def reference_driver(source, report, *, integrated=False):
    state = action_source(source, report, setup=True)
    channels = original(source, report, "upflib/init_us_1.f90").splitlines(keepends=True)
    radial = original(source, report, "Modules/read_pseudo.f90").splitlines(keepends=True)
    # Only the channel initialization through dvan is needed for NC.
    # Do not enter the later augmentation path, where compute_qqr has
    # INTENT(OUT) but does not store qq_nt for this species.
    report.update(channel_lines=[[10, 225], [266, 269]], radial_lines=[[62, 62], [168, 186]])
    channel_body = "".join(channels[9:225] + channels[265:269])
    driver = DRIVER.replace("@RCUT@", radial[61]).replace("@RADIAL@", "".join(radial[167:186]))
    guards = "".join(f"{kind} {name}()\n  error stop 'unexpected {name}'\nend\n"
                     for kind, name in (("integer function", "sph_ind"), ("double precision function", "spinor"),
                                        ("subroutine", "mk_ffnl_gth"), ("subroutine", "vloc_gth"),
                                        ("subroutine", "dvloc_gth"), ("subroutine", "s_psir_gamma"),
                                        ("subroutine", "s_psir_k")))
    modules = (state + original(source, report, "upflib/beta_mod.f90")
            + original(source, report, "upflib/vloc_mod.f90") + channel_body
            + selected(source, report, "PW/src/newd_acc.f90", "newd_lines", "newd_nous")
            + original(source, report, "PW/src/struct_fact.f90")
            + original(source, report, "upflib/init_us_2_acc.f90")
            + "module uspp_init\ncontains\n"
            + selected(source, report, "PW/src/init_us_2.f90", "init_lines", "init_us_2")
            + "end module uspp_init\n" + original(source, report, "PW/src/s_psi.f90"))
    if integrated:
        return modules, driver, guards
    return PRELUDE.replace("@REALUS@", REALUS) + modules + driver + CLOCKS + guards + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    vectors = [(i,j,k) for i in range(-2,3) for j in range(-2,3) for k in range(-2,3)]
    vectors.sort(key=lambda g: sum(x*x for x in g))
    mill = [value for g in vectors[:50] for value in g]
    sizes = (1,7,19,31,50)
    for index in range(10+random_cases):
        n = sizes[index % len(sizes)]
        if index<10:
            label = "fixed"
            q = (0.0,0.0,0.0) if index<5 else (0.25,0.0,0.0)
            tau = (0.0,0.0,0.0) if index%2==0 else (0.125,-0.25,0.375)
        else:
            label = "shifted"
            q = [rng.uniform(-0.5,0.5) for _ in range(3)]
            tau = [rng.uniform(-0.5,0.5) for _ in range(3)]
        igk = sorted(range(50), key=lambda i: sum((a+b)**2 for a,b in zip(q,vectors[i])))
        qg = (0,0.01,math.nextafter(1.0,0),1.0,math.nextafter(1.0,2),rng.uniform(0,3),3,3.25)
        gl = (0,math.nextafter(1e-8,0),1e-8,math.nextafter(1e-8,1),1,4,12.5,rng.uniform(0,14))
        bands = [rng.uniform(-1,1) for _ in range(636)]
        bands[2*n] = -0.0
        bands[318+2*n+1] = -0.0
        data = [rng.uniform(-0.5,0.5) for _ in range(64)]
        deeq = [data[min(i,j)+8*max(i,j)] for j in range(8) for i in range(8)]
        row = (n,*q,*tau,*mill,*(i+1 for i in igk),*qg,*gl,*bands,*deeq)
        yield f"{label}-{index}", label, tuple(map(harness.float_bits,row))


# The first row of each column is active. The unused tail of vkb must
# contain exact zeroes, and each H action must preserve its initial tail.
STAGES = (("channels",158), ("radial",96), ("local",8), ("structure",100),
          ("vkb",848), ("single_overlap",16), ("single_action",106),
          ("overlaps",48), ("action",318), ("overlap_operator",318), ("dense_action",318))
PADDED = {"vkb","single_action","action","dense_action"}


def layout_for(case, ref, got):
    _, _, words = case
    if sum(length for _, length in STAGES) != WIDTH:
        raise ValueError("inconsistent projector layout")
    return dict(STAGES), ref, got, int(harness.bits_float(words[0])), 53


def compare(cases, expected, actual):
    row = compare_stages(cases, expected, actual, tol=TOL, exact_stages={"channels","overlap_operator"},
                         padded=PADDED, layout_for=layout_for)
    row["failures"] = row["failed_cases"]
    return row


def prepare_input(source, report, env):
    name,path,blob,_ = next(row for row in FIXTURES if row[0]=="Ar_ONCV_PBE-1.0.upf")
    fixture = harness.PROJECT / "tests" / "fixtures" / "upf" / name
    data = harness.pinned_blob(source,path,expected=blob)
    if fixture.read_bytes()!=data:
        raise RuntimeError("Ar projector input differs from the pinned object")
    env["QE_RS_PROJECTOR_INPUT"]=str(fixture)
    report["source_sha256"][path]=harness.sha(data)


def main():
    parser = harness.comparison_parser(__doc__,seed=0x564B42,random_cases=22)
    args, source, compiler, env = harness.prepare(parser,serial=True,c_locale=True)
    report = harness.metadata(compiler,env,__file__,RUST)
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/validate_upf.py", "tools/validate_pw_action.py")))
    prepare_input(source, report, env)
    driver = reference_driver(source,report)
    cases = list(corpus(args.seed,args.random_cases))
    report.update(routines=ROUTINES,
                  acceptance={"channels_copy_and_padding":"bitwise","other":"finite absolute error <= tol * (1 + abs(reference))","tol":TOL},
                  scope="Ar scalar NC, one atom, numerical radial tables, complex k points and one or three bands")
    return harness.vector_batch(args,source,compiler,env,report,validator=__file__,
                            sources=SOURCES,driver=driver,cases=cases,compare=compare,
                            flags=("-cpp","-ffree-line-length-none","-fallow-argument-mismatch","-fcheck=bounds",
                                   "-DMYDGEMM=DGEMM","-DMYDGEMV=DGEMV","-DMYZGEMM=ZGEMM","-DMYZGEMV=ZGEMV",
                                   *harness.FP_FLAGS,*harness.SECTION_FLAGS))


if __name__=="__main__":
    harness.cli(main,"PW scalar projectors")
