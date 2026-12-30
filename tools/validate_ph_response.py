#!/usr/bin/env python3
"""Compare the serial reciprocal-space lattice response at Gamma and nonzero q."""
import random
import sys

import oracle as harness
from validate_pw_action import CLOCKS
from validate_ph_dynamics import LATTICE,IMAGES
from validate_smearing import ERROR_DRIVER, POOL_SOURCES
from validate_wannier_projection import check_batch


UNITS = {
    "LR_Modules": ("setqmod", "sgam_lr", "set_kplusq_nc", "mode_group", "qdipol_cryst",
                   "h_prec", "h_prec_freq", "apply_dpot"),
    "Modules": ("generate_k_along_lines", "cryst_to_car_2d", "zvscal", "pw_dot", "rms_residual"),
    "PHonon/PH": ("dwfc",),
}
ROUTINES = ("generate_k_in_plane", "d2wfc",
            *(name.replace("cryst_to_car_2d", "cryst_to_cart_2d")
              for names in UNITS.values() for name in names))
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", *POOL_SOURCES, "PW/src/trnvecc.f90",
           "external/lapack/BLAS/SRC/ddot.f")
FILES = ("tools/ph_response_probe.rs", "tools/ph_probe_data.rs", "src/ph/response.rs", "src/ph/response_operators.rs",
         "src/ph/geometry.rs", "src/ph/symmetry.rs", "src/precision.rs", "src/blas/vector.rs",
         "src/basic_algebra_routines.rs", "src/fortran/mod.rs", "src/pw/nonlocal.rs",
         "src/cell/mod.rs", "src/pw/geometry.rs", "src/w90_ws_distance.rs", "src/constants.rs")
SIZES = dict(path=20, plane=24, planar=12, shifted=49, reciprocal=20, translations=288,
             modes=48, dipoles=108, derivatives=20, perturbation=20, scaled=30,
             metric=6, kinetic=30, frequency=60)
# Only bounded products, sums of at most twenty terms and one square root
# enter each continuous field. The displacement stabilizer must agree exactly.
TOL = 128 * sys.float_info.epsilon
STATE = """
module ions_base
  integer, parameter :: nsp=1,nat=2,ityp(2)=[1,1]
end module
module lsda_mod
  integer, parameter :: nspin=4
end module
module uspp_param
  integer :: nh(1)
end module
module lrus
  use kinds, only: dp
  real(dp) :: dpqq(2,2,3,1)
  complex(dp) :: dpqq_so(2,2,4,3,1)
end module
module cell_base
  use kinds, only: dp
  real(dp) :: at(3,3),bg(3,3),tpiba
end module
module fft_base
  type grid
    logical :: has_task_groups=.false.
    integer :: nr1x=5,nr2x=1,my_nr3p=1
  end type
  type(grid) :: dffts
end module
module mp_bands
  integer, parameter :: intra_bgrp_comm=0,me_bgrp=0
end module
module noncollin_module
  logical :: noncolin,domag,lspinorb
  integer :: npol,nspin_mag
end module
module control_flags
  logical :: gamma_only
end module
module wvfct
  use kinds, only: dp
  integer, parameter :: npwx=5,nbnd=3
  real(dp) :: g2kin(npwx),et(nbnd,1),h0(npwx,2),s0(npwx,2)
end module
module gvect
  use kinds, only: dp
  integer :: gstart
  real(dp) :: g(3,5)
end module
module klist
  use kinds, only: dp
  integer, parameter :: ngk(1)=[4]
  real(dp) :: xk(3,3)
end module
module qpoint
  integer, parameter :: ikks(1)=[1],ikqs(1)=[1]
end module
module control_lr
  integer, parameter :: nbnd_occ(1)=[2]
end module
! Feed the independent diagonal pairs at the interface of h_prec_freq.
subroutine usnldiag(npw,npol,h_dia,s_dia)
  use kinds, only: dp
  use wvfct, only: npwx,h0,s0
  integer :: npw,npol
  real(dp) :: h_dia(npwx,npol),s_dia(npwx,npol)
  if(npw/=4)error stop 'unexpected active range'
  h_dia=h0(:,:npol)
  s_dia=s0(:,:npol)
end subroutine
"""

DRIVER = f"""
program response
  use kinds,only: dp,i8b
  use iso_fortran_env,only: input_unit,output_unit,iostat_end
  use klist
  use wvfct
  use gvect
  use noncollin_module
  use control_flags
  use cell_base
  use uspp_param
  use lrus
  implicit none
  integer :: status,i,nks,invs(48),s(3,3,48),irt(48,2),igk(5)=[5,2,1,3,4]
  integer(i8b) :: bits(295)
  real(dp) :: v(295),result({sum(SIZES.values())}),xq(3),tau(3,2),rtau(3,48,2),qmod(5),qpg(3,5)
  real(dp) :: xline(3,5),wline(5),xplane(3,6),wplane(6),vec(2,6),points(3,12),wk(12)
  real(dp) :: metric(6),h_diag(30)
  complex(dp) :: psi(30),scaled(15),perturbed(10),dv(5,4),dfunc(5),d2func(5),freq(30),omega
  logical :: sym(48)
{LATTICE}
  s=0
  s(:,:,1)=reshape([1,0,0,0,1,0,0,0,1],[3,3])
  s(:,:,2)=reshape([0,1,0,-1,0,0,0,0,1],[3,3])
  s(:,:,3)=-s(:,:,1)
  s(:,:,4)=-s(:,:,2)
{IMAGES}
  do
    read(input_unit,'(295(Z16,1X))',iostat=status)bits
    if(status==iostat_end)exit
    if(status/=0)error stop 'invalid response input'
    v=transfer(bits,v)
    noncolin=v(1)/=0
    npol=merge(2,1,noncolin)
    domag=v(2)/=0
    nspin_mag=merge(4,2,noncolin)
    gamma_only=v(3)/=0
    gstart=int(v(4))
    lspinorb=v(11)/=0
    xq=v(12:14)
    xk=reshape(v(15:23),shape(xk))
    tau=reshape(v(24:29),shape(tau))
    g=reshape(v(30:44),shape(g))
    vec=reshape(v(45:56),shape(vec))
    dpqq=reshape(v(57:68),shape(dpqq))
    dpqq_so=reshape(transfer(v(69:164),psi,48),shape(dpqq_so))
    psi=transfer(v(165:224),psi)
    dv=reshape(transfer(v(225:264),psi,20),shape(dv))
    h0=reshape(v(265:274),shape(h0))
    s0=reshape(v(275:284),shape(s0))
    et(:,1)=v(285:287)
    omega=transfer(v(288:289),omega)
    g2kin=v(290:294)
    tpiba=v(295)
    call generate_k_along_lines(3,xk,[3,0,0],xline,wline,5)
    call generate_k_in_plane(3,xk,[0,2,3],xplane,wplane,6)
    call cryst_to_cart_2d(6,vec,at,int(v(8)))
    nks=3
    points=19
    points(:,:3)=xk
    wk=17
    wk(:3)=[0.25_dp,0.5_dp,1.25_dp]
    call set_kplusq_nc(points,wk,xq,nks,12)
    call setqmod(5,xq,g,qmod,qpg)
    call sgam_lr(at,bg,4,s,irt,tau,rtau,2)
    sym=.true.
    sym(2)=v(7)/=0
    call mode_group(int(v(6)),xq,at,bg,2,4,s,irt,v(7)/=0,rtau,sym)
    nh=gstart
    call qdipol_cryst()
    call dwfc(4,igk,2,int(v(9)),psi,dfunc)
    call d2wfc(4,igk,2,int(v(9)),int(v(10)),psi,d2func)
    perturbed=psi(:10)
    call apply_dpot(5,perturbed,dv,int(v(5)))
    scaled=(16._dp,-16._dp)
    call zvscal(4,5,3,g2kin,psi,scaled)
    call pw_dot('y',4,3,psi,5,scaled,5,metric)
    call rms_residual(9,5,qmod,metric(4),0)
    call rms_residual(0,5,qmod,metric(5),0)
    call rms_residual(5,0,qmod,metric(6),0)
    h_diag=41
    freq=(17._dp,-13._dp)
    call h_prec(1,psi,h_diag)
    call h_prec_freq(1,omega,freq)
    result=[xline,wline,xplane,wplane,vec,real(nks,dp),points,wk,qmod,qpg,rtau,merge(1._dp,0._dp,sym), &
            dpqq,transfer([dpqq_so,dfunc,d2func,perturbed,scaled],v,166),metric,h_diag,transfer(freq,v,60)]
    write(output_unit,'(*(Z16.16,1X))')transfer(result,bits,size(result))
  enddo
end program
"""


def reference(source, report):
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_ph_dynamics.py",)))
    parts = [STATE]
    for group, names in UNITS.items():
        for name in names:
            path = f"{group}/{name}.f90"
            raw = harness.pinned_blob(source, path)
            report["source_sha256"][path] = harness.sha(raw)
            parts.append(raw.decode("utf-8"))
    return "\n".join(parts) + DRIVER + CLOCKS + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    for i in range(24 + random_cases):
        xq = ((0., 0., 0.), (1.e-13, 0., 0.), (1.e-12, 0., 0.), (0.25, 0.5, -0.5))[i % 4]
        controls = ((i // 2) % 2, i % 2, (i // 4) % 2, i % 2 + 1, (i // 8) % 2 + 1,
                    i % 6 + 1, (i // 3) % 2, i % 3 - 1, i % 3 + 1, (i // 3) % 3 + 1, (i // 7) % 2)
        data = [rng.randint(-16, 16) / 16 if i < 24 else rng.uniform(-1., 1.) for _ in range(275)]
        data[150:210] = [x * 0.125 for x in data[150:210]]
        data[250:260] = [x * 5. for x in data[250:260]]
        yield str(i % 4), tuple(map(harness.float_bits, (*controls, *xq, *data, 0., 0.5, 1., 2., 4., 1.25)))


def main():
    return check_batch(__doc__, __file__, 0x504852, corpus, FILES, SOURCES, ROUTINES, reference, SIZES, TOL,
                       "Serial q-point geometry, perturbations, displacement and supplied diagonal pairs",
                       exact=("shifted", "modes", "scaled"), options=("-cpp", "-std=legacy", "-fcheck=bounds"))


if __name__ == "__main__":
    harness.cli(main, "Lattice response")
