#!/usr/bin/env python3
"""Check the full history of a restricted one-atom Slater/PZ SCF against QE 7.6."""
import math

import oracle as harness
import validate_electrons as fixed
from validate_projectors import original
from validate_smearing import selected


BEFORE = (*fixed.BEFORE, "Modules/rgen.f90", "external/lapack/BLAS/SRC/dnrm2.f", "LAXlib/distools.f90",
          *(f"XClib/{file}.f90" for file in ("qe_kind", "qe_constants", "dft_setting_params",
                                            "qe_funct_exch_lda_lsda", "qe_funct_corr_lda_lsda",
                                            "qe_drivers_lda_lsda")))
SOURCES = (*BEFORE, *fixed.SOURCES[len(fixed.BEFORE):], "FFTXlib/src/fft_interpolate.f90",
           "PW/src/set_vrs.f90", "PW/src/ewald.f90")
RUST = (*(path for path in fixed.RUST if path != "tools/electrons_probe.rs"), "tools/scf_probe.rs",
        "src/pw/self_consistency.rs", "src/pw/mix.rs", "src/lattice/rgen.rs",
        *(f"src/xc/{file}.rs" for file in ("drivers_lda", "params", "exch_lda", "corr_lda", "constants_l")))
ROUTINES = ("ewald","v_h","v_xc","v_of_rho","set_vrs","mix_rho","mix_type_AXPY","rho_ddot",
            "electrons_scf","delta_e","delta_escf")
STAGES = dict(steps=1, energies=800, vtxc=1, field_charge=1, potential=512)
for name in ("eigenvalues","occupancies","fermi_and_band","charge","rho_r","rho_g"):
    STAGES[name] = fixed.STAGES[name]
WIDTH = sum(STAGES.values()) + 4*fixed.N*fixed.M
EXACT = {"steps", "occupancies"}
# All 8 energies at each iteration, including dr2. Exact stopping step and
# convergence side, plus a separate density, subspace and residual check.
TOL = dict.fromkeys(STAGES, 1.e-7)
TOL.update(charge=2.e-10, field_charge=2.e-10, potential=2.e-6)
TR2 = 1.e-10

BOUNDARY = """
module martyna_tuckerman
  logical,parameter :: do_comp_mt=.false.
  double precision,external :: wg_corr_ewald
  external wg_corr_h
end module
module Coul_cut_2D
  logical,parameter :: do_cutoff_2D=.false.
  double precision,external :: cutoff_ewald
  external cutoff_hartree
end module
module esm
  logical,parameter :: do_comp_esm=.false.
  character(3),parameter :: esm_bc='pbc'
  external esm_hartree
end module
"""

DECLARATIONS = """
  real(dp),external :: ewald
  real(dp) :: ehart,ewld,etxc,vtxc,deband,descf,dr2,etot,demet,etxcc,charge
  real(dp) :: history(8,100),vin(nnr),vltot(nnr),unused(nnr),rin(nnr),betamix(1,1),work(1),gamma0
  integer :: iter,info,ipiv(1)
  logical :: conv,first_solve
  real(dp) :: ethr,tr2_min
  complex(dp) :: in_g(ngm_g,1),res(ngm_g,1),df(ngm_g,1),dv(ngm_g,1),old_r(ngm_g,1),old_in(ngm_g,1)
"""

START = """
    ewld=ewald(8.0_dp,1,1,ityp,[nelec],bg,bg,tau,omega,g,gg,ngm,gcutm,gstart,.false.,strf)
    vltot=vrs(:,1)
    history=0
    demet=0
    etxcc=0
    rin=nelec/omega
    call rho_r2g(dffts,rin,in_g)
    call field(rin,in_g,vin)
    ethr=p(7)
    do iter=1,100
      if (iter==2) ethr=1.0e-2_dp
      if (iter>1) ethr=max(min(ethr,0.1_dp*dr2/max(1.0_dp,nelec)),1.0e-13_dp)
      first_solve=iter==1
      scf_step: do
      tr2_min=0.0_dp
      if(first_solve) tr2_min=ethr*max(1.0_dp,nelec)
      call set_vrs(vrs,vltot,vin,unused,unused,nnr,1,.false.)
"""

UPDATE = """
      deband=-sum(rho*vin)
      deband=omega*deband/nnr
      res=rhog
      call axpy(-1.0_dp,in_g,res)
      dr2=metric(res,res)
      if(first_solve.and.dr2<tr2_min) then
        first_solve=.false.
        ethr=max(0.1_dp*dr2/max(1.0_dp,nelec),1.0e-13_dp)
        cycle scf_step
      endif
      exit scf_step
      enddo scf_step
      conv=dr2<1.0e-10_dp
      if (conv) then
        call field(rho,rhog,vin)
        descf=0
      else
        if (iter>1) then
          df=old_r
          dv=old_in
          call axpy(-1.0_dp,res,df)
          call axpy(-1.0_dp,in_g,dv)
        endif
        old_r=res
        old_in=in_g
        if (iter>1) then
          betamix(1,1)=metric(df,df)
          call dsytrf('U',1,betamix,1,ipiv,work,1,info)
          if (info/=0) error stop 'singular mixing factor'
          call dsytri('U',1,betamix,1,ipiv,work,info)
          if (info/=0) error stop 'singular mixing inverse'
          work(1)=metric(df,res)
          gamma0=dot_product(betamix(:,1),work)
          call axpy(-gamma0,dv,in_g)
          call axpy(-gamma0,df,res)
        endif
        call axpy(0.3_dp,res,in_g)
        call rho_g2r(dffts,in_g(:,1),rin)
        call field(rin,in_g,vin)
        descf=-sum((rin-rho)*vin)
        descf=omega*descf/nnr
      endif
      @TOTAL@
      history(:,iter)=[eband,etxc,ehart,ewld,deband,descf,etot,dr2]
      if(conv) exit
    enddo
    if(.not.conv) error stop 'unconverged original SCF'
    values=[real(iter,dp),history,vtxc,charge,vin,et,wg,ef,eband,omega*real(rhog(1,1),dp), &
         rho,transfer([rhog,psi,hpsi],p,2*(ngm+2*n*m))]
"""

FIELDS = """
  subroutine field(density,rhog_in,v)
    use qe_drivers_lda_lsda,only: xc_lda
    use dft_setting_params,only: iexch,icorr
    use constants,only: e2
    real(dp) :: density(nnr),v(nnr,1),ex(nnr),ec(nnr),vx(nnr,1),vc(nnr,1),rho_core(nnr),rhoneg1
    complex(dp) :: rhog_in(ngm_g,1)
    type scalar
      real(dp) :: of_r(nnr,1)
    end type
    type(scalar) :: rho
    integer :: ir,dfftp_nnr
    dfftp_nnr=nnr
    rho%of_r(:,1)=density
    rho_core=0
    rhoneg1=0
    iexch=1
    icorr=1
    etxc=0
    vtxc=0
    call xc_lda(nnr,density,ex,ec,vx,vc)
    @XC@
    call v_h(rhog_in,ehart,charge,v)
  end subroutine
  subroutine axpy(a,u,w)
    real(dp) :: a
    complex(dp) :: u(ngm_g,1),w(ngm_g,1)
    w=w+a*u
  end subroutine
  real(dp) function metric(a,b)
    use constants,only: e2,fpi
    complex(dp) :: a(ngm_g,1),b(ngm_g,1)
    type field_type
      complex(dp) :: of_g(ngm_g,1)
    end type
    type(field_type) :: rho1,rho2
    integer :: ig,gf
    real(dp) :: fac,rho_ddot
    rho1%of_g=a
    rho2%of_g=b
    gf=ngm
    @METRIC@
    metric=rho_ddot
  end function
"""


def lines(source, report, path, *ranges):
    text = original(source, report, path).splitlines(keepends=True)
    report.setdefault("active_serial_lines", {})[path] = ranges
    return "".join("".join(text[a-1:b]) for a,b in ranges)


def reference_driver(source, report):
    # The host only connects the scalar branches. Use the pinned Hartree,
    # Ewald, XClib and set_vrs procedures and the original scalar reductions.
    driver = fixed.reference_driver(source, report)
    driver = driver.replace("psi,p(7),et", "psi,ethr,et")
    driver = BOUNDARY + driver.replace("  integer :: gstart", "  integer :: ngm\n  real(dp) :: gg(179)\n  integer :: gstart")
    driver = driver.replace("n,nt,ir,ngm,ig_l2g", "n,nt,ir,ig_l2g").replace("bg(3,3),gg(ngm_g),vloc", "bg(3,3),vloc")
    driver = driver.replace("  npol=1\n", DECLARATIONS + "  npol=1\n")
    driver = driver.replace("    call h_psi(lda,n,m,psi,first)", "    dfftp=dffts\n" + START)
    total = lines(source, report, "PW/src/electrons.f90", (1037,1037))
    driver = driver.replace(fixed.between(driver, "    values=[real([n,nkb]", "    write(output_unit"), UPDATE.replace("@TOTAL@",total))
    xc = lines(source, report, "PW/src/v_of_rho.f90", (466,472), (548,549))
    metric = lines(source, report, "PW/src/mix_rho.f90", (1084,1086), (1122,1127), (1134,1134), (1154,1154))
    fields = FIELDS.replace("@XC@",xc).replace("@METRIC@",metric)
    driver = driver.replace("end program local_action", fields + "end program local_action")
    return driver + selected(source, report, "PW/src/v_of_rho.f90", "hartree_lines", "v_h")


def converged(record):
    steps = harness.bits_float(record[0])
    if not steps.is_integer() or not 1 <= steps <= 100:
        return False
    for index in range(1, int(steps)+1):
        dr2 = harness.bits_float(record[index*8])
        if not math.isfinite(dr2) or dr2 < 0 or (dr2 < TR2) != (index == steps):
            return False
    return not any(record[1+8*int(steps):801])


def final_state(record):
    steps = int(harness.bits_float(record[0]))
    return dict(steps=steps, total_energy=f"{record[8*steps-1]:016x}", dr2=f"{record[8*steps]:016x}")


def compare(cases, expected, actual):
    result = fixed.compare(cases, expected, actual, stages=STAGES, tol=TOL, exact=EXACT, validate=converged)
    result["converged_states"] = [
        dict(case=i, reference=final_state(ref), rust=final_state(got))
        for i, (ref, got) in enumerate(zip(expected, actual, strict=True))
        if converged(ref) and converged(got)
    ]
    return result


def main():
    return fixed.check_state(__doc__, __file__, RUST, SOURCES, WIDTH, ROUTINES, reference_driver,
                             compare, TOL, EXACT, "Slater/PZ LDA override, uniform input, one history, 0.3 mixing, tr2=1e-10")


if __name__=="__main__":
    harness.cli(main, "PW serial SCF")
