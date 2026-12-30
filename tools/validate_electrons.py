#!/usr/bin/env python3
"""Compare an Ar NC Hamiltonian, occupied subspace and density from the same UPF and trial bands."""
from functools import partial
import math
import random

import oracle as harness
import validate_davidson as dav
import validate_projectors as proj
import validate_pw_action as pw
from validate_smearing import selected


BEFORE = tuple(dict.fromkeys((*pw.CORE, *proj.SOURCES, *dav.SOURCES)))
SOURCES = (*BEFORE, *pw.PW, "Modules/fft_rho.f90", "PW/src/iweights.f90", "PW/src/usnldiag.f90",
           *("FFTXlib/src/" + name for name in pw.PROVIDER))
RUST = tuple(dict.fromkeys(("tools/electrons_probe.rs", "tools/nc_probe.rs", "src/pw/electrons.rs", "src/pw/fft_rho.rs",
                            "src/pw/iweights.rs", "src/pw/sumkg.rs",
                            *(path for path in (*pw.RUST, *proj.RUST, *dav.RUST) if path.startswith("src/")))))
ROUTINES = ("usnldiag", "usnldiag_k", "diag_bands_k", "e_band", "get_rho_k", "sum_band_k",
            "rho_r2g_1spin", "rho_g2r_1spin", "cfft3d", "fftx_threed2oned", "fftx_oned2threed", "setlocal")
# The cutoff permits 24 active waves at each selected k and 179 density vectors.
N, M = 24, 4
STAGES = dict(basis=3+N, kinetic=N, coupling=64, projectors=2*N*8, ionic=513,
              h_diag=N, s_diag=N, initial_action=2*N*M, eigenvalues=M, occupancies=M,
              fermi_and_band=2, charge=1, rho_r=512, rho_g=358)
WIDTH = sum(STAGES.values())+4*N*M
ETHR = 1.e-13
# Different FFT and reduced eigensolver providers. Compare the linear
# operator before iteration, then allow O(sqrt(ethr)) in the eigenvectors.
TOL = dict.fromkeys(STAGES, 2.e-12)
TOL.update(eigenvalues=5.e-10, fermi_and_band=5.e-10, charge=2.e-10, rho_r=1.e-7, rho_g=1.e-7)
PAIR = dict(projector_tol=2.e-6, norm_tol=2.e-10, residual_tol=2.e-6)
EXACT = {"basis", "coupling", "s_diag", "occupancies"}

PROGRAM = """
program local_action
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use recvec_subs, only: ggen
  use fft_base, only: dffts,dfftp
  use fft_wave, only: wave_g2r
  use fft_rho, only: rho_r2g,rho_g2r
  use noncollin_module, only: npol,noncolin,colin_mag,domag,lspinorb,nspin_mag
  use wvfct
  use gvect
  use klist
  use cell_base, only: tpiba2,omega,tpiba
  use scf, only: vrs,v_of_0
  use g_psi_mod, only: h_diag,s_diag
  @UPF_USES@
  implicit none
  integer,parameter :: ntyp=1,m=4,lda=24,nx=8,ny=8,nz=8,nnr=512,ngm_g=179,ik=1
  real(dp),parameter :: gcutm=12.5_dp,gcutw=3.125_dp
  character(4096) :: filename
  integer :: ierr,status,n,nt,ir,ngm,ig_l2g(ngm_g),s(3,3,48),t_rev(48),i
  integer :: btype(m),notcnv,dav_iter,nhpsi,ntry
  integer,external :: n_plane_waves
  real(dp),external :: e_band
  external :: h_psi,g_psi,s_psi_disabled
  integer(i8b) :: bits(7+2*lda*m)
  real(dp) :: p(size(bits)),bg(3,3),gg(ngm_g),vloc(ngm_g),ef,eband,nelec,rho(nnr)
  real(dp),allocatable :: values(:)
  complex(dp) :: psi(lda,m),hpsi(lda,m),spsi(lda,m),first(lda,m),psic(nnr)
  complex(dp) :: strf(ngm_g,1),aux(ngm_g),rhog(ngm_g,1)
  @SETUP@
  nspin_mag=1
  lspinorb=.false.
  tpiba2=tpiba**2
  @READ_UPF@
  qq_at=0.0_dp
  nelec=upf(1)%zp
  call init_tab_beta(sqrt(gcutw*tpiba2),omega,0,ierr)
  if (ierr/=0) error stop 'beta table'
  call init_tab_vloc(sqrt(gcutm*tpiba2),.false.,omega,0,ierr)
  if (ierr/=0) error stop 'local table'
  call allocate_bec_type(nkb,2*m,becp)
  allocate(vrs(nnr,1),xk(3,1),g(3,ngm_g),mill(3,ngm_g),g2kin(lda),h_diag(lda,1),s_diag(lda,1))
  nks=1
  nbnd=m
  btype=1
  @GRID@
  dfftp=dffts
  call ggen(dffts,.false.,bg,bg,gcutm,ngm_g,ngm,g,gg,mill,ig_l2g,gstart)
  call vloc_of_g(1,ngm,gg,tpiba2,.false.,omega,vloc)
  do
    read(input_unit,'(*(Z16,1X))',iostat=status) bits
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid electronic case'
    p=transfer(bits,p)
    xk(:,1)=p(1:3)
    tau(:,1)=p(4:6)
    psi=reshape(transfer(p(8:),psi),shape(psi))
    @KPOINT@
    if (n/=lda) error stop 'wrong basis size'
    call g2_kin(ik)
    call struc_fact(nat,tau,ntyp,ityp,ngm,g,bg,nx,ny,nz,strf,eigts1,eigts2,eigts3)
    call init_us_2(n,igk_k(:,ik),xk(:,ik),vkb)
    aux=vloc*strf(:,1)
    v_of_0=real(aux(1),dp)
    call rho_g2r(dffts,aux,vrs(:,1))
    call usnldiag(n,1,h_diag,s_diag)
    call h_psi(lda,n,m,psi,first)
    do ntry=1,6
      call cegterg(h_psi,s_psi_disabled,.false.,g_psi,n,lda,m,2*m,1,psi,p(7),et(:,1),btype,notcnv,.false.,dav_iter,nhpsi)
      if (notcnv==0) exit
    enddo
    if (notcnv/=0) error stop 'unconverged reference bands'
    call h_psi(lda,n,m,psi,hpsi)
    call s_psi(lda,n,m,psi,spsi)
    if (any(spsi/=psi)) error stop 'NC overlap'
    call iweights(1,[2.0_dp],m,nelec,et,ef,wg,0,[1])
    eband=e_band()
    rho=0.0_dp
    do i=1,m
      call wave_g2r(psi(:,i:i),psic,dffts,igk=igk_k(:,ik))
      call get_rho_k(rho,nnr,wg(i,1)/omega,psic)
    enddo
    call rho_r2g(dffts,rho,rhog)
    call rho_g2r(dffts,rhog(:,1),rho)
    values=[real([n,nkb],dp),nelec,real(igk_k(:,ik),dp),g2kin,deeq,transfer(vkb,p,2*n*nkb), &
         v_of_0,vrs,h_diag,s_diag,transfer(first,p,2*n*m),et,wg,ef,eband,omega*real(rhog(1,1),dp), &
         rho,transfer([rhog,psi,hpsi],p,2*(ngm+2*n*m))]
    write(output_unit,'(*(Z16.16,1X))') transfer(values,bits,size(values))
    deallocate(igk_k,ngk)
  enddo
contains
@RHO@
end program local_action
"""


def between(text, start, stop):
    begin = text.index(start)
    return text[begin:text.index(stop, begin)]


def reference_driver(source, report):
    # Combine the same radial data, FFT, projection and solver hosts. No
    # Rust intermediate, fitted potential or precomputed matrix is supplied.
    modules, driver, guards = proj.reference_driver(source, report, integrated=True)
    state = pw.STATE.replace(between(pw.STATE, "module becmod", "module bp"), "")
    state = state.replace("module control_flags\n", between(proj.PRELUDE, "module control_flags", "  logical,parameter"))
    state = state.replace("many_fft=1, offload_type=0", "many_fft=1")
    state = state.replace("me_bgrp=0,", "me_bgrp=0, nproc_bgrp=1,")
    state = state.replace("integer :: npwx, current_k", "integer :: npwx, current_k, nbnd\n  real(dp) :: et(4,1),wg(4,1)")
    state = state.replace("integer :: gstart", """integer :: gstart
  integer, allocatable :: mill(:,:)
  complex(dp) :: eigts1(-8:8,1),eigts2(-8:8,1),eigts3(-8:8,1)""")
    state = state.replace("  real(dp) :: tpiba2", between(proj.PRELUDE, "  use constants, only: tpi", "end module") + "  real(dp) :: tpiba2")
    state = state.replace("real(dp), allocatable :: vrs", "real(dp) :: v_of_0\n  real(dp), allocatable :: vrs")
    state = state.replace("external invfft_orbital_gamma", "external s_psir_gamma, s_psir_k, invfft_orbital_gamma")
    state += between(proj.PRELUDE, "module atom", "module gvect")
    state += between(proj.PRELUDE, "module wavefunctions", "module realus") + modules + dav.reference(source, report)
    program = PROGRAM.replace("@UPF_USES@", between(driver, "  use ions_base", "  implicit none"))
    program = program.replace("@SETUP@", between(driver, "  REAL(DP), parameter :: rcut", "  call get_environment_variable")
                              + between(pw.DRIVER, "  npol=1", "  do\n    read"))
    program = program.replace("@READ_UPF@", between(driver, "  call get_environment_variable", "  call init_tab_beta"))
    grid = between(pw.DRIVER, "    dffts%nr1=nx", "    allocate(g(3,ngm)")
    grid += "    dffts%rho_clock_label='rho'\n"
    program = program.replace("@GRID@", grid).replace("@KPOINT@", between(pw.DRIVER, "    npwx=n_plane_waves", "    if (n>lda"))
    body = proj.original(source, report, "PW/src/sum_band.f90")
    rho = between(body, "     SUBROUTINE get_rho_k(", "     END SUBROUTINE get_rho_k") + "     END SUBROUTINE get_rho_k\n"
    program = program.replace("@RHO@", rho) + selected(source, report, "PW/src/sum_band.f90", "band_lines", "e_band")
    program += guards + pw.DRIVER[pw.DRIVER.index("subroutine infomsg"):]
    disabled = [name for name in pw.DISABLED if name not in ("calbec", "add_vuspsi", "divide_all")]
    return pw.reference_driver(source, report, state=state, program=program, disabled=disabled)


def configure(work, files):
    return [*dav.units(work, files), *dav.LIBS]


def corpus(seed):
    rng = random.Random(seed)
    for k in ((.25, .125, .0625), (.125, .25, .1875)):
        for tau in ((0., 0., 0.), (.125, .0625, .25)):
            vectors = [rng.uniform(-1., 1.) for _ in range(2*N*M)]
            yield tuple(map(harness.float_bits, (*k, *tau, ETHR, *vectors)))


def observations(record, stages):
    i = sum(stages.values())
    columns = [dav.complex_values(record[j:j+2*N*M]) for j in (i, i+2*N*M)]
    e = sum(list(stages.values())[:list(stages).index("eigenvalues")])
    return dav.eigen_observables(N, N, [harness.bits_float(x) for x in record[e:e+M]], *columns)


def compare(cases, expected, actual, *, stages=STAGES, tol=TOL, exact=EXACT, validate=None):
    failed = 0
    maxima = {}
    width = sum(stages.values())+4*N*M
    examples = []
    for i, (_, ref, got) in enumerate(zip(cases, expected, actual, strict=True)):
        if len(ref) != width or len(got) != width:
            raise ValueError("incomplete wave functions or Hamiltonian actions")
        checks = dav.compare_eigenpairs(observations(ref, stages), observations(got, stages), **PAIR)
        ok = checks.pop("passed")
        offset = 0
        if validate:
            ok = validate(ref) and validate(got) and ok
        for stage, length in stages.items():
            checks[stage] = 0.
            for j in range(offset, offset+length):
                a, b = ref[j], got[j]
                passed, error = harness.finite_match(a, b, tol[stage])
                if stage in exact:
                    passed = passed and a == b
                if stage == "charge":
                    passed = passed and all(harness.finite_match(harness.float_bits(8.), x, tol[stage])[0] for x in (a,b))
                if math.isfinite(error):
                    checks[stage] = max(checks[stage], error)
                if not passed:
                    ok = False
                    if len(examples)<8:
                        examples.append(dict(case=i, stage=stage, field=j-offset, reference=f"{a:016x}", rust=f"{b:016x}"))
            offset += length
        for key, value in checks.items():
            maxima[key] = max(maxima.get(key,0.), value)
        failed += not ok
    return dict(cases=len(cases), failed_cases=failed, output_values=sum(len(row) for row in actual),
                stage_values={k:n*len(cases) for k,n in stages.items()},
                maximum_errors=maxima, failure_examples=examples)


def check_state(doc, file, files, sources, width, routines, generate, check, tol, exact, scope):
    args, source, compiler, env = harness.prepare(harness.comparison_parser(doc, seed=0x455643), serial=True, c_locale=True)
    cases = list(corpus(args.seed))
    inputs = "".join(" ".join(f"{word:016x}" for word in case) + "\n" for case in cases)
    report = harness.metadata(compiler, env, file, files)
    helpers = ("tools/validate_" + name + ".py" for name in ("davidson","projectors","pw_action","smearing","upf"))
    report["comparison_tools_sha256"].update(harness.source_hashes(helpers))
    if file != __file__:
        report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_electrons.py",)))
    proj.prepare_input(source, report, env)
    driver = generate(source, report)
    report.update(seed=args.seed, cases=len(cases), comparisons=[], routines=routines,
                  corpus_sha256=harness.sha(inputs.encode()), oracle_driver_sha256=harness.sha(driver.encode()),
                  libraries=dav.LIBS, ethr=ETHR,
                  acceptance=dict(scaled=tol, exact=sorted(exact), eigenpairs=PAIR),
                  scope=scope)
    harness.fixed_observations(args, source, compiler, env, report, validator=file, width=width,
                            sources=sources, driver=driver, cases=cases, inputs=inputs,
                            compare=check, build=partial(pw.build, configure=configure),
                            flags=("-cpp","-D__FFTW","-ffree-line-length-none","-fallow-argument-mismatch",
                                   "-DMYDGEMM=DGEMM","-DMYDGEMV=DGEMV","-DMYZGEMM=ZGEMM","-DMYZGEMV=ZGEMV",
                                   *harness.FP_FLAGS,*harness.SECTION_FLAGS))
    return harness.finish(args,report)


def main():
    return check_state(__doc__, __file__, RUST, SOURCES, WIDTH, ROUTINES, reference_driver,
                       compare, TOL, EXACT, "Fixed ionic potential, Ar NC, 4 occupied bands, one complex k point per cell")


if __name__=="__main__":
    harness.cli(main,"PW fixed electronic state")
