#!/usr/bin/env python3
"""Check the serial plane-wave basis, sparse FFT, local potential and Hamiltonian against QE."""
from collections import Counter
import math
import random
import sys

import oracle as harness
from validate_smearing import ERROR_DRIVER, POOL_SOURCES, selected


# Compare each Fourier component at a fixed tolerance for bounded inputs on
# the small power-of-two grids below. The provider may factor a line differently.
TOL = 256 * sys.float_info.epsilon
FFT = ("fft_param", "fft_error", "fft_support", "stick_base", "fft_types", "fft_ggen",
       "fftw_interfaces", "fft_scalar.FFTW", "fft_scalar", "fft_buffers",
       "fft_smallbox_type", "fft_smallbox", "fft_interfaces", "fft_scatter",
       "fft_scatter_2d", "fft_parallel", "fft_parallel_2d", "fft_fwinv", "fft_helper_subroutines")
PROVIDER = ("fft_stick.c", "fftw.c", "fftw_dp.c", "fftw_sp.c", "fftw.h",
            "fftw_dp.h", "fftw_sp.h", "konst.h")
CORE = ("Modules/kind.f90", "Modules/parameters.f90", "Modules/constants.f90", "Modules/noncol.f90",
        *POOL_SOURCES, "Modules/sort.f90", "Modules/cryst_to_car.f90",
        *("FFTXlib/src/" + name + ".f90" for name in FFT), "Modules/recvec_subs.f90")
PW = ("Modules/fft_wave.f90", "PW/src/gk_sort.f90", "PW/src/n_plane_waves.f90",
      "PW/src/g2_kin.f90", "PW/src/vloc_psi_acc.f90", "PW/src/h_psi.f90")
SOURCES = (*CORE, *PW, *("FFTXlib/src/" + name for name in PROVIDER))
RUST = ("src/precision.rs", "src/constants.rs", "src/cell/mod.rs", "src/fortran/array.rs",
        "src/fortran/mod.rs", "src/sort.rs", "tools/pw_action_probe.rs",
        *(f"src/pw/{p}.rs" for p in ("mod", "geometry", "kinetic", "input", "fft_types", "fft_ggen",
                                    "fft_support", "fft_param", "gk_sort", "klist", "recvec_subs",
                                    "fft_wave", "fft_scalar_FFTW", "fft_helper_subroutines", "hamiltonian")))

# Only state used by the selected CPU path is allocated. The complete
# h_psi.f90 and vloc_psi_acc.f90 translation units are compiled unchanged.
STATE = """
module control_flags
  logical, parameter :: gamma_only=.false., use_gpu=.false., scissor=.false.
  integer, parameter :: many_fft=1, offload_type=0
end module
module mp_bands
  logical, parameter :: use_bgrp_in_hpsi=.false.
  integer, parameter :: me_bgrp=0, inter_bgrp_comm=0, intra_bgrp_comm=0
end module
module fft_base
  use fft_types, only: fft_type_descriptor
  type(fft_type_descriptor) :: dffts, dfftp
end module
module wvfct
  use kinds, only: DP
  integer :: npwx, current_k
  real(dp), allocatable :: g2kin(:)
end module
module gvect
  use kinds, only: DP
  real(dp), allocatable :: g(:,:)
  integer :: gstart
end module
module klist
  use kinds, only: DP
  integer :: nks
  real(dp), allocatable :: xk(:,:)
  integer, allocatable :: ngk(:), igk_k(:,:)
contains
@IGK@
end module
module cell_base
  use kinds, only: DP
  real(dp) :: tpiba2
end module
module gvecw
  use kinds, only: DP
  real(dp), parameter :: ecfixed=0, qcutz=0, q2sigma=1
end module
module lsda_mod
  integer, parameter :: current_spin=1, nspin=1
end module
module scf
  use kinds, only: DP
  real(dp), allocatable :: vrs(:,:)
end module
module becmod
  use kinds, only: DP
  type bec_type
    real(dp), allocatable :: r(:,:)
  end type
  type(bec_type) :: becp
  external calbec
end module
module uspp
  use kinds, only: DP
  integer, parameter :: nkb=0
  complex(dp), allocatable :: vkb(:,:)
end module
module bp
  use kinds, only: DP
  logical, parameter :: lelfield=.false., l3dstring=.false.
  integer :: gdir
  real(dp) :: efield, efield_cry(3)
end module
module ldaU
  logical, parameter :: lda_plus_u=.false.
end module
module realus
  logical, parameter :: real_space=.false.
  external invfft_orbital_gamma, invfft_orbital_k, calbec_rs_gamma, calbec_rs_k, &
           add_vuspsir_gamma, add_vuspsir_k, v_loc_psir_inplace
contains
@REALUS@
end module
module sci_mod
  external p_psi
end module
module exx
  logical, parameter :: use_ace=.false.
  external vexx, vexxace_gamma, vexxace_k, vexxace_gamma_gpu, vexxace_k_gpu
end module
module xc_lib
contains
  logical function exx_is_active()
    exx_is_active=.false.
  end function
  logical function xclib_dft_is(name)
    character(*) :: name
    if (name/='meta') error stop 'unexpected DFT query'
    xclib_dft_is=.false.
  end function
end module
"""
DISABLED = ("divide_all", "calbec", "p_psi", "vexx", "vexxace_gamma", "vexxace_k", "vexxace_gamma_gpu",
            "vexxace_k_gpu", "invfft_orbital_gamma", "invfft_orbital_k", "calbec_rs_gamma", "calbec_rs_k",
            "add_vuspsir_gamma", "add_vuspsir_k", "v_loc_psir_inplace", "vloc_psi_tg_gamma",
            "vloc_psi_tg_k", "vloc_psi_tg_nc", "add_vuspsi", "add_vuspsi_acc", "vhpsi",
            "h_psi_meta", "h_epsi_her_apply")
DRIVER = """
program local_action
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use recvec_subs, only: ggen
  use fft_base, only: dffts
  use fft_wave, only: wave_g2r, wave_r2g
  use noncollin_module, only: npol,noncolin,colin_mag,domag
  use wvfct
  use gvect
  use klist
  use cell_base, only: tpiba2
  use scf, only: vrs
  implicit none
  integer :: nx,ny,nz,nnr,ngm,ngm_g,nk1,k1,ik,m,lda,n,status,i,j
  integer :: s(3,3,48),t_rev(48)
  integer, external :: n_plane_waves
  integer(i8b) :: header(12)
  integer(i8b), allocatable :: bits(:)
  integer, allocatable :: mill(:,:),ig_l2g(:)
  real(dp) :: p(12),bg(3,3),gcutm,gcutw
  real(dp), allocatable :: gg(:),wk(:),values(:)
  complex(dp), allocatable :: psi(:,:),hpsi(:,:),local(:,:),psic(:),back(:,:),realspace(:)
  npol=1
  noncolin=.false.
  colin_mag=0
  domag=.false.
  bg=0
  s=0
  t_rev=0
  do i=1,3
    bg(i,i)=1
    s(i,i,1)=1
  enddo
  do
    read(input_unit,'(12(Z16,1X))',iostat=status) header
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid action header'
    p=transfer(header,p)
    nx=int(p(1))
    ny=int(p(2))
    nz=int(p(3))
    ngm_g=int(p(4))
    nk1=int(p(5))
    k1=int(p(6))
    ik=int(p(7))
    m=int(p(8))
    lda=int(p(9))
    gcutm=p(10)
    gcutw=p(11)
    tpiba2=p(12)
    nnr=nx*ny*nz
    allocate(bits(nnr+2*lda*m),vrs(nnr,1),psi(lda,m),hpsi(lda,m),local(lda,m))
    read(input_unit,'(*(Z16,1X))') bits
    vrs(:,1)=transfer(bits(:nnr),vrs)
    psi=reshape(transfer(bits(nnr+1:),psi),[lda,m])
    allocate(xk(3,nk1),wk(nk1))
    call kpoint_grid(1,.true.,.false.,s,t_rev,bg,nk1,k1,0,0,nk1,1,1,nks,xk,wk)
    if (ik>nks) error stop 'invalid representative'
    dffts%nr1=nx
    dffts%nr2=ny
    dffts%nr3=nz
    dffts%nr1x=nx
    dffts%nr2x=ny
    dffts%nr3x=nz
    dffts%lpara=.false.
    dffts%lgamma=.false.
    dffts%has_task_groups=.false.
    dffts%use_pencil_decomposition=.false.
    dffts%wave_clock_label='wave'
    dffts%nnr=nnr
    dffts%ngw=ngm_g
    dffts%ngm=ngm_g
    allocate(dffts%isind(nx*ny),dffts%iplw(nx))
    dffts%isind=1
    dffts%iplw=1
    ngm=ngm_g
    allocate(g(3,ngm),gg(ngm),mill(3,ngm),ig_l2g(ngm))
    call ggen(dffts,.false.,bg,bg,gcutm,ngm_g,ngm,g,gg,mill,ig_l2g,gstart)
    npwx=n_plane_waves(gcutw,nks,xk,g,ngm)
    call init_igk(npwx,ngm,g,gcutw)
    current_k=ik
    n=ngk(ik)
    if (n>lda.or.n<1) error stop 'invalid plane-wave count'
    allocate(g2kin(n),psic(nnr),realspace(nnr),back(n,1))
    call g2_kin(ik)
    call wave_g2r(psi(1:n,1:1),psic,dffts,igk=igk_k(:,ik))
    realspace=psic
    call wave_r2g(psic,back,dffts,igk=igk_k(:,ik))
    local=(0.0_dp,0.0_dp)
    call vloc_psi_k_acc(lda,n,m,psi,vrs(1,1),local)
    call h_psi(lda,n,m,psi,hpsi)
    values=[real([nks,npwx,n,igk_k(1:n,ik)],dp),g2kin,real(dffts%nl(igk_k(1:n,ik)),dp), &
            g,xk(:,ik),wk(ik),transfer([realspace,back,local(1:n,:),hpsi],p,2*(nnr+n+n*m+lda*m))]
    write(output_unit,'(*(Z16.16,1X))') transfer(values,bits,size(values))
    deallocate(values,bits,xk,wk,g,gg,mill,ig_l2g,igk_k,ngk,g2kin,vrs,psi,hpsi,local,psic,realspace,back)
    deallocate(dffts%isind,dffts%iplw,dffts%nl)
  enddo
end program

subroutine infomsg(routine,message)
  implicit none
  character(*) :: routine,message
  if (routine/='gk_sort') error stop 'unexpected informational message'
end subroutine
"""


REALUS = "".join(f"""  subroutine fwfft_orbital_{kind}(hpsi,ibnd,m,add_to_orbital)
    use kinds, only: dp
    complex(dp) :: hpsi(*)
    integer :: ibnd,m
    logical :: add_to_orbital
    error stop 'unexpected real-space projector'
  end subroutine
""" for kind in ("gamma", "k"))
CLOCKS = "".join(f"subroutine {name}(label)\n  character(*) :: label\nend subroutine\n"
                     for name in ("start_clock", "stop_clock"))


def reference_driver(source, report, *, state=STATE, program=DRIVER, disabled=DISABLED):
    igk = selected(source, report, "PW/src/pwcom.f90", "index_lines", "init_igk")
    grid = selected(source, report, "PW/src/kpoint_grid.f90", "grid_lines", "kpoint_grid")
    guards = "".join(f"subroutine {name}()\n  error stop 'unexpected {name}'\nend subroutine\n"
                     for name in disabled)
    return state.replace("@IGK@", igk).replace("@REALUS@", REALUS) + program + grid + CLOCKS + guards + ERROR_DRIVER


def build(compiler, work, files, env, options, executable, *, configure=None):
    # Insert declarations before compiling their consumers. The numerical
    # translation units and the original FFT implementation stay unmodified.
    path = work / "driver.f90"
    state, body = path.read_text().split("program local_action\n", 1)
    (work / "state.f90").write_text(state)
    path.write_text("program local_action\n" + body)
    units = configure(work, files) if configure else [p for p in files if not p.endswith(".h")]
    units.insert(units.index("fft_wave.f90"), "state.f90")
    harness.compile_program(compiler, work, units, env, options, executable)


def corpus(seed):
    rng = random.Random(seed)
    # Counts are the full cubic reciprocal shells through squared radii
    # 1, 2 and 3. Even grids exclude the half-grid Miller indices.
    for grid in ((4, 4, 4), (8, 4, 4), (4, 8, 4), (4, 4, 8), (8, 8, 8)):
        nnr = math.prod(grid)
        for nk1, k1, ik in ((1, 0, 1), (4, 0, 2), (4, 0, 3), (4, 1, 1), (4, 1, 2)):
            for mode, (gcutm, ngm, gcutw) in enumerate(((1.5, 7, 0.5), (2.5, 19, 1.0), (3.5, 27, 1.75))):
                m = mode + 1
                lda = ngm + 2
                header = (*grid, ngm, nk1, k1, ik, m, lda, gcutm, gcutw, 1.375)
                v = ([0.] * nnr if mode == 0 else [0.75] * nnr if mode == 1
                     else [rng.uniform(-1., 1.) for _ in range(nnr)])
                psi = [rng.uniform(-1., 1.) for _ in range(2 * m * lda)]
                yield header, tuple(map(harness.float_bits, (*header, *v, *psi)))


def layout(header, n):
    nx, ny, nz, ngm, _, _, _, m, lda, *_ = header
    if not 1 <= n <= min(lda, ngm):
        raise ValueError("plane-wave count outside the supplied G sphere")
    return dict(basis=7 + 3 * (ngm + n), real_space=2 * nx * ny * nz, round_trip=2 * n,
                local=2 * n * m, hpsi=2 * lda * m)


def parse_output(output, cases):
    records = []
    for line, case in zip(output.splitlines(), cases, strict=True):
        count = harness.bits_float(int(line.split(None, 3)[2], 16))
        if not count.is_integer():
            raise ValueError("nonintegral plane-wave count")
        sizes = layout(case[0], int(count))
        words, = harness.parse_hex_records(line, [case], width=sum(sizes.values()))
        records.append((sizes, words))
    return records


def compare(cases, expected, actual):
    def layout(case, wanted, result):
        sizes, ref = wanted
        observed, got = result
        if sizes != observed:
            raise ValueError("different number of plane waves")
        return sizes, ref, got, int(harness.bits_float(ref[2])), case[0][8]

    return compare_stages(cases, expected, actual, tol=TOL, exact_stages={"basis"},
                          padded={"hpsi"}, layout_for=layout)


def compare_stages(cases, expected, actual, *, tol, exact_stages, padded, layout_for):
    """Check ordered PW arrays and retain strict comparisons for copies and padding."""
    totals = Counter()
    maxima = Counter()
    failures = exact = 0
    examples = []
    for i, item in enumerate(zip(cases, expected, actual, strict=True)):
        sizes, ref, got, n, lda = layout_for(*item)
        if sum(sizes.values()) != len(ref) or len(ref) != len(got):
            raise ValueError(f"wrong output extent in case {i}")
        offset = 0
        failed = False
        for stage, length in sizes.items():
            totals[stage] += length
            for j in range(length):
                left, right = ref[offset + j], got[offset + j]
                exact += left == right
                if stage in exact_stages or (stage in padded and (j // 2) % lda >= n):
                    ok = left == right
                else:
                    ok, error = harness.finite_match(left, right, tol)
                    if math.isfinite(error):
                        maxima[stage] = max(maxima[stage], error)
                if not ok:
                    failed = True
                    if len(examples) < 8:
                        examples.append(dict(case=i, stage=stage, field=j, reference=f"{left:016x}", rust=f"{right:016x}"))
            offset += length
        failures += failed
    return dict(cases=len(cases), failed_cases=failures, exact_bit_matches=exact,
                output_values=sum(totals.values()), stage_values=dict(totals),
                maximum_absolute_errors=dict(maxima), failure_examples=examples)


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__, seed=0x505748), serial=True)
    cases = list(corpus(args.seed))
    inputs = "".join(" ".join(f"{v:016x}" for v in words[:12]) + "\n"
                     + " ".join(f"{v:016x}" for v in words[12:]) + "\n" for _, words in cases)
    report = harness.metadata(compiler, env, __file__, RUST)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    driver = reference_driver(source, report)
    report.update(cases=len(cases), seed=args.seed, comparisons=[], corpus_sha256=harness.sha(inputs.encode()),
                  oracle_driver_sha256=harness.sha(driver.encode()),
                  acceptance={"basis_and_hpsi_padding": "bitwise", "bounded_FFT_components": TOL,
                              "rule": "finite absolute error <= tolerance * (1 + abs(reference))"},
                  scope="Serial complex Wave, one spin, no projectors, internal QE FFTW, power-of-two grids")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=SOURCES, driver=driver, cases=cases, inputs=inputs, build=build,
                            parse_output=parse_output, compare=compare,
                            flags=("-cpp", "-D__FFTW", "-ffree-line-length-none", "-fcheck=bounds",
                                   *harness.FP_FLAGS, *harness.SECTION_FLAGS))
    return harness.finish(args, report, values="output_values")


if __name__ == "__main__":
    harness.cli(main, "PW local Hamiltonian")
