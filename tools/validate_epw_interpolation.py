#!/usr/bin/env python3
"""Compare serial EPW grid, Wannier and electron-phonon interpolation kernels."""
from itertools import product
import math
import random
import re

import oracle as harness
from validate_smearing import ERROR_DRIVER, selected, utility_module


MODULES = {
    "utilities/kfold": ("backtoBZ",),
    "utilities/bzgrid": ("xkf_otf", "xqf_otf", "kpmq_map"),
    "utilities/utilities": ("degenerate_average_cmplx", "degenerate_average_real"),
    "wigner": ("wigner_divide_ndegen", "wigner_divide_ndegen_epmat"),
    "wannier2bloch": ("rrwan2bloch", "rrwan2bloch_batch", "dmewan2bloch",
                      "ephwan2bloch", "ephwan2bloch_batch", "ephwan2bloch_mem",
                      "dwwan2blochp", "sthwan2blochp", "dgwan2blochp"),
}
ROUTINES = tuple(name for group in MODULES.values() for name in group)
SOURCES = ("Modules/kind.f90", "Modules/constants.f90", "EPW/src/ep_constants.f90",
           *("external/lapack/BLAS/SRC/" + name + ".f" for name in ("lsame", "xerbla", "zgemm", "zgemv")))
RUST = ("src/epw/mod.rs", "src/epw/interpolation.rs",
        *(f"src/epw/{path.split('/')[-1]}.rs" for path in MODULES),
        "src/pw/geometry.rs", "src/ph/geometry.rs", "src/w90_matrix.rs",
        "src/fortran/mod.rs", "src/fortran/array.rs", "src/precision.rs", "src/constants.rs",
        "src/diagnostics.rs", "src/blas.rs", "src/blas/matrix.rs", "src/blas/access.rs",
        "src/blas/complex_matrix.rs", "src/blas/complex_mv.rs", "src/blas/rotations.rs",
        "tools/epw_interpolation_probe.rs")
WIDTH = harness.VECTOR_WIDTHS["epw_interpolation"]
INPUTS = 450

# Only the original state read on these paths. The chosen k mapping imports
# MPI routines but never calls them. Timing has no numerical side effects.
PRELUDE = """module input
  implicit none
  integer :: nkf1,nkf2,nkf3,nqf1,nqf2,nqf3
  integer, parameter :: nqc1=1,nqc2=1,nqc3=1,nbndsub=3,nstemp=2
  logical :: use_ws,eig_read,lpolar
end module
module global_var
  use kinds, only: dp
  implicit none
  integer :: irg_start,irn_start,irn_stop
  integer, parameter :: ibndmin=2,nbndfst=2,nkqtotf=4,nktotf=2
  complex(dp) :: cdmew(3,2,2,2),cpmew(3,2,2,2),crrw(3,2,2,2)
  real(dp) :: epsi(3,3),zstar(3,3,2)
  logical, parameter :: qrpl=.false.
end module
module mp
  implicit none
  external :: mp_bcast,mp_barrier
end module
module longrange
  implicit none
  external :: rgd_blk_epw
end module
subroutine rgd_blk_epw(nx,ny,nz,q,a,n,m,e,z,r,sign)
  use kinds, only: dp
  implicit none
  integer :: nx,ny,nz,n,m
  real(dp) :: q(3),e(3,3),z(3,3,*),sign
  complex(dp) :: a(n,n,m),r(3,n,n)
  error stop 'unexpected long-range correction'
end subroutine
"""

DRIVER = f"""program interpolate
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use input
  use global_var
  use kfold, only: backtoBZ
  use bzgrid, only: xkf_otf,xqf_otf,kpmq_map
  use utilities, only: degenerate_average_real,degenerate_average_cmplx
  use wigner
  use wannier2bloch
  implicit none
  integer(i8b) :: words({INPUTS})
  real(dp) :: v({INPUTS}),xxk(3),xxq(3),fold(3),etf(2),etf_ks(2),etf_all(3,4),aver(2,2,2)
  integer :: status,ik,iq,plus,minus,ndegen(2,2,2)
  logical :: use_momentum
  complex(dp) :: data(144),u(6,6),cuf(2,2,4),cfac(2,4),ave(2,2,2)
  complex(dp) :: epmatw(2,2,2,6),epmatf(2,2,6),batch(2,2,4,6),mem(2,2)
  complex(dp) :: rrf(3,2,2),rrfb(3,2,2,4),dmef(3,2,2),dw(2,2,6),sth(2,2,6),dg(2,2,6)
  complex(dp) :: weights(2,2,2,2,6),epweights(2,2,2,6,2)
  do
    read(input_unit,'({INPUTS}(Z16,1X))',iostat=status) words
    if (status == iostat_end) exit
    if (status /= 0) error stop 'invalid EPW interpolation input'
    v=transfer(words,v)
    nkf1=int(v(1))
    nkf2=int(v(2))
    nkf3=int(v(3))
    nqf1=int(v(4))
    nqf2=int(v(5))
    nqf3=int(v(6))
    ik=int(v(7))
    iq=int(v(8))
    fold=v(9:11)
    use_ws=v(12)/=0
    use_momentum=v(13)/=0
    eig_read=v(14)/=0
    lpolar=v(15)/=0
    irg_start=int(v(16))
    irn_start=int(v(17))
    irn_stop=int(v(18))
    etf=v(19:20)
    etf_ks=v(21:22)
    etf_all=reshape(v(23:34),shape(etf_all))
    ndegen=reshape(int(v(35:42)),shape(ndegen))
    data=transfer(v(43:330),data)
    u=reshape(transfer(v(331:402),data),shape(u))
    cuf=reshape(transfer(v(403:434),data),shape(cuf))
    cfac=reshape(transfer(v(435:450),data),shape(cfac))
    call xkf_otf(ik,xxk)
    call xqf_otf(iq,xxq)
    call backtoBZ(fold(1),fold(2),fold(3),nkf1,nkf2,nkf3)
    call kpmq_map(xxk,xxq,1,plus)
    call kpmq_map(xxk,xxq,-1,minus)
    ave=reshape(data(:8),shape(ave))
    aver=real(ave,dp)
    call degenerate_average_real(aver,etf_all)
    call degenerate_average_cmplx(ave,etf_all)
    crrw=reshape(data(:24),shape(crrw))
    cdmew=reshape(data(25:48),shape(cdmew))
    cpmew=reshape(data(49:72),shape(cpmew))
    epmatw=reshape(data(:48),shape(epmatw))
    call rrwan2bloch(2,2,cfac(:,1),rrf)
    call rrwan2bloch_batch(2,2,2,cfac,rrfb)
    call dmewan2bloch(2,2,cuf(:,:,1),dmef,etf,etf_ks,cfac(:,1),use_momentum)
    call ephwan2bloch(2,2,epmatw,cuf(:,:,1),cuf(:,:,2),epmatf,6,cfac(:,1),xxq,rrf,.not.lpolar)
    call ephwan2bloch_batch(2,2,epmatw,2,cuf,batch,6,cfac,xxq,rrfb,.not.lpolar)
    call ephwan2bloch_mem(2,2,epmatw(:,:,:,1),cuf(:,:,1),cuf(:,:,2),mem,reshape(cfac,[2,2,2]),2)
    call dwwan2blochp(2,reshape(data(:72),[2,2,3,6]),u,dw,6)
    call sthwan2blochp(2,reshape(data,[2,2,6,6]),u,sth,6)
    call dgwan2blochp(2,reshape(data(:24),[2,2,6]),u,dg,6)
    weights=reshape(data(:96),shape(weights))
    epweights=reshape(data(49:144),shape(epweights))
    call wigner_divide_ndegen(weights,2,2,2,6,ndegen,2)
    call wigner_divide_ndegen_epmat(epweights,2,2,2,6,ndegen,2,2)
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer([xxk,xxq,fold,real([plus,minus],dp),aver],words), &
        transfer([ave,rrf,rrfb,dmef,epmatf,batch,mem,dw,sth,dg,weights,epweights],words)
  end do
end program
"""


def reference_driver(source, report):
    parts = [PRELUDE]
    for path, names in MODULES.items():
        module = path.split("/")[-1]
        if module == "utilities":
            parts.append(utility_module(source, report, *names))
        else:
            procedures = selected(source, report, f"EPW/src/{path}.f90", f"{module}_lines", *names)
            parts.append(f"module {module}\n  implicit none\ncontains\n{procedures}end module\n")
    for timer in ("start_clock", "stop_clock"):
        parts.append(f"subroutine {timer}(label)\n  character(*) :: label\nend subroutine\n")
    return "".join(parts) + DRIVER + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    settings = list(product((0, 1), repeat=4))
    grids = [((4, 6, 2), (2, 3, 1)), ((3, 2, 4), (3, 2, 4)), ((1, 1, 1), (1, 1, 1))]
    ranges = [(1, 1, 12), (1, 2, 9), (2, 8, 12), (1, 6, 5)]
    for i in range(2 * len(settings) + random_cases):
        fixed = i < 2 * len(settings)
        use_ws, momentum, eig_read, lpolar = settings[i % len(settings)]
        kmesh, qmesh = grids[i % len(grids)]
        ik = math.prod(kmesh) if fixed else rng.randint(1, math.prod(kmesh))
        iq = math.prod(qmesh) if fixed else rng.randint(1, math.prod(qmesh))
        shift = (-2.5, 2.5, -0.5) if fixed else tuple(rng.uniform(-2.5, 2.5) for _ in range(3))
        fold = [x*n for x, n in zip(shift, kmesh)]
        gap = (1e-4, math.nextafter(1e-4, math.inf), -0.25, 0.0)[i//2 % 4]
        energies = (9, 0, 0.5e-6, 9, 2, 2, 9, 0, 1e-6, 9, 3, 3)
        weights = (2, 3, 4, 5, 1, 2, 3, 4) if not use_ws else (0, 2, 3, -1, 1, 4, 0, 2)
        values = [rng.uniform(-1, 1) for _ in range(408)]
        if fixed:
            # Signed permutations make the band and mode index order visible.
            for start, n, count in ((288, 6, 1), (360, 2, 4)):
                for k in range(count):
                    matrix = [0.0]*(2*n*n)
                    for j in range(n):
                        matrix[2*(n*j + (j+k+1) % n) + (j+k) % 2] = -1.0 if j % 2 else 1.0
                    values[start:start+len(matrix)] = matrix
                    start += len(matrix)
        row = (*kmesh, *qmesh, ik, iq, *fold, use_ws, momentum, eig_read, lpolar,
               *ranges[(i//2) % 4], 0.2, -0.5, 0, gap, *energies, *weights, *values)
        if len(row) != INPUTS:
            raise ValueError("invalid interpolation record")
        category = "permutation" if fixed else "dense"
        yield f"{category}-{i}", category, tuple(map(harness.float_bits, row))


def main():
    args, source, compiler, env = harness.prepare(
        harness.comparison_parser(__doc__, seed=0x45505749, random_cases=96), serial=True)
    calls = re.findall(r"^    call (\w+)\(", DRIVER, re.MULTILINE)
    # kpmq_map is called for both signs. Count its two observable results
    # separately but register the procedure once in the coverage check.
    if calls.count("kpmq_map") != 2 or not harness.core.case_coverage(ROUTINES, sorted(set(calls)))["complete"]:
        raise ValueError("missing EPW interpolation call")
    report = harness.metadata(compiler, env, __file__, RUST)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    report.update(lapack_commit=harness.LAPACK_COMMIT, routines=ROUTINES,
                  acceptance="Exact grid labels, weights, interpolated matrices and preserved storage",
                  scope="Serial CPU, no long-range correction, finite inputs, two bands and six modes")
    return harness.vector_batch(args, source, compiler, env, report, validator=__file__,
                                sources=SOURCES, driver=reference_driver(source, report),
                                cases=list(corpus(args.seed, args.random_cases)),
                                flags=("-cpp", "-std=legacy", "-ffree-line-length-none", "-fcheck=bounds", *harness.FP_FLAGS))


if __name__ == "__main__":
    harness.cli(main, "EPW interpolation")
