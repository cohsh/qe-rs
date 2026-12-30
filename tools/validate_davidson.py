#!/usr/bin/env python3
"""Compare QE's serial complex Davidson solver with independent LAPACK diagonalization."""
import math
import os
import random
import shutil
from functools import partial

import oracle as harness
from validate_pw_action import CLOCKS
from validate_smearing import ERROR_DRIVER, POOL_SOURCES, selected


# The caller additionally provides kinds and the serial POOL_SOURCES modules.
SOURCES = ("UtilXlib/mp_bands_util.f90", "UtilXlib/divide.f90", "PW/src/g_psi_mod.f90",
           "PW/src/g_psi.f90", "LAXlib/laxlib_kinds.h", "LAXlib/laxlib_hi.h",
           "KS_Solvers/Davidson/cegterg.f90")
LIBS = {"openblas": ("-l:libopenblas.so.0",), "lapack": ("-llapack", "-lblas")}[
    os.environ.get("QE_RS_DAVIDSON_LAPACK", "openblas")]
ROUTINES = ("cegterg", "g_psi", "laxlib_cdiaghg", "MYDDOT_VECTOR_GPU")

# CPU implementations of the array sections used by the device copy interface.
# The inactive overlap callback must never run for norm-conserving inputs.
STATE = """
module laxlib_parallel_include
  implicit none
end module
module device_memcpy_m
  use kinds, only: dp
  implicit none
  interface dev_memcpy
    module procedure copy_real,copy_complex
  end interface
contains
  subroutine copy_real(dst,src,rows,first)
    real(dp), intent(inout) :: dst(:)
    real(dp), intent(in) :: src(:)
    integer :: rows(2)
    integer, optional :: first
    dst(rows(1):rows(2))=src(rows(1):rows(2))
  end subroutine
  subroutine copy_complex(dst,src,rows,first,cols,start)
    complex(dp), intent(inout) :: dst(:,:)
    complex(dp), intent(in) :: src(:,:)
    integer :: rows(2),cols(2),first,start
    dst(rows(1):rows(2),cols(1):cols(2))=src(rows(1):rows(2),cols(1):cols(2))
  end subroutine
  subroutine dev_memset(dst,value,rows,first,cols,start)
    complex(dp), intent(inout) :: dst(:,:)
    complex(dp), intent(in) :: value
    integer :: rows(2),cols(2),first
    integer, optional :: start
    dst(rows(1):rows(2),cols(1):cols(2))=value
  end subroutine
end module
subroutine s_psi_disabled()
  error stop 'unexpected overlap callback'
end subroutine
subroutine lax_error__(where,message,code)
  implicit none
  character(*) :: where,message
  integer :: code
  call errore(where,message,code)
end subroutine
"""


def reference(source, report):
    """Provide serial CPU support and the two original auxiliary procedures."""
    helpers = selected(source, report, "UtilXlib/device_helper.f90", "device_lines", "MYDDOT_VECTOR_GPU")
    diag = selected(source, report, "LAXlib/cdiaghg.f90", "laxlib_lines", "laxlib_cdiaghg")
    return STATE + helpers + "\n" + diag + "\n"


def units(work, files):
    """Compile the unmodified solver after its host copy module and interface."""
    shutil.copyfile(work / "laxlib_kinds.h", work / "laxlib_kinds.fh")
    header = (work / "laxlib_hi.h").read_text()
    start = header.index("SUBROUTINE laxlib_cdiaghg(")
    stop = header.index("END SUBROUTINE", start) + len("END SUBROUTINE")
    (work / "laxlib.fh").write_text("INTERFACE diaghg\n" + header[start:stop] + "\nEND INTERFACE\n")
    # Keep MYDDOT_VECTOR_GPU in a separate compilation unit from its caller.
    return [f for f in files if not f.endswith(".h") and f != "cegterg.f90"] + ["cegterg.f90"]


def build(compiler, work, files, env, options, executable):
    harness.compile_program(compiler, work, [*units(work, files), *LIBS], env, options, executable)


def complex_values(words):
    """Decode interleaved binary64 words in the original column order."""
    return [complex(harness.bits_float(re), harness.bits_float(im))
            for re, im in zip(words[::2], words[1::2], strict=True)]


def eigen_observables(n, lda, e, evc, hpsi, *, occupied=None):
    """Measure every eigenpair and form the projector of the selected bands."""
    if n <= 0 or lda < n or not len(e) or len(evc) != lda * len(e) or len(hpsi) != len(evc):
        raise ValueError("invalid eigenvector dimensions")
    include = [True] * len(e) if occupied is None else list(occupied)
    if len(include) != len(e) or not any(include):
        raise ValueError("missing occupied vectors")
    columns = [evc[i*lda:i*lda+n] for i in range(len(e))]
    norm = orthogonality = residual = 0.0
    for i, (energy, vector) in enumerate(zip(e, columns, strict=True)):
        action = hpsi[i*lda:i*lda+n]
        if not math.isfinite(energy) or any(not math.isfinite(abs(v)) for v in (*vector, *action)):
            raise ValueError("nonfinite eigenpair")
        residual = max(residual, math.sqrt(sum(abs(y-energy*x)**2 for x, y in zip(vector, action, strict=True))))
        norm = max(norm, abs(sum(abs(x)**2 for x in vector) - 1.0))
        for other in columns[:i]:
            inner = sum(x.conjugate()*y for x, y in zip(other, vector, strict=True))
            orthogonality = max(orthogonality, abs(inner))
    selected = [col for col, keep in zip(columns, include, strict=True) if keep]
    projection = [sum(col[i]*col[j].conjugate() for col in selected) for j in range(n) for i in range(n)]
    return dict(norm_error=norm, orthogonality_error=orthogonality, residual=residual,
                projector=projection, rank=len(selected))


def compare_eigenpairs(reference, candidate, *, projector_tol, norm_tol, residual_tol):
    """Check phase-independent observables and both sides' residuals."""
    limits = dict(norm_error=norm_tol, orthogonality_error=norm_tol, residual=residual_tol,
                  projector_error=projector_tol)
    errors = {name: max(reference[name], candidate[name]) for name in ("norm_error", "orthogonality_error", "residual")}
    pairs = zip(reference["projector"], candidate["projector"], strict=True)
    errors["projector_error"] = max(abs(left-right) for left, right in pairs)
    passed = reference["rank"] == candidate["rank"] and all(
        harness.finite_match(harness.float_bits(0.0), harness.float_bits(error), limits[name])[0]
        for name, error in errors.items())
    return dict(passed=passed, **errors)


# Nondegenerate, diagonally dominated Hermitian matrices. Scalar bands and
# projectors are compared separately from convergence at the two energy
# thresholds used for occupied and empty states.
N, LDA, BANDS = 12, 14, 2
WIDTH = 3 + BANDS + 6*LDA*BANDS
ENERGY_TOL = 2.0e-11
PROJECTOR_TOL = 2.0e-8
NORM_TOL = 2.0e-10
RESIDUAL_TOL = {0: 2.0e-2, 1: 2.0e-5}
RUST = ("src/pw/davidson.rs", "src/pw/fft_scalar_FFTW.rs", "src/w90_matrix.rs",
        "src/fortran/mod.rs", "src/precision.rs", "src/diagnostics.rs", "src/lapack.rs",
        "src/blas.rs", "src/dense.rs", "tools/davidson_probe.rs",
        *(f"src/lapack/{name}.rs" for name in ("hermitian", "selected_eigen", "tridiagonal", "orthogonal", "reflector", "norms", "aux_matrix",
                                             "lu", "complex_division", "linear", "triangle_solve", "cholesky",
                                             "block_reflector", "unitary", "reduction_q")),
        *(f"src/blas/{name}.rs" for name in ("access", "vector", "rotations", "matrix", "matrix_in",
                                            "symmetric_mv", "triangular",
                                            "triangular_solve_mv", "complex_triangular_mv",
                                            "complex_matrix", "complex_mv", "complex_dot", "complex_update",
                                            "complex_vector", "complex_rank1", "complex_hermitian_mv",
                                            "complex_hermitian_rank", "complex_hermitian_rankk")))

DRIVER = f"""
module operator_state
  use kinds, only: dp
  implicit none
  complex(dp) :: h({N},{N})
end module
program davidson
  use kinds, only: dp,i8b
  use iso_fortran_env, only: input_unit,output_unit,iostat_end
  use operator_state, only: h
  use g_psi_mod, only: h_diag,s_diag
  implicit none
  integer, parameter :: npw={N},npwx={LDA},nvec={BANDS}
  integer :: nvecx,btype(nvec),notcnv,dav_iter,nhpsi,status
  integer(i8b) :: words(360)
  real(dp) :: values(360),ethr,e(nvec)
  complex(dp) :: evc(npwx,nvec),acted(npwx,nvec),pre(npwx,nvec)
  logical :: lrot
  external :: dense_action,g_psi,s_psi_disabled
  allocate(h_diag(npwx,1),s_diag(npwx,1))
  h_diag=0.0_dp
  s_diag=1.0_dp
  do
    read(input_unit,'(360(Z16,1X))',iostat=status) words
    if(status==iostat_end) exit
    if(status/=0) error stop 'invalid Davidson case'
    values=transfer(words,values)
    nvecx=int(values(1))
    lrot=values(2)/=0
    btype=[1,int(values(3))]
    ethr=values(4)
    h_diag(1:npw,1)=values(5:16)
    h=reshape(transfer(values(17:304),h),shape(h))
    evc=reshape(transfer(values(305:360),evc),shape(evc))
    pre=evc
    call g_psi(npwx,npw,nvec,1,pre,[-0.25_dp,1.0_dp])
    call cegterg(dense_action,s_psi_disabled,.false.,g_psi,npw,npwx,nvec,nvecx,1, &
                 evc,ethr,e,btype,notcnv,lrot,dav_iter,nhpsi)
    call dense_action(npwx,npw,nvec,evc,acted)
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer([real([dav_iter,nhpsi,notcnv],dp),e],words), &
        transfer([evc,acted,pre],words)
  enddo
end program

subroutine dense_action(lda,n,m,psi,hpsi)
  use kinds, only: dp
  use operator_state, only: h
  implicit none
  integer :: lda,n,m
  complex(dp) :: psi(lda,m),hpsi(lda,m)
  hpsi=(0.0_dp,0.0_dp)
  call zgemm('N','N',n,m,n,(1.0_dp,0.0_dp),h,n,psi,lda,(0.0_dp,0.0_dp),hpsi,lda)
end subroutine
"""


def corpus(seed, count):
    rng = random.Random(seed)
    for i in range(count + 12):
        nvecx, lrot, second = (4, 6, 8)[i % 3], (i//3) % 2, (i//6) % 2
        diagonal = [float(j) + 0.125 for j in range(N)]
        h = [0j]*(N*N)
        for j, d in enumerate(diagonal):
            h[j+N*j] = d
            for k in range(j):
                if lrot and j < BANDS:
                    continue
                z = complex(rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04))
                h[k+N*j] = z
                h[j+N*k] = z.conjugate()
        # Nonzero suffixes detect stores beyond the active plane waves.
        evc = [complex(j == k) if j < N else complex(-2, 3)
               for k in range(BANDS) for j in range(LDA)]
        values = [nvecx, lrot, second, 1.0e-12, *diagonal]
        values.extend(component for z in (*h, *evc) for component in (z.real, z.imag))
        yield tuple(map(harness.float_bits, values))


def observables(words):
    start = 3+BANDS
    width = 2*LDA*BANDS
    e = [harness.bits_float(word) for word in words[3:start]]
    evc = complex_values(words[start:start+width])
    hpsi = complex_values(words[start+width:start+2*width])
    return eigen_observables(N, LDA, e, evc, hpsi)


def compare(cases, expected, actual):
    failures = 0
    examples = []
    maxima = {}
    start = 3+BANDS
    end = start+4*LDA*BANDS
    for i, (inputs, left, right) in enumerate(zip(cases, expected, actual, strict=True)):
        second = int(harness.bits_float(inputs[2]))
        errors = compare_eigenpairs(observables(left), observables(right), projector_tol=PROJECTOR_TOL,
                                    norm_tol=NORM_TOL, residual_tol=RESIDUAL_TOL[second])
        failed = not errors.pop("passed")
        if left[:3] != right[:3] or left[2] != harness.float_bits(0.0):
            failed = True
            errors["counts"] = 1
        for j, (ref, got) in enumerate(zip(left, right, strict=True)):
            if j < 3:
                continue
            if j >= start and ((j-start)//2) % LDA >= N:
                failed |= ref != got
            elif start <= j < end:
                continue
            else:
                label, tol = ("energy", ENERGY_TOL) if j < start else ("preconditioner", 0.0)
                ok, error = harness.finite_match(ref, got, tol, exact_zero=True)
                failed |= not ok
                if math.isfinite(error):
                    errors[label] = max(errors.get(label, 0.0), error)
        for key, value in errors.items():
            maxima[key] = max(maxima.get(key, 0.0), value)
        if failed:
            failures += 1
            if len(examples) < 8:
                examples.append(dict(case=i, errors=errors,
                                     original=[harness.bits_float(x) for x in left[:start]],
                                     candidate=[harness.bits_float(x) for x in right[:start]]))
    return dict(cases=len(cases), failed_cases=failures, maximum_errors=maxima, failure_examples=examples)


def main():
    args, source, compiler, env = harness.prepare(
        harness.comparison_parser(__doc__, seed=0x444156, random_cases=24), serial=True)
    cases = list(corpus(args.seed, args.random_cases))
    inputs = "".join(" ".join(f"{word:016x}" for word in case) + "\n" for case in cases)
    report = harness.metadata(compiler, env, __file__, RUST)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py","tools/validate_pw_action.py")))
    driver = reference(source, report) + DRIVER + CLOCKS + ERROR_DRIVER
    report.update(lapack_commit=harness.LAPACK_COMMIT, seed=args.seed, cases=len(cases), comparisons=[], routines=ROUTINES,
                  corpus_sha256=harness.sha(inputs.encode("ascii")), oracle_driver_sha256=harness.sha(driver.encode()),
                  libraries=LIBS, energy_tolerance=ENERGY_TOL, projector_tolerance=PROJECTOR_TOL,
                  norm_tolerance=NORM_TOL, residual_tolerances=RESIDUAL_TOL,
                  acceptance="Equal counts, convergence, padding and preconditioning. Bound energies, projector, residuals and orthogonality.",
                  scope="Serial complex norm-conserving CPU. Full ZHEGV and index-selected ZHEGVX paths.")
    harness.compare_batches(args, source, compiler, env, report, name=harness.probe_name(__file__),
                            sources=("Modules/kind.f90", *POOL_SOURCES, *SOURCES), driver=driver, cases=cases,
                            inputs=inputs, parse_output=partial(harness.parse_hex_records, width=WIDTH),
                            compare=compare, build=build,
                            flags=("-cpp", "-std=legacy", "-ffree-line-length-none", *harness.FP_FLAGS))
    return harness.finish(args, report)


if __name__ == "__main__":
    harness.cli(main, "Davidson")
