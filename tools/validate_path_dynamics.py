#!/usr/bin/env python3
"""Compare NEB input geometry, spline redistribution, gradients, charge response and image motion."""

import random
import sys

import oracle as harness
from validate_smearing import ERROR_DRIVER, POOL_SOURCES, selected
from validate_wannier_projection import check_batch, original_module


PATH_UNITS = {
    "path_base": (
        "initial_guess",
        "real_space_tangent",
        "elastic_constants",
        "neb_gradient",
        "smd_gradient",
        "new_tangent",
        "compute_error",
        "fcp_compute_error",
        "optimisation_step",
    ),
    "path_opt_routines": ("langevin", "steepest_descent", "quick_min"),
    "path_reparametrisation": (
        "spline_interpolation_1D",
        "spline_interpolation_2D",
        "reparametrise",
        "cubic_interpolation",
    ),
    "fcp_opt_routines": ("fcp_line_minimization", "step_newton", "fcp_opt_scale"),
}
ALGEBRA = (
    "dot_product_",
    "external_product_",
    "norm",
    "matrix_times_vector",
    "vector_times_matrix",
    "matrix",
    "identity",
)
ENGINE = ("engine_to_path_pos", "engine_to_path_fix_atom_pos", "path_to_engine_fix_atom_pos")
ROUTINES = (*ALGEBRA, *ENGINE, "path_allocation", *(r for names in PATH_UNITS.values() for r in names))
SOURCES = (
    "Modules/kind.f90",
    "Modules/constants.f90",
    "Modules/io_global.f90",
    *POOL_SOURCES,
    "Modules/cryst_to_car.f90",
    "Modules/basic_algebra_routines.f90",
    "NEB/src/path_variables.f90",
    "upflib/upf_kinds.f90",
    "upflib/upf_parallel_include.f90",
    "upflib/upf_error.f90",
    "upflib/splinelib.f90",
    *(f"external/lapack/BLAS/SRC/{r}.f" for r in ("lsame", "xerbla", "dnrm2", "ddot", "dgemv", "dger")),
)
FILES = (
    "tools/path_dynamics_probe.rs",
    "src/constants.rs",
    "src/basic_algebra_routines.rs",
    "src/blas.rs",
    "src/blas/vector.rs",
    "src/blas/matrix.rs",
    "src/blas/access.rs",
    "src/blas/matrix_in.rs",
    "src/precision.rs",
    "src/lapack/aux_matrix.rs",
    "src/dense.rs",
    "src/cell/mod.rs",
    "src/w90_matrix.rs",
    "src/fortran/array.rs",
    "src/pw/geometry.rs",
    "src/pw/gk_sort.rs",
    "src/upf/spline.rs",
    *(f"src/neb/{name}.rs" for name in ("mod", "path_variables", "engine", *PATH_UNITS)),
)
SIZES = dict(
    algebra=29,
    engine=13,
    initial=21,
    scalar=5,
    vector=15,
    cubic=15,
    reparametrized=15,
    tangent=15,
    string=15,
    springs=8,
    neb=15,
    error=6,
    frozen=5,
    fcp=6,
    response=11,
    step=30,
)
# Small bounded coordinates with nonzero lengths and nondegenerate charge steps.
# The norm, spline and charge reductions use the same operation order.
TOL = 256 * sys.float_info.epsilon

STATE = """
module mp_images
  integer,parameter :: nimage=1
end module
module mp_world
  integer,parameter :: world_comm=0
end module
module path_io_units_module
  integer,parameter :: iunpath=37
end module
module ions_base
  use kinds,only: dp
  integer,allocatable :: if_pos(:,:)
  integer :: ityp(1)=[2]
  real(dp) :: tau(3,1)
end module
module path_input_parameters_module
  use kinds,only: dp
  integer,parameter :: nat=1,input_images=3
  logical :: minimum_image
  integer,allocatable :: typ(:)
  real(dp),allocatable :: pos(:,:)
  real(dp) :: alat
end module
module cell_base
  use kinds,only: dp
  real(dp) :: at(3,3),bg(3,3)
end module
module fcp_variables
  use kinds,only: dp
  logical :: lfcp,lfcp_coupled=.false.,firstcall(5)
  real(dp) :: fcp_nelec(5),fcp_ef(5),fcp_dos(5),fcp_error(5),fcp_mu=0.5_dp
  real(dp) :: fcp_max_volt=0.25_dp,nelec0(5),force0(5)
end module
module random_numbers
  use kinds,only: dp
contains
  function gauss_dist(a,b,n) result(val)
    integer :: n
    real(dp) :: a,b,val(n)
    error stop 'unexpected stochastic gradient'
  end function
end module
subroutine fcp_capacitance(capacitance)
  use kinds,only: dp
  real(dp) :: capacitance
  capacitance=0.8_dp
end subroutine
"""
COMMON = """
  use kinds,only: dp
  use io_global,only: meta_ionode,meta_ionode_id
  use mp,only: mp_bcast
  use mp_world,only: world_comm
  use path_io_units_module,only: iunpath
  use basic_algebra_routines
"""
HOST = {
    "path_reparametrisation": """
  implicit none
  interface spline_interpolation
    module procedure spline_interpolation_1D,spline_interpolation_2D
  end interface
""",
    "path_opt_routines": """
  use constants,only: eps16
  use path_variables,only: ds,pos,grad
  implicit none
  external :: broyden,broyden2
""",
    "fcp_opt_routines": """
  use path_variables,only: num_of_images
  use fcp_variables
  use constants,only: e2
  implicit none
  external :: fcp_opt_perform
""",
    # optimisation_step imports both optimizer modules. Their definitions
    # must be complete before the compiler reaches this host.
    "path_base": """
  use constants,only: eps32,pi,autoev,bohr_radius_angs
  implicit none
""",
}
PROGRAM = f"""
program path_dynamics
  use kinds,only: dp,i8b
  use iso_fortran_env,only: input_unit,output_unit,iostat_end
  use path_variables
  use basic_algebra_routines
  use path_base, only: initial_guess,new_tangent,smd_gradient,neb_gradient,compute_error,fcp_compute_error,optimisation_step
  use path_reparametrisation, only:spline_interpolation,cubic_interpolation,reparametrise
  use fcp_opt_routines,only:fcp_line_minimization,fcp_opt_scale
  use fcp_variables
  use path_io_units_module,only:iunpath
  use ions_base,only:tau,if_pos
  use cell_base,only:at,bg
  use path_input_parameters_module,only:input_pos=>pos,typ,minimum_image,alat
  implicit none
  integer :: status,idx,climb
  integer(i8b) :: bits(122)
  real(dp) :: v(122),result({sum(SIZES.values())}),a(3),b(3),mat(3,3),start(3,5),init(21),scalar(5),vector(3,5)
  real(dp) :: cubic(3,5),spline(3,5),string(3,5),err,fcperr,response(11),restraint(3)
  open(iunpath,file='path.txt',status='replace')
  dim1=3
  num_of_images=5
  call path_allocation()
  at=identity(3)
  bg=at
  do
    read(input_unit,'(122(Z16,1X))',iostat=status) bits
    if(status==iostat_end)exit
    if(status/=0)error stop 'invalid path input'
    v=transfer(bits,v)
    ds=v(1)
    first_last_opt=v(2)/=0
    use_freezing=v(3)/=0
    path_thr=v(4)
    k_min=v(5)
    k_max=v(6)
    climb=int(v(8))
    climbing=.false.
    if(climb>0)climbing(climb)=.true.
    minimum_image=v(9)/=0
    alat=v(10)
    do idx=1,3
      tau(:,1)=v(96+idx*3:98+idx*3)
      call engine_to_path_pos(idx)
    enddo
    allocate(if_pos(3,1))
    if_pos(:,1)=[1,0,1]
    call engine_to_path_fix_atom_pos()
    deallocate(if_pos)
    call path_to_engine_fix_atom_pos()
    restraint=real(if_pos(:,1),dp)
    deallocate(if_pos,fix_atom_pos)
    a=v(108:110)
    b=v(111:113)
    mat=reshape(v(114:122),[3,3])
    start=reshape(v(11:25),[3,5])
    pos=start
    lfcp=.true.
    fcp_nelec=v(79:83)
    call initial_guess()
    init=[path_length,pos,fcp_nelec]
    scalar=v(79:83)
    call spline_interpolation(scalar,1,5,3)
    vector=start
    call spline_interpolation(vector,1,5,3)
    pos=start
    call cubic_interpolation(1,5)
    cubic=pos
    pos=start
    call reparametrise()
    spline=pos
    pos=start
    grad_pes=reshape(v(26:40),[3,5])
    posold=reshape(v(41:55),[3,5])
    mass=v(71:73)
    pes=v(74:78)
    tangent=new_tangent()
    llangevin=.false.
    call smd_gradient()
    string=grad
    Emin=minval(pes)
    Emax=maxval(pes)
    call neb_gradient()
    lquick_min=int(v(7))==2
    call compute_error(err)
    fcp_ef=v(84:88)
    call fcp_compute_error(fcperr)
    firstcall=.true.
    fcp_nelec=v(79:83)
    fcp_dos=v(89:93)
    response(1)=fcp_opt_scale()
    call fcp_line_minimization(0.1_dp)
    response(2:6)=fcp_nelec
    fcp_ef=v(94:98)
    call fcp_line_minimization(0.1_dp)
    response(7:11)=fcp_nelec
    lfcp=.false.
    istep_path=2
    lsteep_des=int(v(7))==1
    llangevin=int(v(7))==3
    lang=reshape(v(56:70),[3,5])
    call optimisation_step()
    result=[dot_product_(a,b),norm(a),external_product_(a,b),matrix_times_vector(mat,a),vector_times_matrix(a,mat), &
            matrix(a,b),identity(3),input_pos,real(typ,dp),restraint,init,scalar,vector,cubic,spline,tangent,string, &
            k,elastic_grad,grad,error,err,merge(1.0_dp,0.0_dp,frozen),fcp_error,fcperr,response,pos,posold]
    write(output_unit,'(*(Z16.16,1X))') transfer(result,bits,size(result))
  enddo
  close(iunpath)
  call path_deallocation()
end program
"""


def reference(source, report):
    parts = [STATE]
    for name in ENGINE:
        parts.append(selected(source, report, f"NEB/src/{name}.f90", name + "_lines", name))
    for module, state in HOST.items():
        parts.append(
            original_module(
                source, report, f"NEB/src/{module}.f90", module, PATH_UNITS[module], COMMON + state
            )
        )
    for name in ("broyden", "broyden2"):
        parts.append(f"""subroutine {name}(lfcp)
  implicit none
  logical, intent(in) :: lfcp
  error stop 'unexpected {name}'
end subroutine
""")
    parts.append("subroutine fcp_opt_perform()\n error stop 'unexpected FCP driver'\nend subroutine\n")
    return "".join(parts) + PROGRAM + ERROR_DRIVER


def corpus(seed, random_cases):
    rng = random.Random(seed)
    energies = ((0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (0, 2, 1, 3, 0), (0, 1, 0, 1, 0), (1,) * 5, (1, 4, 3, 1, 2))
    for i in range(24 + random_cases):
        controls = (
            0.1 if i % 3 else 0.75,
            i % 2,
            i // 2 % 2,
            0.15,
            0.1,
            0.3,
            i % 3 + 1,
            (0, 2, 3, 4)[i % 4],
            i // 4 % 2,
            4.0,
        )
        pos = [
            c
            for j in range(5)
            for c in (j + rng.uniform(-0.1, 0.1), rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2))
        ]
        grad = [rng.uniform(-2.0, 2.0) for _ in pos]
        previous = [p + rng.uniform(-0.5, 0.5) for p in pos]
        noise = [rng.uniform(-0.1, 0.1) for _ in pos]
        charges = [2.0, 2.25, 2.75, 2.4, 2.5]
        ef = [rng.uniform(0.125, 0.5) for _ in charges]
        dos = [rng.uniform(0.125, 2.0) for _ in charges]
        shifted = [e + 0.125 if j % 2 else e for j, e in enumerate(ef)]
        tau = (0.25, 0.5, -0.125, 0.875, 0.75, 0.375, 0.375, -0.75, 0.5)
        algebra = [rng.randint(-8, 8) / 4 for _ in range(15)]
        values = (
            *controls,
            *pos,
            *grad,
            *previous,
            *noise,
            1.0,
            2.0,
            3.0,
            *energies[i % len(energies)],
            *charges,
            *ef,
            *dos,
            *shifted,
            *tau,
            *algebra,
        )
        yield f"scheme-{i % 3 + 1}", tuple(map(harness.float_bits, values))


def main():
    return check_batch(
        __doc__,
        __file__,
        0x4E4542,
        corpus,
        FILES,
        SOURCES,
        ROUTINES,
        reference,
        SIZES,
        TOL,
        "Serial NEB and deterministic string gradients, unclamped and clipped moves",
        exact=("engine", "frozen"),
        options=("-cpp",),
        provenance=dict(lapack_commit=harness.LAPACK_COMMIT),
    )


if __name__ == "__main__":
    harness.cli(main, "Path dynamics")
