#!/usr/bin/env python3
"""Compare coordinate transforms, atom checks and reduced PW k-point grids."""
import math
from pathlib import Path
import random
import tempfile

import oracle as harness
import validate_cell as cell
from validate_smearing import selected


SOURCES = ("Modules/kind.f90", "Modules/io_global.f90", "Modules/parameters.f90",
           "Modules/noncol.f90", "Modules/cryst_to_car.f90", "PW/src/trnvecc.f90",
           "PW/src/eqvect.f90", "PW/src/lchk_tauxk.f90")
RUST_FILES = ("src/pw/geometry.rs", "src/pw/mod.rs", "src/pw/klist.rs", "src/pw/gk_sort.rs",
              "src/cell/mod.rs", "src/precision.rs", "src/fortran/mod.rs", "src/fortran/array.rs",
              "src/fortran/format.rs", "src/fortran/formatted_write.rs", "tools/pw_geometry_probe.rs")
DRIVER = """program pw_geometry
  use kinds, only: DP,i8b
  use noncollin_module, only: colin_mag
  use oracle_capture
  use iso_fortran_env, only: input_unit,iostat_end
  implicit none
  character(16384) :: line
  character(16) :: op,fields(499)
  integer :: control,ninput,i,status,code,npk,nrot,nk(3),k(3),s(3,3,48),t_rev(48)
  integer(i8b) :: bits(499)
  real(DP) :: v(499),vec(3,3),trmat(3,3)
  real(DP),allocatable :: outputs(:),xk(:,:),wk(:)
  complex(DP) :: u(3)
  logical,external :: eqvect
  do
    read(input_unit,'(A)',iostat=status) line
    if(status==iostat_end) exit
    if(status/=0) error stop 'invalid geometry record'
    read(line,*) op,control
    select case(op)
    case('grid')
      ninput=19+10*control
    case('cryst')
      ninput=15
    case('trnvecc')
      ninput=24
    case('eqvect')
      ninput=10
    case('atoms')
      ninput=9+3*control
    case default
      error stop 'unknown operation'
    end select
    read(line,*) op,control,fields(1:ninput)
    do i=1,ninput
      read(fields(i),'(Z16)') bits(i)
    enddo
    v(1:ninput)=transfer(bits(1:ninput),v)
    captured_info=''
    code=0
    select case(op)
    case('grid')
      nrot=control
      colin_mag=int(v(3))
      npk=int(v(4))
      k=int(v(5:7))
      nk=int(v(8:10))
      trmat=reshape(v(11:19),[3,3])
      s=0
      t_rev=0
      s(:,:,1:nrot)=reshape(int(v(20:19+9*nrot)),[3,3,nrot])
      t_rev(1:nrot)=int(v(20+9*nrot:ninput))
      allocate(xk(3,npk),wk(npk))
      call kpoint_grid(nrot,v(1)/=0,v(2)/=0,s,t_rev,trmat,npk,k(1),k(2),k(3),nk(1),nk(2),nk(3),code,xk,wk)
      outputs=[reshape(xk(:,1:code),[3*code]),wk(1:code)]
      deallocate(xk,wk)
    case('cryst')
      vec(:,1:2)=reshape(v(10:15),[3,2])
      call cryst_to_cart(2,vec,reshape(v(1:9),[3,3]),control)
      outputs=reshape(vec(:,1:2),[6])
    case('trnvecc')
      u=transfer(v(19:24),u)
      call trnvecc(u,reshape(v(1:9),[3,3]),reshape(v(10:18),[3,3]),control)
      outputs=transfer(u,v)
    case('eqvect')
      code=merge(1,0,eqvect(v(1:3),v(4:6),v(7:9),v(10)))
      allocate(outputs(0))
    case('atoms')
      vec(:,1:control)=reshape(v(10:ninput),[3,control])
      call check_atoms(control,vec,reshape(v(1:9),[3,3]))
      outputs=reshape(vec(:,1:control),[3*control])
    end select
    write(output_unit,'("OK ",I0," - ",A,1X,I0)',advance='no') code,hex_text(captured_info),size(outputs)
    if(size(outputs)>0) write(output_unit,'(*(1X,Z16.16))',advance='no') transfer(outputs,bits)
    write(output_unit,'(A)') ''
    deallocate(outputs)
  enddo
end program pw_geometry
"""


def corpus(seed):
    cases = []
    rng = random.Random(seed)
    skew = (1, 0, 0, 0.5, 1, 0, -0.25, 0, 2)
    dual = (1, -0.5, 0.125, 0, 1, 0, 0, 0, 0.5)

    def add(op, category, control, values, fatal=False):
        cell.add_case(cases, f"{op}-{len(cases)}", category, op, control, values)
        cases[-1]["fatal"] = fatal

    for flag in (-1, 0, 1, 2):
        for at, bg in ((cell.IDENTITY, cell.IDENTITY), (skew, dual)):
            for vector in [(0.0, -0.0, 1, 3, -4, 2)] + [
                    tuple(rng.uniform(-8, 8) for _ in range(6)) for _ in range(8)]:
                add("cryst", "coordinates", flag, (*(at if flag == 1 else bg), *vector))
                add("trnvecc", "displacement", flag, (*at, *bg, *vector))

    for value in (0, math.nextafter(1e-5, 0), 1e-5, math.nextafter(1e-5, 1), 1.0, -2.0):
        add("eqvect", "strict-cutoff", 0, (value, 2.25, -1.25, 0, 0, 0, 0, 0.25, -0.25, 1e-5))
    for last, fatal in ((0.125, False), (0, True), (1, True), (128, True)):
        add("atoms", "pairs", 3, (*cell.IDENTITY, 0, 0, 0, 0, 0.5, 0, last, 0, 0), fatal)
    add("atoms", "skew", 2, (*dual, 0, 0, 0, 0.5, 1, 0), True)

    def grid(rotations, reversal, skip, mag, mesh, shift, *, capacity=None, fatal=False):
        matrices = [component for matrix, _ in rotations for component in matrix]
        flags = [t for _, t in rotations]
        npk = math.prod(mesh) if capacity is None else capacity
        add("grid", "full-grid" if skip else "irreducible", len(rotations),
            (reversal, skip, mag, npk, *shift, *mesh, *dual, *matrices, *flags), fatal)

    identity = (cell.IDENTITY, 0)
    turn = ((0, 1, 0, -1, 0, 0, 0, 0, 1), 0)
    rotations = (identity, turn, ((-1, 0, 0, 0, -1, 0, 0, 0, 1), 0),
                 ((0, -1, 0, 1, 0, 0, 0, 0, 1), 0))
    for mesh in ((1, 1, 1), (2, 2, 2), (3, 3, 2), (4, 4, 3), (3, 4, 2)):
        for shift in ((0, 0, 0), (1, 1, 1), (1, 0, 1)):
            for operations in ((identity,), rotations):
                for reverse in (0, 1):
                    grid(operations, reverse, 0, -1, mesh, shift)
            for mag in (1, 2):
                grid((identity, (cell.IDENTITY, 1)), 0, 0, mag, mesh, shift)
            grid(rotations, 1, 1, -1, mesh, shift)
    grid((identity,), 0, 0, -1, (2, 2, 2), (0, 0, 0), capacity=1, fatal=True)
    grid((turn,), 0, 0, -1, (3, 3, 1), (0, 0, 0), fatal=True)
    return cases


def main():
    args, source, compiler, env = harness.prepare(harness.comparison_parser(__doc__, seed=0x505747), serial=True)
    cases = corpus(args.seed)
    report = harness.metadata(compiler, env, __file__, RUST_FILES)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_cell.py", "tools/validate_smearing.py")))
    report.update(seed=args.seed, comparisons=[], acceptance="Exact non-NaN words, NaN classification, count and ordered diagnostics",
                  scope="Serial PW geometry and Bravais reductions, excluding electric fields and Berry strings")
    cell.record_cases(report, cases)
    with tempfile.TemporaryDirectory(prefix="qe-rs-pw-geometry-") as work:
        temp = Path(work)
        files = harness.stage_sources(source, temp, SOURCES, report)
        driver = selected(source, report, "PW/src/kpoint_grid.f90", "grid_lines", "kpoint_grid") + DRIVER
        oracles = cell.compile_cell(compiler, temp, files, env, report, cell.CAPTURE_SHIM, driver)
        cell.run_profiles(args, report, oracles, cases, temp, env, harness.probe_name(__file__))
    return harness.finish(args, report, values="float_values")


if __name__ == "__main__":
    harness.cli(main, "PW geometry")
