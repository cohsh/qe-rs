#!/usr/bin/env python3
"""Compare all acoustic sum rules and the nearest-image search with pinned matdyn."""
from itertools import product
import random

import oracle as harness
from validate_smearing import ERROR_DRIVER, selected


SOURCE = "PHonon/PH/matdyn.f90"
ROUTINES = ("set_asr", "ws_all", "sp_zeu", "sp1", "sp2", "sp3")
WIDTH = harness.VECTOR_WIDTHS["ph_asr"]
FILES = ("src/ph/ifconstants.rs", "src/ph/dynamics.rs", "src/ph/geometry.rs", "src/blas.rs",
         "src/cell/mod.rs", "src/constants.rs", "src/precision.rs", "src/fortran/mod.rs",
         "src/fortran/array.rs", "src/fortran/pointer.rs", "src/fortran/chars.rs", "tools/ph_asr_probe.rs")

PRELUDE = """module io_global
  use iso_fortran_env, only: error_unit
  implicit none
  integer, parameter :: stdout=error_unit
end module io_global
"""
DRIVER = f"""program phonon_asr
  use kinds, only: dp, i8b
  use iso_fortran_env, only: input_unit, output_unit, iostat_end
  use ifconstants, only: frc,frc_lr,zeu,tau_blk
  implicit none
  character(10), parameter :: rules(0:4)=[character(10) :: 'simple','crystal','one-dim','zero-dim','all']
  integer :: dims(3),nr1,nr2,nr3,neq,status
  integer(i8b) :: bits(256)
  real(dp) :: v(256),out({WIDTH}),at_blk(3,3),tau(3,48)
  allocate(zeu(3,3,2),tau_blk(3,2))
  do
    read(input_unit,'(256(Z16,1X))',iostat=status) bits
    if (status==iostat_end) exit
    if (status/=0) error stop 'invalid acoustic sum rule input'
    v=transfer(bits,v)
    dims=1
    dims(int(v(2))+1)=3
    nr1=dims(1)
    nr2=dims(2)
    nr3=dims(3)
    allocate(frc(nr1,nr2,nr3,3,3,2,2),frc_lr(nr1,nr2,nr3,3,3,2,2))
    at_blk=reshape(v(8:16),shape(at_blk))
    tau_blk=reshape(v(17:22),shape(tau_blk))
    zeu=reshape(v(23:40),shape(zeu))
    frc=reshape(v(41:148),shape(frc))
    frc_lr=reshape(v(149:256),shape(frc_lr))
    call set_asr(rules(int(v(1))),nr1,nr2,nr3,frc,frc_lr,zeu,2,int(v(3)),tau_blk,at_blk,v(4)/=0)
    call ws_all(tau,neq,nr1,nr2,nr3,v(5:7),at_blk)
    if (neq<1.or.neq>48) error stop 'invalid nearest-image count'
    out=0.0_dp
    out(1:235)=[frc,frc_lr,zeu,real(neq,dp)]
    out(236:235+3*neq)=reshape(tau(:,1:neq),[3*neq])
    write(output_unit,'({WIDTH}(Z16.16,1X))') transfer(out,bits,{WIDTH})
    deallocate(frc,frc_lr)
  end do
end program phonon_asr
"""


def corpus(seed, random_cases):
    rng = random.Random(seed)
    settings = list(product(((0,0),(1,0),(2,0),(3,0),(4,0),(4,1)), range(3)))
    cells = [(1,0,0,0,1,0,0,0,1), (1,0.25,0,-0.125,1,0,0,0.25,1.25)]
    for index in range(2*len(settings)+random_cases):
        (rule, huang), axis = settings[index % len(settings)]
        if index < 2*len(settings):
            lattice = cells[index // len(settings)]
            tau = (0,0,0,0.25,-0.125,0.375)
            r_ws = [0.5]*3
            r_ws[axis] = 1.5
            label = "fixed"
        else:
            lattice = rng.choice(cells)
            tau = [rng.uniform(-0.5,0.5) for _ in range(6)]
            r_ws = [rng.uniform(-1,1) for _ in range(3)]
            label = "random"
        values = [rng.uniform(-1,1) for _ in range(234)]
        record = (rule,axis,(1,4,2)[index%3],huang,*r_ws,*lattice,*tau,*values)
        yield f"{label}-{index}", f"rule-{rule}-huang-{huang}", tuple(map(harness.float_bits,record))


def main():
    parser = harness.comparison_parser(__doc__,seed=0x415352,random_cases=18)
    args, source, compiler, env = harness.prepare(parser,serial=True)
    report = harness.metadata(compiler,env,__file__,FILES)
    report["comparison_tools_sha256"].update(harness.source_hashes(("tools/validate_smearing.py",)))
    routines = selected(source,report,SOURCE,"matdyn_lines",*ROUTINES)
    # The fixed module is separate from the matdyn main program.
    lines = harness.pinned_blob(source,SOURCE).decode().splitlines(keepends=True)
    module = "".join(lines[7:29])
    if not module.startswith("Module ifconstants\n") or not module.rstrip().endswith("end Module ifconstants"):
        raise RuntimeError("unexpected matdyn module boundaries")
    report.update(routines=ROUTINES, ifconstants_lines=[8,29],
                  acceptance="Exact force constants, unchanged long-range data, effective charges, image count and active images",
                  scope="Two atoms and three cells. Image slots beyond neq have zero protocol padding. Formatted diagnostics are separate.")
    return harness.vector_batch(args,source,compiler,env,report,validator=__file__,sources=("Modules/kind.f90",),
                                driver=PRELUDE+module+routines+DRIVER+ERROR_DRIVER,
                                cases=list(corpus(args.seed,args.random_cases)),
                                flags=(*harness.FORTRAN_FLAGS,"-fcheck=bounds"))


if __name__ == "__main__":
    harness.cli(main,"PHonon acoustic sum rules")
