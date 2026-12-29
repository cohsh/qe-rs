#!/usr/bin/env python3
"""Pinned, independent-process oracle for DNRM2 and QE rgen.

Acceptance is fixed before comparison: exact non-NaN binary64 values (including
zero signs/infinity), NaN classification, and exact counts/errors/vector order.
Fortran fatal errors use a diagnostic-only shim stopping with 86; Rust's Result
is rendered as ERR and returns normally. Undefined fatal output buffers are not
read. Array bounds and nonfinite/overflowing default-integer index estimates are
outside the original valid calling domain and are tested by Rust unit tests.
"""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import tempfile

from validate_recips import REFERENCE_COMMIT, bits_float, float_bits, is_nan_bits, run


LAPACK_COMMIT = "12d825396fcef1e0a1b27be9f119f9e554621e55"
I = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
RUST_FILES = ("src/blas.rs", "src/lattice/rgen.rs", "src/lattice.rs", "src/sort.rs",
              "src/diagnostics.rs", "src/bin/rgen_probe.rs", "tools/validate_rgen.py",
              "tools/validate_recips.py", "Cargo.toml", "Cargo.lock")
DRIVER = r"""program rgen_oracle
  use kinds,only:DP,i8b
  use,intrinsic::iso_fortran_env,only:input_unit,output_unit
  implicit none
  character(len=65536)::line
  character(len=16)::op
  character(len=16),allocatable::words(:)
  integer(i8b),allocatable::input_bits(:)
  real(DP),allocatable::values(:),r(:,:),r2(:)
  real(DP)::at(3,3),bg(3,3),dtau(3),norm
  real(DP),external::dnrm2
  integer::first,second,ninput,status,j,nrm
  if(storage_size(0.0_DP)/=64.or.digits(0.0_DP)/=53.or.radix(0.0_DP)/=2.or.&
     maxexponent(0.0_DP)/=1024.or.minexponent(0.0_DP)/=-1021.or.bit_size(0_i8b)/=64)&
     error stop 'Requires binary64 and 64-bit i8b'
  read(input_unit,'(A)',iostat=status) line
  if(status/=0) error stop 'Missing input'
  read(line,*,iostat=status) op,first,second,ninput
  if(status/=0.or.ninput<0) error stop 'Invalid header'
  allocate(words(ninput),input_bits(ninput),values(ninput))
  if(ninput>0)then
    read(line,*,iostat=status) op,first,second,ninput,words
    if(status/=0) error stop 'Missing values'
    do j=1,ninput
      read(words(j),'(Z16)',iostat=status) input_bits(j)
      if(status/=0) error stop 'Invalid hexadecimal word'
    end do
    values=transfer(input_bits,values)
  end if
  select case(trim(op))
  case('norm')
    norm=dnrm2(first,values,second)
    call output(0,[norm])
  case('rgen')
    if(ninput/=22)error stop 'rgen requires 22 values'
    dtau=values(2:4)
    at=reshape(values(5:13),[3,3])
    bg=reshape(values(14:22),[3,3])
    allocate(r(3,max(first,1)),r2(max(first,1)))
    call rgen(dtau,values(1),first,at,bg,r,r2,nrm)
    call output(nrm,[reshape(r(:,1:nrm),[3*nrm]),r2(1:nrm)])
  case default
    error stop 'Unknown operation'
  end select
contains
  subroutine output(code,outputs)
    integer,intent(in)::code
    real(DP),intent(in)::outputs(:)
    integer(i8b)::bits(size(outputs))
    integer::k
    bits=transfer(outputs,bits)
    write(output_unit,'("OK ",I0,1X,I0)',advance='no')code,size(outputs)
    do k=1,size(outputs)
      write(output_unit,'(1X,Z16.16)',advance='no')bits(k)
    end do
    write(output_unit,'(A)')''
  end subroutine
end program
"""
SHIM = r"""subroutine errore(routine,message,code)
  use,intrinsic::iso_fortran_env,only:output_unit
  implicit none
  character(len=*),intent(in)::routine,message
  integer,intent(in)::code
  character(len=:),allocatable::text,encoded
  integer::i
  text=trim(routine)//':'//trim(message)
  allocate(character(len=2*len(text))::encoded)
  do i=1,len(text)
    write(encoded(2*i-1:2*i),'(Z2.2)')iachar(text(i:i))
  end do
  write(output_unit,'("ERR ",I0,1X,A)')code,encoded
  flush(output_unit)
  stop 86
end subroutine
"""


def reciprocal(a):
    def cross(x, y):
        return (x[1]*y[2]-x[2]*y[1], x[2]*y[0]-x[0]*y[2], x[0]*y[1]-x[1]*y[0])
    b1 = cross(a[1], a[2])
    det = sum(x*y for x, y in zip(a[0], b1))
    return tuple(tuple(x/det for x in b) for b in (b1, cross(a[2], a[0]), cross(a[0], a[1])))


def make_corpus(seed, count):
    cases = []

    def add_norm(name, values, n=None, inc=1, raw=False):
        cases.append({"name": name, "op": "norm", "first": len(values) if n is None else n,
                      "second": inc, "bits": tuple(values) if raw else tuple(float_bits(x) for x in values)})

    def add_rgen(name, dtau, radius, at=I, bg=None, capacity=512):
        bg = reciprocal(at) if bg is None else bg
        values = (radius,) + tuple(dtau) + tuple(x for a in at for x in a) + tuple(x for b in bg for x in b)
        cases.append({"name": name, "op": "rgen", "first": capacity, "second": 0, "bits": tuple(float_bits(x) for x in values)})

    for name, vector in (
        ("empty", ()), ("zero", (0.0, -0.0, 0.0)), ("single", (-3.0,)),
        ("single-negative-zero", (-0.0,)), ("3-4", (3.0, -4.0)),
        ("2-3-6", (2.0, 3.0, 6.0)), ("huge", (3e300, 4e300)),
        ("tiny", (3e-300, 4e-300)), ("subnormal", (math.ulp(0.0),)*3),
        ("infinity-one", (math.inf, 2.0)), ("infinity-two", (math.inf, -math.inf)),
        ("nan-first", (math.nan, 2.0)), ("nan-last", (2.0, math.nan)),
    ):
        add_norm(name, vector)
    for n, inc in ((-3, 1), (0, 1), (3, 0), (3, -1), (1, 2147483647)):
        add_norm(f"quick-{n}-{inc}", (-3.0,) if n == 1 else (), n=n, inc=inc)
    for inc in (1, 2, 3, 7):
        values = [math.nan] * (1 + 3*inc)
        values[::inc] = [1.0, -2.0, 2.0, -4.0]
        add_norm(f"stride-{inc}", values, n=4, inc=inc)
    for payload in (0x7FF8000000000001, 0xFFF8000000001234, 0x7FF0000000000001):
        add_norm(f"nan-payload-{payload:x}", (payload, float_bits(0.0)), raw=True)
    for radius in (0.0, -0.0, 0.01, 1.0, math.nextafter(1.0, 0.0), math.nextafter(1.0, math.inf),
                   math.sqrt(2.0), math.nextafter(math.sqrt(2.0), 0.0), 2.0, 2.5, -1.0, -2.0, -3.0):
        add_rgen(f"cubic-radius-{radius}", (0.0,)*3, radius)
    add_rgen("zero-radius-empty", (math.nan,)*3, 0.0, capacity=0, bg=((math.nan,)*3,)*3)
    for half in (-1.5, -0.5, 0.5, 1.5):
        add_rgen(f"half-{half}", (half, -half, half), 1.5)
    add_rgen("far-translated-half", (1000.5, -2000.5, 100.0), 1.0)
    for value in (math.nan, math.inf, -math.inf):
        add_rgen(f"nonfinite-position-{value}", (value, 0.0, 0.0), 1.0)
    skew = ((1.0, 0.25, 0.0), (0.0, 1.5, 0.125), (0.25, 0.0, 2.0))
    for at in (skew, ((-1.0,0.0,0.0),I[1],I[2]), ((2.0,0.0,0.0),(0.0,3.0,0.0),(0.0,0.0,4.0))):
        add_rgen(f"skew-{at}", (0.15,-0.23,0.31), 2.5, at=at)
    for tiny in (1e-5, math.nextafter(1e-5, 0.0), math.nextafter(1e-5, math.inf)):
        at = tuple(tuple(tiny if i == j else 0.0 for j in range(3)) for i in range(3))
        add_rgen(f"epsilon-cutoff-{tiny}", (0.0,)*3, tiny, at=at)
    for capacity in (1, 2, 5):
        add_rgen(f"capacity-fatal-{capacity}", (0.0,)*3, 1.0, capacity=capacity)
    # Deliberately inconsistent duals expose the literal centering/finite-bound
    # behavior; these are routine-input tests, not physically reciprocal cells.
    small = tuple(tuple(0.1 if i == j else 0.0 for j in range(3)) for i in range(3))
    add_rgen("anint-positive-tie-inconsistent-dual", (0.5,0.0,0.0), 0.3, at=small, bg=I)
    add_rgen("anint-negative-tie-inconsistent-dual", (-0.5,0.0,0.0), 0.3, at=small, bg=I)
    rng = random.Random(seed)
    for index in range(count):
        n = rng.randrange(1, 33)
        inc = rng.randrange(1, 5)
        values = [math.nan] * (1 + (n-1)*inc)
        values[::inc] = [math.ldexp(rng.uniform(-1.0,1.0),rng.randint(-1074,1023)) for _ in range(n)]
        add_norm(f"random-norm-{index}", values, n=n, inc=inc)
        if index % 3 == 0:
            at = ((rng.uniform(0.8,2.0),0.125,0.0),(0.0,rng.uniform(0.8,2.0),0.25),(0.25,0.0,rng.uniform(0.8,2.0)))
            add_rgen(f"random-rgen-{index}", tuple(rng.uniform(-3.0,3.0) for _ in range(3)), rng.uniform(0.1,2.4), at=at)
    return cases


def protocol(case):
    return f"{case['op']} {case['first']} {case['second']} {len(case['bits'])}" + "".join(f" {x:016x}" for x in case["bits"]) + "\n"


def execute(executable, case, cwd, env, oracle):
    process = subprocess.run([str(executable)], cwd=cwd, env=env, input=protocol(case),
                             text=True,capture_output=True,check=False)
    words = process.stdout.split()
    if words and words[0] == "ERR" and len(words) == 3:
        record = {"kind":"ERR","code":int(words[1]),"message":bytes.fromhex(words[2]).decode("ascii"),"bits":()}
        expected_exit = 86 if oracle else 0
    elif len(words) >= 3 and words[0] == "OK" and len(words) == 3+int(words[2]):
        record = {"kind":"OK","code":int(words[1]),"message":"","bits":tuple(int(x,16) for x in words[3:])}
        expected_exit = 0
    else:
        raise RuntimeError(f"Invalid {case['name']} output, exit {process.returncode}: {process.stdout!r} {process.stderr!r}")
    if process.returncode != expected_exit:
        raise RuntimeError(f"{case['name']}: expected exit {expected_exit}, got {process.returncode}")
    record["exit_code"] = process.returncode
    return record


def compare(cases, expected, actual):
    counts = Counter()
    examples = []
    max_absolute_error = 0.0
    max_ulp_distance = 0
    for case,wanted,got in zip(cases,expected,actual):
        issues=[]
        counts["cases"]+=1
        counts["fatal_cases"]+=int(wanted["kind"]=="ERR")
        for key in ("kind","code","message"):
            if wanted[key]!=got[key]:
                counts["metadata_mismatches"]+=1
                issues.append({"field":key,"fortran":wanted[key],"rust":got[key]})
        if len(wanted["bits"])!=len(got["bits"]):
            counts["length_mismatches"]+=1
            issues.append({"field":"nfloat","fortran":len(wanted["bits"]),"rust":len(got["bits"])})
        for index,(left,right) in enumerate(zip(wanted["bits"],got["bits"])):
            counts["float_values"]+=1
            counts[case["op"]+"_float_values"]+=1
            if left==right: counts["exact_bit_matches"]+=1
            elif is_nan_bits(left) and is_nan_bits(right):
                counts["differing_nan_bits"]+=1
                counts["differing_nan_signs"]+=int((left>>63)!=(right>>63))
                counts["differing_nan_payloads"]+=int((left&0xFFFFFFFFFFFFF)!=(right&0xFFFFFFFFFFFFF))
            else:
                counts["float_mismatches"]+=1
                counts[case["op"]+"_float_mismatches"]+=1
                left_value,right_value=bits_float(left),bits_float(right)
                if math.isfinite(left_value) and math.isfinite(right_value):
                    max_absolute_error=max(max_absolute_error,abs(left_value-right_value))
                    ordered_left=(~left&0xFFFFFFFFFFFFFFFF)if left>>63 else(left|0x8000000000000000)
                    ordered_right=(~right&0xFFFFFFFFFFFFFFFF)if right>>63 else(right|0x8000000000000000)
                    max_ulp_distance=max(max_ulp_distance,abs(ordered_left-ordered_right))
                issues.append({"field":f"float[{index}]","fortran":f"{left:016x}","rust":f"{right:016x}"})
        if issues:
            counts["failed_cases"]+=1
            if len(examples)<16:
                examples.append({"case":case["name"],"op":case["op"],"input":protocol(case).strip(),"issues":issues[:16]})
    for key in ("failed_cases","metadata_mismatches","length_mismatches","float_mismatches","differing_nan_bits","differing_nan_signs","differing_nan_payloads"):
        counts.setdefault(key,0)
    return {**counts,"max_finite_absolute_error":max_absolute_error,"max_finite_ulp_distance":max_ulp_distance,"failure_examples":examples}


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--lapack",type=Path)
    parser.add_argument("--profiles",choices=("both","debug","release"),default="both")
    parser.add_argument("--random-cases",type=int,default=256)
    parser.add_argument("--seed",type=lambda x:int(x,0),default=0x5247454E)
    parser.add_argument("--fortran-compiler",default="gfortran")
    parser.add_argument("--report",type=Path)
    args=parser.parse_args()
    if args.random_cases<0: parser.error("random-cases must be nonnegative")
    repo=Path(__file__).resolve().parent.parent
    source=(args.source or repo.parent/"q-e-7.6").resolve()
    lapack=(args.lapack or source/"external/lapack").resolve()
    compiler=shutil.which(args.fortran_compiler)
    if not compiler: parser.error("Fortran compiler not found")
    env=os.environ.copy()
    for name in ("RUSTFLAGS","RUSTC","RUSTC_WRAPPER","RUSTC_WORKSPACE_WRAPPER"):env.pop(name,None)
    env.update({"CARGO_ENCODED_RUSTFLAGS":"","CARGO_BUILD_JOBS":"1","CARGO_NET_OFFLINE":"true","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1"})
    cases=make_corpus(args.seed,args.random_cases)
    canonical=[{**case,"bits":[f"{x:016x}" for x in case["bits"]]}for case in cases]
    report={
        "reference_commit":REFERENCE_COMMIT,"lapack_commit":LAPACK_COMMIT,"source_sha256":{},
        "rust_source_sha256":{name:hashlib.sha256((repo/name).read_bytes()).hexdigest()for name in RUST_FILES},
        "oracle_driver_sha256":hashlib.sha256(DRIVER.encode()).hexdigest(),"capture_shim_sha256":hashlib.sha256(SHIM.encode()).hexdigest(),
        "corpus_sha256":hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
        "platform":{"system":platform.system(),"release":platform.release(),"machine":platform.machine()},
        "rustc":run(["rustc","--version"],cwd=repo).stdout.strip(),"cargo":run(["cargo","--version"],cwd=repo).stdout.strip(),
        "python":platform.python_version(),"fortran_compiler":run([compiler,"--version"],cwd=repo).stdout.splitlines()[0],
        "environment":{key:env.get(key)for key in ("CARGO_ENCODED_RUSTFLAGS","CARGO_BUILD_JOBS","CARGO_NET_OFFLINE","CARGO_TARGET_DIR","RUSTFLAGS","RUSTC","RUSTC_WRAPPER","RUSTC_WORKSPACE_WRAPPER","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")},
        "acceptance":"Predeclared exact non-NaN bits, NaN classification, and exact count/error/vector order; no post-hoc tolerance relaxation.",
        "seed":args.seed,"cases":len(cases),"case_operations":dict(Counter(c["op"]for c in cases)),"comparisons":[],"explicit_frontend_comparisons":[],
        "limits":[
            "DNRM2 and rgen only. No BLAS FFI or host-library substitution; pinned dnrm2.f performs every oracle norm.",
            "All source files compile unchanged from pinned Git objects; errore alone is captured and stops 86. Rust errors return normally. MPI/production fatal termination is not integrated.",
            "Reference default-integer INT(NaN/Inf), overflowing index bounds/counts and insufficient/zero nonzero-radius buffers are undefined domains, not numerical acceptance cases. Rust unit tests cover their safe rejection.",
            "Only the nrm defined prefix is compared. Fatal output buffers are not read; Rust unit tests separately check retained partial mutations.",
            "ANINT rounds half-ties away from zero. Matrix inputs and output vectors use the original column-vector convention.",
            "Two explicitly labeled inconsistent-dual cases probe literal centering behavior; they do not represent physically reciprocal cells.",
            "Default -O0 and -O3 may lower original MATMUL differently. Their strict failures are retained; extra -ffrontend-optimize configurations are reported separately and do not change the original acceptance result.",
        ],
    }
    profiles=("debug","release")if args.profiles=="both"else(args.profiles,)
    with tempfile.TemporaryDirectory(prefix="qe-rs-rgen-")as temporary:
        temp=Path(temporary)
        specs=[(source,REFERENCE_COMMIT,"Modules/"+name+".f90")for name in ("kind","sort","rgen")]+[(lapack,LAPACK_COMMIT,"BLAS/SRC/dnrm2.f")]
        for repository,commit,name in specs:
            data=subprocess.run(["git","-C",str(repository),"show",f"{commit}:{name}"],capture_output=True,check=True,).stdout
            (temp/Path(name).name).write_bytes(data)
            report["source_sha256"][name]=hashlib.sha256(data).hexdigest()
        (temp/"driver.f90").write_text(DRIVER)
        (temp/"shim.f90").write_text(SHIM)
        expected={}
        report["fortran_matmul_lowering"]={}
        for label,optimization,frontend in (("default-O0","-O0",False),("default-O3","-O3",False),("frontend-O0","-O0",True),("frontend-O3","-O3",True)):
            flags=[optimization,"-std=f2008","-ffree-line-length-none","-ffp-contract=off","-fno-fast-math"]
            if frontend:flags.append("-ffrontend-optimize")
            executable=temp/("oracle-"+label)
            run([compiler,*flags,"kind.f90","sort.f90","rgen.f90","dnrm2.f","shim.f90","driver.f90","-o",executable],cwd=temp,env=env)
            expected[label]=([execute(executable,case,temp,env,True)for case in cases],flags)
            assembly=temp/(label+".s")
            run([compiler,*flags,"-S","rgen.f90","-o",assembly],cwd=temp,env=env)
            report["fortran_matmul_lowering"][label]={"flags":flags,"runtime_matmul_references":[line.strip()for line in assembly.read_text().splitlines()if"matmul_r8"in line]}
        self_check=compare(cases,expected["default-O0"][0],expected["default-O3"][0])
        for example in self_check["failure_examples"]:
            for issue in example["issues"]:
                if"fortran"in issue:issue["fortran_default_O0"]=issue.pop("fortran")
                if"rust"in issue:issue["fortran_default_O3"]=issue.pop("rust")
        report["original_fortran_O0_vs_O3"]=self_check
        for profile in profiles:
            command=["cargo","build","--offline","--locked","--features","oracle-probe","--bin","rgen-probe","--message-format=json"]
            if profile=="release":command.append("--release")
            build=run(command,cwd=repo,env=env)
            artifacts=[json.loads(line)for line in build.stdout.splitlines()]
            executables=[item["executable"]for item in artifacts if item.get("reason")=="compiler-artifact"and item.get("target",{}).get("name")=="rgen-probe"and item.get("executable")]
            if len(executables)!=1:raise RuntimeError("Missing Rust probe executable")
            actual=[execute(executables[0],case,repo,env,False)for case in cases]
            for label,(wanted,flags)in expected.items():
                entry=compare(cases,wanted,actual)
                entry.update({"rust_profile":profile,"fortran_flags":flags,"configuration":label})
                report["explicit_frontend_comparisons"if label.startswith("frontend")else"comparisons"].append(entry)
    report["passed"]=all(entry["failed_cases"]==0 for entry in report["comparisons"])
    report["explicit_frontend_passed"]=all(entry["failed_cases"]==0 for entry in report["explicit_frontend_comparisons"])
    output=json.dumps(report,indent=2,sort_keys=True)+"\n"
    if args.report:args.report.write_text(output)
    sys.stdout.write(output)
    return 0 if report["passed"]else 1


if __name__=="__main__":
    try:sys.exit(main())
    except(OSError,RuntimeError,ValueError,subprocess.SubprocessError)as error:
        print(f"rgen validation failed: {error}",file=sys.stderr)
        sys.exit(2)
