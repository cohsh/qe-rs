#!/usr/bin/env python3
"""Pinned, independent-process oracle for DNRM2 and QE rgen.

Acceptance is fixed before comparison: exact non-NaN binary64 values (including
zero signs/infinity), NaN classification, and exact counts/errors/vector order.
Fortran fatal errors use a diagnostic-only shim stopping with 86; Rust's Result
is rendered as ERR and returns normally. Undefined fatal output buffers are not
read. Array bounds and nonfinite/overflowing default-integer index estimates are
outside the original valid calling domain and are tested by Rust unit tests.
"""

from collections import Counter
import math
from pathlib import Path
import random
import tempfile

import oracle as harness
from oracle import PROJECT as repo, bits_float, float_bits, is_nan_bits, run


I = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
RUST_FILES = ("src/blas.rs", "src/precision.rs", "src/dense.rs", "src/lattice/rgen.rs", "src/lattice.rs", "src/sort.rs",
              "src/cell/mod.rs", "src/fortran/mod.rs", "src/diagnostics.rs", "src/bin/rgen_probe.rs", "tools/validate_rgen.py",
              "Cargo.toml", "Cargo.lock")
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


def rgen_case(name, dtau, radius, at=I, bg=None, capacity=512):
    bg = reciprocal(at) if bg is None else bg
    values = (radius,) + tuple(dtau) + tuple(x for a in at for x in a) + tuple(x for b in bg for x in b)
    return {"name": name, "op": "rgen", "first": capacity, "second": 0, "bits": tuple(map(float_bits, values))}


def matmul_cases():
    """Separate cancellation probes for the two MATMUL calls in Modules/rgen.f90."""
    # (1+d)*(1-d) rounds to 1 in binary64. Subtracting the unrounded
    # product instead leaves d**2. Both reciprocal pairs have one neighbour
    # at radius 0.5, so its first coordinate needs no sorting or matching.
    d = 2.0**-27
    return [
        # dtau*bg can change ds(1) from 0 to d**2, then r(1,1) from d+d**2 to d.
        rgen_case("dtau-times-bg", (1.0, 1.0-d, 0.25), 0.5,
                  at=(I[0], (1.0+d, 1.0, 0.0), I[2])),
        # Here ds(1) rounds to 1/4 either way. at*ds can change r(1,1)
        # from zero to -d**2/4. Neither input diagnoses a compiler on its own.
        rgen_case("at-times-ds", (0.0, (1.0-d)/4, 0.25), 0.5,
                  at=(I[0], (-1.0-d, 1.0, 0.0), I[2])),
    ]


def make_corpus(seed, count):
    cases = []

    def add_norm(name, values, n=None, inc=1, raw=False):
        cases.append({"name": name, "op": "norm", "first": len(values) if n is None else n,
                      "second": inc, "bits": tuple(values) if raw else tuple(float_bits(x) for x in values)})

    def add_rgen(*args, **kwargs):
        cases.append(rgen_case(*args, **kwargs))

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
    process = run([executable], cwd, case["input_line"], env, check=False)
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


def execute_cases(executable, cases, env, *, oracle):
    # Each input has its own process, including calls that stop in the error shim.
    cwd = executable.parent if oracle else repo
    return harness.map_cases(lambda case: execute(executable, case, cwd, env, oracle), cases, env)


def compare(cases, expected, actual, *, matches=None):
    counts = Counter()
    examples = []
    max_absolute_error = 0.0
    max_ulp_distance = 0
    for case,wanted,got in zip(cases,expected,actual,strict=True):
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
        if matches is not None:
            matches.append(not issues)
        if issues:
            counts["failed_cases"]+=1
            if len(examples)<16:
                examples.append({"case":case["name"],"op":case["op"],"input":case["input_line"].strip(),"issues":issues[:16]})
    for key in ("failed_cases","metadata_mismatches","length_mismatches","float_mismatches","differing_nan_bits","differing_nan_signs","differing_nan_payloads"):
        counts.setdefault(key,0)
    return {**counts,"max_finite_absolute_error":max_absolute_error,"max_finite_ulp_distance":max_ulp_distance,"failure_examples":examples}


def default_agreement(cases, original, rust_o0, rust_o3):
    """Classify complete records using the three existing pairwise comparisons."""
    categories = {
        (True, True, True): "all_agree",
        (True, False, False): "fortran_agrees_rust_differs",
        (False, True, False): "rust_matches_O0_only",
        (False, False, True): "rust_matches_O3_only",
        (False, False, False): "all_differ",
    }
    counts = dict.fromkeys(categories.values(), 0)
    differences = {}
    for case, same, o0, o3 in zip(cases, original, rust_o0, rust_o3, strict=True):
        category = categories[same, o0, o3]
        counts[category] += 1
        if category != "all_agree":
            differences.setdefault(category, []).append(case["name"])
    return {"counts": counts, "differing_cases": differences}


def main():
    parser = harness.comparison_parser(__doc__, seed=0x5247454E, random_cases=256)
    parser.add_argument("--lapack",type=Path)
    args, source, compiler, env = harness.prepare(parser, serial=True)
    cases=make_corpus(args.seed,args.random_cases)
    report = {
        **harness.metadata(compiler, env, __file__, RUST_FILES, env_key="environment"),
        "lapack_commit": harness.LAPACK_COMMIT,
        "oracle_driver_sha256": harness.sha(DRIVER.encode()), "capture_shim_sha256": harness.sha(SHIM.encode()),
        "corpus_sha256": harness.corpus_hash(cases),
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
    # Keep the corpus digest independent of this reusable wire representation.
    size = len(cases)
    inputs = [dict(case, input_line=protocol(case)) for case in cases + matmul_cases()]
    cases = inputs[:size]
    report["default_agreement"] = {}
    diagnostics = report["matmul_diagnostics"] = {
        case["name"]: {"input": case["input_line"].strip(), "outputs": {}} for case in inputs[size:]
    }

    def collect(executable, label, *, oracle):
        records = execute_cases(executable, inputs, env, oracle=oracle)
        # The two diagnostic records never enter acceptance or regression digests.
        for case, record in zip(inputs[size:], records[size:], strict=True):
            diagnostics[case["name"]]["outputs"][label] = {
                **record, "bits": [f"{word:016x}" for word in record["bits"]]
            }
        return records[:size]

    with tempfile.TemporaryDirectory(prefix="qe-rs-rgen-")as temporary:
        temp=Path(temporary)
        paths = ("Modules/kind.f90", "Modules/sort.f90", "Modules/rgen.f90", "external/lapack/BLAS/SRC/dnrm2.f")
        files = harness.stage_sources(source, temp, paths, report, lapack=args.lapack)
        # Retain the original submodule-relative DNRM2 key in this report.
        report["source_sha256"]["BLAS/SRC/dnrm2.f"] = report["source_sha256"].pop(paths[-1])
        (temp/"driver.f90").write_text(DRIVER)
        (temp/"shim.f90").write_text(SHIM)
        expected={}
        report["fortran_matmul_lowering"]={}
        for variant, extra in (("default", ()), ("frontend", ("-ffrontend-optimize",))):
            compiled = harness.compile_oracles(compiler, temp, [*files, "shim.f90", "driver.f90"], env,
                                               (*harness.FORTRAN_FLAGS, *extra), prefix=variant + "-")
            for opt, (executable, flags) in compiled.items():
                label = f"{variant}-{opt[1:]}"
                records = collect(executable, label, oracle=True)
                expected[label] = (records, flags, harness.corpus_hash(records))
                assembly = executable.parent / (label + ".s")
                run([compiler, *flags, "-S", "rgen.f90", "-o", assembly], cwd=executable.parent, env=env)
                report["fortran_matmul_lowering"][label] = {
                    "flags": flags, "runtime_matmul_references": [
                        line.strip() for line in assembly.read_text().splitlines() if "matmul_r8" in line
                    ],
                }
        original = []
        self_check=compare(cases,expected["default-O0"][0],expected["default-O3"][0],matches=original)
        for example in self_check["failure_examples"]:
            for issue in example["issues"]:
                if"fortran"in issue:issue["fortran_default_O0"]=issue.pop("fortran")
                if"rust"in issue:issue["fortran_default_O3"]=issue.pop("rust")
        report["original_fortran_O0_vs_O3"]=self_check
        for profile in args.profiles:
            executable = harness.build_rust(repo, profile, harness.probe_name(__file__), env)
            actual = collect(executable, f"rust-{profile}", oracle=False)
            rust_digest = harness.corpus_hash(actual)
            agreement = {"default-O0": [], "default-O3": []}
            for label,(wanted,flags,reference_digest)in expected.items():
                entry=compare(cases,wanted,actual,matches=agreement.get(label))
                entry.update(rust_output_sha256=rust_digest, fortran_output_sha256=reference_digest)
                entry.update({"rust_profile":profile,"fortran_flags":flags,"configuration":label})
                report["explicit_frontend_comparisons"if label.startswith("frontend")else"comparisons"].append(entry)
            report["default_agreement"][profile] = default_agreement(
                cases, original, agreement["default-O0"], agreement["default-O3"])
    report["explicit_frontend_passed"] = all(
        entry["failed_cases"] == 0 for entry in report["explicit_frontend_comparisons"]
    )
    return harness.finish(args, report)


if __name__ == "__main__":
    harness.cli(main, "rgen")
