#!/usr/bin/env python3
"""Validate seven real level-one BLAS ports against pinned, unmodified sources.

Acceptance, fixed before evaluation: arithmetic outputs require exact non-NaN
bits and NaN classification. Copy/swap and every unmodified array element
require all bits, including NaN payloads. IDAMAX's integer result is exact.
No tolerance is used. Bounds/index-overflow precondition errors are tested
in Rust, never by invoking undefined Fortran array/index arithmetic.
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
import struct
import subprocess
import sys
import tempfile

REFERENCE_COMMIT = "9f93ddec427d2b9a45bb72d828c6d324f62fcabd"
LAPACK_COMMIT = "12d825396fcef1e0a1b27be9f119f9e554621e55"
ROUTINES = ("dasum", "daxpy", "dcopy", "ddot", "dscal", "dswap", "idamax")
FLAGS = ("-ffp-contract=off", "-fno-fast-math", "-fcheck=bounds")
DRIVER = """program blas_vector_oracle
  use, intrinsic :: iso_fortran_env, only: real64, int64, input_unit, output_unit, iostat_end
  implicit none
  integer :: mode, n, incx, incy, nx, ny, stat, i, integer_result
  integer(int64) :: alpha_bits
  character(16) :: word
  integer(int64), allocatable :: raw(:)
  real(real64), allocatable :: x(:), y(:)
  real(real64) :: alpha, result
  real(real64), external :: dasum, ddot
  integer, external :: idamax
  if (storage_size(0.0_real64) /= 64 .or. radix(0.0_real64) /= 2 .or. &
      digits(0.0_real64) /= 53 .or. maxexponent(0.0_real64) /= 1024 .or. &
      minexponent(0.0_real64) /= -1021 .or. bit_size(0_int64) /= 64 .or. bit_size(0) /= 32) &
      error stop 'Oracle requires binary64/default integer32'
  do
    read(input_unit, *, iostat=stat) mode, n, incx, incy, nx, ny, word
    if (stat == iostat_end) exit
    if (stat /= 0) error stop 'Invalid header'
    read(word, '(Z16)') alpha_bits
    alpha = transfer(alpha_bits, alpha)
    allocate(x(nx), y(ny), raw(nx))
    read(input_unit, '(*(Z16,1X))') raw
    x = transfer(raw, x, nx)
    deallocate(raw)
    allocate(raw(ny))
    read(input_unit, '(*(Z16,1X))') raw
    y = transfer(raw, y, ny)
    deallocate(raw)
    result = 0.0_real64
    integer_result = 0
    select case(mode)
    case(0)
      result = dasum(n,x,incx)
    case(1)
      call daxpy(n,alpha,x,incx,y,incy)
    case(2)
      call dcopy(n,x,incx,y,incy)
    case(3)
      result = ddot(n,x,incx,y,incy)
    case(4)
      call dscal(n,alpha,x,incx)
    case(5)
      call dswap(n,x,incx,y,incy)
    case(6)
      integer_result = idamax(n,x,incx)
    case default
      error stop 'Invalid mode'
    end select
    write(output_unit, '(A,1X,Z16.16,1X,I0)', advance='no') 'ok', transfer(result,0_int64), integer_result
    do i=1,nx
      write(output_unit, '(1X,Z16.16)', advance='no') transfer(x(i),0_int64)
    end do
    do i=1,ny
      write(output_unit, '(1X,Z16.16)', advance='no') transfer(y(i),0_int64)
    end do
    write(output_unit,'(A)') ''
    deallocate(x,y)
  end do
end program blas_vector_oracle
"""


def run(command, cwd, input_text=None, env=None):
    proc = subprocess.run([str(x) for x in command], cwd=cwd, input=input_text, text=True,
                          capture_output=True, env=env, check=False)
    if proc.returncode:
        raise RuntimeError(f"Command exited {proc.returncode}: {command!r}\n{proc.stdout}\n{proc.stderr}")
    return proc


def bits(value):
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def is_nan(word):
    return word & 0x7ff0000000000000 == 0x7ff0000000000000 and word & 0x000fffffffffffff != 0


def corpus(seed, random_cases):
    rng = random.Random(seed)
    cases = []
    specials = [bits(v) for v in (0.0, -0.0, 1.0, -1.0, math.inf, -math.inf)] + [
        1, 0x8000000000000001, 0x0010000000000000, 0x7fefffffffffffff,
        0x7ff8000000000123, 0xfff8000000000456, 0x7ff0000000000001,
        0xfff0000000001234, bits(1e16), bits(-1e16), bits(1e-250), bits(1e250)]

    def add(name, category, mode, n, ix, iy, alpha, x, y):
        cases.append(dict(name=name, category=category, mode=mode, n=n, incx=ix,
                          incy=iy, alpha=alpha, x=list(x), y=list(y)))

    for mode in range(7):
        for n in (-(2**31), -3, 0):
            for ix, iy in ((1, 1), (0, 0), (-(2**31), 2**31-1)):
                add(f"early-{mode}-{n}-{ix}-{iy}", "early-return", mode, n, ix, iy,
                    bits(math.nan), specials[:3], specials[-3:])
        if mode in (0, 4, 6):
            for ix in (-(2**31), -2, 0):
                add(f"nonpositive-{mode}-{ix}", "early-return", mode, 2**31-1, ix, 1,
                    bits(math.nan), specials[:3], [])
        for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 29, 30, 31):
            strides = ((ix, iy) for ix in (-3, -1, 0, 1, 2, 4) for iy in (-2, 0, 1, 3))
            for ix, iy in strides:
                nx = 1+(n-1)*abs(ix)+3
                ny = 1+(n-1)*abs(iy)+2
                x = [bits((i % 9 - 4)/3) for i in range(nx)]
                y = [bits((i % 7 - 3)*0.25) for i in range(ny)]
                add(f"stride-{mode}-{n}-{ix}-{iy}", "stride-and-unroll", mode, n, ix, iy, bits(0.75), x, y)
        for ix, iy in ((1, 1), (-2, 3), (0, 0), (2, -1)):
            for index, special in enumerate(specials):
                n = 8
                x = [bits(0.5)]*(1+(n-1)*abs(ix)+2)
                y = [bits(-2.0)]*(1+(n-1)*abs(iy)+3)
                x[0] = special
                x[(n-1)*abs(ix)] = specials[(index+7) % len(specials)]
                y[0] = specials[(index+3) % len(specials)]
                add(f"ieee-{mode}-{ix}-{iy}-{index}", "ieee-special", mode, n, ix, iy, special, x, y)
        for index in range(random_cases):
            n = rng.randrange(1, 65)
            ix, iy = rng.randrange(-4, 5), rng.randrange(-4, 5)
            if index % 4 == 0:
                ix = iy = 1
            nx, ny = 1+(n-1)*abs(ix)+rng.randrange(5), 1+(n-1)*abs(iy)+rng.randrange(5)
            def value():
                if index % 3 == 0:
                    return rng.choice(specials)
                if index % 3 == 1:
                    return rng.getrandbits(64)
                return bits(math.ldexp(rng.uniform(-1, 1), rng.randrange(-200, 201)))
            add(f"random-{mode}-{index}", "random", mode, n, ix, iy, value(),
                [value() for _ in range(nx)], [value() for _ in range(ny)])
    # Explicit source early returns with nominally enormous unused dimensions.
    for a in (bits(0.0), bits(-0.0)):
        add(f"alpha-zero-{a:x}", "early-return", 1, 2**31-1, -(2**31), 2**31-1, a, [], [])
    add("idamax-one-no-read", "early-return", 6, 1, 2**31-1, 1, bits(1.0), [], [])
    for mode in (0, 3):
        for n in range(1, 33):
            x = [bits(v) for v in ([1e16, 1.0, -1e16, 1.0, 1e-250]*7)[:n]]
            add(f"cancellation-{mode}-{n}", "cancellation", mode, n, 1, 1, bits(1.0), x, [bits(1.0)]*n)
    return cases


def serialize(cases):
    records = []
    for c in cases:
        records.extend([f"{c['mode']} {c['n']} {c['incx']} {c['incy']} {len(c['x'])} {len(c['y'])} {c['alpha']:016x}",
                        " ".join(f"{w:016x}" for w in c['x']), " ".join(f"{w:016x}" for w in c['y'])])
    return "\n".join(records)+"\n"


def parse_output(text, cases):
    lines = text.splitlines()
    if len(lines) != len(cases):
        raise RuntimeError(f"Expected {len(cases)} records, got {len(lines)}")
    records = []
    for c, line in zip(cases, lines):
        words = line.split()
        if len(words) != 3+len(c['x'])+len(c['y']) or words[0] != "ok":
            raise RuntimeError(f"Invalid output for {c['name']}: {line[:300]}")
        records.append((int(words[1],16),int(words[2]),[int(w,16) for w in words[3:]]))
    return records


def modified(c, array):
    mode, n = c['mode'], c['n']
    if n <= 0 or mode == 1 and c['alpha'] & 0x7fffffffffffffff == 0:
        return set()
    if array == 'x':
        if mode not in (4,5) or mode == 4 and c['incx'] <= 0:
            return set()
        inc = c['incx']
    else:
        if mode not in (1,2,5):
            return set()
        inc = c['incy']
    start = (1-n)*inc if inc < 0 else 0
    return {start+i*inc for i in range(n)}


def compare(cases, expected, actual):
    counts = Counter()
    examples = []
    for c, left, right in zip(cases, expected, actual):
        failed = False
        counts['cases'] += 1
        if left[1] != right[1]:
            counts['integer_mismatches'] += 1
            failed = True
        counts['integer_values'] += 1
        touched = modified(c,'x') | {len(c['x'])+i for i in modified(c,'y')}
        pairs = [(left[0],right[0],False)]
        pairs += [(a,b,c['mode'] in (2,5) or i not in touched)
                  for i,(a,b) in enumerate(zip(left[2],right[2]))]
        # Verify the oracle as well as Rust did not modify any untouched bits.
        for i,(a,b,original) in enumerate(zip(left[2],right[2],c['x']+c['y'])):
            if i not in touched and (a != original or b != original):
                counts['unchanged_input_mismatches'] += 1
                failed = True
        for i,(a,b,all_bits) in enumerate(pairs):
            counts['float_values'] += 1
            counts['bitwise_equal_values'] += a == b
            counts['all_bits_required_values'] += all_bits
            mismatch = a != b
            if mismatch and not all_bits and is_nan(a) and is_nan(b):
                counts['differing_nan_bits'] += 1
                counts['differing_nan_signs'] += (a ^ b) >> 63
                counts['differing_nan_payloads'] += (a & 0xfffffffffffff) != (b & 0xfffffffffffff)
                mismatch = False
            if mismatch:
                counts['float_mismatches'] += 1
                failed = True
                if len(examples) < 10:
                    examples.append(dict(case=c['name'],routine=ROUTINES[c['mode']],index=i,
                                         fortran=f"{a:016x}",rust=f"{b:016x}",all_bits_required=all_bits))
        counts['failed_cases'] += failed
    return {**dict(counts),'failure_examples':examples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--report',type=Path)
    parser.add_argument('--seed',type=lambda v:int(v,0),default=0x5145424c4153)
    parser.add_argument('--random-cases',type=int,default=320)
    parser.add_argument('--fortran-compiler',default='gfortran')
    args=parser.parse_args()
    if args.random_cases < 0:
        parser.error('--random-cases must be nonnegative')
    repo=Path(__file__).resolve().parents[1]
    source=(args.source or repo.parent/'q-e-7.6').resolve()
    dependency=source/'external/lapack'
    compiler=shutil.which(args.fortran_compiler)
    if compiler is None:
        parser.error('Fortran compiler unavailable')
    gitlink=run(['git','-C',source,'ls-tree',REFERENCE_COMMIT,'external/lapack'],repo).stdout.split()
    if len(gitlink) < 3 or gitlink[2] != LAPACK_COMMIT:
        raise RuntimeError('Pinned QE LAPACK gitlink mismatch')
    env=os.environ.copy()
    for name in ('RUSTFLAGS','RUSTC','RUSTC_WRAPPER','RUSTC_WORKSPACE_WRAPPER'):
        env.pop(name,None)
    env['CARGO_ENCODED_RUSTFLAGS']=''
    cases=corpus(args.seed,args.random_cases)
    input_text=serialize(cases)
    hash_file=lambda name:hashlib.sha256((repo/name).read_bytes()).hexdigest()
    report=dict(reference_commit=REFERENCE_COMMIT,lapack_commit=LAPACK_COMMIT,reference_repository="pinned Git objects",
                source_sha256={},rust_source_sha256={name:hash_file(name) for name in
                ('Cargo.toml','Cargo.lock','src/blas.rs','src/blas/vector.rs','tools/blas_vector_probe.rs','tests/blas_vector.rs')},
                validator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                oracle_driver_sha256=hashlib.sha256(DRIVER.encode()).hexdigest(),
                corpus_sha256=hashlib.sha256(input_text.encode('ascii')).hexdigest(),
                seed=args.seed,random_cases_per_routine=args.random_cases,cases=len(cases),
                cases_by_routine=dict(Counter(ROUTINES[c['mode']] for c in cases)),
                case_categories=dict(Counter(c['category'] for c in cases)),
                platform=dict(system=platform.system(),release=platform.release(),machine=platform.machine()),
                rustc=run(['rustc','--version'],repo,env=env).stdout.strip(),
                cargo=run(['cargo','--version'],repo,env=env).stdout.strip(),python=platform.python_version(),
                fortran_compiler=run([compiler,'--version'],repo).stdout.splitlines()[0],
                rust_build_environment={key:env.get(key) for key in ('CARGO_ENCODED_RUSTFLAGS','RUSTFLAGS','RUSTC','RUSTC_WRAPPER','RUSTC_WORKSPACE_WRAPPER')},
                acceptance='Arithmetic non-NaN bitwise/NaN classification; copies, swaps, untouched buffers all bits; integer results exact',
                bounds_policy='Nonaliasing slices; Rust rejects insufficient storage and default-integer32 index overflow before mutation; oracle cases stay within defined source arithmetic',
                limits='Standalone serial CPU only; no QE executable/MPI/GPU integration or floating-point trap/flag compatibility',comparisons=[])
    with tempfile.TemporaryDirectory(prefix='qe-rs-blas-vector-') as tmp:
        temp=Path(tmp)
        for name in ROUTINES:
            path=f'BLAS/SRC/{name}.f'
            data=subprocess.check_output(['git','-C',str(dependency),'show',f'{LAPACK_COMMIT}:{path}'],)
            report['source_sha256']['external/lapack/'+path]=hashlib.sha256(data).hexdigest()
            (temp/(name+'.f')).write_bytes(data)
        (temp/'driver.f90').write_text(DRIVER)
        oracle={}
        for opt in ('-O0','-O3'):
            executable=temp/('oracle-'+opt[1:])
            run([compiler,opt,*FLAGS,*[name+'.f' for name in ROUTINES],'driver.f90','-o',executable],temp)
            oracle[opt]=parse_output(run([executable],temp,input_text).stdout,cases)
        for profile in ('debug','release'):
            command=['cargo','build','--offline','--locked','--features','oracle-probe','--bin','blas-vector-probe','--message-format=json']
            if profile == 'release':
                command.append('--release')
            build=run(command,repo,env=env)
            artifacts=[json.loads(line) for line in build.stdout.splitlines()]
            executable=next(a['executable'] for a in artifacts if a.get('reason')=='compiler-artifact' and a.get('target',{}).get('name')=='blas-vector-probe' and a.get('executable'))
            actual=parse_output(run([executable],repo,input_text,env).stdout,cases)
            for opt,expected in oracle.items():
                item=compare(cases,expected,actual)
                item.update(rust_profile=profile,fortran_flags=[opt,*FLAGS])
                report['comparisons'].append(item)
    report['passed']=all(c['failed_cases']==0 for c in report['comparisons'])
    output=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if args.report:
        args.report.write_text(output)
    sys.stdout.write(output)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError,RuntimeError,subprocess.SubprocessError,ValueError) as error:
        print(f'BLAS vector validation failed: {error}',file=sys.stderr)
        sys.exit(2)
