#!/usr/bin/env python3
"""Run both complete fqha programs from standard input and compare their output files."""

from hashlib import sha256
from pathlib import Path
import tempfile

import oracle as harness


SOURCE = "PHonon/PH/fqha.f90"
FILES = ("src/bin/fqha.rs","src/ph/fqha.rs","src/ph/mod.rs","src/upf/read_ps.rs","src/upf/xml.rs",
         "src/blas/vector.rs","src/fortran/mod.rs","src/fortran/chars.rs","src/fortran/format.rs",
         "src/fortran/formatted_write.rs","src/fortran/list_read.rs")


def corpus():
    regular = b"0 0\n25 0.0125\n50 0.025\n75 0.03\n100 0.0525\n"
    limit = b"".join(f"{i} 0.0003\n".encode("ascii") for i in range(10000))
    return [
        ("default",regular,b"\n0\n150\n300\n600\n-1\n"),
        ("named",regular,b"free energy.dat\n25.0\n1.5d2\n300\n"),
        ("blank-name",regular,b"   \n-0.0\n300\n/\n-2\n"),
        ("single",b"1.25 0.125\n",b"out.dat\n0\n50\n-1\n"),
        ("last-spacing",b"2*0.0\n10 0.01\n25 0.125\n27 0.5\n",b"out.dat\n0\n100\n-1\n"),
        ("clipped",b"-1.0 0.25\n-0.125 0.125\n25.0 0.5\n",b"\n0\n273.15\n-1\n"),
        ("split-records",b"0\n\n1.0\n1.5,0.25\n3.0 0.125 9\n",b"out.dat\n\n0\n200\n-1\n"),
        ("bad-grid",b"0 1\n-1.25 1\n",b""),
        ("bad-row",b"0 0\n25 invalid\n",b""),
        ("bad-temperature",regular,b"free.dat\n300\nbad\n"),
        ("no-temperature",regular,b"out.dat\n-1\n"),
        ("exact-limit",limit,b"\n0\n-1\n"),
        ("over-limit",limit+b"10000 0.5\n",b"out.dat\n0\n-1\n"),
    ]


def observe(executable, root, env, case):
    name, dos, answers = case
    with tempfile.TemporaryDirectory(dir=root,prefix="fqha-") as work:
        folder = Path(work)
        path = folder / "phonon dos.dat"
        path.write_bytes(dos)
        process = harness.run([executable],folder,path.name.encode("ascii")+b"\n"+answers,
                              env=env,check=False,text=False)
        if process.returncode!=0 or path.read_bytes()!=dos:
            raise RuntimeError(f"unexpected fqha exit or changed input in {name}")
        files = {entry.name:entry.read_bytes() for entry in folder.iterdir() if entry!=path}
        return process.stdout,process.stderr,files


def compare(cases, expected, actual):
    failed = 0
    file_count = 0
    rows = 0
    examples = []
    for (name,_,_), (out,err,files), (got,diag,written) in zip(cases,expected,actual,strict=True):
        file_count += len(files)
        rows += sum(len(data.splitlines()) for data in files.values())
        differences = []
        for stream,left,right in (("stdout",out,got),("stderr",err,diag)):
            if left!=right:
                offset = next((i for i,(a,b) in enumerate(zip(left,right)) if a!=b), min(len(left),len(right)))
                differences.append(dict(stream=stream,byte=offset,fortran=left[offset:offset+12].hex(),
                                        rust=right[offset:offset+12].hex()))
        if files!=written:
            differences.append(dict(stream="files",fortran={k:harness.sha(v) for k,v in files.items()},
                                    rust={k:harness.sha(v) for k,v in written.items()}))
        if differences:
            failed += 1
            examples.append(dict(case=name,differences=differences))
    if not rows or not file_count:
        raise RuntimeError("missing reference free-energy files")
    return dict(cases=len(cases),failed_cases=failed,output_files=file_count,free_energy_rows=rows,
                failure_examples=examples)


def main():
    args,source,compiler,env = harness.prepare(harness.comparison_parser(__doc__),serial=True,c_locale=True)
    report = harness.metadata(compiler,env,__file__,FILES)
    cases = corpus()
    digest = sha256()
    for name,dos,answers in cases:
        for value in (name.encode("ascii"),dos,answers):
            digest.update(len(value).to_bytes(8,"little"))
            digest.update(value)
    with tempfile.TemporaryDirectory(prefix="qe-rs-fqha-") as temporary:
        root = Path(temporary)
        units = harness.stage_sources(source,root,[SOURCE],report)
        report.update(cases=len(cases),comparisons=[],case_names=[name for name,_,_ in cases],
                      corpus_sha256=digest.hexdigest(),oracle_driver_sha256=report["source_sha256"][SOURCE],
                      acceptance="Identical standard streams, successful exits, output filenames and complete file bytes",
                      scope="Unmodified fqha program with regular DOS files and scripted temperatures")
        compiled = harness.compile_oracles(compiler,root,units,env,(*harness.FORTRAN_FLAGS,"-fcheck=bounds"))

        def run_all(executable):
            return harness.map_cases(lambda case: observe(executable,root,env,case),cases,env)

        expected = {opt:run_all(executable) for opt,(executable,_) in compiled.items()}
        for profile in args.profiles:
            executable = harness.build_rust(harness.PROJECT,profile,harness.probe_name(__file__),env)
            harness.compare_profile(report,profile,compiled,cases,expected,run_all(executable),compare)
    return harness.finish(args,report)


if __name__=="__main__":
    harness.cli(main,"Phonon free energies")
