"""Build the pinned serial PWscf, DOS and optional PHonon and atomic executables."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Callable, NamedTuple

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import oracle
from reference_inventory import pinned_repositories


# Metadata key and file under bin of each program whose digest identifies a build.
PROGRAMS = {"executable": "pw.x", "dos": "dos.x"}
# A phonon build links and records these programs too.
PHONON = {"ph": "ph.x", "dynmat": "dynmat.x", "q2r": "q2r.x", "matdyn": "matdyn.x"}
ATOMIC = {"ld1": "ld1.x"}


def extract(repo, revision, destination):
    """Extract the exact tracked objects without consulting a remote or working files."""
    destination.mkdir(parents=True, exist_ok=True)
    with subprocess.Popen(
        ["git", "archive", "--format=tar", revision], cwd=repo, stdout=subprocess.PIPE
    ) as archive:
        subprocess.run(
            ["tar", "-xf", "-", "--no-same-owner", "--no-same-permissions"],
            stdin=archive.stdout,
            cwd=destination,
            check=True,
        )
        if archive.wait():
            raise RuntimeError("could not export the pinned reference")


def build(source, output, jobs, optimization, phonon=False, atomic=False):
    repos = pinned_repositories(source)
    commits = oracle.pinned_commits()
    output = output.resolve()
    if output.is_relative_to(source.resolve()) or output.is_relative_to(oracle.PROJECT):
        raise ValueError("choose an empty build location outside the sources")
    output.mkdir(mode=0o700)
    for path in (".", "external/devxlib", "external/mbd"):
        extract(repos[path], commits[path], output / path)
    env = dict(os.environ, **dict.fromkeys(oracle.THREAD_COUNTS, "1"))
    flags = [
        "--disable-parallel",
        "--disable-openmp",
        "--with-scalapack=no",
        "F90=gfortran",
        "MPIF90=gfortran",
        "CC=gcc",
        "BLAS_LIBS=-lopenblas",
        "LAPACK_LIBS=-lopenblas",
        f"FFLAGS=-{optimization} -g -fallow-argument-mismatch -ffp-contract=off -fno-fast-math",
    ]
    subprocess.run(["./configure", *flags], cwd=output, env=env, check=True)
    # The two required submodules are already materialized from the lock.
    steps = [("pw",), ("-C", "PP/src", "dos.x")]
    linked = PROGRAMS.copy()
    if phonon:
        # The top-level target prepares the PW and linear-response libraries
        # and libph.a.
        steps += [("phlibs",), ("-C", "PHonon/PH", *PHONON.values())]
        linked.update(PHONON)
    if atomic:
        steps.append(("ld1",))
        linked.update(ATOMIC)
    for step in steps:
        subprocess.run(["make", "-j", str(jobs), "update_submodule=:", *step], cwd=output, env=env, check=True)
    record = dict(
        commits=commits,
        configure=flags,
        **{key: oracle.sha((output / "bin" / name).read_bytes()) for key, name in linked.items()},
        make_inc=oracle.sha((output / "make.inc").read_bytes()),
        compiler=subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
    )
    (output / "pw-reference.json").write_text(json.dumps(record, indent=2) + "\n")


def prepared(source, root, env, optimization, *, phonon=(), atomic=()):
    """Return pw.x and the record of a named or freshly built tree after checking its identity.

    `phonon` and `atomic` name the optional programs that the comparison runs.
    """
    path = env.get("QE_RS_PW_" + optimization)
    tree = Path(path).resolve() if path else root / optimization
    if not path:
        build(source, tree, oracle.job_count(env[oracle.WORKERS]), optimization, bool(phonon), bool(atomic))
    exe = tree / "bin/pw.x"
    record = json.loads((tree / "pw-reference.json").read_bytes())
    # Check every recorded program, even those outside the current comparison.
    wanted = PROGRAMS | {key: name for key, name in (PHONON | ATOMIC).items()
                         if key in phonon or key in atomic or key in record}
    for key, name in wanted.items():
        if key not in record:
            hint = " with --phonon" if key in PHONON else " with --atomic" if key in ATOMIC else ""
            raise ValueError(f"the prepared reference has no {name} record, rebuild it{hint}")
    if (
        record["commits"] != oracle.pinned_commits()
        or any(record[key] != oracle.sha(exe.with_name(name).read_bytes()) for key, name in wanted.items())
        or record["make_inc"] != oracle.sha((tree / "make.inc").read_bytes())
        or not any(x.startswith("FFLAGS=-" + optimization + " ") for x in record["configure"])
    ):
        raise ValueError("invalid reference identity or build flags")
    return exe, record


class Diagnostic(NamedTuple):
    """A separate reference for the same inputs and the same Rust observations."""

    label: str
    build: Callable
    execute: Callable
    compare: Callable
    coverage: Callable


def compare_programs(validator, description, *, tools, inputs, acceptance, driver, execute, compare,
                     phonon=(), atomic=(), builder=None, diagnostic=None):
    """Run every input through both reference builds and the selected Rust profiles.

    `inputs(source, report)` returns the files of each case by name. Each run starts in a
    fresh directory that holds only those files. `execute(name, exe, reference, work, files,
    env)` returns the observations of one program and `compare(cases, expected, actual)` the
    comparison record of one build pair. The inputs must be unchanged after every run.

    Programs that need no complete tree have their own `builder(compiler, source, root, env, opt,
    report)`. It returns the first executable and a record with the flags as `configure` and the
    digest of each program.
    """
    parser = oracle.comparison_parser(description)
    if diagnostic:
        parser.add_argument("--diagnose", action="store_true",
                            help=f"also run the {diagnostic.label} diagnostic without changing acceptance")
    args, source, compiler, env = oracle.prepare(parser, serial=True, c_locale=True)
    files = sorted(str(p.relative_to(oracle.PROJECT)) for p in (oracle.PROJECT / "src").rglob("*.rs"))
    report = oracle.metadata(compiler, env, validator, files)
    report["comparison_tools_sha256"].update(oracle.source_hashes(("tools/pw_reference.py", *tools)))
    samples = inputs(source, report)
    hashes = {name: {k: oracle.sha(v) for k, v in files.items()} for name, files in samples.items()}
    report.update(
        cases=len(samples),
        comparisons=[],
        inputs=hashes,
        reference_builds={},
        corpus_sha256=oracle.sha(json.dumps(hashes, sort_keys=True).encode()),
        acceptance=acceptance,
        oracle_driver_sha256=oracle.sha(oracle.pinned_blob(source, driver)),
    )
    with tempfile.TemporaryDirectory(prefix="qe-rs-pw-") as folder:
        root = Path(folder)

        def run(name, exe, reference, action=execute):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                work = Path(tmp)
                for filename, data in samples[name].items():
                    (work / filename).write_bytes(data)
                result = action(name, exe, reference, work, samples[name], env)
                if any((work / f).read_bytes() != v for f, v in samples[name].items()):
                    raise ValueError("calculation changed its input")
                return result

        originals = {}
        observations = {}
        diagnose = diagnostic and args.diagnose

        def compare_set(target, action, judge):
            compiled = {}
            expected = {}
            for opt in ("O0", "O3"):
                if target is report:
                    if builder:
                        exe, record = builder(compiler, source, root, env, opt, report)
                    else:
                        exe, record = prepared(source, root, env, opt, phonon=phonon, atomic=atomic)
                    originals[opt] = exe, record
                else:
                    exe, record = diagnostic.build(compiler, source, root, env, opt, target, *originals[opt])
                target["reference_builds"][opt] = record
                key = "-" + opt
                compiled[key] = (exe, [key, *record["configure"]])
                expected[key] = oracle.map_cases(lambda name: run(name, exe, True, action), samples, env)

            for profile in args.profiles:
                if target is report:
                    # Programs in a group find the other executables beside the first one.
                    exe, *_ = [oracle.build_rust(oracle.PROJECT, profile, name, env)
                               for name in oracle.PROBES[oracle.driver_id(validator)]]
                    got = oracle.map_cases(lambda name: run(name, exe, False), samples, env)
                    if diagnose:
                        observations[profile] = got
                else:
                    got = observations[profile]
                oracle.compare_profile(target, profile, compiled, samples, expected, got, judge)

        compare_set(report, execute, compare)
        if diagnose:
            extra = dict(required=False, passed=False, complete=False, cases=len(samples),
                         comparisons=[], reference_builds={}, source_sha256={})
            report["reference_variants"] = {diagnostic.label: extra}
            try:
                compare_set(extra, diagnostic.execute, diagnostic.compare)
                covered = diagnostic.coverage(extra, report)
                extra["complete"] = covered and len(extra["comparisons"]) == 2 * len(args.profiles)
                extra["passed"] = extra["complete"] and all(row["failed_cases"] == 0 for row in extra["comparisons"])
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
                # Retain the ordinary comparison even with an incomplete prepared tree.
                extra["error"] = str(error)
    return oracle.finish(args, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=oracle.job_count, default=1)
    parser.add_argument("--optimization", choices=("O0", "O2", "O3"), default="O2")
    parser.add_argument("--phonon", action="store_true",
                        help="also build and record " + ", ".join(PHONON.values()))
    parser.add_argument("--atomic", action="store_true",
                        help="also build and record " + ", ".join(ATOMIC.values()))
    args = parser.parse_args()
    os.umask(0o077)
    build(args.source, args.output, args.jobs, args.optimization, args.phonon, args.atomic)


if __name__ == "__main__":
    main()
