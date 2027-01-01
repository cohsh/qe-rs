"""Build the pinned serial PWscf, DOS and optional PHonon, atomic and utility programs."""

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
from port_status import TARGETS
from reference_inventory import pinned_repositories


# Metadata key and file under bin of each program whose digest identifies a build.
PROGRAMS = {"executable": "pw.x", "dos": "dos.x"}
# A phonon build links and records these programs too.
PHONON = {"ph": "ph.x", "dynmat": "dynmat.x", "q2r": "q2r.x", "matdyn": "matdyn.x"}
ATOMIC = {"ld1": "ld1.x"}
UTILITIES = oracle.UTILITIES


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


def configuration(optimization):
    return [
        "--disable-parallel",
        "--disable-openmp",
        "--with-scalapack=no",
        "F90=gfortran",
        "MPIF90=gfortran",
        "CC=gcc",
        "BLAS_LIBS=-lopenblas",
        "LAPACK_LIBS=-lopenblas",
        f"FFLAGS=-{optimization} -g -fallow-argument-mismatch " + " ".join(oracle.FP_FLAGS),
    ]


def build(source, output, jobs, optimization, phonon=False, atomic=False, utilities=()):
    repos = pinned_repositories(source)
    commits = oracle.pinned_commits()
    output = output.resolve()
    if output.is_relative_to(source.resolve()) or output.is_relative_to(oracle.PROJECT):
        raise ValueError("choose an empty build location outside the sources")
    output.mkdir(mode=0o700)
    for path in (".", "external/devxlib", "external/mbd"):
        extract(repos[path], commits[path], output / path)
    env = dict(os.environ, **dict.fromkeys(oracle.THREAD_COUNTS, "1"))
    flags = configuration(optimization)
    subprocess.run(["./configure", *flags], cwd=output, env=env, check=True)
    # The two required submodules are already materialized from the lock.
    steps = [("pw",), ("-C", "PP/src", "dos.x")]
    linked = PROGRAMS.copy()
    if phonon or "epa" in utilities:
        # The top-level target prepares the PW and linear-response libraries
        # and libph.a.
        steps.append(("phlibs",))
    if phonon:
        steps.append(("-C", "PHonon/PH", *PHONON.values()))
        linked.update(PHONON)
    if atomic:
        steps.append(("ld1",))
        linked.update(ATOMIC)
    for key in utilities:
        target = linked[key] = UTILITIES[key]
        steps.append(("-C", str(Path(TARGETS[target]).parent), target))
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


def prepared(source, root, env, optimization, *, phonon=(), atomic=(), utilities=()):
    """Return pw.x and the record of a named or freshly built tree after checking its identity.

    The keyword arguments name the optional programs that the comparison runs.
    """
    path = env.get("QE_RS_PW_" + optimization)
    tree = Path(path).resolve() if path else root / optimization
    if not path:
        build(source, tree, oracle.job_count(env[oracle.WORKERS]), optimization, bool(phonon), bool(atomic), utilities)
    exe = tree / "bin/pw.x"
    record = json.loads((tree / "pw-reference.json").read_bytes())
    # Check every recorded program, even those outside the current comparison.
    wanted = PROGRAMS | {key: name for key, name in (PHONON | ATOMIC | UTILITIES).items()
                         if key in phonon or key in atomic or key in utilities or key in record}
    for key, name in wanted.items():
        if key not in record:
            hint = next((f" with --{flag}" for flag, targets in (
                ("phonon", PHONON), ("atomic", ATOMIC), ("utilities", UTILITIES)) if key in targets), "")
            raise ValueError(f"the prepared reference has no {name} record, rebuild it{hint}")
    if (
        record["commits"] != oracle.pinned_commits()
        or any(record[key] != oracle.sha(exe.with_name(name).read_bytes()) for key, name in wanted.items())
        or record["make_inc"] != oracle.sha((tree / "make.inc").read_bytes())
        or record["configure"] != configuration(optimization)
    ):
        raise ValueError("invalid reference identity or build flags")
    return exe, record


def reference_pair(report, prepare):
    """Bind each executable to its recorded flags and reference identity."""
    builds = report["reference_builds"] = {}
    compiled = {}
    for opt in ("O0", "O3"):
        exe, record = prepare(opt)
        builds[opt] = record
        key = "-" + opt
        compiled[key] = exe, [key, *record["configure"]]
    return compiled


class Diagnostic(NamedTuple):
    """A separate reference for the same inputs and the same Rust observations."""

    label: str
    build: Callable
    execute: Callable
    compare: Callable
    coverage: Callable


def select_inputs(cases, args, report):
    """Select fresh runs by name. Previous verdicts supply names only."""
    retry = None
    if args.failed_from is not None:
        if args.report is not None and args.report.exists() and args.report.samefile(args.failed_from):
            raise ValueError("choose a new output path to preserve the previous report")
        raw = args.failed_from.read_bytes()
        previous = json.loads(raw)
        try:
            if any(previous[key] != report[key] for key in ("reference_commit", "oracle_driver_sha256")):
                raise ValueError("different reference revision or program")
            if not isinstance(previous["inputs"], dict) or previous["cases"] != len(previous["inputs"]):
                raise ValueError("invalid previous input list")
            rows = previous["comparisons"]
            profiles = previous.get("requested_profiles", {row["rust_profile"] for row in rows})
            if not set(profiles) <= {"debug", "release"}:
                raise ValueError("invalid previous profile")
            runs = []
            for row in rows:
                results = row["results"]
                if any(type(r["failed"]) is not bool for r in results):
                    raise ValueError("invalid previous input verdict")
                names = [r["case"] for r in results if r["failed"]]
                if row["failures"] != names or row["failed_cases"] != len(names):
                    raise ValueError("inconsistent previous failures")
                observations = [(r["case"], "fail" if r["failed"] else "pass") for r in results]
                runs.append((oracle.build_pair(row, "fortran_flags"), observations))
            retry = dict(cases=list(previous["inputs"]), configurations=oracle.build_pairs(profiles), runs=runs)
        except (AttributeError, IndexError, KeyError, TypeError) as error:
            raise ValueError("invalid previous comparison report") from error
        report["previous_report_sha256"] = oracle.sha(raw)
    selection = oracle.core.select_cases(list(cases), only=args.input_case, retry=retry)
    if not selection["focused"]:
        return cases
    selected = {name: cases[name] for name in selection["cases"]}
    report["input_selection"] = dict(names=list(selected), available=len(cases))
    return selected


def compare_programs(validator, description, *, tools, inputs, acceptance, driver, execute, compare,
                     phonon=(), atomic=(), builder=None, diagnostics=(), cases=None, coverage=None, programs=None):
    """Run every input through both reference builds and the selected Rust profiles.

    `inputs(source, report)` returns the files of each case by name. Drivers with a
    case registry also receive the selected cases as the third argument. Each run starts in a
    fresh directory that holds only those files. `execute(name, exe, reference, work, files,
    env)` returns the observations of one program and `compare(cases, expected, actual)` the
    comparison record of one build pair. The inputs must be unchanged after every run.

    Programs that need no complete tree have their own `builder(compiler, source, root, env, opt,
    report, programs=names)`. It returns the first executable and a record with the flags as `configure` and the
    digest of each program.
    """
    parser = oracle.comparison_parser(description)
    if cases is not None:
        selection = parser.add_mutually_exclusive_group()
        selection.add_argument("--input-case", choices=cases, action="append",
                               help="run this input only, repeat for several inputs")
        selection.add_argument("--failed-from", type=Path, metavar="REPORT",
                               help="rerun the union of failed inputs from the primary comparisons")
    if diagnostics:
        labels = [item.label for item in diagnostics]
        if len(set(labels)) != len(labels):
            raise ValueError("duplicate reference variant")
        parser.add_argument("--diagnose", action="store_true",
                            help=f"also compare {', '.join(labels)} without changing acceptance")
    args, source, compiler, env = oracle.prepare(parser, serial=True, c_locale=True)
    files = sorted(str(p.relative_to(oracle.PROJECT)) for p in (oracle.PROJECT / "src").rglob("*.rs"))
    report = oracle.metadata(compiler, env, validator, files)
    report["comparison_tools_sha256"].update(oracle.source_hashes(("tools/pw_reference.py", *tools)))
    report["oracle_driver_sha256"] = oracle.sha(oracle.pinned_blob(source, driver))
    names = oracle.PROBES[oracle.driver_id(validator)]
    selected = None
    if cases is None:
        samples = inputs(source, report)
    else:
        selected = select_inputs(cases, args, report)
        # Preserve the format of complete reports for compare_runs.
        if "input_selection" in report or len(args.profiles) == 1:
            report["requested_profiles"] = args.profiles
        if programs:
            names = programs(selected)
        samples = inputs(source, report, selected)
        if not oracle.core.case_coverage(selected, samples)["complete"]:
            raise ValueError("incomplete input selection")
    hashes = {name: {k: oracle.sha(v) for k, v in files.items()} for name, files in samples.items()}
    report.update(
        cases=len(samples),
        comparisons=[],
        inputs=hashes,
        reference_builds={},
        corpus_sha256=oracle.sha(json.dumps(hashes, sort_keys=True).encode()),
        acceptance=acceptance,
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
        variants = diagnostics if diagnostics and args.diagnose else ()

        def compare_set(target, variant=None):
            if variant is None:
                action, judge = execute, compare
            else:
                action, judge = variant.execute, variant.compare
                directory = Path(tempfile.mkdtemp(dir=root))

            def prepare(opt):
                if variant is not None:
                    return variant.build(compiler, source, directory, env, opt, target, *originals[opt])
                if builder:
                    result = builder(compiler, source, root, env, opt, report, programs=names)
                else:
                    result = prepared(source, root, env, opt, phonon=phonon, atomic=atomic)
                originals[opt] = result
                return result

            compiled = reference_pair(target, prepare)
            expected = {}
            for key, (exe, _) in compiled.items():
                expected[key] = oracle.map_cases(lambda name: run(name, exe, True, action), samples, env)

            for profile in args.profiles:
                if variant is None:
                    # Programs in a group find the other executables beside the first one.
                    exe = oracle.build_programs(oracle.PROJECT, profile, names, env)[names[0]]
                    got = oracle.map_cases(lambda name: run(name, exe, False), samples, env)
                    if variants:
                        observations[profile] = got
                else:
                    got = observations[profile]
                oracle.compare_profile(target, profile, compiled, samples, expected, got, judge)

        compare_set(report)
        for diagnostic in variants:
            extra = dict(required=False, passed=False, complete=False, cases=len(samples),
                         comparisons=[], reference_builds={}, source_sha256={})
            report.setdefault("reference_variants", {})[diagnostic.label] = extra
            try:
                compare_set(extra, diagnostic)
                covered = diagnostic.coverage(extra, report, selected)
                extra["complete"] = covered and oracle.complete_matrix(
                    extra["comparisons"], "fortran_flags", oracle.build_pairs(args.profiles))
                extra["passed"] = extra["complete"] and all(row["failed_cases"] == 0 for row in extra["comparisons"])
            except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
                # Retain the ordinary comparison even with an incomplete prepared tree.
                extra["error"] = str(error)
    complete = True
    if "input_selection" in report:
        complete = (oracle.complete_matrix(report["comparisons"], "fortran_flags", oracle.build_pairs(args.profiles))
                    and coverage(report, selected))
        report["selection_complete"] = complete
    return oracle.finish(args, report, diagnostics=complete)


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
    parser.add_argument("--utilities", action="store_true",
                        help="also build and record " + ", ".join(UTILITIES.values()))
    args = parser.parse_args()
    os.umask(0o077)
    build(args.source, args.output, args.jobs, args.optimization, args.phonon, args.atomic,
          tuple(UTILITIES) if args.utilities else ())


if __name__ == "__main__":
    main()
