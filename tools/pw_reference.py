"""Build the pinned serial PWscf and DOS executables in a fresh private tree."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if __name__ == "__main__" and sys.flags.isolated:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import oracle
from reference_inventory import pinned_repositories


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


def build(source, output, jobs, optimization):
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
    subprocess.run(["make", "-j", str(jobs), "update_submodule=:", "pw"], cwd=output, env=env, check=True)
    subprocess.run(["make", "-C", "PP/src", "-j", str(jobs), "update_submodule=:", "dos.x"],
                   cwd=output, env=env, check=True)
    exe = output / "bin/pw.x"
    record = dict(
        commits=commits,
        configure=flags,
        executable=oracle.sha(exe.read_bytes()),
        dos=oracle.sha((output / "bin/dos.x").read_bytes()),
        make_inc=oracle.sha((output / "make.inc").read_bytes()),
        compiler=subprocess.check_output(["gfortran", "--version"], text=True).splitlines()[0],
    )
    (output / "pw-reference.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=oracle.job_count, default=1)
    parser.add_argument("--optimization", choices=("O0", "O2", "O3"), default="O2")
    args = parser.parse_args()
    os.umask(0o077)
    build(args.source, args.output, args.jobs, args.optimization)


if __name__ == "__main__":
    main()
