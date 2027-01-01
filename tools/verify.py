#!/usr/bin/env python3
"""Check a pinned QE checkout and run independent numerical comparisons."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from importlib import import_module
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from oracle import (BUILT_PROBES, COMPILERS, DEFAULT_JOBS, PROBES, PROJECT, REFERENCE_COMMIT, UTILITIES,
                    THREAD_COUNTS, VECTOR_WIDTHS, WORKERS, add_compiler, add_workers, build_group, job_count,
                    build_pair, build_pairs, complete_matrix, pinned_commits, sha, source_hashes)
from port2rust_pin import core

DRIVERS = tuple(PROBES)
FILE_PROGRAMS = (
    *UTILITIES,
    "fqha", "plotproj", "abcoeff_to_eps", "memory_pw4gww", "jdos_gaus", "rotate",
    "kpoints_band_str_unfold", "create_qlist", "lambda", "cell2ibrav", "ibrav2cell", "pwi2xsf", "sumpdos",
)
STAGE_BATCHES = (
    "wannier_projection", "w90_interpolation", "cp_dynamics", "path_dynamics", "wigner_cells",
    "cubic_symmetry", "cp_cell", "cp_ions", "epw_kernels", "epw_bridge", "ph_response",
    "w90_localisation", "epw_transport",
)
ROUTINE_BATCHES = (
    "rz_panels",
    "rz",
    "generalized_qr",
    "spectrum",
    "amv",
    "growth",
    "lapacke_factor",
    "lapacke_solve",
    "lapacke_storage",
    "unitary_panels", "general_refine", "epw_transport", "structured_refine", "auxiliary", "inverse_panels",
    "lu_panel", "reduction_q", "path_dynamics", "gt_refine", "unitary", "estimates",
    "positive_tridiagonal", "reflector", "indefinite", "linear", "triangle_solve", "equilibration",
    "tridiagonal", "davidson", "projectors", "electrons", "scf", "factor_ops", "ph_symmetry",
    "cholesky", "w90_interpolation", "norms", "storage_norms", "other_norms", "division",
    "structured_blas", "complex_vector", "real_matrix", "orthogonal", "ph_dynamics",
    "epw_interpolation", "paw",
)
DEPENDENCIES = {
    "lapack": (*ROUTINE_BATCHES, "blas_vector", "rgen", "rotations", "aux_matrix", "ph_geometry",
               "w90_operations"),
    "wannier90": ("w90_utility", "w90_matrix", "w90_operations", "w90_interpolation", "wigner_cells", "w90_localisation", "epw_bridge"),
}


def language(name):
    return "c" if name == "pbecor" else "fortran"


def check_utility(name, builds, sessions, rows):
    """Require the exact source build, case list and files for every linked utility."""
    from pw_reference import configuration

    def digest(value):
        return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)

    if set(builds) != {"O0", "O3"} or any(
            not digest(build.get(name)) or build.get("configure") != configuration(opt)
            for opt, build in builds.items()):
        raise ValueError(f"missing or inconsistent {name} reference executable")
    count = sum(len(session.outputs) for _, session in sessions)
    for row in rows:
        outputs = row["output_sha256"]
        flags = row["fortran_flags"]
        if (flags[1:] != configuration(flags[0][1:]) or not count or row["output_files"] != count
                or row["output_rows"] <= 0 or len(outputs) != len(sessions)):
            raise ValueError(f"incomplete {name} output")
        for case, session in sessions:
            files = outputs.get(case)
            if (not isinstance(files, dict) or set(files) != set(session.outputs)
                    or not all(map(digest, files.values()))):
                raise ValueError(f"incomplete {name} output for {case}")


def check_counts(required, counts, total, label):
    """Each selected routine or order must own at least one input."""
    if (not core.case_coverage(required, counts.keys())["complete"]
            or any(type(size) is not int or size < 1 for size in counts.values())
            or sum(counts.values()) != total):
        raise ValueError(f"incomplete {label}")


def report_counts(name, report, *, details=None, require_pass=True):
    """Require one result per requested build pair, even for per-input runs."""
    if "input_selection" in report:
        raise ValueError("a focused input selection cannot certify a complete driver")
    if report["reference_commit"] != REFERENCE_COMMIT:
        raise ValueError("reference revision mismatch")
    for dependency, drivers in DEPENDENCIES.items():
        if name in drivers and report[f"{dependency}_commit"] != pinned_commits()[f"external/{dependency}"]:
            raise ValueError("dependency revision mismatch")
    flag_key = language(name) + "_flags"
    pairs = build_pairs()
    if name == "upf":
        rows = report["runs"]
        inputs = [(reader, case["name"]) for case in report["inputs"]
                  for reader in ("new", "v1") if reader == "new" or case["legacy"]]
        if not any(reader == "v1" for reader, _ in inputs):
            raise ValueError("missing legacy input")
        if len(set(inputs)) != len(inputs) or report["source_snapshot_unchanged"] is not True:
            raise ValueError("duplicate input or changed sources")
        numerical = set()
        failed_records = 0
        for row in rows:
            if row["passed"] is not True or row.get("lines", 0) <= 0:
                failed_records += 1
                continue
            if row["reference_domain"] == "defined" and row.get("real_values", 0) > 0:
                numerical.add(build_pair(row, flag_key))
        if numerical != set(pairs):
            raise ValueError("missing defined numerical reader comparisons")
        undefined = sum(row["reference_domain"] != "defined" for row in rows)
    else:
        rows = report["comparisons"]
        if name == "rgen" and any(row["configuration"] != "default-" + row["fortran_flags"][0][1:]
                                  or "-ffrontend-optimize" in row["fortran_flags"] for row in rows):
            raise ValueError("diagnostics cannot replace the default rgen comparison")
        if name == "smearing" and any(3 * row["retained_values"] != 4 * report["cases"] for row in rows):
            raise ValueError("incomplete inactive spin coverage")
        if name == "upf_sections":
            from validate_upf_sections import REAL_VALUES, ROUTINES
            if (not core.case_coverage(ROUTINES, report["routines"])["complete"]
                    or any(row.get("real_values") != REAL_VALUES or row.get("explicit_skip_lines", 0) != 0 for row in rows)):
                raise ValueError("incomplete defined UPF sections")
        if name in FILE_PROGRAMS:
            sessions = import_module("validate_" + name).corpus()
            expected = [case[0] for case in sessions]
            if report["cases"] != len(expected) or not core.case_coverage(expected, report["case_names"])["complete"]:
                raise ValueError(f"incomplete {name} input selection")
            if name in UTILITIES:
                check_utility(name, report["reference_builds"], sessions, rows)
        if name == "fqha":
            if any(row["output_files"] <= 0 or row["free_energy_rows"] <= 0
                           or (row["output_files"], row["free_energy_rows"])
                           != (rows[0]["output_files"], rows[0]["free_energy_rows"]) for row in rows):
                raise ValueError("incomplete phonon free-energy comparison")
        if name in STAGE_BATCHES:
            sizes = import_module("validate_" + name).SIZES
            if any(row["stage_values"] != {key: n*report["cases"] for key,n in sizes.items()}
                   or row["output_values"] != sum(sizes.values())*report["cases"] for row in rows):
                raise ValueError("incomplete projection or interpolation observables")
        if name == "pw_action":
            stages = ("basis", "real_space", "round_trip", "local", "hpsi")
            for row in rows:
                counts = row["stage_values"]
                if (not core.case_coverage(stages, counts)["complete"] or min(counts.values()) < report["cases"]
                        or sum(counts.values()) != row["output_values"] or counts != rows[0]["stage_values"]):
                    raise ValueError("incomplete plane-wave action")
        if name == "epw":
            from validate_epw import ORDERS, output_width
            counts = report["cases_by_order"]
            check_counts(map(str, ORDERS), counts, report["cases"], "Padé orders")
            words = sum(output_width(int(n)) * count for n, count in counts.items())
            if any(row["output_values"] != words for row in rows):
                raise ValueError("incomplete EPW output")
        if name in ("ph_geometry", "electrons", "scf"):
            driver = import_module("validate_" + name)
            if name != "ph_geometry":
                fields = {key: size*report["cases"] for key,size in driver.STAGES.items()}
                if any(row["stage_values"] != fields for row in rows):
                    raise ValueError("missing electronic state measurements")
            if any(row["output_values"] != driver.WIDTH * report["cases"] for row in rows):
                raise ValueError(f"incomplete {name} comparison")
        if name in (*ROUTINE_BATCHES, *STAGE_BATCHES, "ph_asr"):
            required = import_module("validate_" + name).ROUTINES
            if not core.case_coverage(required, report["routines"])["complete"]:
                raise ValueError("incomplete matrix or vector routine coverage")
        if "call_arity" in report:
            audit = report["call_arity"]
            if (type(audit["checked"]) is not int or audit["checked"] < max(1, len(report["routines"]))
                    or audit["mismatches"] != []):
                raise ValueError("invalid call-arity audit")
        if name in ("rotations", "blas_vector", "aux_matrix"):
            required = import_module("validate_" + name).ROUTINES
            check_counts(required, report["cases_by_routine"], report["cases"], name + " routine coverage")
        if name == "rotations":
            from validate_rotations import WIDTH
            if any(row["output_values"] != WIDTH * report["cases"] or row["retained_values"] <= 0
                   for row in rows):
                raise ValueError("incomplete BLAS rotation coverage")
        if name == "crystal":
            import pw_lsda
            import pw_relax
            from validate_crystal import (BAND_CASES, CASES, CORE_CASES, LIMITS, METAL_CELLS, METALS,
                                          NSCF, ONLY_PAW, PAW, PAW_ENERGIES, STRESS_CASES)
            if report["cases"]!=len(CASES):
                raise ValueError("missing direct PW input")
            for row in rows:
                cases = [r["case"] for r in row["results"]]
                if not core.case_coverage(CASES, cases)["complete"]:
                    raise ValueError("incomplete crystal selection")
                for r in row["results"]:
                    counts = r["measurements"]
                    expected = set(LIMITS) | {"fermi", "demet"}
                    nbnd = CASES[r["case"]][1] // 2
                    occupation = "occupation"
                    if r["case"] in METALS:
                        nbnd, occupation = METAL_CELLS[r["case"].partition("-")[0]][1], "fractional"
                        expected.remove("occupation")
                        expected.add(occupation)
                    nscf = 0
                    if r["case"] == NSCF:
                        expected.update(("nscf", "nscf_fermi", "dos"))
                        nscf = 27 * 6
                        if counts.get("nscf") != nscf or counts.get("dos") != 141:
                            raise ValueError("incomplete NSCF spectrum or DOS")
                    if r["case"] in STRESS_CASES:
                        expected.add("stress")
                        if counts.get("stress") != 9:
                            raise ValueError("incomplete stress tensor")
                    if r["case"] in CORE_CASES:
                        expected.add("core")
                        if counts.get("core") != counts.get("force"):
                            raise ValueError("incomplete core forces")
                    if r["case"] in pw_lsda.CASES:
                        expected.update(pw_lsda.LIMITS)
                        if not pw_lsda.coverage(r):
                            raise ValueError("incomplete spin channels")
                    if r["case"] in PAW:
                        expected.add("paw")
                        if counts.get("paw") != len(PAW_ENERGIES):
                            raise ValueError("incomplete one-center energies")
                    if r["case"] in ONLY_PAW:
                        expected.add("all_electron")
                    if r["case"] in pw_relax.CASES:
                        expected.update(pw_relax.LIMITS)
                        if not pw_relax.coverage(r.get("relaxation"), counts):
                            raise ValueError("incomplete relaxation trajectory")
                    if r["case"] in BAND_CASES:
                        expected.add("path")
                        if counts.get("path") != 72:
                            raise ValueError("incomplete band path")
                    if (not core.case_coverage(expected, counts)["complete"] or min(counts.values())<=0
                            or counts["rho"]!=2*r["ngm"] or len(r["npw"])<2
                            or r["steps"] != [counts["step_energy"]]*2
                            or counts["step_energy"]!=counts["step_residual"]
                            or counts["eigenvalues"]+nscf!=counts[occupation]
                            or counts[occupation]!=len(r["npw"])*nbnd+nscf):
                        raise ValueError("incomplete SCF measurements")
        if name == "scf":
            for row in rows:
                reached = (record["case"] for record in row["converged_states"])
                if not core.case_coverage(range(report["cases"]), reached)["complete"]:
                    raise ValueError("missing SCF convergence record")
        if name in ("cholesky", "lu_panel", "inverse_panels", "w90_localisation", "phonon", "dispersion", "dynmat",
                    "q2r", "matdyn", "interpolation", "paw", "upfconv", "ld1"):
            if not import_module("validate_"+name).coverage(report):
                raise ValueError(f"incomplete {name} shapes or output")
        if name == "fermi":
            from validate_fermi import coverage
            if not coverage(report):
                raise ValueError("incomplete Fermi observations")
        if name in ("pz", "pbecor"):
            counts = report["cases_by_routine"]
            if sum(counts.values()) != report["cases"] or len(counts) != 3 or min(counts.values()) <= 0:
                raise ValueError("incomplete correlation routines")
            if name == "pz" and any(row["output_values"] != 2 * report["cases"] for row in rows):
                raise ValueError("incomplete energy or potential")
            if name == "pbecor" and any(not 0 < row["retained_values"] < row["output_values"]
                                         for row in rows):
                raise ValueError("missing retained or computed PBE cells")
        if name == "smearing" and any(row.get("phonon_values") != report["cases"] for row in rows):
            raise ValueError("incomplete PHonon DOS comparison")
        inputs = [(None, None)]
        undefined = len(report.get("undefined_domains", []))
        count, scale, failed = {
            **{driver: ("output_values", width, "failures") for driver, width in VECTOR_WIDTHS.items()},
            "cholesky": ("output_values", None, "failures"),
            "lu_panel": ("output_values", None, "failures"),
            "inverse_panels": ("output_values", None, "failures"),
            "quadrature": ("asum_values", 1, "failures"),
            "sort": ("cases_compared", 1, "failed_cases"),
            "ylmr2": ("cases_compared", 1, "failures"),
        }.get(name, ("cases", 1, "failed_cases"))
        if scale is not None and any(row.get(count) != scale * report["cases"] for row in rows):
            raise ValueError("incomplete numerical comparison")
        failed_records = sum(row.get(failed) != 0 for row in rows)
    cases = len(report["inputs"]) if name == "upf" else report["cases"]
    if type(cases) is not int or cases < 1 or not complete_matrix(rows, flag_key, pairs, inputs):
        raise ValueError("empty, repeated or incomplete comparison matrix")
    counts = {"inputs": cases, "comparison_records": len(rows), "undefined_records": undefined,
              "failed_records": failed_records,
              "skipped_lines": sum(row.get("explicit_skip_lines", 0) for row in rows)}
    if details is not None:
        details.update(counts)
    if require_pass and (report["passed"] is not True or failed_records):
        raise ValueError("comparison failed")
    return counts


def candidate_hashes():
    paths = ["Cargo.toml", "Cargo.lock"]
    for directory in ("src", "tests", "tools", "reference"):
        paths.extend(str(path.relative_to(PROJECT)) for path in sorted((PROJECT / directory).rglob("*"))
                     if path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts)
    return source_hashes(paths)


def verify(source, output, drivers, compiler, rust_tests, c_compiler=COMPILERS["c"], *,
           jobs=DEFAULT_JOBS, workers_per_case=DEFAULT_JOBS, batch_build=False, diagnose=False):
    started = monotonic()
    jobs = job_count(jobs)
    workers_per_case = job_count(workers_per_case)
    drivers = tuple(dict.fromkeys(drivers))
    if not drivers or not set(drivers).issubset(DRIVERS):
        raise ValueError("select at least one registered comparison")
    variants = [name for name in drivers if diagnose and name in ("ld1", "upfconv")]
    if diagnose and not variants:
        raise ValueError("select ld1 or upfconv for reference diagnostics")
    output.mkdir(parents=True, mode=0o700, exist_ok=False)
    env = dict(os.environ, TMPDIR=str(output), TEMP=str(output), TMP=str(output),
               **dict.fromkeys(THREAD_COUNTS, "1"))
    env.setdefault("CARGO_TARGET_DIR", str(output / "target"))
    env.pop("PYTHONPATH", None)
    env.pop(BUILT_PROBES, None)
    env.pop(WORKERS, None)
    env["PYTHONNOUSERSITE"] = "1"
    summary = {"reference_commit": REFERENCE_COMMIT, "candidate_sha256": candidate_hashes(),
               "jobs": jobs, "workers_per_case": workers_per_case, "batch_build": batch_build,
               "comparison_seconds": 0.0,
               "requested": list(drivers), "steps": {}, "passed": False}
    if variants:
        summary["diagnose"] = variants
    python = [sys.executable, "-IB"]

    def save():
        summary["elapsed_seconds"] = monotonic() - started
        pending = output / "summary.tmp"
        pending.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        pending.replace(output / "summary.json")

    def step(name, command, report=None):
        step_start = monotonic()
        entry = {"passed": False}
        try:
            with (output / f"{name}.log").open("xb") as log:
                result = subprocess.run(command, cwd=PROJECT, env=env, stdout=log,
                                        stderr=subprocess.STDOUT, check=False)
            entry["exit"] = result.returncode
            if report is not None:
                raw = report.read_bytes()
                entry["sha256"] = sha(raw)
                data = json.loads(raw)
                if name == "names":
                    if data["passed"] is not True:
                        raise ValueError("declaration check failed")
                    entry["coverage"] = data["coverage"]["actual"]
                else:
                    report_counts(name, data, details=entry)
            entry["passed"] = result.returncode == 0
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            entry["error"] = str(error)
        entry["elapsed_seconds"] = monotonic() - step_start
        return entry

    def record(name, entry):
        summary["steps"][name] = entry
        save()
        print(name, json.dumps(entry), flush=True)
        return entry["passed"]

    prerequisites = [
        ("status", [*python, "tools/port_status.py", "--check"], None),
        ("inventory", [*python, "tools/reference_inventory.py", "--reference", source, "--check"], None),
        ("names", [*python, "tools/check_upstream_names.py", "--reference", source,
                   "--output", output / "names"], output / "names/report.json"),
    ]
    if rust_tests:
        prerequisites.append(("rust", ["cargo", "test", "--locked", "--offline", "--all-features"], None))
    for name, command, report in prerequisites:
        summary["steps"][name] = {"passed": False}
        save()
        if not record(name, step(name, command, report)):
            return False

    if batch_build:
        build_start = monotonic()
        try:
            binaries = build_group(drivers, env)
            env[BUILT_PROBES] = json.dumps(binaries)
            entry = {"passed": True, "exit": 0, "digests": {
                profile: {name: digest for name, (_, digest) in artifacts.items()}
                for profile, artifacts in binaries.items()}}
        except (OSError, ValueError, RuntimeError, TypeError, KeyError) as error:
            (output / "probes.log").write_text(str(error) + "\n", encoding="utf-8")
            entry = {"passed": False, "exit": 1, "error": "Cargo probe build failed"}
        entry["elapsed_seconds"] = monotonic() - build_start
        if not record("probes", entry):
            return False

    def compare(name):
        path = output / f"{name}.json"
        lang = language(name)
        command = [sys.executable, "-B", f"tools/validate_{name}.py", "--source", source,
                   f"--{lang}-compiler", c_compiler if lang == "c" else compiler, "--report", path]
        command.extend(["--workers-per-case", str(workers_per_case)])
        if batch_build:
            command.append("--use-group")
        if name in variants:
            command.append("--diagnose")
        if name == "upf":
            command.extend(["--reader", "both"])
        return step(name, command, path)

    # Reserve the requested order. Only this thread publishes results, including
    # failures, while each driver owns its log, report and temporary build tree.
    summary["steps"].update((name, {"passed": False}) for name in drivers)
    save()
    comparison_start = monotonic()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(compare, name): name for name in drivers}
        for future in as_completed(futures):
            entry = future.result()
            summary["comparison_seconds"] = monotonic() - comparison_start
            record(futures[future], entry)
    summary["unchanged"] = candidate_hashes() == summary["candidate_sha256"]
    summary["passed"] = summary["unchanged"] and all(item["passed"] for item in summary["steps"].values())
    save()
    return summary["passed"]


def add_arguments(parser):
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new directory outside both source trees")
    for lang in COMPILERS:
        add_compiler(parser, lang)
    parser.add_argument("--rust-tests", action="store_true", help="run all Rust tests before comparisons")
    parser.add_argument("--jobs", type=job_count, default=DEFAULT_JOBS, metavar="N",
                        help="run up to N independent comparison drivers at once (default %(default)s)")
    add_workers(parser)
    parser.add_argument("--batch-build", action="store_true",
                        help="build all selected Rust probes together once per profile")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", choices=DRIVERS, action="append", help="repeat to select drivers, default all")
    selection.add_argument("--crystal-changed", metavar="PATH", action="append",
                           help="select the affected crystal, band and force checks from a changed path")
    selection.add_argument("--electrons-changed", metavar="PATH", action="append",
                           help="focus on changes in the serial electronic-state graph, repeat for more paths")
    selection.add_argument("--pw-changed", metavar="PATH", action="append",
                           help="focus on changes in the serial PW action graph, repeat for more paths")


def selection(parser, args):
    for paths, scope in ((args.pw_changed, "pw-action"), (args.electrons_changed, "electrons"),
                         (args.crystal_changed, "crystal")):
        if not paths:
            continue
        from plan_occupations import plan
        try:
            return plan(paths, scope=scope)["suggested_cases"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(str(exc))
    return list(dict.fromkeys(args.case or DRIVERS))


def validate_paths(parser, args, *extra_roots):
    source = args.source.resolve()
    output = args.output.resolve()
    if output.exists() or any(output.is_relative_to(root.resolve()) for root in (PROJECT, source, *extra_roots)):
        parser.error("choose an unused output directory outside both source trees")
    if not __debug__:
        parser.error("enable Python assertions")
    return source, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_arguments(parser)
    parser.add_argument("--diagnose", action="store_true",
                        help="also run reference diagnostics for selected ld1 and upfconv cases")
    args = parser.parse_args()
    source, output = validate_paths(parser, args)
    os.umask(0o077)
    return int(not verify(source, output, selection(parser, args),
                          args.fortran_compiler, args.rust_tests, args.c_compiler, jobs=args.jobs,
                          workers_per_case=args.workers_per_case, batch_build=args.batch_build,
                          diagnose=args.diagnose))


if __name__ == "__main__":
    raise SystemExit(main())
