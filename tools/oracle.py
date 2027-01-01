"""Shared build and reporting steps for independent QE comparison drivers."""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from port2rust_pin import PIN, core
from port_status import LINKED_UTILITIES
from reference_inventory import COMMIT as REFERENCE_COMMIT, PROJECT, pinned_blob as pinned_blob, pinned_blobs, pinned_commits


LAPACK_COMMIT = pinned_commits()["external/lapack"]
FP_FLAGS = ("-ffp-contract=off", "-fno-fast-math")
FORTRAN_FLAGS = ("-std=f2008", "-ffree-line-length-none", *FP_FLAGS)
SECTION_FLAGS = ("-ffunction-sections", "-Wl,--gc-sections")
RUST_OVERRIDES = ("RUSTFLAGS", "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER")
THREAD_COUNTS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


WORKERS = "QE_RS_WORKERS_PER_CASE"
BUILT_PROBES = "QE_RS_BUILT_PROBES"
DEFAULT_JOBS = 1

# One registry for suite selection, grouped Cargo builds and standalone probes.
UTILITIES = {target.removesuffix(".x"): target for target in LINKED_UTILITIES}
PROBES = {
    **{name: (name,) for name in UTILITIES},
    "epw_bridge": ("epw-bridge-probe",),
    "epw_kernels": ("epw-kernels-probe",),
    "rz_panels": ("rz-panels-probe",),
    "rz": ("rz-probe",),
    "cp_ions": ("cp-ions-probe",),
    "generalized_qr": ("generalized-qr-probe",),
    "cp_cell": ("cp-cell-probe",),
    "spectrum": ("spectrum-probe",),
    "amv": ("amv-probe",),
    "growth": ("growth-probe",),
    "w90_localisation": ("w90-localisation-probe",),
    "ph_response": ("ph-response-probe",),
    "lapacke_factor": ("lapacke-factor-probe",),
    "lapacke_solve": ("lapacke-solve-probe",),
    "plotproj": ("plotproj",),
    "lapacke_storage": ("lapacke-storage-probe",),
    "abcoeff_to_eps": ("abcoeff_to_eps",),
    "memory_pw4gww": ("memory_pw4gww",),
    "jdos_gaus": ("jdos_gaus",),
    "rotate": ("rotate",),
    "kpoints_band_str_unfold": ("kpoints_band_str_unfold",),
    "create_qlist": ("create_qlist",),
    "recips": ("recips-probe",),
    "cell": ("cell-probe",),
    "cell_wrappers": ("cell-wrapper-probe",),
    "sort": ("sort-probe",),
    "quadrature": ("quadrature-probe",),
    "ylmr2": ("ylmr2-probe",),
    "rgen": ("rgen-probe",),
    "blas_vector": ("blas-vector-probe",),
    "rotations": ("rotations-probe",),
    "aux_matrix": ("aux-matrix-probe",),
    "norms": ("norms-probe",),
    "storage_norms": ("storage-norms-probe",),
    "iweights": ("iweights-probe",),
    "epw": ("epw-probe",),
    "w90_matrix": ("w90-matrix-probe",),
    "ph_geometry": ("ph-geometry-probe",),
    "pw_geometry": ("pw-geometry-probe",),
    "structured_blas": ("structured-blas-probe",),
    "complex_vector": ("complex-level1-probe",),
    "real_matrix": ("real-matrix-probe",),
    "pw_action": ("pw-action-probe",),
    "other_norms": ("other-norms-probe",),
    "division": ("division-probe",),
    "w90_operations": ("w90-operations-probe",),
    "ph_dynamics": ("ph-dynamics-probe",),
    "epw_interpolation": ("epw-interpolation-probe",),
    "orthogonal": ("orthogonal-probe",),
    "upf_sections": ("upf-sections-probe",),
    "ph_asr": ("ph-asr-probe",),
    "crystal": ("qe-pw",),
    "phonon": ("qe-pw",),
    "dispersion": ("qe-pw",),
    "dynmat": ("dynmat",),
    "matdyn": ("matdyn",),
    "q2r": ("q2r",),
    "interpolation": ("qe-pw", "q2r", "matdyn"),
    "pwi2xsf": ("pwi2xsf",),
    "ibrav2cell": ("ibrav2cell",),
    "cell2ibrav": ("cell2ibrav",),
    "lambda": ("lambda",),
    "sumpdos": ("sumpdos",),
    "fqha": ("fqha",),
    "linear": ("linear-probe",),
    "triangle_solve": ("triangle-solve-probe",),
    "equilibration": ("equilibration-probe",),
    "davidson": ("davidson-probe",),
    "projectors": ("projectors-probe",),
    "paw": ("paw-probe",),
    "tridiagonal": ("tridiagonal-probe",),
    "factor_ops": ("factor-ops-probe",),
    "electrons": ("electrons-probe",),
    "wannier_projection": ("wannier-projection-probe",),
    "ph_symmetry": ("ph-symmetry-probe",),
    "cholesky": ("cholesky-probe",),
    "w90_interpolation": ("w90-interpolation-probe",),
    "scf": ("scf-probe",),
    "indefinite": ("indefinite-probe",),
    "reflector": ("reflector-probe",),
    "cp_dynamics": ("cp-dynamics-probe",),
    "positive_tridiagonal": ("positive-tridiagonal-probe",),
    "estimates": ("estimates-probe",),
    "unitary": ("unitary-probe",),
    "gt_refine": ("gt-refine-probe",),
    "path_dynamics": ("path-dynamics-probe",),
    "reduction_q": ("reduction-q-probe",),
    "lu_panel": ("lu-panel-probe",),
    "inverse_panels": ("inverse-panels-probe",),
    "auxiliary": ("auxiliary-probe",),
    "wigner_cells": ("wigner-cells-probe",),
    "cubic_symmetry": ("cubic-symmetry-probe",),
    "structured_refine": ("structured-refine-probe",),
    "epw_transport": ("epw-transport-probe",),
    "general_refine": ("general-refine-probe",),
    "unitary_panels": ("unitary-panels-probe",),
    "upf": ("upf-probe", "upf-v1-probe"),
    "upfconv": ("upfconv", "virtual_v2", "casino2upf", "hgh2qe", "cpmd-fhi-probe"),
    "ld1": ("ld1",),
    "smearing": ("smearing-probe",),
    "fermi": ("fermi-probe",),
    "w90_utility": ("w90-utility-probe",),
    "d2mxc": ("d2mxc-probe",),
    "pz": ("xc-corr-lda-probe",),
    "pbecor": ("beef-pbecor-probe",),
}


def driver_id(validator):
    return Path(validator).stem.removeprefix("validate_")


def probe_name(validator, *, legacy=False):
    return PROBES[driver_id(validator)][int(legacy)]


def job_count(value):
    if isinstance(value, str):
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError("jobs must be a positive integer")
    return value


def map_cases(call, cases, env):
    """Preserve input order and process isolation for independent invocations."""
    workers = job_count(env.get(WORKERS, DEFAULT_JOBS))
    if workers == 1:
        return list(map(call, cases))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(call, cases))


def run(command, cwd, input_text=None, env=None, *, check=True, text=True):
    """Capture bytes when required by the protocol, e.g. exact Fortran WRITE output."""
    result = subprocess.run([str(arg) for arg in command], cwd=cwd, input=input_text,
                            text=text, capture_output=True, env=env, check=False)
    if check and result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command!r}\n{result.stdout}\n{result.stderr}")
    return result


float_bits = core.encode_f64
bits_float = core.decode_f64


@lru_cache(typed=True)
def _scaled_rule(tolerance):
    return core.Rule("scaled", tolerance=tolerance)


def finite_match(left, right, tolerance, *, exact_zero=False):
    """Compare binary64 words relative to one plus the reference magnitude."""
    result = core.compare_f64(left, right, rule=_scaled_rule(tolerance), exact_zero=exact_zero)
    return result.passed, result.error


def hex_word(value):
    return f"{float_bits(value):016x}"


class Tally:
    """Judge each observation of one input by its field rule and keep the evidence."""

    def __init__(self, rules):
        self.rules = rules
        self.errors = {}
        self.counts = {}
        self.first_difference = {}
        self.failed = False

    def record(self, field, passed, error, left, right):
        """Count one decided observation with its absolute error and both encodings."""
        self.counts[field] = self.counts.get(field, 0) + 1
        if not passed:
            if not self.first_difference:
                self.first_difference.update(field=field, index=self.counts[field] - 1, qe=left, rust=right)
            self.failed = True
        if math.isfinite(error):
            self.errors[field] = max(self.errors.get(field, 0.0), error)

    def __call__(self, field, left, right):
        """The first value is the reference for both the absolute and the relative bound."""
        outcome = core.compare_f64(float_bits(left), float_bits(right), rule=self.rules[field], exact_zero=False)
        self.record(field, outcome.passed, outcome.error, hex_word(left), hex_word(right))


def is_nan_bits(value):
    return value & 0x7FF0000000000000 == 0x7FF0000000000000 and bool(value & 0x000FFFFFFFFFFFFF)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def corpus_hash(cases):
    canonical = [{**case, "bits": [f"{word:016x}" for word in case["bits"]]} for case in cases]
    return sha(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("ascii"))


COMPILERS = {"fortran": "gfortran", "c": "cc"}


def add_compiler(parser, language):
    parser.add_argument(f"--{language}-compiler", default=COMPILERS[language])


def add_workers(parser):
    parser.add_argument("--workers-per-case", type=job_count, default=DEFAULT_JOBS, metavar="N",
                        help="parallelism for independent builds and inputs in each driver (default %(default)s)")


def comparison_parser(description, *, seed=None, random_cases=None, random_vectors=None,
                      required_report=False, language="fortran"):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, help="QE Git repository (only pinned objects are read)")
    parser.add_argument("--report", type=Path, required=required_report)
    parser.add_argument("--profiles", choices=("both", "debug", "release"), default="both")
    add_compiler(parser, language)
    add_workers(parser)
    parser.add_argument("--use-group", action="store_true", help=argparse.SUPPRESS)
    parser.set_defaults(language=language)
    if seed is not None:
        parser.add_argument("--seed", type=lambda value: int(value, 0), default=seed)
    for option, default in (("--random-cases", random_cases), ("--random-vectors", random_vectors)):
        if default is not None:
            parser.add_argument(option, type=int, default=default)
    return parser


def set_rust_environment(env):
    for key in RUST_OVERRIDES:
        env.pop(key, None)
    # Cargo gives this variable precedence over RUSTFLAGS and config rustflags.
    env.update(CARGO_ENCODED_RUSTFLAGS="", CARGO_NET_OFFLINE="true")


def prepare(parser, *, serial=False, c_locale=False):
    args = parser.parse_args()
    for key in ("random_cases", "random_vectors"):
        if getattr(args, key, 0) < 0:
            parser.error(f"--{key.replace('_', '-')} must be nonnegative")
    args.profiles = ("debug", "release") if args.profiles == "both" else (args.profiles,)
    source = (args.source or PROJECT.parent / "q-e-7.6").resolve()
    requested = getattr(args, args.language + "_compiler")
    compiler = shutil.which(requested)
    if not compiler:
        parser.error(f"Compiler is unavailable: {requested}")
    env = os.environ.copy()
    # Standalone invocations never inherit an earlier suite's build choices.
    env[WORKERS] = str(args.workers_per_case)
    if not args.use_group:
        env.pop(BUILT_PROBES, None)
    elif not env.get(BUILT_PROBES):
        parser.error("missing grouped Cargo records")
    set_rust_environment(env)
    if serial:
        env.update(dict.fromkeys(THREAD_COUNTS, "1"))
    if c_locale:
        env["LC_ALL"] = "C"
    return args, source, compiler, env


def source_hashes(files):
    return {name: sha((PROJECT / name).read_bytes()) for name in files}


def metadata(compiler, env, validator, rust_files, *, env_key="rust_build_environment",
             language="fortran"):
    if any(name.endswith("_probe.rs") and b"mod probe_values;" in (PROJECT / name).read_bytes()
           for name in rust_files):
        rust_files = (*rust_files, "tools/probe_values.rs")
    keys = ("CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_JOBS", "CARGO_NET_OFFLINE",
            "CARGO_BUILD_TARGET", "CARGO_TARGET_DIR", *RUST_OVERRIDES, *THREAD_COUNTS, "LC_ALL")
    return {
        "reference_commit": REFERENCE_COMMIT, "reference_repository": "pinned Git objects",
        "source_sha256": {}, "rust_source_sha256": source_hashes(rust_files),
        "validator_sha256": sha(Path(validator).read_bytes()),
        "comparison_tools_sha256": {
            **source_hashes(("tools/oracle.py", "tools/reference_inventory.py", "tools/port2rust_pin.py")),
            "port2rust": PIN,
        },
        "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "rustc": run(["rustc", "--version"], PROJECT, env=env).stdout.strip(),
        "cargo": run(["cargo", "--version"], PROJECT, env=env).stdout.strip(),
        "python": platform.python_version(),
        f"{language}_compiler": run([compiler, "--version"], PROJECT, env=env).stdout.splitlines()[0],
        env_key: {key: env.get(key) for key in keys},
    }


def stage_sources(source, temp, names, report, *, lapack=None):
    """Stage unmodified source objects in compiler order, failing on basename collisions."""
    repositories = {"external/lapack": lapack} if lapack else None
    files = []
    with pinned_blobs(source, repositories=repositories) as read:
        for name in names:
            data = read(name)
            path = temp / Path(name).name
            with path.open("xb") as handle:
                handle.write(data)
            files.append(path.name)
            report["source_sha256"][name] = sha(data)
    return files


def compile_program(compiler, work, files, env, options, executable):
    run([compiler, *options, *files, "-o", executable], cwd=work, env=env)


def compile_oracles(compiler, temp, files, env, flags=FORTRAN_FLAGS, *, prefix="", build=compile_program,
                    optimizations=("-O0", "-O3")):
    """Isolate compiler module files, including for a second diagnostic build."""
    sources = [p for p in temp.iterdir() if p.is_file()]

    def compile_one(optimization):
        label = prefix + optimization[1:]
        work = temp / label
        work.mkdir()
        for path in sources:
            shutil.copyfile(path, work / path.name)
        executable = work / f"oracle-{label}"
        options = [optimization, *flags]
        build(compiler, work, files, env, options, executable)
        return optimization, (executable, options)

    return dict(map_cases(compile_one, optimizations, env))


def cargo_binaries(repo, profile, names, env):
    """Only accept the exact set of executable artifacts emitted by Cargo."""
    command = ["cargo", "build", "--offline", "--locked", "--features", "oracle-probe",
               "--message-format=json"]
    for name in names:
        command.extend(("--bin", name))
    if profile == "release":
        command.append("--release")
    result = run(command, cwd=repo, env=env)
    paths = {}
    for line in result.stdout.splitlines():
        item = json.loads(line)
        if item.get("reason") == "compiler-artifact" and item.get("executable"):
            name = item["target"]["name"]
            if name in paths or name not in names or "bin" not in item["target"]["kind"]:
                raise RuntimeError(f"Unexpected Cargo executable for {name}")
            paths[name] = Path(item["executable"])
    if paths.keys() != set(names):
        raise RuntimeError(f"Missing Cargo binaries: {sorted(set(names) - paths.keys())}")
    return paths


def build_group(drivers, env):
    """Build each selected probe once per profile in this verification run."""
    # Several drivers can exercise one program through different options.
    names = list(dict.fromkeys(name for driver in drivers for name in PROBES[driver]))
    build_env = env.copy()
    set_rust_environment(build_env)
    artifacts = {}
    for profile in ("debug", "release"):
        paths = cargo_binaries(PROJECT, profile, names, build_env)
        artifacts[profile] = {name: (str(path), sha(path.read_bytes())) for name, path in paths.items()}
    return artifacts


def build_programs(repo, profile, names, env):
    if BUILT_PROBES not in env:
        return cargo_binaries(repo, profile, names, env)
    return {name: checked_program(repo, profile, name, env) for name in names}


def build_rust(repo, profile, name, env):
    return build_programs(repo, profile, [name], env)[name]


def checked_program(repo, profile, name, env):
    try:
        filename, digest = json.loads(env[BUILT_PROBES])[profile][name]
        path = Path(filename)
        target = (repo / env["CARGO_TARGET_DIR"]).resolve()
    except (KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Invalid Cargo record for {profile} {name}") from error
    if (not path.resolve().is_relative_to(target) or path.parent.name != profile
            or path.stem != name or sha(path.read_bytes()) != digest):
        raise RuntimeError(f"Changed Cargo artifact for {profile} {name}")
    return path


def parse_hex_records(output, cases, *, width):
    expected_cases = len(cases)
    records = []
    for line in output.splitlines():
        words = line.split()
        if len(words) != width or any(len(word) != 16 for word in words):
            raise RuntimeError(f"Unexpected probe output: {line!r}")
        records.append(tuple(int(word, 16) for word in words))
    if len(records) != expected_cases:
        raise RuntimeError(f"Expected {expected_cases} output records, got {len(records)}")
    return records


# Each probe and the evidence checker must agree on complete output records.
VECTOR_WIDTHS = {
    "rz_panels": 131674,
    "rz": 2072,
    "generalized_qr": 2276,
    "spectrum": 232,
    "amv": 202,
    "growth": 1230,
    "lapacke_factor": 6090,
    "lapacke_solve": 6013,
    "lapacke_storage": 2400,
    "unitary_panels": 280986,
    "general_refine": 860,
    "structured_refine": 2386,
    "auxiliary": 362,
    "reduction_q": 1380,
    "gt_refine": 1048,
    "unitary": 1260,
    "estimates": 288,
    "positive_tridiagonal": 1068,
    "reflector": 1484,
    "indefinite": 1446,
    "linear": 1632,
    "projectors": 2334,
    "tridiagonal": 720,
    "factor_ops": 356,
    "ph_symmetry": 783,
    "triangle_solve": 806,
    "equilibration": 1218,
    "aux_matrix": 210,
    "complex_vector": 406,
    "iweights": 32,
    "norms": 78,
    "division": 16,
    "epw_interpolation": 955,
    "orthogonal": 676,
    "other_norms": 180,
    "ph_asr": 379,
    "ph_dynamics": 449,
    "real_matrix": 376,
    "recips": 9,
    "storage_norms": 80,
    "structured_blas": 944,
    "w90_matrix": 35,
    "w90_operations": 127,
    "w90_utility": 9 + 2 + 3 * 9,
}


def _output_class(word):
    value = bits_float(word)
    if math.isnan(value):
        return "nan"
    if math.isinf(value):
        return "infinite"
    return "zero" if value == 0.0 else "finite-nonzero"


def compare_words(cases, expected, actual, nan_policy):
    exact = 0
    nan_differences = 0
    nan_sign_differences = 0
    nan_payload_differences = 0
    non_nan_mismatches = 0
    nan_classification_mismatches = 0
    failures = 0
    examples = []
    by_output = Counter()
    nan_examples = []
    classes = Counter()
    for (name, _, inputs), wanted, got in zip(cases, expected, actual, strict=True):
        # LAPACK records contain large repeated regions of untouched storage.
        # Compare the entire tuple of raw words, including padding, before
        # aggregating equal reference values for the diagnostic histogram.
        if len(wanted) >= 128 and wanted == got:
            for word, count in Counter(wanted).items():
                classes[_output_class(word)] += count
            exact += len(wanted)
            continue
        for index, (left, right) in enumerate(zip(wanted, got, strict=True)):
            classes[_output_class(left)] += 1
            if left == right:
                exact += 1
                continue
            both_nan = is_nan_bits(left) and is_nan_bits(right)
            nan_differences += int(both_nan)
            if both_nan:
                nan_sign_differences += int((left >> 63) != (right >> 63))
                nan_payload_differences += int((left & 0x000FFFFFFFFFFFFF) != (right & 0x000FFFFFFFFFFFFF))
                if len(nan_examples) < 8:
                    nan_examples.append({"case": name, "output_index": index, "fortran": f"{left:016x}", "rust": f"{right:016x}"})
            elif is_nan_bits(left) or is_nan_bits(right):
                nan_classification_mismatches += 1
            else:
                non_nan_mismatches += 1
            if both_nan and nan_policy == "classification":
                continue
            failures += 1
            by_output[index] += 1
            if len(examples) < 8:
                examples.append({
                    "case": name,
                    **({"output_vector": index // 3 + 1, "output_component": index % 3 + 1}
                       if len(wanted) in (9, 38) and index < 9 else {"output_index": index}),
                    "inputs": [f"{x:016x}" for x in inputs],
                    "fortran": f"{left:016x}",
                    "rust": f"{right:016x}",
                })
    return {
        **({"failures_by_output": dict(by_output)} if failures else {}),
        "output_values": sum(classes.values()),
        "exact_bit_matches": exact,
        "differing_nan_bits": nan_differences,
        "differing_nan_signs": nan_sign_differences,
        "differing_nan_payloads": nan_payload_differences,
        "non_nan_bitwise_mismatches": non_nan_mismatches,
        "nan_classification_mismatches": nan_classification_mismatches,
        "failures": failures,
        "oracle_output_classes": dict(classes),
        "failure_examples": examples,
        "nan_difference_examples": nan_examples,
    }


def build_pair(row, flag_key):
    return row["rust_profile"], row[flag_key][0]


def build_pairs(profiles=("debug", "release")):
    return [(profile, flag) for profile in profiles for flag in ("-O0", "-O3")]


def complete_matrix(rows, flag_key, pairs, inputs=((None, None),)):
    observed = ((row.get("reader"), row.get("case"), *build_pair(row, flag_key)) for row in rows)
    expected = ((*item, *pair) for item in inputs for pair in pairs)
    return core.case_coverage(expected, observed)["complete"]


def compare_profile(report, profile, compiled, cases, expected, actual, compare, *, language="fortran"):
    """Compare one probe run with the observations at every reference optimization."""
    for opt, (_, flags) in compiled.items():
        row = compare(cases, expected[opt], actual)
        row.update(rust_profile=profile, **{f"{language}_flags": flags})
        report["comparisons"].append(row)


def compare_batches(args, source, compiler, env, report, *, name, sources, driver,
                    cases, inputs, parse_output, compare, flags=FORTRAN_FLAGS, language="fortran",
                    build=compile_program, diagnose_vectorization=False, audit=None, reference_variants=None):
    """Build and run drivers that consume the same batch in each process."""
    with tempfile.TemporaryDirectory(prefix=f"qe-rs-{name}-") as temporary:
        temp = Path(temporary)
        files = stage_sources(source, temp, sources, report)
        if audit is not None:
            report["call_arity"] = audit(driver, lambda path: (temp / Path(path).name).read_bytes())
        if language == "c":
            # The C probe includes the pinned file so it can call static definitions.
            driver_file, units = "driver.c", ["driver.c", "-lm"]
        else:
            driver_file, units = "driver.f90", [*files, "driver.f90"]
        with (temp / driver_file).open("x", encoding="utf-8") as handle:
            handle.write(driver)
        compiled = compile_oracles(compiler, temp, units, env, flags, build=build)

        def reference(item):
            opt, (executable, _) = item
            # Keep the two reference processes in distinct working directories.
            output = run([executable], executable.parent, inputs, env).stdout
            return opt, parse_output(output, cases)

        expected = dict(map_cases(reference, compiled.items(), env))
        if diagnose_vectorization:
            # Extra runs explain a difference. Neither supersedes the required
            # optimization pairs or changes the comparisons used for acceptance.
            detail = compile_oracles(compiler, temp, units, env, (*flags, "-fno-tree-vectorize"),
                                     prefix="scalar-", build=build, optimizations=("-O3",))
            _, scalar = reference(("-O3", detail["-O3"]))
            report["reference_vectorization"] = {
                "flags": detail["-O3"][1],
                "O0_vs_O3": compare(cases, expected["-O0"], expected["-O3"]),
                "O0_vs_scalar_O3": compare(cases, expected["-O0"], scalar),
            }
        # Link extra pinned objects in isolated compiler directories. Never
        # replace the normal reference or re-run a profile for each variant.
        targets = [(report, compiled, expected)]
        if reference_variants:
            extras = tuple(dict.fromkeys(path for paths in reference_variants.values() for path in paths))
            staged = dict(zip(extras, stage_sources(source, temp, extras, report), strict=True))
            variants = report["reference_variants"] = {}
            for index, (label, paths) in enumerate(reference_variants.items()):
                if not paths:
                    raise ValueError("empty additional reference")
                sources_for_variant = [*units, *(staged[path] for path in paths)]
                builds = compile_oracles(compiler, temp, sources_for_variant, env, flags,
                                         prefix=f"variant-{index}-", build=build)
                observations = dict(map_cases(reference, builds.items(), env))
                variants[label] = dict(added_sources=paths, comparisons=[], versus_default={
                    opt: compare(cases, expected[opt], observations[opt]) for opt in builds})
                targets.append((variants[label], builds, observations))
        for profile in args.profiles:
            executable = build_rust(PROJECT, profile, name, env)
            actual = parse_output(run([executable], PROJECT, inputs, env).stdout, cases)
            for target, builds, observations in targets:
                compare_profile(target, profile, builds, cases, observations, actual, compare, language=language)


def fixed_observations(*args, validator, width, **kwargs):
    """Require an entire binary64 record before checking a structured observation."""
    compare_batches(*args, name=probe_name(validator),
                    parse_output=partial(parse_hex_records, width=width), **kwargs)


def vector_batch(args, source, compiler, env, report, *, validator, sources, driver,
                 cases, nan_policy="bitwise", flags=FORTRAN_FLAGS, diagnose_vectorization=False,
                 compare=None, parse_output=None, audit=None, build=compile_program):
    """Compare all binary64 output words for every input record."""
    name = probe_name(validator)
    inputs = "".join(" ".join(f"{word:016x}" for word in bits) + "\n" for _, _, bits in cases)
    report.update(seed=args.seed, cases=len(cases), comparisons=[], nan_policy=nan_policy,
                  case_categories=dict(Counter(category for _, category, _ in cases)),
                  oracle_driver_sha256=sha(driver.encode()), corpus_sha256=sha(inputs.encode("ascii")))
    compare_batches(args, source, compiler, env, report, name=name, sources=sources,
                    driver=driver, flags=flags, cases=cases, inputs=inputs,
                    parse_output=parse_output or partial(parse_hex_records, width=VECTOR_WIDTHS[driver_id(validator)]),
                    compare=compare or partial(compare_words, nan_policy=nan_policy),
                    diagnose_vectorization=diagnose_vectorization, audit=audit, build=build)
    return finish(args, report, failures="failures", values="output_values")


def finish(args, report, *, failures="failed_cases", values=None, diagnostics=True):
    """Keep diagnostic bit equality separate from the driver's required criteria."""
    rows = report["comparisons"]
    report["passed"] = bool(rows) and diagnostics and all(item[failures] == 0 for item in rows)
    if values:
        report["all_bits_equal"] = bool(rows) and all(item["exact_bit_matches"] == item[values] for item in rows)
    return write_report(args.report, report)


def write_report(path, report):
    output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path:
        path.write_text(output, encoding="utf-8")
    sys.stdout.write(output)
    return 0 if report["passed"] else 1


def cli(main, label):
    try:
        sys.exit(main())
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as error:
        print(f"{label} validation failed: {error}", file=sys.stderr)
        sys.exit(2)
