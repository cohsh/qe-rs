#!/usr/bin/env python3
"""Compare identical SCF inputs through the serial pw.x and qe-pw program interfaces."""

import json
import math
import re
from pathlib import Path
import struct
import tempfile
from xml.etree import ElementTree

import oracle
import pw_reference
from validate_upf import FIXTURES


# Full program runs include independent initialization, FFT and BLAS providers.
# The SCF criterion is an energy error. First-order quantities can retain
# errors of order sqrt(conv_thr), unlike the stationary total energy.
CONV_THR = 1.0e-12
LIMITS = dict(
    step_energy=1.0e-7,
    step_residual=1.0e-7,
    etot=2.0e-9,
    eband=1.0e-5,
    ehart=1.0e-5,
    etxc=1.0e-5,
    ewald=2.0e-11,
    k=1.0e-13,
    weight=1.0e-14,
    occupation=1.0e-14,
    eigenvalues=3.0e-6,
    rho=5.0e-8,
    electrons=1.0e-10,
)
# QE prints the components at eight decimal places. The total is read
# at full precision in Hartree per bohr from the restart XML.
FORCES = {
    "local": "The local contribution",
    "nonlocal": "The non-local contrib.",
    "ionic": "The ionic contribution",
    "correction": "The SCF correction term",
}
LIMITS.update(dict.fromkeys((*FORCES, "force"), 2.0e-6), ionic=5.1e-9)
RULES = {
    k: oracle.core.Rule("absolute_relative", atol=v, rtol=0.0)
    for k, v in dict(LIMITS, path=LIMITS["eigenvalues"]).items()
}
AR = next(row[:3] for row in FIXTURES if row[0].startswith("Ar_ONCV"))
SI = (
    "Si_ONCV_PBE-1.1.upf",
    "QEHeat/examples/pseudo/Si_ONCV_PBE-1.1.upf",
    "2bdaf24d7b70bb2f2cf2d1b069842cb5915f6d83",
)
CASES = {
    "ar": (AR, 16),
    "si": (SI, 8),
    "ar-pbe": (AR, 16),
    "si-pbe": (SI, 8),
    "ar-cubic": (AR, 16),
    "ar-free": (AR, 16),
}
BAND_CASES = {"si", "si-pbe"}
ENERGIES = ("etot", "eband", "ehart", "etxc", "ewald")


def binary_density(path, ngm):
    """Read complete GNU sequential records for a non-Gamma, one-spin save."""
    with path.open("rb") as stream:

        def record(size):
            marker = struct.pack("<I", size)
            if stream.read(4) != marker:
                raise ValueError("unexpected density record length")
            data = stream.read(size)
            if len(data) != size or stream.read(4) != marker:
                raise ValueError("incomplete charge density")
            return data

        if struct.unpack("<iii", record(12)) != (0, ngm, 1):
            raise ValueError("expected a complex single-spin density")
        record(72)  # reciprocal lattice
        mill = struct.iter_unpack("<iii", record(12 * ngm))
        values = struct.iter_unpack("<QQ", record(16 * ngm))
        rho = {g: tuple(map(oracle.bits_float, z)) for g, z in zip(mill, values, strict=True)}
        if len(rho) != ngm or stream.read(1) or (0, 0, 0) not in rho:
            raise ValueError("repeated, missing or trailing density vectors")
        return rho


def band_blocks(root, occupied):
    bs = root.find("band_structure")
    bands = []
    for block in bs.findall("ks_energies"):
        point = block.find("k_point")
        k = tuple(map(float, point.text.split()))
        weight = float(point.attrib["weight"])
        eig = [2.0 * float(x) for x in block.findtext("eigenvalues").split()]
        occ = [float(x) * weight for x in block.findtext("occupations").split()] if occupied else []
        if len(k) != 3 or len(eig) != int(bs.findtext("nbnd")) or (occupied and len(occ) != len(eig)):
            raise ValueError("incomplete band block")
        bands.append((int(block.findtext("npw")), k, weight, eig, occ))
    if len(bands) != int(bs.findtext("nks")) or not bands:
        raise ValueError("incomplete k list")
    return bands


def original(work, output):
    if "JOB DONE." not in output:
        raise ValueError("PWscf did not finish normally")
    save = work / "crystal.save"
    root = ElementTree.parse(save / "data-file-schema.xml").find("output")
    if root is None:
        raise ValueError("missing PWscf output")
    scf = root.find("convergence_info/scf_conv")
    if scf.findtext("convergence_achieved") != "true":
        raise ValueError("unconverged PWscf output")
    basis = root.find("basis_set")
    grid = tuple(int(basis.find("fft_grid").attrib["nr" + i]) for i in "123")
    rho = binary_density(save / "charge-density.dat", int(basis.findtext("ngm")))
    bs = root.find("band_structure")
    bands = band_blocks(root, True)
    energy = {k: 2.0 * float(root.findtext("total_energy/" + k)) for k in ENERGIES}
    nat = int(root.find("atomic_structure").attrib["nat"])
    forces = {"force": [2.0 * float(x) for x in root.findtext("forces").split()]}
    lines = output.splitlines()
    for field, heading in FORCES.items():
        (start,) = [i + 1 for i, line in enumerate(lines) if line.strip().startswith(heading)]
        forces[field] = [
            float(x) for line in lines[start : start + nat] for x in line.split("force =")[-1].split()
        ]
    if any(len(row) != 3 * nat for row in forces.values()):
        raise ValueError("incomplete PWscf forces")
    energies = re.findall(r"^!? +total energy += +([^ ]+) Ry", output, re.M)
    residuals = re.findall(r"^ +estimated scf accuracy +< +([^ ]+) Ry", output, re.M)
    history = [(float(e), float(r)) for e, r in zip(energies, residuals, strict=True)]
    if len(history) != int(scf.findtext("n_scf_steps")):
        raise ValueError("incomplete PWscf iteration history")
    return dict(
        grid=grid,
        bands=bands,
        rho=rho,
        energy=energy,
        forces=forces,
        history=history,
        electrons=float(bs.findtext("nelec")),
        steps=int(scf.findtext("n_scf_steps")),
        dr2=2.0 * float(scf.findtext("scf_error")),
    )


def candidate(output):
    bands, steps, rho = [], [], {}
    path = []
    grid = charge = volume = None
    forces = {k: [] for k in ("force", *FORCES)}
    for line in output.splitlines():
        key, *values = line.split()
        if key == "grid" and len(values) == 3 and grid is None:
            grid = tuple(map(int, values))
        elif key == "volume" and len(values) == 1 and volume is None:
            volume = float(values[0])
        elif key == "step" and len(values) == 10 and int(values[0]) == len(steps) + 1:
            steps.append(list(map(float, values[1:])))
        elif key in ("k", "path_k") and len(values) == 6:
            target = bands if key == "k" else path
            if int(values[0]) != len(target) + 1:
                raise ValueError("out-of-order k point")
            target.append((int(values[1]), tuple(map(float, values[3:])), float(values[2]), [], []))
        elif (
            key == "path_band"
            and len(values) == 3
            and path
            and int(values[0]) == len(path)
            and int(values[1]) == len(path[-1][3]) + 1
        ):
            path[-1][3].append(float(values[2]))
        elif (
            key == "band"
            and len(values) == 4
            and bands
            and int(values[0]) == len(bands)
            and int(values[1]) == 1 + len(bands[-1][3])
        ):
            bands[-1][3].append(float(values[2]))
            bands[-1][4].append(float(values[3]))
        elif key == "electrons" and len(values) == 1 and charge is None:
            charge = float(values[0])
        elif key in forces and len(values) == 4 and int(values[0]) == len(forces[key]) // 3 + 1:
            forces[key].extend(map(float, values[1:]))
        elif key == "rho" and len(values) == 5:
            g = tuple(map(int, values[:3]))
            if g in rho:
                raise ValueError("duplicate Miller triplet")
            rho[g] = tuple(map(float, values[3:]))
        else:
            raise ValueError("unexpected or out-of-order record " + key)
    if not steps or not bands or not grid or not volume or charge is None or (0, 0, 0) not in rho:
        raise ValueError("missing Rust result")
    if not all(math.isfinite(v) for step in steps for v in step):
        raise ValueError("nonfinite Rust iteration")
    if any(step[1] < CONV_THR for step in steps[:-1]):
        raise ValueError("iteration after convergence")
    etot, dr2, _, eband, ehart, etxc, ewald, _, _ = steps[-1]
    return dict(
        grid=grid,
        bands=bands,
        path=path,
        rho=rho,
        forces=forces,
        history=[r[:2] for r in steps],
        energy=dict(etot=etot, eband=eband, ehart=ehart, etxc=etxc, ewald=ewald),
        steps=len(steps),
        dr2=dr2,
        electrons=charge,
        volume=volume,
    )


def compare(cases, expected, actual):
    failures = []
    results = []
    for name, ref, got in zip(cases, expected, actual, strict=True):
        errors = {}
        first_difference = {}
        counts = {}

        def check(field, left, right):
            outcome = oracle.core.compare_f64(
                oracle.float_bits(left), oracle.float_bits(right), rule=RULES[field], exact_zero=False
            )
            counts[field] = counts.get(field, 0) + 1
            if not outcome.passed:
                if not first_difference:
                    first_difference.update(
                        field=field,
                        index=counts[field] - 1,
                        qe=f"{oracle.float_bits(left):016x}",
                        rust=f"{oracle.float_bits(right):016x}",
                    )
                if name not in failures:
                    failures.append(name)
            if math.isfinite(outcome.error):
                errors[field] = max(errors.get(field, 0.0), outcome.error)

        if got["grid"] != ref["grid"] or not oracle.core.case_coverage(ref["rho"], got["rho"])["complete"]:
            raise ValueError(f"{name}: FFT dimensions or reciprocal vectors differ")
        if any(not 0.0 <= row["dr2"] < CONV_THR or row["steps"] < 1 for row in (ref, got)):
            raise ValueError(f"{name}: SCF convergence failure")
        if (
            ref["steps"] != got["steps"]
            or ref["steps"] != len(ref["history"])
            or got["steps"] != len(got["history"])
        ):
            raise ValueError(f"{name}: different SCF stopping iteration")
        for (e, r), (ee, rr) in zip(ref["history"], got["history"], strict=True):
            check("step_energy", e, ee)
            check("step_residual", r, rr)
        for k in ENERGIES:
            check(k, ref["energy"][k], got["energy"][k])
        for a, b in zip(ref["bands"], got["bands"], strict=True):
            if a[0] != b[0]:
                raise ValueError(f"{name}: different plane wave count")
            check("weight", a[2], b[2])
            for key, index in (("k", 1), ("eigenvalues", 3), ("occupation", 4)):
                for left, right in zip(a[index], b[index], strict=True):
                    check(key, left, right)
        if name in BAND_CASES:
            if len(ref["path"]) != 9:
                raise ValueError("missing band path")
            for a, b in zip(ref["path"], got["path"], strict=True):
                if a[0] != b[0] or len(a[3]) != 8:
                    raise ValueError("unexpected band dimensions")
                for left, right in zip(a[1], b[1], strict=True):
                    check("k", left, right)
                for left, right in zip(a[3], b[3], strict=True):
                    check("path", left, right)
        elif got["path"]:
            raise ValueError("unexpected non-SCF result")
        for g, z in ref["rho"].items():
            for left, right in zip(z, got["rho"][g], strict=True):
                check("rho", left, right)
        for field, array in ref["forces"].items():
            for left, right in zip(array, got["forces"][field], strict=True):
                check(field, left, right)
        for item in (ref, got):
            check("electrons", float(CASES[name][1]), item["electrons"])
            check("electrons", item["electrons"], item["rho"][0, 0, 0][0] * got["volume"])
        results.append(
            dict(
                case=name,
                errors=errors,
                measurements=counts,
                grid=ref["grid"],
                first_difference=first_difference,
                ngm=len(ref["rho"]),
                npw=[row[0] for row in ref["bands"]],
                steps=[ref["steps"], got["steps"]],
                dr2=[ref["dr2"], got["dr2"]],
                etot=[ref["energy"]["etot"], got["energy"]["etot"]],
            )
        )
    return dict(cases=len(cases), failed_cases=len(failures), failures=failures, results=results)


def main():
    parser = oracle.comparison_parser(__doc__)
    args, source, compiler, env = oracle.prepare(parser, serial=True, c_locale=True)
    files = sorted(str(p.relative_to(oracle.PROJECT)) for p in (oracle.PROJECT / "src").rglob("*.rs"))
    report = oracle.metadata(compiler, env, __file__, files)
    report["comparison_tools_sha256"].update(
        oracle.source_hashes(("tools/pw_reference.py", "tools/validate_upf.py"))
    )
    samples = {}
    for name, ((upf, path, blob), _) in CASES.items():
        data = oracle.pinned_blob(source, path, expected=blob)
        if name == "ar" and data != (oracle.PROJECT / "tests/fixtures/upf" / upf).read_bytes():
            raise ValueError("unexpected argon input")
        cell, _, functional = name.partition("-")
        text = (oracle.PROJECT / f"tests/pw/{cell}.in").read_bytes()
        if functional == "free":
            text = text.replace(b"ibrav = 1,", b"ibrav = 0,")
            text += b"\nCELL_PARAMETERS alat\n1 0 0\n0 1 0\n0 0 1\n"
        if functional == "cubic":
            text = text.replace(b"nosym = .true.", b"nosym = .false.")
            text = text.replace(b"Ar 0.45 0.40 0.37", b"Ar 0.5 0.5 0.5")
            text = text[: text.index(b"K_POINTS")] + b"K_POINTS automatic\n4 4 4 1 1 1\n"
        inputs = {"crystal.in": text}
        if name in BAND_CASES:
            inputs["bands.in"] = (oracle.PROJECT / "tests/pw/si-bands.in").read_bytes()
        if functional == "pbe":
            for filename, raw in inputs.items():
                if raw.count(b"'PZ'") != 1:
                    raise ValueError("missing functional selection")
                inputs[filename] = raw.replace(b"'PZ'", b"'PBE'")
        samples[name] = {**inputs, upf: data}
        report["source_sha256"][path] = oracle.sha(data)
    hashes = {name: {k: oracle.sha(v) for k, v in files.items()} for name, files in samples.items()}
    report.update(
        cases=len(CASES),
        comparisons=[],
        inputs=hashes,
        reference_builds={},
        corpus_sha256=oracle.sha(json.dumps(hashes, sort_keys=True).encode()),
        acceptance=dict(
            absolute=dict(LIMITS, path=LIMITS["eigenvalues"]),
            conv_thr=CONV_THR,
            exact=["grid", "npw", "Miller triplets", "SCF steps"],
        ),
        oracle_driver_sha256=oracle.sha(oracle.pinned_blob(source, "PW/src/pwscf.f90")),
    )
    with tempfile.TemporaryDirectory(prefix="qe-rs-pw-") as folder:
        root = Path(folder)

        def execute(name, exe, reference):
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                work = Path(tmp)
                for filename, data in samples[name].items():
                    (work / filename).write_bytes(data)
                command = [exe, "-in", "crystal.in"]
                second = name in BAND_CASES
                if second and not reference:
                    command.extend(["--bands", "bands.in"])
                process = oracle.run(command, work, env=env)
                result = original(work, process.stdout) if reference else candidate(process.stdout)
                if reference and second:
                    run = oracle.run([exe, "-in", "bands.in"], work, env=env)
                    if "JOB DONE." not in run.stdout:
                        raise ValueError("incomplete bands calculation")
                    xml = ElementTree.parse(work / "crystal.save" / "data-file-schema.xml")
                    result["path"] = band_blocks(xml.find("output"), False)
                if any((work / f).read_bytes() != v for f, v in samples[name].items()):
                    raise ValueError("calculation changed its input")
                return result

        compiled = {}
        expected = {}
        for opt in ("O0", "O3"):
            path = env.get("QE_RS_PW_" + opt)
            build = Path(path).resolve() if path else root / opt
            if not path:
                pw_reference.build(source, build, oracle.job_count(env[oracle.WORKERS]), opt)
            exe = build / "bin/pw.x"
            record = json.loads((build / "pw-reference.json").read_bytes())
            if (
                record["commits"] != oracle.pinned_commits()
                or record["executable"] != oracle.sha(exe.read_bytes())
                or record["make_inc"] != oracle.sha((build / "make.inc").read_bytes())
                or not any(x.startswith("FFLAGS=-" + opt + " ") for x in record["configure"])
            ):
                raise ValueError("invalid reference identity or build flags")
            report["reference_builds"][opt] = record
            key = "-" + opt
            compiled[key] = (exe, [key, *record["configure"]])
            expected[key] = oracle.map_cases(lambda name: execute(name, exe, True), CASES, env)
        for profile in args.profiles:
            exe = oracle.build_rust(oracle.PROJECT, profile, oracle.probe_name(__file__), env)
            got = oracle.map_cases(lambda name: execute(name, exe, False), CASES, env)
            oracle.compare_profile(report, profile, compiled, CASES, expected, got, compare)
    return oracle.finish(args, report)


if __name__ == "__main__":
    oracle.cli(main, "PW crystal")
