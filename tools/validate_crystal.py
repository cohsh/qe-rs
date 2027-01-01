#!/usr/bin/env python3
"""Compare identical SCF inputs through the serial pw.x and qe-pw program interfaces."""

import math
import re
import struct
from xml.etree import ElementTree

import oracle
import pw_reference
import pw_relax
import pw_lsda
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
# The metal occupations vary continuously with eigenvalues and Fermi energy.
# Fixed occupations retain their exact original comparison threshold.
EXTRA_LIMITS = dict(nscf=LIMITS["eigenvalues"], nscf_fermi=2.0e-9, fermi=2.0e-9, demet=2.0e-9, fractional=2.0e-9,
                    stress=2.0e-7, core=LIMITS["force"], path=LIMITS["eigenvalues"])
EXTRA_LIMITS.update(pw_relax.LIMITS)
EXTRA_LIMITS.update(pw_lsda.LIMITS)
# The one-center energy of the PAW method and its four parts are first-order
# quantities like the other components of the energy. QE prints the total
# energy with the energy of the cores at six decimal places.
EXTRA_LIMITS.update(paw=LIMITS["etxc"], all_electron=5.1e-7)
RULES = {
    k: oracle.core.Rule("absolute_relative", atol=v, rtol=0.0)
    for k, v in dict(LIMITS, **EXTRA_LIMITS).items()
}
AR = next(row[:3] for row in FIXTURES if row[0].startswith("Ar_ONCV"))
SI = (
    "Si_ONCV_PBE-1.1.upf",
    "QEHeat/examples/pseudo/Si_ONCV_PBE-1.1.upf",
    "2bdaf24d7b70bb2f2cf2d1b069842cb5915f6d83",
)
D3Q = "external/d3q/Examples/"
MGO = (
    ("Mg_ONCV_PBE-1.0.UPF", D3Q + "MgO/UPF/Mg_ONCV_PBE-1.0.UPF", "33552746f5f70ab44998b01ef78cbc0e23a67aaa"),
    ("O_ONCV_PBE-1.0.UPF", D3Q + "MgO/UPF/O_ONCV_PBE-1.0.UPF", "aa7714c2e72b2e1687058cdfa61945eb1d35ec85"),
)
AL = ("Al.pz-rrkj.UPF", D3Q + "Tutorial2016/DAY1-TOTAL_ENERGY/Al.pz-rrkj.UPF",
      "3f184b4bc2eb303bdf3ed76c80cb5da2babcbe18")
SI_CORE = ("Si.upf", "KCW/examples/example05.1/pseudo/Si.upf", "4d788c9000b642eaa06c784b5feace0eea32b1c0")
METALS = {"al-" + scheme: scheme for scheme in ("gaussian", "mp", "mv", "fd")}
METALS["al-sym"] = "gaussian"
METALS.update(dict.fromkeys(pw_lsda.CASES, "gaussian"))
# Two aluminum atoms displaced from the body-centred positions of a cubic cell.
METALS.update({"al2-gaussian": "gaussian", "al2-mv": "mv", "al2-sym": "gaussian"})
# Ultrasoft potentials, two of them in formats older than UPF.
SI_US = ("Si_PBE_USPP.UPF", "XSpectra/examples/pseudo/Si_PBE_USPP.UPF", "7f29ba5a804a37574083b25d3c4e381c15ff98b9")
O_US = ("O_PBE_USPP.UPF", "XSpectra/examples/pseudo/O_PBE_USPP.UPF", "88726e38c7048f7431f95955e3859698a578456b")
WATER = (
    ("O_US.van", "pseudo/O_US.van", "a8a9fb06dd8acd129dce93068cc9213ec881c080"),
    ("H_US.van", "pseudo/H_US.van", "e04631e63d4cebe9d96ee5d1d02e5dbd517e88c1"),
)
RH = ("Rh.pbe-rrkjus_lb.UPF", "pseudo/Rh.pbe-rrkjus_lb.UPF", "a05bc6ec2cadfff4978b7eebaaefea7d61f45429")
AU = ("Au.pz-rrkjus_aewfc.UPF", "pseudo/Au.pz-rrkjus_aewfc.UPF", "0a139353bb9aea792cd65ee3194b73c407aad922")
NI = ("NiUSPBE.RRKJ3", "atomic/examples/pseudo-test/NiUSPBE.RRKJ3", "0da3b4291c8fa3e58574a1f83493b3259e3a3cff")
# These inputs have a density cutoff above four times ecutwfc, and with it a
# coarser grid for the orbitals. Magnesium in mgo-us keeps its
# norm-conserving potential.
ULTRASOFT = {
    "si-us": ((SI_US,), 8),
    "mgo-us": ((MGO[0], O_US), 16),
    "sio2": ((SI_US, O_US), 32),
    "h2o": (WATER, 8),
    "rh": ((RH,), 9),
    "au": ((AU,), 11),
    **{name: ((NI,), 20 if name.startswith("ni2") else 10) for name in pw_lsda.CASES if name.startswith("ni")},
}
METALS.update({"rh": "gaussian", "au": "mv"})
# PAW data sets, both with a nonlinear core correction, in inputs with two
# grids like the ultrasoft ones: zincblende GaAs with arsenic displaced, with
# all its operations, with the LDA and with a norm-conserving potential for
# gallium, fcc gallium, and an arsenic atom with its magnetic moment in a
# cubic cell.
GA_PAW = ("Ga.pbe-dn-kjpaw_psl.0.2.upf", "PP/simple_transport/examples/scf/Ga.pbe-dn-kjpaw_psl.0.2.upf",
          "a5700b34aebd7a412ff87c9635f8695dc5f03fec")
AS_PAW = ("As.pbe-n-kjpaw_psl.0.2.upf", "PP/simple_transport/examples/scf/As.pbe-n-kjpaw_psl.0.2.upf",
          "4c28e05c15bf2446bdd132e1432665257e384924")
GA_NC = ("Ga_ONCV_LDA-1.0.upf", "EPW/examples/gan/pp/Ga_ONCV_LDA-1.0.upf", "6b3029cf467de3f215f9ef67d2536e9c7d87f19b")
PAW = {
    **{name: ((GA_PAW, AS_PAW), 18) for name in ("gaas", "gaas-sym", "gaas-pz")},
    "gaas-nc": ((GA_NC, AS_PAW), 18),
    "ga": ((GA_PAW,), 13),
    **{name: ((AS_PAW,), 5) for name in pw_lsda.CASES if name.startswith("as")},
}
# Cells in which every atom is PAW. For them QE prints the all-electron energy.
ONLY_PAW = tuple(name for name in PAW if name != "gaas-nc")
ULTRASOFT.update(PAW)
METALS["ga"] = "mv"
# Electrons and bands of each metal cell.
METAL_CELLS = {"al": (3, 6), "al2": (6, 10), "rh": (9, 9), "au": (11, 9), "ni": (10, 9),
               "ni2": (20, 16), "ga": (13, 10), "as": (5, 8)}
NSCF = "al-gaussian"
# Cells with a nonlinear core correction.
SI_CORE_CASES = ("si-nlcc", "si-nlcc-pbe")
CORE_CASES = (*SI_CORE_CASES, *(name for name in ULTRASOFT if name.startswith("ni")), *PAW)
CASES = {
    "ar": ((AR,), 16),
    "si": ((SI,), 8),
    "si-atomic": ((SI,), 8),
    "ar-pbe": ((AR,), 16),
    "si-pbe": ((SI,), 8),
    "ar-cubic": ((AR,), 16),
    "ar-free": ((AR,), 16),
    "mgo": (MGO, 16),
    "mgo-pz": (MGO, 16),
    "mgo-default": (MGO, 16),
    "mgo-sym": (MGO, 16),
    "mgo-pz-sym": (MGO, 16),
    "si-sym": ((SI,), 8),
    "si-list-sym": ((SI,), 8),
    "si-c2h": ((SI,), 8),
    "si-inv": ((SI,), 8),
    **{name: ((SI_CORE,), 8) for name in SI_CORE_CASES},
    **{name: ((AL,), METAL_CELLS[name.partition("-")[0]][0]) for name in METALS if name.startswith("al")},
    **ULTRASOFT,
}
STRESS_CASES = {*METALS, *CORE_CASES, *ULTRASOFT, "mgo", "mgo-pz", "mgo-default", "mgo-sym", "mgo-pz-sym"}
BAND_CASES = {"si", "si-pbe"}
ENERGIES = ("etot", "eband", "ehart", "etxc", "ewald")
# Labels of the one-center energy and of its Hartree and xc parts in the
# output of QE, each with the all-electron and the pseudized sum over atoms.
PAW_ENERGIES = ("one-center paw contrib.", "-> PAW hartree energy AE", "-> PAW hartree energy PS",
                "-> PAW xc energy AE", "-> PAW xc energy PS")


def printed(output, label):
    """The only energy in Ry that PWscf prints after a label."""
    (value,) = re.findall(r"^ +" + re.escape(label) + r" *= *([^ ]+) Ry", output, re.M)
    return float(value)


def binary_density(path, ngm, nspin=1):
    """Read complete GNU sequential records for a non-Gamma save."""
    with path.open("rb") as stream:

        def record(size):
            marker = struct.pack("<I", size)
            if stream.read(4) != marker:
                raise ValueError("unexpected density record length")
            data = stream.read(size)
            if len(data) != size or stream.read(4) != marker:
                raise ValueError("incomplete charge density")
            return data

        if nspin not in (1, 2) or struct.unpack("<iii", record(12)) != (0, ngm, nspin):
            raise ValueError("unexpected spin count or G-vector dimension")
        record(72)  # reciprocal lattice
        mill = list(struct.iter_unpack("<iii", record(12 * ngm)))
        if len(set(mill)) != ngm or (0, 0, 0) not in mill:
            raise ValueError("repeated or missing density vectors")
        channels = []
        for _ in range(nspin):
            values = struct.iter_unpack("<QQ", record(16 * ngm))
            channels.append({g: tuple(map(oracle.bits_float, z)) for g, z in zip(mill, values, strict=True)})
        if stream.read(1):
            raise ValueError("trailing density vectors")
        return channels[0] if nspin == 1 else tuple(channels)


def band_blocks(root, occupied, expected_bands=None):
    bs = root.find("band_structure")
    if expected_bands is None:
        expected_bands = int(bs.findtext("nbnd"))
    bands = []
    for block in bs.findall("ks_energies"):
        point = block.find("k_point")
        k = tuple(map(float, point.text.split()))
        weight = float(point.attrib["weight"])
        eig = [2.0 * float(x) for x in block.findtext("eigenvalues").split()]
        occ = [float(x) * weight for x in block.findtext("occupations").split()] if occupied else []
        if len(k) != 3 or len(eig) != expected_bands or (occupied and len(occ) != len(eig)):
            raise ValueError("incomplete band block")
        bands.append((int(block.findtext("npw")), k, weight, eig, occ))
    if len(bands) != int(bs.findtext("nks")) or not bands:
        raise ValueError("incomplete k list")
    return bands


def original(work, output, name):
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
    grid = tuple(tuple(int(basis.find(item).attrib["nr" + i]) for i in "123") for item in ("fft_grid", "fft_smooth"))
    lsda = name in pw_lsda.CASES
    rho = binary_density(save / "charge-density.dat", int(basis.findtext("ngm")), 2 if lsda else 1)
    bs = root.find("band_structure")
    bands = None if lsda else band_blocks(root, True)
    energy = {k: 2.0 * float(root.findtext("total_energy/" + k)) for k in ENERGIES}
    nat = int(root.find("atomic_structure").attrib["nat"])
    forces = {"force": [2.0 * float(x) for x in root.findtext("forces").split()]}
    lines = output.splitlines()
    headings = dict(FORCES)
    if name in CORE_CASES:
        headings["core"] = "The core correction contribution"
    for field, heading in headings.items():
        (start,) = [i + 1 for i, line in enumerate(lines) if line.strip().startswith(heading)]
        forces[field] = [
            float(x) for line in lines[start : start + nat] for x in line.split("force =")[-1].split()
        ]
    if any(len(row) != 3 * nat for row in forces.values()):
        raise ValueError("incomplete PWscf forces")
    energy["fermi"] = 2.0 * float(bs.findtext("fermi_energy"))
    energy["demet"] = 2.0 * float(root.findtext("total_energy/demet", "0") if name not in METALS
                                  else root.findtext("total_energy/demet"))
    if name in STRESS_CASES:
        forces["stress"] = [2.0 * float(x) for x in root.findtext("stress").split()]
        if len(forces["stress"]) != 9:
            raise ValueError("missing stress tensor")
    energies = re.findall(r"^!? +total energy += +([^ ]+) Ry", output, re.M)
    residuals = re.findall(r"^ +estimated scf accuracy +< +([^ ]+) Ry", output, re.M)
    history = [(float(e), float(r)) for e, r in zip(energies, residuals, strict=True)]
    if len(history) != int(scf.findtext("n_scf_steps")):
        raise ValueError("incomplete PWscf iteration history")
    if name in ONLY_PAW:
        energy["all_electron"] = printed(output, "total all-electron energy")
    row = dict(
        grid=grid,
        bands=bands,
        rho=rho,
        energy=energy,
        forces=forces,
        history=history,
        electrons=float(bs.findtext("nelec")),
        steps=int(scf.findtext("n_scf_steps")),
        dr2=2.0 * float(scf.findtext("scf_error")),
        paw=[printed(output, label) for label in PAW_ENERGIES] if name in PAW else None,
    )
    return pw_lsda.original(root, row, band_blocks) if lsda else row


def candidate(output, *, nscf=False):
    bands, steps, rho = [], [], {}
    path = []
    grid = smooth = charge = volume = paw = None
    forces = {k: [] for k in ("force", *FORCES)}
    metal = {}
    core = {}
    for line in output.splitlines():
        key, *values = line.split()
        if key == "grid" and len(values) == 3 and grid is None:
            grid = tuple(map(int, values))
        elif key == "smooth_grid" and len(values) == 3 and grid and smooth is None:
            smooth = tuple(map(int, values))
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
        elif key == "fermi" and len(values) == 2 and not metal:
            metal = dict(fermi=float(values[0]), demet=float(values[1]))
        elif key == "paw" and len(values) == len(PAW_ENERGIES) and steps and paw is None:
            paw = list(map(float, values))
        elif key == "all_electron" and len(values) == 1 and paw and not core:
            core = dict(all_electron=float(values[0]))
        elif key in (*FORCES, "force", "stress", "core") and len(values) == 4:
            items = forces.setdefault(key, [])
            if int(values[0]) != len(items) // 3 + 1:
                raise ValueError("unexpected force or stress index")
            items.extend(map(float, values[1:]))
        elif key == "rho" and len(values) == 5:
            g = tuple(map(int, values[:3]))
            if g in rho:
                raise ValueError("duplicate Miller triplet")
            rho[g] = tuple(map(float, values[3:]))
        else:
            raise ValueError("unexpected or out-of-order record " + key)
    if nscf:
        if (not bands or not metal or steps or path or grid or rho or charge is not None or any(forces.values())
                or paw):
            raise ValueError("invalid NSCF output")
        return bands, metal["fermi"]
    if not steps or not bands or not grid or not volume or charge is None or (0, 0, 0) not in rho:
        raise ValueError("missing Rust result")
    if not all(math.isfinite(v) for step in steps for v in step):
        raise ValueError("nonfinite Rust iteration")
    if any(step[1] < CONV_THR for step in steps[:-1]):
        raise ValueError("iteration after convergence")
    etot, dr2, _, eband, ehart, etxc, ewald, _, _ = steps[-1]
    return dict(
        grid=(grid, smooth or grid),
        bands=bands,
        path=path,
        rho=rho,
        forces=forces,
        history=[r[:2] for r in steps],
        energy=dict(etot=etot, eband=eband, ehart=ehart, etxc=etxc, ewald=ewald, **metal, **core),
        steps=len(steps),
        dr2=dr2,
        electrons=charge,
        volume=volume,
        paw=paw,
    )


def same_stopping(name, ref, got):
    """Both programs must reach the SCF threshold at the same iteration."""
    if any(not 0.0 <= row["dr2"] < CONV_THR or row["steps"] < 1 for row in (ref, got)):
        raise ValueError(f"{name}: SCF convergence failure")
    if ref["steps"] != got["steps"]:
        raise ValueError(f"{name}: different SCF stopping iteration")


def band_count(name):
    """Bands of the SCF run: the filled ones of an insulator, the requested ones of a metal."""
    return METAL_CELLS[name.partition("-")[0]][1] if name in METALS else CASES[name][1] // 2


def compare_bands(check, name, left, right, energies="eigenvalues"):
    """Judge two complete lists of k points with their weights, energies and occupations."""
    occupation = "fractional" if name in METALS else "occupation"
    for a, b in zip(left, right, strict=True):
        if a[0] != b[0]:
            raise ValueError(f"{name}: different plane wave count")
        check("weight", a[2], b[2])
        for key, index in (("k", 1), (energies, 3), (occupation, 4)):
            for x, y in zip(a[index], b[index], strict=True):
                check(key, x, y)


def compare(cases, expected, actual):
    failures = []
    results = []
    for name, ref, got in zip(cases, expected, actual, strict=True):
        check = oracle.Tally(RULES)
        if got["grid"] != ref["grid"] or not oracle.core.case_coverage(ref["rho"], got["rho"])["complete"]:
            raise ValueError(f"{name}: FFT dimensions or reciprocal vectors differ")
        if (name in ULTRASOFT) != (len(set(ref["grid"])) == 2):
            raise ValueError(f"{name}: unexpected number of FFT grids")
        same_stopping(name, ref, got)
        if ref["steps"] != len(ref["history"]) or got["steps"] != len(got["history"]):
            raise ValueError(f"{name}: different SCF stopping iteration")
        for (e, r), (ee, rr) in zip(ref["history"], got["history"], strict=True):
            check("step_energy", e, ee)
            check("step_residual", r, rr)
        if ref["energy"].keys() != got["energy"].keys() or ref["forces"].keys() != got["forces"].keys():
            raise ValueError(f"{name}: incomplete energy, force or stress fields")
        for k in ref["energy"]:
            check(k, ref["energy"][k], got["energy"][k])
        one_center = [row.get("paw") or [] for row in (ref, got)]
        if any((name in PAW) != (len(row) == len(PAW_ENERGIES)) for row in one_center):
            raise ValueError(f"{name}: missing or unexpected one-center energies")
        for left, right in zip(*one_center, strict=True):
            check("paw", left, right)
        compare_bands(check, name, ref["bands"], got["bands"])
        if name == NSCF:
            compare_bands(check, name, ref["nscf"], got["nscf"], "nscf")
            check("nscf_fermi", ref["nscf_fermi"], got["nscf_fermi"])
            if ref["dos"] != got["dos"] or len(ref["dos"].splitlines()) != 142:
                raise ValueError("different DOS file or incomplete energy grid")
            check.counts["dos"] = len(ref["dos"].splitlines()) - 1
        if name in METALS:
            for item in (ref, got):
                if not any(0.0 < w < row[2] for row in item["bands"] for w in row[4]):
                    raise ValueError("missing fractional occupations")
                check("electrons", item["electrons"], math.fsum(w for row in item["bands"] for w in row[4]))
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
        spin = pw_lsda.compare(ref, got, check) if name in pw_lsda.CASES else None
        relaxation = None
        if name in pw_relax.CASES:
            relaxation = pw_relax.compare(ref["relaxation"], got["relaxation"], check)
        if check.failed:
            failures.append(name)
        results.append(
            dict(
                case=name,
                errors=check.errors,
                measurements=check.counts,
                relaxation=relaxation,
                spin=spin,
                fermi=[row["energy"].get("fermi") for row in (ref, got)],
                grid=ref["grid"],
                first_difference=check.first_difference,
                ngm=len(ref["rho"]),
                npw=[row[0] for row in ref["bands"]],
                steps=[ref["steps"], got["steps"]],
                dr2=[ref["dr2"], got["dr2"]],
                etot=[ref["energy"]["etot"], got["energy"]["etot"]],
            )
        )
    return dict(cases=len(cases), failed_cases=len(failures), failures=failures, results=results)


def changed(text, old, new):
    """Replace the only occurrence of one setting."""
    if text.count(old) != 1:
        raise ValueError(f"missing or repeated {old.decode()}")
    return text.replace(old, new)


def input_files(source, report):
    samples = {}
    for name, (species, _) in CASES.items():
        cell, _, functional = name.partition("-")
        text = (oracle.PROJECT / f"tests/pw/{cell}.in").read_bytes()
        if functional.endswith("sym"):
            text = re.sub(
                rb"nosym\s*=\s*\.true\.", b"nosym=.false.", text)
            if cell == "mgo":
                text = text.replace(b"O 0.485 0.5 0.5", b"O 0.5 0.5 0.5")
            if cell == "gaas":
                text = changed(text, b"As 0.24 0.25 0.25", b"As 0.25 0.25 0.25")
        if functional == "atomic":
            text = changed(text, b"startingwfc='random'", b"startingwfc='atomic'")
        if functional == "default":
            text = changed(text, b"startingwfc='random', ", b"")
        if functional.startswith("list"):
            # The two special points of the fcc lattice, without reduction.
            text = text[: text.index(b"K_POINTS")]
            text += b"K_POINTS tpiba\n2\n0.25 0.25 0.25 1.0\n0.25 0.25 0.75 3.0\n"
        if functional == "inv":
            # Keep the unreduced grid and let time reversal join k and -k.
            text = changed(text, b"noinv=.true.", b"noinv=.false.")
        if functional.startswith("pz"):
            text = changed(text, b"'PBE'", b"'PZ'")
        if functional == "c2h":
            # Displace the pair along [110] about its inversion center at the
            # origin. The identity, the inversion, one mirror plane and one
            # twofold axis remain, and all four are symmorphic.
            text = changed(text, b"nosym=.true., noinv=.true.", b"nosym=.false., noinv=.false.")
            text = changed(text, b"Si 0.0 0.0 0.0", b"Si -0.12 -0.12 -0.125")
            text = changed(text, b"Si 0.25 0.25 0.25", b"Si 0.12 0.12 0.125")
        if functional == "free":
            text = text.replace(b"ibrav = 1,", b"ibrav = 0,")
            text += b"\nCELL_PARAMETERS alat\n1 0 0\n0 1 0\n0 0 1\n"
        if functional == "cubic":
            text = text.replace(b"nosym = .true.", b"nosym = .false.")
            text = text.replace(b"Ar 0.45 0.40 0.37", b"Ar 0.5 0.5 0.5")
            text = text[: text.index(b"K_POINTS")] + b"K_POINTS automatic\n4 4 4 1 1 1\n"
        if name in METALS:
            text = changed(text, b"'gaussian'", repr(METALS[name]).encode())
        if name in SI_CORE_CASES or name == "si-us":
            text = changed(text, SI[0].encode(), species[0][0].encode())
            text = changed(text, b"tprnfor=.true.,", b"tprnfor=.true., tstress=.true.,")
            text = changed(text, b"Si 0.25 0.25 0.25", b"Si 0.24 0.25 0.25")
        if name == "si-us":
            text = changed(text, b"ecutwfc=5.0,", b"ecutwfc=8.0, ecutrho=64.0,")
            text = changed(text, b"'PZ'", b"'PBE'")
        if name == "mgo-us":
            text = changed(text, MGO[1][0].encode(), O_US[0].encode())
            text = changed(text, b"ecutwfc=10.0,", b"ecutwfc=10.0, ecutrho=60.0,")
        if name == "gaas-nc":
            text = changed(text, GA_PAW[0].encode(), GA_NC[0].encode())
            # The first diagonalization ends with unconverged eigenvalues. From
            # random orbitals the two builds of the original then differ by
            # 3e-7 Ry in the first steps. From the default start, atomic
            # orbitals with noise, they stay within the limits at every step.
            text = changed(text, b"startingwfc='random', ", b"")
        if name in pw_lsda.CASES:
            text = pw_lsda.lsda_input(text)
        inputs = {"crystal.in": text}
        if name in pw_relax.CASES:
            inputs["relax.in"] = pw_relax.relax_input(text, name)
        if name == NSCF:
            for kind in ("nscf", "dos"):
                inputs[kind + ".in"] = (oracle.PROJECT / f"tests/pw/al-{kind}.in").read_bytes()
        if name in BAND_CASES:
            inputs["bands.in"] = (oracle.PROJECT / "tests/pw/si-bands.in").read_bytes()
        if functional.endswith("pbe"):
            for filename, raw in inputs.items():
                inputs[filename] = changed(raw, b"'PZ'", b"'PBE'")
        for upf, path, blob in species:
            data = oracle.pinned_blob(source, path, expected=blob)
            if name == "ar" and data != (oracle.PROJECT / "tests/fixtures/upf" / upf).read_bytes():
                raise ValueError("unexpected argon input")
            if text.count(upf.encode()) != 1 or upf in inputs:
                raise ValueError("missing or repeated potential")
            inputs[upf] = data
            report["source_sha256"][path] = oracle.sha(data)
        samples[name] = inputs
    return samples


def execute(name, exe, reference, work, files, env):
    """Run one input and its follow-up calculations for either program in a prepared directory."""
    command = [exe, "-in", "crystal.in"]
    second = name in BAND_CASES
    save_density = not reference and (second or name in (NSCF, *pw_lsda.CASES))
    if save_density:
        command.extend(["--density", "charge-density.dat"])
    if second and not reference:
        command.extend(["--bands", "bands.in"])
    process = oracle.run(command, work, env=env)
    if reference:
        result = original(work, process.stdout, name)
    elif name in pw_lsda.CASES:
        result = pw_lsda.candidate(process.stdout, candidate)
    else:
        result = candidate(process.stdout)
    if save_density:
        lsda = name in pw_lsda.CASES
        saved = binary_density(work / "charge-density.dat", len(result["rho"]), 2 if lsda else 1)
        columns = (result["rho"], result["rho_spin"]) if lsda else result["rho"]
        if saved != columns:
            raise ValueError("saved density differs from the computed coefficients")
    if reference and second:
        run = oracle.run([exe, "-in", "bands.in"], work, env=env)
        if "JOB DONE." not in run.stdout:
            raise ValueError("incomplete bands calculation")
        xml = ElementTree.parse(work / "crystal.save" / "data-file-schema.xml")
        result["path"] = band_blocks(xml.find("output"), False)
    if second and not reference:
        saved_run = oracle.run([exe, "-in", "bands.in", "--density", "charge-density.dat"],
                               work, env=env)
        original_path = [line for line in process.stdout.splitlines() if line.startswith("path_")]
        if not original_path or saved_run.stdout.splitlines() != original_path:
            raise ValueError("restarted bands differ from the in-memory path")
    if name == NSCF:
        args = [exe, "-in", "nscf.in"]
        if reference:
            response = oracle.run(args, work, env=env)
            post = oracle.run([exe.with_name("dos.x"), "-in", "dos.in"], work, env=env)
            if any("JOB DONE." not in proc.stdout for proc in (response, post)):
                raise ValueError("incomplete PW or DOS calculation")
            xml = ElementTree.parse(work / "crystal.save" / "data-file-schema.xml").find("output")
            result["nscf"] = band_blocks(xml, True)
            result["nscf_fermi"] = 2.0 * float(xml.findtext("band_structure/fermi_energy"))
        else:
            args.extend(["--density", "charge-density.dat", "--dos", "dos.in"])
            response = oracle.run(args, work, env=env)
            result["nscf"], result["nscf_fermi"] = candidate(response.stdout, nscf=True)
        result["dos"] = (work / "al.dos").read_bytes()
    if name in pw_relax.CASES:
        ionic = work / "relax"
        ionic.mkdir()
        needed = (*(upf for upf, _, _ in CASES[name][0]), "relax.in")
        for filename in needed:
            (ionic / filename).write_bytes(files[filename])
        response = oracle.run([exe, "-in", "relax.in"], ionic, env=env)
        result["relaxation"] = (pw_relax.original(ionic, response.stdout) if reference
                                else pw_relax.candidate(response.stdout))
        if any((ionic / f).read_bytes() != files[f] for f in needed):
            raise ValueError("changed ionic input")
    return result


def main():
    return pw_reference.compare_programs(
        __file__,
        __doc__,
        tools=("tools/pw_relax.py", "tools/pw_lsda.py", "tools/validate_upf.py"),
        inputs=input_files,
        acceptance=dict(
            absolute=dict(LIMITS, **EXTRA_LIMITS),
            conv_thr=CONV_THR,
            exact=["FFT grids", "npw", "Miller triplets", "SCF steps"],
        ),
        driver="PW/src/pwscf.f90",
        execute=execute,
        compare=compare,
    )


if __name__ == "__main__":
    oracle.cli(main, "PW crystal")
