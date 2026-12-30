"""Compare all evaluations in a fresh, fixed-cell Si BFGS trajectory."""

import math
import re
from xml.etree import ElementTree


# Energy and force carry the same absolute limits as the independent
# crystal check. Allow a displacement error of two microbohr per coordinate.
LIMITS = dict(relax_position=2.0e-6, relax_force=2.0e-6, relax_energy=2.0e-9)
NAT = 2


def relax_input(si_bytes):
    """Displace one atom in the same nonmagnetic two-site Si primitive cell."""
    for old, new in (
        (b"calculation='scf'", b"calculation='relax'"),
        (b"ATOMIC_SPECIES", b"&IONS\n  ion_dynamics='bfgs'\n/\nATOMIC_SPECIES"),
        (b"Si 0.25 0.25 0.25", b"Si 0.24 0.25 0.25"),
    ):
        if si_bytes.count(old) != 1:
            raise ValueError("unexpected Si relaxation template")
        si_bytes = si_bytes.replace(old, new)
    return si_bytes


def original(work, output):
    """Read the evaluation before each move_ions call, including rejected steps."""
    match = re.search(r"bfgs converged in\s+(\d+) scf cycles and\s+(\d+) bfgs steps", output)
    if "JOB DONE." not in output or not match or int(match[2]) < 1:
        raise ValueError("missing BFGS convergence after an ionic update")
    root = ElementTree.parse(work / "crystal.save/data-file-schema.xml")
    if root.findtext("output/convergence_info/opt_conv/convergence_achieved") != "true":
        raise ValueError("unconverged PWscf geometry")
    rows = []
    # The serial schema stores successive step records in document order.
    for index, step in enumerate(root.findall("step"), 1):
        atoms = step.findall("atomic_structure/atomic_positions/atom")
        if (
            int(step.attrib.get("n_step", index)) != index
            or step.findtext("scf_conv/convergence_achieved") != "true"
            or len(atoms) != NAT
            or [int(a.attrib["index"]) for a in atoms] != list(range(1, NAT + 1))
        ):
            raise ValueError("incomplete PWscf relaxation step")
        rows.append(
            dict(
                nscf=int(step.findtext("scf_conv/n_scf_steps")),
                etot=2.0 * float(step.findtext("total_energy/etot")),
                position=[float(x) for a in atoms for x in a.text.split()],
                force=[2.0 * float(x) for x in step.findtext("forces").split()],
            )
        )
    if len(rows) != int(match[1]):
        raise ValueError("missing PWscf ionic evaluation")
    return rows


def candidate(output):
    rows = []
    for line in output.splitlines():
        key, *values = line.split()
        if key == "ionic" and len(values) == 3 and int(values[0]) == len(rows) + 1:
            rows.append(dict(nscf=int(values[1]), etot=float(values[2]), position=[], force=[]))
        elif key == "atom" and len(values) == 7 and rows:
            if int(values[0]) != 1 + len(rows[-1]["position"]) // 3:
                raise ValueError("out-of-order atom in BFGS trajectory")
            rows[-1]["position"].extend(map(float, values[1:4]))
            rows[-1]["force"].extend(map(float, values[4:7]))
        else:
            raise ValueError("unexpected ionic output")
    return rows


def compare(ref, got, check):
    if len(ref) < 2:
        raise ValueError("relaxation did not move the ions")
    for a, b in zip(ref, got, strict=True):
        if a["nscf"] < 1 or a["nscf"] != b["nscf"]:
            raise ValueError("different electronic stopping iterations during relaxation")
        check("relax_energy", a["etot"], b["etot"])
        for field in ("position", "force"):
            if len(a[field]) != 3 * NAT:
                raise ValueError("incomplete ionic vector")
            for x, y in zip(a[field], b[field], strict=True):
                check("relax_" + field, x, y)
    return dict(step_counts=[s["nscf"] for s in ref], nat=NAT, etot=[ref[-1]["etot"], got[-1]["etot"]])


def coverage(relaxation, measurements):
    if not isinstance(relaxation, dict) or relaxation.get("nat") != NAT:
        return False
    steps = relaxation.get("step_counts")
    energies = relaxation.get("etot")
    return (
        isinstance(steps, list)
        and len(steps) >= 2
        and all(type(n) is int and n > 0 for n in steps)
        and isinstance(energies, list)
        and len(energies) == 2
        and all(type(e) is float and math.isfinite(e) for e in energies)
        and measurements.get("relax_energy") == len(steps)
        and measurements.get("relax_position") == measurements.get("relax_force") == 3 * NAT * len(steps)
    )
