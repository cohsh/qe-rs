"""Adapt the shared PW crystal comparison to the collinear runs."""

import math

import oracle


LIMITS = dict(rho_spin=5.0e-8, magnetization=2.0e-6)
# Collinear inputs with their number of k points in each spin channel.
CASES = {"al-lsda": 8, "al-lsda-pbe": 8, "ni-lsda": 2, "ni-lsda-pbe": 2, "ni2-lsda-pbe": 2,
         "as-lsda": 1, "as-lsda-pbe": 1}


def lsda_input(text):
    """Request a spin-dependent initial potential and a common Fermi energy."""
    if text.count(b"&SYSTEM") != 1:
        raise ValueError("unexpected LSDA template")
    return text.replace(b"&SYSTEM", b"&SYSTEM\n  nspin=2, starting_magnetization(1)=0.3,")


def original(root, row, band_blocks):
    """Expand the two spin blocks at each XML k point into QE internal order."""
    bs = root.find("band_structure")
    up = int(bs.findtext("nbnd_up"))
    down = int(bs.findtext("nbnd_dw"))
    mag = root.find("magnetization")
    if up != down or up <= 0 or mag.findtext("lsda") != "true":
        raise ValueError("expected two collinear spin channels")
    combined = band_blocks(root, True, up + down)
    row["bands"] = [
        (n, point, weight, eig[i : i + up], wg[i : i + up])
        for i in (0, up)
        for n, point, weight, eig, wg in combined
    ]
    row["rho"], row["rho_spin"] = row["rho"]
    row["magnetization"] = (float(mag.findtext("total")), float(mag.findtext("absolute")))
    return row


def candidate(output, parse_candidate):
    """Keep the existing scalar SCF checks and parse the second density once."""
    common = []
    rho_spin = {}
    mag = None
    for line in output.splitlines():
        key, *values = line.split()
        if key == "magnetization" and len(values) == 2 and mag is None:
            mag = tuple(map(float, values))
        elif key == "rho_spin" and len(values) == 5:
            g = tuple(map(int, values[:3]))
            if g in rho_spin:
                raise ValueError("duplicate magnetic Miller triplet")
            rho_spin[g] = tuple(map(float, values[3:]))
        else:
            common.append(line)
    if mag is None or (0, 0, 0) not in rho_spin:
        raise ValueError("missing collinear spin observables")
    return dict(parse_candidate("\n".join(common)), rho_spin=rho_spin, magnetization=mag)


def compare(ref, got, check):
    for row in (ref, got):
        if not oracle.core.case_coverage(row["rho"], row["rho_spin"])["complete"]:
            raise ValueError("incomplete magnetization density")
        if len(row["bands"]) % 2:
            raise ValueError("inconsistent spin populations")
        nks = len(row["bands"]) // 2
        for a, b in zip(row["bands"][:nks], row["bands"][nks:], strict=True):
            if a[:3] != b[:3]:
                raise ValueError("different k grids between spin channels")
    for g, z in ref["rho_spin"].items():
        for a, b in zip(z, got["rho_spin"][g], strict=True):
            check("rho_spin", a, b)
    for a, b in zip(ref["magnetization"], got["magnetization"], strict=True):
        check("magnetization", a, b)
    return dict(nks=nks, moments=[list(row["magnetization"]) for row in (ref, got)])


def coverage(result):
    spin = result.get("spin")
    if not isinstance(spin, dict) or not isinstance(spin.get("moments"), list):
        return False
    moments = spin["moments"]
    counts = result["measurements"]
    return (
        len(moments) == 2
        and all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(v) is float and math.isfinite(v) for v in pair)
            for pair in moments
        )
        and spin.get("nks") == CASES[result["case"]]
        and len(result["npw"]) == 2 * spin["nks"]
        and counts.get("magnetization") == 2
        and counts.get("rho_spin") == 2 * result["ngm"]
    )
