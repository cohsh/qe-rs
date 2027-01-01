#!/usr/bin/env python3
"""Compare epa frequencies (cm^-1), squared couplings (eV^2) and histograms byte for byte."""

# QE 7.6 PHonon/PH/epa.f90, Copyright (C) 2018 Quantum ESPRESSO group.
# PHonon/PH/elphon.f90 (elphfil_epa), Copyright (C) 2001-2018 Quantum ESPRESSO group.
# Original routine by Georgy Samsonidze. GNU General Public License, version 2 or later.
# Synthetic sequential records and program comparison for qe-rs, 2027-01-01.

import math
from struct import pack

import oracle as harness
import standalone


NBND = 4
KZ = (0.0, 0.5)
FIN = "sample.epa.k"
FOUT = "epa result.dat"


def integers(*values):
    return pack(f"<{len(values)}i", *values)


def reals(*values):
    return pack(f"<{len(values)}d", *values)


def complexes(values):
    return reals(*(part for z in values for part in (z.real, z.imag)))


def q_records(nat, nspin, nsymq, qz):
    """One elphfil_epa block. At Gamma k and k+q share a slot, otherwise they alternate."""
    nmodes = 3 * nat
    modes = range(nmodes)
    gamma = qz == 0
    minus_q = gamma or qz == 0.5
    pairs = [(spin, k) for spin in range(nspin) for k in KZ]
    points = [(spin, k + dq, dq == 0) for spin, k in pairs
              for dq in ((0,) if gamma else (0, qz))]
    nkstot, nksqtot = len(points), len(pairs)
    ikks = [i for i, (_, _, initial) in enumerate(points, 1) if initial]
    ikqs = [i if gamma else i + 1 for i in ikks]
    wk = [2 / nksqtot if initial else 0.0 for _, _, initial in points]
    et = []
    for spin, z, _ in points:
        # Two occupied and two empty bands in Ry. The top at Gamma lies
        # exactly on the shared (lower, upper] boundary of the two grids.
        shift = (2 * min(z, 1 - z) + spin / 4) / 32
        et.extend((-1/16 - shift, -shift, 1/32 + shift, 1/16 + shift))

    # The two-site cell also admits the x <-> y mirror. Each site has
    # symmetric and antisymmetric in-plane patterns and one axial pattern.
    identity = (1, 0, 0, 0, 1, 0, 0, 0, 1)
    mirror = (0, 1, 0, 1, 0, 0, 0, 0, 1)
    s = (identity + mirror)[:9 * nsymq] + (0,) * (9 * (48 - nsymq))
    invs = tuple(range(1, nsymq + 1)) + (0,) * (48 - nsymq)
    irt = [a if i < nsymq else 0 for a in range(1, nat + 1) for i in range(48)]
    c = math.sqrt(0.5)
    axes = (c, c, 0, c, -c, 0, 0, 0, 1) if nat == 2 else identity
    u = [axes[i % 3 + 3 * (j % 3)] if i // 3 == j // 3 else 0 for j in modes for i in modes]
    parity = [1 if nat == 2 and j % 3 == 1 else 0 for j in modes]
    t = [(1, (-1)**odd)[i] if i < nsymq else 0 for odd in parity for i in range(48)]

    # Acoustic and optical eigenvectors of equal-mass sites, stored by column.
    # The transverse doublet crosses the 20 cm^-1 cutoff between 1/4 and 1/2.
    phase = 1j if qz == 0.25 else 1
    mixing = ((1,),) if nat == 1 else ((c, c), (phase * c, -phase * c))
    dyn = [mixing[i // 3][j // 3] if i % 3 == j % 3 else 0 for j in modes for i in modes]
    w2 = ((qz * 0.0005)**2,) * 2 + ((qz * 0.0015)**2,)
    if nat == 2:
        w2 += ((0.001 + qz / 2048)**2,) * 2 + (4.e-6,)

    # A Hermitian band matrix at Gamma, with opposite site displacements.
    # At finite q distinguish initial/final bands, spin slots and complex phases.
    def coupling(ipert, ik, ibnd, jbnd):
        site, axis = divmod(ipert, 3)
        amplitude = (ibnd + jbnd + ik + qz * (1 + ibnd)) * (1 + axis)
        return (-1)**site * complex(amplitude, jbnd - ibnd + qz * (site + 1)) / 32768

    el_ph_mat = (coupling(ipert, ik, ibnd, jbnd)
                 for ipert in modes for ik in range(nksqtot)
                 for ibnd in range(NBND) for jbnd in range(NBND))
    # Keep even the records skipped by epa, including the unused symmetry slots.
    return (
        integers(nsymq, int(minus_q), nmodes, 1, nkstot, nksqtot),
        integers(minus_q, False), integers(*invs), integers(*([1] * nmodes)),
        bytes(8 * 3 * 48 * nat), bytes(8 * 3 * 48), reals(0, 0, 1 if qz == 0.5 else 0),
        complexes(u), complexes(t), complexes([int(minus_q)] * nmodes),
        b"".join((b"B" if odd else b"A").ljust(15) for odd in parity),
        integers(*(1 + odd for odd in parity)), integers(*s), integers(*invs),
        bytes(4 * 3 * 48), bytes(8 * 3 * 48), reals(*s),
        b"identity".ljust(45) + (b"mirror" if nsymq == 2 else b"").ljust(45 * 47),
        bytes(4 * 48), integers(*irt),
        reals(*(v for _, z, _ in points for v in (0, 0, z))),
        reals(*wk), reals(*et), reals(*(v for w in wk for v in (w, w, 0, 0))),
        integers(*(spin + 1 for spin, _, _ in points)), integers(*([32] * nkstot)),
        integers(*ikks), integers(*ikqs),
        complexes(complex(math.cos(a * qz), -math.sin(a * qz)) for a in (0, math.pi / 2)[:nat]),
        reals(*w2), complexes(dyn), complexes(el_ph_mat),
    )


def epa_k(nat, nspin, mesh):
    """Write the 16 header records followed by 32 records per irreducible q point."""
    nsym = 2 if nat == 2 else 1
    nq3 = sum(m for _, m in mesh)
    records = [
        b"".join(field.ljust(32) for field in (b"EPA-Complex", b"01-Jan-2027", b"12:34:56")),
        integers(0, nat, 1, nsym, nsym, nsym, nsym, 128, nspin, NBND, 3 * nat, len(mesh)),
        integers(1, 1, nq3, 1, 1, len(KZ), 0, 0, 0),
        integers(1, 0, 0, 0, 0, 0, 0), reals(6, 432, math.pi / 3, 4, 40, 10),
        *([integers(12, 12, 24)] * 3),
        reals(1, 0, 0, 0, 1, 0, 0, 0, 2), reals(1, 0, 0, 0, 1, 0, 0, 0, 0.5),
        integers(14), integers(*([1] * nat)), reals(*(0, 0, 0, 0, 0, 0.5)[:3 * nat]),
        reals(*(v for z, _ in mesh for v in (0, 0, z))),
        reals(*(m / nq3 for _, m in mesh)),
        integers(*(z == 0 for z, _ in mesh)),
    ]
    for z, _ in mesh:
        records.extend(q_records(nat, nspin, nsym, z))
    return b"".join(map(standalone.framed, records))


def corpus():
    cases = []
    for nat, nspin, mesh in (
        (2, 1, ((0., 1),)),
        (1, 1, ((0., 1), (1/3, 2))),
        (2, 2, ((0., 1), (0.25, 2), (0.5, 1))),
    ):
        data = epa_k(nat, nspin, mesh)
        # ghist stores every accepted pair, even outside the histogram.
        # There is no bounds check against ngmax in the original loop.
        ngmax = len(mesh) * len(KZ) * nspin * NBND**2
        for job, label, valence, conduction in (
            ("bpair", "all", "-0.25 -0.5 1 2 2", "0.25 0.5 1 3 3"),
            ("egrid", "unequal", "-0.25 -0.5 4 0 0", "0.25 0.5 2 0 0"),
            ("egrid", "single", "-0.25 -1.5 1 2 2", "0.25 1.5 1 3 3"),
            # Both 0 and nbnd+1 make epa restore the full range.
            ("ghist", "wide", "-0.25 -1.5 1 0 0", "0.25 1.5 1 5 5"),
            ("ghist", "empty-conduction", "-0.25 -0.5 1 2 2", "0.25 0.5 1 4 4"),
        ):
            stdin = f"{FIN}\n{FOUT}\n{job}\n{valence}\n{conduction}\n0.002 12 {ngmax}\n"
            name = f"{job}-{label}-q{len(mesh)}-spin{nspin}"
            cases.append((name, standalone.Session(stdin.encode("ascii"), ((FIN, data),), outputs=(FOUT,))))
    # An unknown job must STOP 1 before opening the absent input or creating fout.
    invalid = f"{FIN}\n{FOUT}\nEGRID\n-0.25 -0.5 1 0 0\n0.25 0.5 1 0 0\n0.002 12 1\n"
    cases.append(("wrong-job", standalone.Session(invalid.encode("ascii"), exit_code=1)))
    return cases


def main():
    rust_sources = ("src/ph/epa.rs", "src/fortran/unformatted.rs", "src/upf/read_ps.rs",
                    "src/constants.rs", "src/precision.rs", "src/pw/gk_sort.rs",
                    "src/pw/nonlocal.rs", "src/pw/geometry.rs", "src/ph/geometry.rs",
                    "src/ph/symmetry.rs", "src/ph/dynamics.rs")
    scope = ("Serial epa with synthetic elphfil_epa records, one and two spins, one and two sites, "
             "bpair, egrid, ghist and invalid job STOP 1. Exact exits, both streams and all file bytes.")
    return standalone.check(__doc__, __file__, ("PHonon/PH/epa.f90",), rust_sources,
                            corpus(), scope, linked=True)


if __name__ == "__main__":
    harness.cli(main, "Electron-phonon averaging")
