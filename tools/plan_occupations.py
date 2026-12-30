"""Plan focused checks for serial occupations and the local PW Hamiltonian."""

import argparse
import json
from collections import defaultdict

import oracle
import port_status
from port2rust_pin import core


# Rust owner, mapped declarations in scope, direct prerequisites, focused checks.
# A change to gweights.rs can affect both the fixed-energy and solver paths.
GROUPS = {
    "smearing": ("src/smearing.rs", ("wgauss", "w0gauss", "w1gauss", "w2gauss"),
                 (), ("smearing", "fermi")),
    "sumkg": ("src/pw/sumkg.rs", ("sumkg", "sumkg1", "sumkg2"), ("smearing",), ("fermi",)),
    # This Rust owner uses BandGrid and selected_spin from sumkg.rs.
    "iweights": ("src/pw/iweights.rs", ("iweights", "iweights_only", "weights", "weights_only"),
                 ("sumkg",), ("iweights",)),
    "efermig": ("src/pw/efermig.rs", ("efermig",), ("sumkg",), ("fermi",)),
    "gweights": ("src/pw/gweights.rs", ("gweights", "gweights_mix", "gweights_only"),
                 ("efermig", "sumkg", "smearing"), ("smearing", "fermi")),
    "epw": ("src/epw/utilities.rs", ("fermi_dirac", "dos_ef_seq"), ("smearing",), ("smearing",)),
    "ph_dos_ef": ("src/ph/mod.rs", ("dos_ef",), ("epw",), ("smearing",)),
}


# The reciprocal-vector and FFT descriptor code call each other. A change
# in either direction requires rebuilding the entire group.
ACTION = {
    "sort": ("src/sort.rs", ("hpsort_eps",), (), ("sort", "rgen")),
    "geometry": ("src/pw/geometry.rs", ("kpoint_grid", "cryst_to_cart"), (), ("pw_geometry",)),
    "fft_support": ("src/pw/fft_support.rs", ("good_fft_dimension", "allowed", "good_fft_order"),
                    (), ("pw_action",)),
    "reciprocal": (("src/pw/fft_types.rs", "src/pw/recvec_subs.rs", "src/pw/fft_ggen.rs"),
                   ("realspace_grid_init", "fft_stick_index", "ggen", "fft_set_nl"),
                   ("fft_support", "sort"), ("pw_action",)),
    "basis": ("src/pw/gk_sort.rs", ("gk_sort", "n_plane_waves"), ("sort",), ("pw_action",)),
    "index": ("src/pw/klist.rs", ("init_igk",), ("basis",), ("pw_action",)),
    "kinetic": ("src/pw/kinetic.rs", ("g2_kin",), ("basis",), ("pw_action",)),
    "wave": (("src/pw/fft_wave.rs", "src/pw/fft_helper_subroutines.rs", "src/pw/fft_scalar_FFTW.rs"),
             ("cfft3ds", "invfft_y", "fwfft_y", "fftx_c2psi_k",
                                    "fftx_psi2c_k", "wave_r2g", "wave_g2r"),
             ("reciprocal",), ("pw_action",)),
    "hamiltonian": ("src/pw/hamiltonian.rs", ("vloc_psi_k_acc", "h_psi_", "h_psi"),
                    ("geometry", "index", "kinetic", "wave"), ("pw_action",)),
}
SCOPES = {"occupations": GROUPS, "pw-action": ACTION}


def project_for(scope, mapped):
    # Index the distributed map once. Each output group names the exact
    # subset of procedures in scope, including files with several owners.
    by_rust = defaultdict(list)
    for path, entry in mapped.items():
        for rust in entry["rust_paths"]:
            by_rust[rust].append(path)
    sources, groups = {}, []
    for name, (output, routines, depends, checks) in SCOPES[scope].items():
        owners = (output,) if isinstance(output, str) else output
        paths = dict.fromkeys(path for owner in owners for path in by_rust[owner])
        inputs, found = [], []
        for path in paths:
            entry = mapped[path]
            selected = [r for r in entry["translated_routines"] if r in routines]
            if selected:
                found.extend(selected)
                inputs.append(path)
                sources[path] = entry["source_blob"]
        if not core.case_coverage(routines, found)["complete"]:
            raise ValueError(f"missing or ambiguous {scope} mapping for {output}")
        if not set(checks).issubset(oracle.PROBES):
            raise ValueError(f"unregistered comparison for {name}")
        groups.append(dict(id=name, inputs=inputs, outputs=oracle.source_hashes(owners),
                           depends=depends, required=checks, configuration="serial-planning-only",
                           policy="no-verification"))
    return dict(sources=sources, groups=groups, rules={})


def plan(changed=None, *, scope="occupations", mapped=None):
    if mapped is None:
        mapped = port_status.read_map(oracle.PROJECT)[1]
    project = project_for(scope, mapped)
    selection = None if changed is None else {"paths": list(dict.fromkeys(changed))}
    result = core.plan(project, changed=selection)
    groups = {name: {key: row[key] for key in ("depends", "sources", "outputs", "required")}
              for name, row in result["groups"].items()}
    return dict(planning_only=True,
                scope=scope, source_paths=list(dict.fromkeys(path for item in groups.values()
                                                             for path in item["sources"])),
                limits="Selected serial callers only. Use the full suite for changes outside this graph.",
                waves=result["waves"], groups=groups,
                suggested_cases=sorted({case for group in groups.values() for case in group["required"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=SCOPES, default="occupations")
    parser.add_argument("--changed", action="append", metavar="PATH",
                        help="QE source or Rust path, repeat for multiple changes. Omit for the whole scope.")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(plan(args.changed, scope=args.scope), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
