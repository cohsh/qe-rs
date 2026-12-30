"""Plan changes within the serial occupation routines. Never select a full regression suite here."""

import argparse
import json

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
    "ph_dos_ef": ("src/ph.rs", ("dos_ef",), ("epw",), ("smearing",)),
}


def occupation_project():
    _, mapped, _, _ = port_status.read_map(oracle.PROJECT)
    sources, groups = {}, []
    for name, (output, routines, depends, checks) in GROUPS.items():
        inputs, found = [], []
        for path, entry in mapped.items():
            if output not in entry["rust_paths"]:
                continue
            selected = [r for r in entry["translated_routines"] if r in routines]
            if selected:
                found.extend(selected)
                inputs.append(path)
                sources[path] = entry["source_blob"]
        if not core.case_coverage(routines, found)["complete"]:
            raise ValueError(f"missing or ambiguous occupation mapping for {output}")
        if not set(checks).issubset(oracle.PROBES):
            raise ValueError(f"unregistered comparison for {name}")
        # Only plan work. These labels cannot identify a measured configuration or verdict.
        groups.append(dict(id=name, inputs=inputs, outputs=oracle.source_hashes([output]),
                           depends=depends, required=checks, configuration="serial-planning-only",
                           policy="no-verification"))
    return dict(sources=sources, groups=groups, rules={})


def plan(changed=None):
    project = occupation_project()
    selection = None if changed is None else {"paths": list(dict.fromkeys(changed))}
    result = core.plan(project, changed=selection)
    groups = {name: {key: row[key] for key in ("depends", "sources", "outputs", "required")}
              for name, row in result["groups"].items()}
    return dict(planning_only=True,
                scope="Serial occupations only. PHonon covers dos_ef only. Excludes d2mxc, MPI, "
                      "other callers and full programs. Never use for full regression selection.",
                waves=result["waves"], groups=groups,
                suggested_cases=sorted({case for group in groups.values() for case in group["required"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changed", action="append", metavar="PATH",
                        help="QE source or Rust path, repeat for multiple changes. Omit for all occupation groups.")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(plan(args.changed), indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
