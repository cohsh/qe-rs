"""Compare pinned serial command-line programs with the same inputs and fresh directories."""
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
import struct
import tempfile

import oracle as harness
from validate_smearing import POOL_SOURCES


DIAGNOSTICS = (*POOL_SOURCES, "UtilXlib/error_handler.f90")
COMMON = ("src/bin/driver/mod.rs", "src/diagnostics.rs", "src/fortran/mod.rs",
          "src/fortran/chars.rs", "src/fortran/stream.rs", "src/fortran/format.rs",
          "src/fortran/formatted_read.rs", "src/fortran/formatted_write.rs",
          "src/fortran/list_read.rs")
FLAGS = ("-cpp", "-std=legacy", "-ffree-line-length-none", "-fcheck=bounds",
         *harness.FP_FLAGS, *harness.SECTION_FLAGS)


def framed(data):
    """One little-endian sequential record with matching four-byte markers."""
    size = struct.pack("<i", len(data))
    return size + data + size


@dataclass(frozen=True)
class Session:
    stdin: bytes = b""
    files: tuple = ()
    args: tuple = ()
    exit_code: int = 0
    outputs: tuple = ()

    def fields(self):
        yield self.stdin
        yield str(self.exit_code).encode("ascii")
        yield str(len(self.args)).encode("ascii")
        for arg in self.args:
            yield arg.encode("ascii")
        for name, data in self.files:
            yield name.encode("ascii")
            yield data


def observe(executable, root, env, name, session):
    with tempfile.TemporaryDirectory(dir=root, prefix="cli-") as work:
        folder = Path(work)
        for filename, data in session.files:
            (folder / filename).write_bytes(data)
        process = harness.run([executable, *session.args], folder, session.stdin,
                              env=env, check=False, text=False)
        if process.returncode != session.exit_code:
            raise RuntimeError(f"unexpected exit {process.returncode} in {name}: {process.stderr[:120]!r}")
        files = {entry.name: entry.read_bytes() for entry in folder.iterdir()}
        for filename, data in session.files:
            if files.pop(filename, None) != data:
                raise RuntimeError(f"changed input file in {name}")
        def channels(outputs):
            return ["stdout", "stderr", *("file/" + f for f in outputs)]

        if not harness.core.case_coverage(channels(session.outputs), channels(files))["complete"]:
            raise RuntimeError(f"unexpected output file set in {name}")
        if not (process.stdout or process.stderr or any(files.values())):
            raise RuntimeError(f"empty program observations in {name}")
        return process.stdout, process.stderr, files


def compare(cases, expected, actual, *, record_outputs=False):
    examples = []
    digests = {}
    file_count = rows = 0
    for case, (out, err, files), (got, diag, written) in zip(cases, expected, actual, strict=True):
        file_count += len(files)
        rows += sum(len(data.splitlines()) for data in files.values())
        if record_outputs:
            digests[case[0]] = {name: harness.sha(data) for name, data in written.items()}
        differences = []
        channels = [("stdout", out, got), ("stderr", err, diag)]
        channels.extend(("file/" + key, files[key], written[key]) for key in files if key in written)
        for stream, left, right in channels:
            if left != right:
                offset = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                              min(len(left), len(right)))
                differences.append(dict(stream=stream, byte=offset, line=1+left.count(b"\n", 0, offset),
                                        fortran=left[offset:offset+12].hex(), rust=right[offset:offset+12].hex()))
        if files != written:
            differences.append(dict(stream="files", fortran={k: harness.sha(v) for k, v in files.items()},
                                    rust={k: harness.sha(v) for k, v in written.items()}))
        if differences:
            examples.append(dict(case=case[0], differences=differences))
    result = dict(cases=len(cases), failed_cases=len(examples), output_files=file_count,
                  output_rows=rows, failure_examples=examples)
    if record_outputs:
        result["output_sha256"] = digests
    return result


def check(doc, validator, sources, rust, cases, scope, *, session=lambda case: case[1],
          contract=None, flags=FLAGS, helpers=(), old_digest=False, linked=False):
    args, source, compiler, env = harness.prepare(harness.comparison_parser(doc), serial=True, c_locale=True)
    name = harness.probe_name(validator)
    report = harness.metadata(compiler, env, validator, (*COMMON, f"src/bin/{name}.rs", *rust))
    report["comparison_tools_sha256"].update(harness.source_hashes(
        ("tools/standalone.py", "tools/validate_smearing.py", *helpers)))
    names = [case[0] for case in cases]
    if not names or len(set(names)) != len(names):
        raise ValueError("expected distinct named program sessions")
    batch = list(zip(names, map(session, cases), strict=True))
    digest = sha256()
    for case, (label, item) in zip(cases, batch, strict=True):
        for value in (label.encode("ascii"), *(case[1:] if old_digest else item.fields())):
            digest.update(len(value).to_bytes(8, "little"))
            digest.update(value)
    with tempfile.TemporaryDirectory(prefix=f"qe-rs-{name}-") as temporary:
        root = Path(temporary)
        units = harness.stage_sources(source, root, sources, report)
        report.update(cases=len(cases), comparisons=[], case_names=names, corpus_sha256=digest.hexdigest(),
                      oracle_driver_sha256=report["source_sha256"][sources[-1]],
                      acceptance="Identical standard streams, expected exits, output filenames and complete file bytes",
                      scope=scope)
        if linked:
            import pw_reference
            target = harness.UTILITIES[name]
            if sources != (pw_reference.TARGETS[target],) or flags != FLAGS:
                raise ValueError("expected the registered program and prepared reference flags")
            report["comparison_tools_sha256"].update(harness.source_hashes(
                ("tools/pw_reference.py", "tools/port_status.py")))

            def prepare(opt):
                pw, build = pw_reference.prepared(source, root, env, opt, utilities=(name,))
                if build["compiler"] != report["fortran_compiler"]:
                    raise ValueError("different compiler for the prepared utility")
                return pw.with_name(target), build

            compiled = pw_reference.reference_pair(report, prepare)
        else:
            compiled = harness.compile_oracles(compiler, root, units, env, flags)

        def run_all(executable):
            return harness.map_cases(lambda pair: observe(executable, root, env, *pair), batch, env)

        expected = {opt: run_all(executable) for opt, (executable, _) in compiled.items()}
        for profile in args.profiles:
            executable = harness.build_rust(harness.PROJECT, profile, name, env)
            harness.compare_profile(report, profile, compiled, cases, expected, run_all(executable),
                                    contract or partial(compare, record_outputs=linked))
    return harness.finish(args, report)
