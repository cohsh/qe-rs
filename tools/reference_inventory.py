#!/usr/bin/env python3
"""Inventory the pinned QE Git objects, never the reference working-tree files.

Usage (from any directory):
    python3 tools/reference_inventory.py --write
    python3 tools/reference_inventory.py --check [--reference /path/to/q-e-7.6]

Physical lines include blank lines and comments; they are not a porting metric.
Only Python 3.10+'s standard library and the Git command-line program are required.
"""

from __future__ import annotations

import argparse
import collections
import configparser
from contextlib import ExitStack, contextmanager
from functools import cache
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import unicodedata


PROJECT = Path(__file__).resolve().parents[1]
COMMIT = "9f93ddec427d2b9a45bb72d828c6d324f62fcabd"
TAG = "qe-7.6"
URL = "https://gitlab.com/QEF/q-e.git"
SUBMODULE_COUNT = 8
SOURCE_CATEGORIES = {"source", "source_header", "source_template", "build_script"}
LANGUAGES = {
    ".f": "Fortran", ".for": "Fortran", ".ftn": "Fortran",
    ".f77": "Fortran", ".f90": "Fortran", ".f95": "Fortran",
    ".f03": "Fortran", ".f08": "Fortran", ".fpp": "Fortran",
    ".c": "C", ".h": "C/C++ header", ".cpp": "C++", ".cc": "C++",
    ".cxx": "C++", ".c++": "C++", ".hpp": "C++", ".hh": "C++",
    ".hxx": "C++", ".cu": "CUDA", ".cuh": "CUDA", ".cl": "OpenCL",
    ".clh": "OpenCL", ".py": "Python", ".pyw": "Python",
    ".sh": "Shell", ".bash": "Shell", ".zsh": "Shell", ".csh": "C shell",
    ".tcsh": "C shell", ".ksh": "Shell", ".pl": "Perl", ".pm": "Perl",
    ".tcl": "Tcl", ".itcl": "Tcl", ".el": "Emacs Lisp", ".awk": "AWK",
    ".sed": "sed", ".rb": "Ruby", ".js": "JavaScript", ".rs": "Rust",
    ".m": "MATLAB/Objective-C (unresolved)", ".jl": "Julia", ".lua": "Lua",
    ".gnu": "Gnuplot", ".gp": "Gnuplot", ".gpi": "Gnuplot",
    ".s": "Assembly", ".asm": "Assembly", ".xsl": "XSLT", ".xslt": "XSLT",
    ".css": "CSS", ".fypp": "Fortran/Fypp", ".jf90": "Fortran/Jinja",
}
HEADER_EXTENSIONS = {".h", ".hpp", ".hh", ".hxx", ".cuh", ".clh", ".inc", ".fh"}
TEMPLATE_SUFFIXES = {".in", ".tmpl", ".template", ".fix", ".bak", ".old", ".orig"}
DOCUMENT_EXTENSIONS = {".md", ".rst", ".tex", ".html", ".htm", ".dox", ".man", ".txt"}
ASSET_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".eps", ".ps", ".fig", ".ico"}
DATA_EXTENSIONS = {
    ".dat", ".xml", ".xsd", ".dtd", ".upf", ".vdb", ".psp", ".psp8",
    ".out", ".in", ".inp", ".pwi", ".pwo", ".win", ".wout", ".amn", ".mmn",
    ".eig", ".nnkp", ".nscf", ".scf", ".bands", ".dos", ".pdos", ".cube",
    ".xsf", ".xyz", ".cif", ".pdb", ".freq", ".fc", ".dyn", ".mat",
    ".p2wi", ".pw2wan", ".spn", ".csv", ".json", ".yaml", ".yml",
    ".toml", ".ini", ".cfg", ".conf", ".def", ".xsl", ".xslt",
}
EXTERNAL_DEPENDENCIES = (
    ("MPI", "QE_ENABLE_MPI"), ("OpenMP", "QE_ENABLE_OPENMP"),
    ("BLAS provider", "LAPACK discovery / vendor selection"),
    ("LAPACK provider (when external)", "QE_LAPACK_INTERNAL=OFF"),
    ("FFTW / vendor FFT provider", "QE_FFTW_VENDOR"),
    ("ScaLAPACK", "QE_ENABLE_SCALAPACK"), ("ELPA", "QE_ENABLE_ELPA"),
    ("Libxc", "QE_ENABLE_LIBXC"), ("HDF5", "QE_ENABLE_HDF5"),
    ("CUDA toolkit / libraries", "QE_GPU"), ("ROCm / HIP libraries", "QE_GPU"),
    ("oneAPI / GPU offload toolchain", "QE_GPU"),
    ("Environ", "QE_ENABLE_ENVIRON"),
    ("Additional QE plugins", "QE_ENABLE_PLUGINS"),
    ("Externally selected replacements for vendored libraries", "*_ROOT options"),
)


def git(repo: Path, *args: str) -> bytes:
    result = subprocess.run(["git", "--no-replace-objects", "-C", str(repo), *args], capture_output=True)
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def relative_path(path: str) -> PurePosixPath:
    relative = PurePosixPath(path)
    if not relative.parts or relative.is_absolute() or ".." in relative.parts or str(relative) != path:
        raise ValueError(f"Invalid upstream path: {path}")
    return relative


@cache
def pinned_commits() -> dict[str, str]:
    """Read the QE and submodule revisions from the distributed lock."""
    lock = json.loads((PROJECT / "reference/upstream-lock.json").read_bytes())
    if lock["commit"] != COMMIT or len(lock["submodules"]) != SUBMODULE_COUNT:
        raise ValueError("Unexpected QE revision or submodule count")
    commits = {".": COMMIT}
    for pin in lock["submodules"]:
        prefix = str(relative_path(pin["path"]))
        if prefix in commits or not re.fullmatch("[0-9a-f]{40}", pin["commit"]):
            raise ValueError(f"Invalid submodule pin for {prefix}")
        commits[prefix] = pin["commit"]
    return commits


@cache
def repository_commit(source: Path, prefix: str) -> str:
    commit = pinned_commits()[prefix]
    if prefix != "." and git(source, "rev-parse", f"{COMMIT}:{prefix}").strip() != commit.encode():
        raise ValueError(f"Pinned QE gitlink mismatch for {prefix}")
    return commit


def pinned_repositories(source: Path) -> dict[str, Path]:
    """Require each working checkout to start at its own pinned repository root."""
    source = source.resolve()
    repositories = {}
    for prefix in pinned_commits():
        repo = source / prefix
        if repo.resolve() != repo or git(repo, "rev-parse", "--show-toplevel").rstrip(b"\n") != bytes(repo):
            raise ValueError(f"Unexpected checkout root for {prefix}")
        expected = repository_commit(source, prefix)
        if git(repo, "rev-parse", "HEAD").strip() != expected.encode():
            raise ValueError(f"Wrong checkout revision for {prefix}")
        repositories[prefix] = repo
    return repositories


@cache
def inventory() -> dict[str, dict]:
    index = json.loads((PROJECT / "reference/inventory.json").read_bytes())
    if index["upstream_commit"] != COMMIT:
        raise ValueError("Unexpected inventory revision")
    return {item["path"]: item for item in index["artifacts"] if item["object_type"] == "blob"}


@contextmanager
def pinned_blobs(source: Path, *, repositories=None):
    """Resolve each pinned commit:path and stream its blob through one reader per repository."""
    with ExitStack() as stack:
        readers = {}

        def read(name: str, *, expected=None) -> bytes:
            entry = inventory().get(name)
            if entry is None:
                raise ValueError(f"Missing source object for {name}")
            prefix = entry["repository"]
            path = relative_path(name).relative_to(prefix)
            commit = repository_commit(source, prefix)
            repo = (repositories or {}).get(prefix, source / prefix)
            oid = entry["oid"]
            if expected is not None and oid != expected:
                raise ValueError(f"Pinned blob mismatch for {name}")
            if repo not in readers:
                readers[repo] = stack.enter_context(BlobReader(repo))
            return readers[repo].read(oid, query=f"{commit}:{path}")

        yield read


def pinned_blob(source: Path, name: str, *, repositories=None, expected=None) -> bytes:
    """Read one pinned object without depending on checkout state or file contents."""
    with pinned_blobs(source, repositories=repositories) as read:
        return read(name, expected=expected)


class BlobReader:
    """Stream objects individually so large reference data does not accumulate."""

    def __init__(self, repo: Path):
        self.process = subprocess.Popen(
            ["git", "--no-replace-objects", "-C", str(repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )

    def __enter__(self):
        self.process.__enter__()
        return self

    def __exit__(self, kind, value, traceback):
        # Close the output pipe before waiting, even if a rejected header left
        # a large unread blob. Preserve the original exception on early exit.
        self.process.__exit__(kind, value, traceback)
        if kind is None and self.process.returncode:
            raise RuntimeError("git cat-file --batch failed")

    def read(self, oid: str, *, query=None) -> bytes:
        assert self.process.stdin is not None and self.process.stdout is not None
        request = oid if query is None else query
        if any(char in request for char in "\0\r\n"):
            raise ValueError("Invalid Git batch request")
        self.process.stdin.write(request.encode("utf-8", "surrogateescape") + b"\n")
        self.process.stdin.flush()
        header = self.process.stdout.readline().split()
        if len(header) != 3 or header[1] != b"blob" or not header[2].isdigit():
            raise RuntimeError(f"Expected Git blob {oid}, got {header!r}")
        if header[0] != oid.encode("ascii"):
            raise ValueError(f"Pinned blob mismatch for {request}")
        size = int(header[2])
        content = self.process.stdout.read(size)
        if len(content) != size or self.process.stdout.read(1) != b"\n":
            raise RuntimeError(f"Truncated Git blob {oid}")
        return content


def tree(repo: Path, commit: str) -> list[dict]:
    entries = []
    for record in git(repo, "ls-tree", "-r", "-l", "-z", commit).split(b"\0"):
        if not record:
            continue
        metadata, path = record.split(b"\t", 1)
        mode, kind, oid, size = metadata.decode("ascii").split()
        entries.append({
            "path": path.decode("utf-8", "surrogateescape"), "mode": mode,
            "object_type": kind, "oid": oid, "size": None if size == "-" else int(size),
        })
    return entries


def submodules(repo: Path, commit: str, entries: list[dict]) -> list[dict]:
    links = {e["path"]: e["oid"] for e in entries if e["mode"] == "160000"}
    if not links:
        return []
    modules_entry = next((e for e in entries if e["path"] == ".gitmodules"), None)
    if modules_entry is None:
        raise RuntimeError(f"Gitlinks without .gitmodules at {commit}")
    parser = configparser.ConfigParser(interpolation=None, strict=True)
    parser.read_string(git(repo, "cat-file", "blob", modules_entry["oid"]).decode("utf-8"))
    records = []
    for section in parser.sections():
        path = parser.get(section, "path")
        if path not in links:
            raise RuntimeError(f"Submodule {path} has no pinned gitlink")
        relative_path(path)
        records.append({"path": path, "url": parser.get(section, "url"), "commit": links.pop(path)})
    if links:
        raise RuntimeError(f"Gitlinks missing from .gitmodules: {sorted(links)}")
    return sorted(records, key=lambda x: x["path"])


def detect_language(content: bytes, *, fortran: bool = True) -> str | None:
    head = content[:8192].decode("utf-8", "replace")
    first = head.split("\n", 1)[0].lower()
    if first.startswith("#!"):
        for pattern, language in (("python", "Python"), ("perl", "Perl"), ("tcl", "Tcl"),
                                  ("ruby", "Ruby"), ("awk", "AWK"), ("csh", "C shell"),
                                  ("sh", "Shell")):
            if pattern in first:
                return language
    if fortran and re.search(r"(?im)^\s*(?:module\s+(?!procedure\b)\w+|subroutine\s+\w+\s*(?:\([^\n]*\))?|program\s+\w+|use\s+\w+(?:\s*,\s*only\s*:[^\n]*)?|implicit\s+none)\s*(?:![^\n]*)?$", head):
        return "Fortran"
    return None


def classify(path: str, mode: str, content: bytes) -> tuple[str, str | None]:
    if mode == "160000":
        return "submodule", None
    if mode == "120000":
        return "symlink", None
    name = PurePosixPath(path).name
    lower = name.lower()
    suffix = PurePosixPath(lower).suffix
    if lower.startswith(("license", "licence", "copying", "copyright")):
        return "license", None
    if (lower == "cmakelists.txt" or suffix == ".cmake"):
        return "build_script", "CMake"
    if (lower.startswith(("makefile", "gnumakefile", "make.inc", "make.libs"))
            or suffix in {".mk", ".make"} or lower.startswith("arch.make")):
        return "build_script", "Make"
    if suffix == ".m4" or lower in {"configure.ac", "configure.in", "aclocal.m4"}:
        return "build_script", "Autoconf/M4"
    base = PurePosixPath(lower)
    template = False
    while base.suffix in TEMPLATE_SUFFIXES:
        base = base.with_suffix("")
        template = True
    source_ext = base.suffix
    # A capital .C conventionally denotes C++, unlike a capital .F (Fortran).
    if PurePosixPath(name).suffix == ".C":
        return "source", "C++"
    if base.name == "cmakelists.txt" or source_ext == ".cmake":
        return "build_script", "CMake"
    if source_ext == ".am":
        return "build_script", "Automake"
    language = LANGUAGES.get(source_ext)
    if language:
        return ("source_template" if template or source_ext in {".jf90", ".fypp"} else
                "source_header" if source_ext in HEADER_EXTENSIONS else "source"), language
    if source_ext in {".inc", ".fh"}:
        language = detect_language(content) or "Unknown include language"
        return "source_template" if template else "source_header", language
    if suffix == ".tmpl":
        return "source_template", detect_language(content) or "Unknown template language"
    if suffix == ".def" and re.search(rb"(?m)^\s*input_description\b", content[:8192]):
        return "source_template", "Tcl input-description DSL"
    if lower.endswith((".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tar", ".zip")):
        return "archive_requires_review", None
    if suffix in {".gz", ".bz2", ".xz"}:
        return "compressed_data_requires_review", None
    if lower.startswith(("readme", "changelog", "changes", "authors", "todo", "news")):
        return "documentation", None
    if suffix in ASSET_EXTENSIONS:
        return "asset", None
    if suffix in DOCUMENT_EXTENSIONS:
        return "documentation", None
    language = detect_language(content, fortran=False)
    if language:
        return "source", language
    if suffix in DATA_EXTENSIONS or "benchmark.out." in lower or re.search(r"\.out(?:_|-|\.)", lower):
        return "data_or_configuration", None
    if lower in {".gitignore", ".gitmodules", ".gitattributes", ".editorconfig", ".travis.yml", ".cmake-format"}:
        return "configuration", None
    # These heuristics cannot prove that every unknown file is non-source.
    language = detect_language(content)
    if language:
        return "source", language
    if b"\0" in content[:8192]:
        return "unknown_binary", "Unknown"
    return "unknown_text", "Unknown"


def canonical(value: dict) -> bytes:
    return (json.dumps(value, indent=2, ensure_ascii=True, sort_keys=True) + "\n").encode("utf-8")


def generate(reference: Path) -> tuple[dict, dict]:
    resolved = git(reference, "rev-parse", f"{TAG}^{{commit}}").decode().strip()
    if resolved != COMMIT:
        raise RuntimeError(f"{TAG} resolves to {resolved}; expected {COMMIT}")
    root_entries = tree(reference, COMMIT)
    pins = submodules(reference, COMMIT, root_entries)
    if len(pins) != SUBMODULE_COUNT:
        raise RuntimeError(f"Expected eight QE 7.6 submodules, found {len(pins)}")
    lock = {
        "schema_version": 1, "name": "Quantum ESPRESSO", "tag": TAG, "url": URL,
        "commit": COMMIT, "submodules": pins,
        "external_dependencies": [{"name": name, "selection": selection, "status": "unlocked",
                                   "commit_or_version": None} for name, selection in EXTERNAL_DEPENDENCIES],
        "dependency_closure_complete": False,
        "dependency_note": "Vendored Git objects are pinned. Optional and system providers, toolchains, plugins, and source archives still require an explicit supported-configuration lock and audit.",
    }
    repositories = [(".", reference, COMMIT, root_entries)]
    for pin in pins:
        repo = reference / pin["path"]
        # These are object reads. A dirty checkout or a case collision cannot
        # replace the content of the commit recorded in the parent gitlink.
        git(repo, "cat-file", "-e", pin["commit"] + "^{commit}")
        entries = tree(repo, pin["commit"])
        if any(e["mode"] == "160000" for e in entries):
            raise RuntimeError(f"Nested submodules require a lock-schema update: {pin['path']}")
        repositories.append((pin["path"], repo, pin["commit"], entries))
    artifacts = []
    counts = collections.Counter()
    language_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    repo_counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    collisions: dict[str, list[str]] = collections.defaultdict(list)
    for prefix, repo, _, entries in repositories:
        with BlobReader(repo) as reader:
            for entry in entries:
                local_path = entry["path"]
                path = local_path if prefix == "." else f"{prefix}/{local_path}"
                content = b"" if entry["object_type"] == "commit" else reader.read(entry["oid"])
                category, language = classify(path, entry["mode"], content)
                artifact = dict(entry, path=path, repository=prefix, category=category, language=language)
                artifact["physical_lines"] = None
                if entry["size"] is not None and len(content) != entry["size"]:
                    raise RuntimeError(f"Blob size mismatch: {path}")
                counts[category] += 1
                repo_counts[prefix]["tracked_entries"] += 1
                if category in SOURCE_CATEGORIES:
                    lines = content.count(b"\n") + int(bool(content) and not content.endswith(b"\n"))
                    artifact["physical_lines"] = lines
                    language_counts[language or "Unknown"]["files"] += 1
                    language_counts[language or "Unknown"]["physical_lines"] += lines
                    repo_counts[prefix]["source_artifacts"] += 1
                    repo_counts[prefix]["source_physical_lines"] += lines
                artifacts.append(artifact)
                collisions[unicodedata.normalize("NFC", path).casefold()].append(path)
    artifacts.sort(key=lambda e: e["path"])
    unknown = sum(n for c, n in counts.items() if c.startswith("unknown_"))
    unresolved_source = sum(v["files"] for lang, v in language_counts.items() if "Unknown" in lang or "unresolved" in lang)
    inventory = {
        "schema_version": 1, "upstream_commit": COMMIT,
        "upstream_lock_sha256": hashlib.sha256(canonical(lock)).hexdigest(),
        "method": {
            "content_source": "git ls-tree and git cat-file at pinned commits; working-tree files are never read",
            "tracked_scope": "All tracked blobs, symlinks and gitlinks in QE and all eight pinned submodules",
            "line_definition": "LF-terminated physical lines plus a final nonempty unterminated line; includes comments and blank lines",
            "symlinks": "Git symlink blobs record target paths; aliases are catalogued without dereferencing or counting target source lines twice",
            "source_categories": sorted(SOURCE_CATEGORIES),
            "classification": "Filename and shebang/Fortran-content heuristics; uncertain artifacts remain explicit and require audit",
            "line_counts_are_implementation_progress": False,
        },
        "completeness": {
            "all_pinned_git_trees_catalogued": True,
            "source_classification_complete": unknown == 0 and unresolved_source == 0 and counts["archive_requires_review"] == 0 and counts["compressed_data_requires_review"] == 0,
            "dependency_closure_complete": False,
            "port_complete": False,
            "implementation_evidence": "Not assessed by this inventory; physical lines establish no implementation, numerical, integration, or configuration coverage",
            "unknown_artifacts": unknown, "source_artifacts_with_unresolved_language": unresolved_source,
            "archives_requiring_review": counts["archive_requires_review"] + counts["compressed_data_requires_review"],
            "blockers": ["Unclassified artifacts and embedded archives require source audit",
                         "Optional/system dependencies and supported configurations are not locked",
                         "Rust implementations and numerical/integration/configuration evidence require separate tracking"],
        },
        "summary": {
            "tracked_entries": len(artifacts), "categories": dict(sorted(counts.items())),
            "source_by_language": {k: dict(v) for k, v in sorted(language_counts.items())},
            "by_repository": {k: dict(v) for k, v in sorted(repo_counts.items())},
            "casefold_path_collisions": sorted(sorted(v) for v in collisions.values() if len(v) > 1),
        },
        "artifacts": artifacts,
    }
    return lock, inventory


def report(inventory: dict) -> None:
    summary = inventory["summary"]
    print(f"Pinned QE {TAG}: {summary['tracked_entries']:,} tracked entries, 8 submodules")
    print("Source artifacts and physical lines (not implementation progress):")
    for language, counts in summary["source_by_language"].items():
        print(f"  {language:32} {counts['files']:6,} files {counts['physical_lines']:10,} lines")
    state = inventory["completeness"]
    print(f"Unknown artifacts: {state['unknown_artifacts']:,}; archives requiring review: {state['archives_requiring_review']:,}")
    print("Dependency closure: incomplete; Rust port progress: not assessed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true", help="Write the deterministic lock and inventory")
    mode.add_argument("--check", action="store_true", help="Regenerate from pinned Git objects and fail on any difference")
    parser.add_argument("--reference", type=Path, default=PROJECT.parent / "q-e-7.6", help="Reference Git checkout (default: sibling ../q-e-7.6)")
    args = parser.parse_args()
    try:
        lock, inventory = generate(args.reference)
        outputs = {PROJECT / "reference/upstream-lock.json": canonical(lock),
                   PROJECT / "reference/inventory.json": canonical(inventory)}
        failed = False
        for path, expected in outputs.items():
            if args.write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(expected)
                print(f"Wrote {path.relative_to(PROJECT)}")
            elif not path.is_file() or path.read_bytes() != expected:
                print(f"Mismatch: {path.relative_to(PROJECT)}; regenerate with --write after reviewing the cause", file=sys.stderr)
                failed = True
        report(inventory)
        if args.check and not failed:
            print("Lock and complete tracked-artifact inventory match pinned Git objects.")
        return 1 if failed else 0
    except (OSError, RuntimeError, ValueError, configparser.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
