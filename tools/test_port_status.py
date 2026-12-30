"""Checks for source selection and workflow claims in port_status."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

import port_status


class SourceSelection(unittest.TestCase):
    files = {"EPW/z.f90": "a", "EPW/sub/a.f90": "b", "EPW/mapped.f90": "c",
             "EPWextra/other.f90": "d", "external/wannier90/w.F90": "e",
             "external/wannier90-other/w.F90": "f", "PW/mapped.f90": "g"}
    entry = {"status": "implemented", "rust_paths": ["src/example.rs"],
             "translated_routines": ["example"]}
    mapped = {"EPW/mapped.f90": entry, "PW/mapped.f90": entry}

    def query(self, *args):
        data = self.files, self.mapped, 2, set()
        output = io.StringIO()
        with patch.object(port_status, "read_map", return_value=data), redirect_stdout(output):
            status = port_status.main(args)
        return status, json.loads(output.getvalue())

    def test_chart_handles_small_coverage_and_does_not_round_up_to_complete(self):
        counts = port_status.Counter(total=1000)
        for count, expected in ((0, "··"), (1, "▏·"), (250, "▌·"), (999, "█▉"), (1000, "██")):
            counts["Compared"] = count
            self.assertEqual(port_status.bar(counts, 2), expected)

    def test_group_counts_include_unmapped_paths_and_merge_partial_states(self):
        mapped = dict(self.mapped)
        mapped["EPW/z.f90"] = dict(status="partially_validated")
        mapped["EPW/sub/a.f90"] = dict(status="partially_numerically_validated")
        mapped["external/wannier90/w.F90"] = dict(status="numerically_validated")
        totals = port_status.groups(self.files, mapped)
        self.assertEqual(totals["EPW"], {"total": 3, "Partial checks": 2, "Mapped only": 1})
        self.assertEqual(totals["external/wannier90"], {"total": 1, "Compared": 1})
        self.assertEqual(totals["external/wannier90-other"], {"total": 1})

    def test_pending_uses_exact_group_and_sorted_paths(self):
        self.assertEqual(self.query("--pending", "EPW"), (0, [
            {"source_path": "EPW/sub/a.f90", "source_blob": "b"},
            {"source_path": "EPW/z.f90", "source_blob": "a"},
        ]))
        self.assertEqual(self.query("--pending", "external/wannier90"), (0, [
            {"source_path": "external/wannier90/w.F90", "source_blob": "e"},
        ]))

    def test_mapped_group_differs_from_unknown_group(self):
        self.assertEqual(self.query("--pending", "PW"), (0, []))
        for name in ("epw", "external", "EPW/sub"):
            with self.subTest(name=name), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    self.query("--pending", name)
                self.assertEqual(caught.exception.code, 2)

    def test_find_keeps_case_insensitive_mapped_lookup(self):
        self.assertEqual(self.query("--find", "EPW/MAPPED"), (0, [self.entry]))
        self.assertEqual(self.query("--find", "z.f90"), (1, []))


class WorkflowClaims(unittest.TestCase):
    def test_require_each_claimed_entry(self):
        claims = {"supported_qe_executables": ["epw.x"], "supported_qe_libraries": ["libwannier.a"]}
        mapped = {port_status.TARGETS[name]: {} for name in ("epw.x", "libwannier.a")}
        for path in mapped:
            with self.assertRaisesRegex(ValueError, "unmapped entry point"):
                port_status.supported_targets(claims, mapped.keys() - {path})
        self.assertEqual(port_status.supported_targets(claims, mapped), {"epw.x", "libwannier.a"})
        self.assertEqual(port_status.supported_targets({"supported_qe_executables": []}, mapped), set())

    def test_unknown_target(self):
        with self.assertRaisesRegex(ValueError, "unknown entry point"):
            port_status.supported_targets({"supported_qe_executables": ["unknown.x"]}, {})


class RoutineRegistration(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.reference = self.root / "reference"
        self.reference.mkdir()
        src = self.root / "src"
        src.mkdir()
        (src / "main.rs").write_text("fn Done() {} fn next() {} fn more() {} fn done() {}")
        (src / "ambiguous.rs").write_text("fn next() {} mod inner { fn next() {} }")
        (src / "decl.rs").write_text("trait A { fn next(); }")
        (self.root / "README.md").write_text(f"Header\n{port_status.BEGIN}\n{port_status.END}\nFooter\n")
        settings = patch.multiple(port_status, ROOT=self.root, GROUPS=("PH",), TARGETS={"ph.x": "PH/new.f90"})
        settings.start()
        self.addCleanup(settings.stop)
        lock = b'{"commit": "fixed"}'
        (self.reference / "upstream-lock.json").write_bytes(lock)
        self.store("inventory", dict(upstream_commit="fixed", upstream_lock_sha256=port_status.hashlib.sha256(lock).hexdigest(),
                                     artifacts=[dict(path=f"PH/{name}.f90", oid=oid * 40, language="Fortran",
                                                     category="source", object_type="blob")
                                                for name, oid in (("old", "a"), ("new", "b"))]))
        self.entry = dict(source_path="PH/old.f90", source_blob="a" * 40, rust_paths=["src/main.rs"],
                          status="numerically_validated", translated_routines=["Done"], whole_source_implemented=False)
        self.port = dict(upstream_commit="fixed", entries=[self.entry], standalone_translated_routine_count=1,
                         supported_qe_executables=[])
        self.counts = dict(artifacts=1, procedures=1, modules=3)
        self.store("port-map", self.port)
        self.store("upstream-names", dict(upstream_commit="fixed", expected_implemented_subset_counts=self.counts))
        self.args = ["--add-routine", "PH/new.f90", "src/main.rs", "next"]

    def store(self, name, data):
        (self.reference / (name + ".json")).write_text(json.dumps(data))

    def snapshot(self):
        return {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}

    def test_preview_then_register_a_batch(self):
        args = [*self.args, "--add-routine", "PH/new.f90", "src/main.rs", "more",
                "--add-routine", "PH/old.f90", "src/main.rs", "next"]
        initial = self.snapshot()
        preview = io.StringIO()
        with redirect_stdout(preview):
            self.assertEqual(port_status.main(args), 0)
        self.assertEqual(self.snapshot(), initial)
        proposed = json.loads(preview.getvalue())
        self.assertEqual(proposed["counts"], dict(artifacts=2, procedures=4, modules=3))
        with redirect_stdout(io.StringIO()):
            self.assertEqual(port_status.main([*args, "--write"]), 0)
            self.assertEqual(port_status.main(["--check"]), 0)
        _, mapped, count, supported = port_status.read_map(self.root)
        self.assertFalse(supported)
        self.assertEqual(count, 4)
        self.assertEqual(mapped["PH/old.f90"]["status"], "partially_numerically_validated")
        fresh = mapped["PH/new.f90"]
        self.assertEqual(fresh, proposed["entries"][0])
        self.assertEqual(fresh["source_blob"], "b" * 40)
        self.assertEqual(fresh["translated_routines"], ["next", "more"])
        self.assertEqual(fresh["rust_paths"], ["src/main.rs"])
        self.assertEqual(fresh["status"], "implemented")
        self.assertFalse(fresh["whole_source_implemented"])
        saved = json.loads((self.reference / "upstream-names.json").read_bytes())
        self.assertEqual(saved["expected_implemented_subset_counts"], proposed["counts"])

    def test_invalid_batch_cannot_apply_an_earlier_addition(self):
        initial = self.snapshot()
        for path, rust, name in (("new", "main", "next"), ("old", "main", "done"),
                                 ("old", "ambiguous", "next"), ("new", "decl", "more"),
                                 ("new", "main", "Missing"), ("unknown", "main", "next"),
                                 ("old", "../src/main", "next"), ("old", "decl", "next")):
            with self.subTest(path=path, rust=rust, name=name), self.assertRaises(ValueError):
                port_status.main([*self.args, "--write", "--add-routine", f"PH/{path}.f90", f"src/{rust}.rs", name])
            self.assertEqual(self.snapshot(), initial)

    def test_stale_evidence_or_special_module_requires_review(self):
        for change in (dict(translated_modules=["alpha"]), dict(whole_source_implemented=True),
                       dict(source_blob="c" * 40)):
            self.store("port-map", self.port | {"entries": [self.entry | change]})
            with self.subTest(change=change), self.assertRaises(ValueError):
                port_status.main(["--add-routine", "PH/old.f90", "src/main.rs", "next"])
        self.store("port-map", self.port)
        self.store("upstream-names", dict(upstream_commit="fixed",
                                         expected_implemented_subset_counts=self.counts | {"procedures": 5}))
        with self.assertRaisesRegex(ValueError, "stale"):
            port_status.main([*self.args, "--write"])

    def test_reject_symlinks_before_writing_metadata(self):
        (self.root / "TARGETS.md").symlink_to(self.root / "README.md")
        initial = self.snapshot()
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            port_status.main([*self.args, "--write"])
        self.assertEqual(self.snapshot(), initial)
