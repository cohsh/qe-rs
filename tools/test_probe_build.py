"""Synthetic controls for grouped Cargo artifacts and native build isolation."""
import json
import os
import sys
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

import oracle


class ProbeBuild(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name).resolve()
        self.env = {"CARGO_TARGET_DIR": str(self.root)}

    def artifact(self, profile, name):
        path = self.root / profile / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes((profile + "/" + name).encode())
        return json.dumps(dict(reason="compiler-artifact", executable=str(path),
                               target=dict(kind=["bin"], name=name)))

    def test_only_selected_binaries_once_per_profile(self):
        names = ["recips-probe", "upf-probe", "upf-v1-probe"]

        def cargo(command, cwd, env):
            self.assertEqual(cwd, oracle.PROJECT)
            self.assertEqual([command[i+1] for i, word in enumerate(command) if word == "--bin"], names)
            self.assertIn("--offline", command)
            self.assertIn("--locked", command)
            self.assertEqual(env["CARGO_ENCODED_RUSTFLAGS"], "")
            self.assertNotIn("RUSTFLAGS", env)
            profile = "release" if "--release" in command else "debug"
            output = "\n".join(self.artifact(profile, name) for name in reversed(names))
            return CompletedProcess(command, 0, output)

        with patch.object(oracle, "run", side_effect=cargo) as build:
            group = oracle.build_group(["recips", "upf"], dict(self.env, RUSTFLAGS="other"))
            env = dict(self.env)
            env[oracle.BUILT_PROBES] = json.dumps(group)
            for profile in ("debug", "release"):
                for name in names:
                    self.assertEqual(oracle.build_rust(self.root, profile, name, env), self.root / profile / name)
            with self.assertRaises(RuntimeError):
                oracle.build_rust(self.root, "debug", "other", env)
            path = self.root / "release" / names[0]
            path.write_bytes(b"modified")
            with self.assertRaises(RuntimeError):
                oracle.build_rust(self.root, "release", names[0], env)
            self.assertEqual(build.call_count, 2)

    def test_standalone_driver_ignores_inherited_group(self):
        stale = {oracle.BUILT_PROBES: "old", oracle.WORKERS: "6"}
        with (patch.dict(os.environ, stale), patch.object(sys, "argv", ["probe"]),
              patch.object(oracle.shutil, "which", return_value="compiler")):
            _, _, _, env = oracle.prepare(oracle.comparison_parser("example"))
            self.assertNotIn(oracle.BUILT_PROBES, env)
            self.assertEqual(env[oracle.WORKERS], "1")

    def test_standalone_build_rejects_missing_duplicate_and_extra_targets(self):
        probe = self.artifact("debug", "one")
        for output in ("", probe + "\n" + probe, self.artifact("debug", "other")):
            with self.subTest(output=output), patch.object(oracle, "run", return_value=CompletedProcess([], 0, output)):
                with self.assertRaises(RuntimeError):
                    oracle.build_rust(self.root, "debug", "one", self.env)

    def test_separate_compiler_outputs_in_serial_and_parallel(self):
        (self.root / "module.f90").write_text("source")
        (self.root / "header.h").write_text("header")

        def build(compiler, work, files, env, options, executable):
            self.assertEqual(executable.parent, work)
            self.assertEqual((work / files[0]).read_text(), "source")
            self.assertEqual((work / "header.h").read_text(), "header")
            with (work / "module.mod").open("x") as handle:
                handle.write(options[0])

        for i in (1, 2):
            env = {oracle.WORKERS: str(i)}
            results = oracle.compile_oracles("compiler", self.root, ["module.f90"], env,
                                             prefix=f"run{i}-", build=build)
            self.assertEqual(list(results), ["-O0", "-O3"])
            for opt, (path, flags) in results.items():
                self.assertEqual(flags, [opt, *oracle.FORTRAN_FLAGS])
                self.assertEqual((path.parent / "module.mod").read_text(), opt)
        self.assertFalse((self.root / "module.mod").exists())

    def test_parallel_failures_propagate(self):
        with self.assertRaises(ZeroDivisionError):
            oracle.map_cases(lambda x: 1 / x, [1, 0, 2], {oracle.WORKERS: "2"})
