"""Exercise repository boundaries without requiring a reference checkout."""
from pathlib import Path
import unittest
from unittest.mock import patch

import reference_inventory as ref


class ReferenceIdentity(unittest.TestCase):
    root = Path("fixture").resolve()
    prefix = "external/wannier90"

    def setUp(self):
        self.addCleanup(ref.repository_commit.cache_clear)
        self.commits = ref.pinned_commits()
        self.repositories = {self.root / key: value for key, value in self.commits.items()}
        self.heads = self.repositories.copy()
        self.toplevel = {path: path for path in self.repositories}

    def checkout(self, repo, command, query):
        self.assertEqual(command, "rev-parse")
        if query == "--show-toplevel":
            return bytes(self.toplevel[repo]) + b"\n"
        if query == "HEAD":
            return self.heads[repo].encode()
        self.assertEqual(repo, self.root)
        return self.commits[query.removeprefix(ref.COMMIT + ":")].encode()

    def test_every_checkout_must_have_the_pinned_head(self):
        with patch.object(ref, "git", self.checkout):
            repositories = ref.pinned_repositories(self.root)
            self.assertEqual(set(repositories.values()), set(self.repositories))
            self.heads[self.root / self.prefix] = "0" * 40
            with self.assertRaisesRegex(ValueError, self.prefix):
                ref.pinned_repositories(self.root)

    def test_reject_parent_repository_fallback(self):
        self.toplevel[self.root / self.prefix] = self.root
        with patch.object(ref, "git", self.checkout), self.assertRaisesRegex(ValueError, "checkout root"):
            ref.pinned_repositories(self.root)

    def test_reject_wrong_gitlink(self):
        with patch.object(ref, "git", return_value=b"bad"), self.assertRaisesRegex(ValueError, "gitlink"):
            ref.repository_commit(self.root, self.prefix)

    def test_lookup_uses_repository_relative_path_and_checks_both_blob_ids(self):
        name = self.prefix + "/src/example.F90"
        entry = {"repository": self.prefix, "oid": "a" * 40}
        oid = entry["oid"].encode()
        with patch.object(ref, "inventory", return_value={name: entry}), patch.object(ref, "git") as git:
            commit = self.commits[self.prefix]
            git.side_effect = [commit.encode(), oid, b"source", oid, b"wrong"]
            self.assertEqual(ref.pinned_blob(self.root, name), b"source")
            git.assert_any_call(self.root / self.prefix, "rev-parse", commit + ":src/example.F90")
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                ref.pinned_blob(self.root, name, expected="b" * 40)
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                ref.pinned_blob(self.root, name)

    def test_reject_unsafe_or_ambiguous_paths(self):
        for path in ("", ".", "/outside", "external/../other", "external//other"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                ref.relative_path(path)
