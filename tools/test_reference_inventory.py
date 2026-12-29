"""Exercise repository boundaries without requiring a reference checkout."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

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

    def batch_process(self, contents, code=0):
        return MagicMock(stdin=BytesIO(), stdout=BytesIO(contents), returncode=code)

    def test_batch_uses_pinned_repository_relative_queries_and_one_process_per_tree(self):
        name = self.prefix + "/src/example.F90"
        index = {name: dict(repository=self.prefix, oid="a" * 40),
                 "a b.c": dict(repository=".", oid="b" * 40)}
        dep = self.batch_process((b"a" * 40 + b" blob 6\nsource\n") * 2)
        root = self.batch_process(b"b" * 40 + b" blob 0\n\n")
        with (patch.object(ref, "inventory", return_value=index),
              patch.object(ref, "git", self.checkout),
              patch.object(ref.subprocess, "Popen", side_effect=[dep, root]) as start,
              ref.pinned_blobs(self.root, repositories=ref.pinned_repositories(self.root)) as read):
            self.assertEqual(read(name, expected="a" * 40), b"source")
            self.assertEqual(read("a b.c"), b"")
            self.assertEqual(read(name), b"source")
        self.assertEqual(dep.stdin.getvalue(), (self.commits[self.prefix] + ":src/example.F90\n").encode() * 2)
        self.assertEqual(root.stdin.getvalue(), (ref.COMMIT + ":a b.c\n").encode())
        self.assertEqual(start.call_count, 2)
        for call, repo, proc in zip(start.call_args_list, [self.root / self.prefix, self.root], [dep, root]):
            self.assertEqual(call.args[0], ["git", "--no-replace-objects", "-C", str(repo), "cat-file", "--batch"])
            proc.__exit__.assert_called_once()

    def test_single_lookup_checks_map_and_actual_oid(self):
        index = {"file": dict(repository=".", oid="a" * 40)}
        good = self.batch_process(b"a" * 40 + b" blob 6\nsource\n")
        wrong = self.batch_process(b"b" * 40 + b" blob 5\nother\n")
        with (patch.object(ref, "inventory", return_value=index),
              patch.object(ref.subprocess, "Popen", side_effect=[good, wrong]) as start):
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                ref.pinned_blob(self.root, "file", expected="b" * 40)
            start.assert_not_called()
            self.assertEqual(ref.pinned_blob(self.root, "file"), b"source")
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                ref.pinned_blob(self.root, "file")
        wrong.__exit__.assert_called_once()

    def test_reject_invalid_batch_responses(self):
        oid = b"a" * 40
        for output, code in ((b"request missing\n", 0), (oid + b" tree 3\nabc\n", 0),
                             (oid + b" blob 4\nabc", 0), (oid + b" blob 3\nabc", 0),
                             (oid + b" blob 3\nabc\n", 1)):
            with (self.subTest(output=output, code=code),
                  patch.object(ref.subprocess, "Popen", return_value=self.batch_process(output, code)),
                  self.assertRaises(RuntimeError), ref.BlobReader(self.root) as reader):
                reader.read(oid.decode())

    def test_reject_batch_record_separators_before_write(self):
        process = self.batch_process(b"")
        with (patch.object(ref.subprocess, "Popen", return_value=process),
              ref.BlobReader(self.root) as reader):
            for separator in ("\n", "\r", "\0"):
                with self.subTest(separator=separator), self.assertRaises(ValueError):
                    reader.read("a" * 40, query="file" + separator + "other")
        self.assertEqual(process.stdin.getvalue(), b"")

    def test_reject_unsafe_or_ambiguous_paths(self):
        for path in ("", ".", "/outside", "external/../other", "external//other"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                ref.relative_path(path)
