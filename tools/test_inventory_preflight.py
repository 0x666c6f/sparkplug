"""The local inventory check must follow the proposed object, even in a dirty checkout."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "ci"))
import inventory_preflight as check


class Preflight(unittest.TestCase):
    def test_exact_tree(self):
        with tempfile.TemporaryDirectory() as repo, tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(repo), Path(tmp)
            check.git(src, "init", "-q", "--template=")
            path = src / "input"
            path.write_bytes(b"candidate")
            check.git(src, "add", "input")
            tree = check.git(src, "write-tree").decode().strip()
            path.write_bytes(b"different")
            check.git(src, "add", "input")
            path.write_bytes(b"unstaged")
            entries = check.materialize(src, tree, dst)
            self.assertEqual((dst / "input").read_bytes(), b"candidate")
            self.assertEqual(path.read_bytes(), b"unstaged")
            self.assertEqual(check.git(src, "show", ":input"), b"different")
            (dst / "input").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "blob mismatch"):
                check.verify(dst, tree, entries)

    def test_no_reuse(self):
        result = dict(verdict="PASS", candidate="a"*40, verified_after=True, passed=14)
        self.assertTrue(check.permits(0, result, "a"*40))
        self.assertFalse(check.permits(0, result, "b"*40))
        self.assertFalse(check.permits(1, result, "a"*40))
        with self.assertRaisesRegex(ValueError, "full commit"):
            check.check(None, "HEAD", {})

    def test_outcomes(self):
        ok = "test_inventory (__main__.Inventory.test_inventory) ... ok\nRan 1 test in 0.1s\nOK\n"

        def judge(output, status=0):
            run = subprocess.CompletedProcess([], status, output)
            check.check_result(run, ["test_inventory"], {})

        judge(ok)
        for log, code, reason in [
            ("Ran 0 tests in 0s\nOK\n", 0, "empty inventory"),
            ("", 0, "missing or ambiguous"),
            (ok + ok, 0, "ambiguous"),
            (ok.replace("test_inventory", "test_other"), 0, "incomplete"),
            (ok, 1, "failed"),
            ("CUDA inventory changed.\nRan 1 test in 1s\nFAILED", 1, "stale"),
            ("Review inventory before changing the pinned digest\nRan 1 test in 1s\nFAILED", 1, "wrong digest"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                judge(log, code)


if __name__ == "__main__":
    unittest.main()
