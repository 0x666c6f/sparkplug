"""Unit tests for files.py (stdlib only)."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from files import atomic_write, parse_line, read_jsonl  # noqa: E402


class _InTempDir(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)


class TestAtomicWrite(_InTempDir):
    def test_the_file_is_there_when_it_is_complete_and_not_before(self) -> None:
        path = self.dir / "new" / "folder" / "out.bin"
        with atomic_write(path) as f:
            f.write(b"first ")
            f.flush()
            self.assertFalse(path.exists())
            f.write(b"second")
        self.assertEqual(path.read_bytes(), b"first second")
        self.assertEqual(os.listdir(path.parent), ["out.bin"])

    def test_an_error_leaves_the_old_file_and_nothing_else(self) -> None:
        path = self.dir / "out.bin"
        path.write_bytes(b"old")
        for error in (OSError("disk full"), KeyboardInterrupt()):
            with self.subTest(error=error), self.assertRaises(type(error)):
                with atomic_write(path) as f:
                    f.write(b"half of the new")
                    raise error
            self.assertEqual(path.read_bytes(), b"old")
            self.assertEqual(os.listdir(self.dir), ["out.bin"])

    def test_it_writes_what_open_would_write(self) -> None:
        """To the target of a link, and with the permissions that the umask leaves."""
        target, link, plain = self.dir / "target.bin", self.dir / "link.bin", self.dir / "plain.bin"
        target.write_bytes(b"old")
        link.symlink_to(target.name)
        with atomic_write(link) as f:
            f.write(b"new")
        with open(plain, "wb") as f:
            f.write(b"new")
        self.assertTrue(link.is_symlink())
        self.assertEqual(target.read_bytes(), b"new")
        self.assertEqual(target.stat().st_mode, plain.stat().st_mode)


class TestReadJsonl(_InTempDir):
    def test_each_line_has_its_number_and_a_value_or_an_error(self) -> None:
        path = self.dir / "in.jsonl"
        path.write_bytes(
            b"\xef\xbb\xbf" + b'{"a": 1}\r\n' + b"\n" + b"   \n" + b"{broken\n" + b'"\xff"\n' + b"3\n" + '{"b": "one\u2028line\x85"}'.encode()
        )
        got = [(n, "error" if isinstance(value, ValueError) else value) for n, value in read_jsonl(path)]
        self.assertEqual(got, [(1, {"a": 1}), (4, "error"), (5, "error"), (6, 3), (7, {"b": "one\u2028line\x85"})])

    def test_a_line_that_is_nested_too_deeply_is_an_error_too(self) -> None:
        self.assertIsInstance(parse_line(b"[" * 200_000), ValueError)


if __name__ == "__main__":
    unittest.main()
