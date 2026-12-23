"""Unit tests for files.py (stdlib only)."""

import contextlib
import errno
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_the_disk_has_the_content_before_the_name_and_then_the_name(self) -> None:
        """A rename is only in memory until the directory is synced, and a run deletes its state after the last one."""
        path, synced = self.dir / "out.bin", []

        def fsync(fd: int) -> None:
            of_directory = os.path.samestat(os.fstat(fd), self.dir.stat())
            synced.append(("directory" if of_directory else os.fstat(fd).st_size, path.exists()))

        with mock.patch("os.fsync", fsync), atomic_write(path) as f:
            f.write(b"new")
        self.assertEqual(synced, [(3, False), ("directory", True)])

    def test_a_directory_that_cannot_be_synced(self) -> None:
        """Some file systems say EINVAL to that, and have the file all the same. Any other error is one."""
        path, fsync = self.dir / "out.bin", os.fsync
        for code, content in ((errno.EINVAL, b"one"), (errno.EIO, b"two")):

            def fail(fd: int) -> None:
                if os.path.samestat(os.fstat(fd), self.dir.stat()):
                    raise OSError(code, os.strerror(code))
                fsync(fd)

            with self.subTest(code=code), mock.patch("os.fsync", fail):
                with self.assertRaises(OSError) if code == errno.EIO else contextlib.nullcontext():
                    with atomic_write(path) as f:
                        f.write(content)
                self.assertEqual((path.read_bytes(), os.listdir(self.dir)), (content, ["out.bin"]))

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
