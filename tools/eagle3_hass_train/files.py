"""Reading and writing files so that a crash or a broken line costs as little as it can (stdlib only)."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import secrets
from pathlib import Path
from typing import Any, BinaryIO, Iterator, Tuple, Union


@contextlib.contextmanager
def atomic_write(path: Union[str, Path]) -> Iterator[BinaryIO]:
    """A binary file that takes the place of `path` when the block ends without an error, and leaves no trace otherwise.

    So whoever reads `path` finds the old file or the whole new one, also after a crash or on a full disk.
    """
    target = Path(os.path.realpath(path))  # through a link, as open() goes
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "xb") as f:  # not tempfile, whose files only their owner can read
            yield f
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)
        _sync_directory(target.parent)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _sync_directory(path: Path) -> None:
    """Puts the names in a directory on the disk. Before that a power cut can take a rename back."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno != errno.EINVAL:  # which a file system says that syncs no directories
            raise
    finally:
        os.close(fd)


def read_jsonl(path: Union[str, Path]) -> Iterator[Tuple[int, Any]]:
    """The lines of a JSONL file that are not blank: the number of each, and its value or the ValueError it gives."""
    with open(path, "rb") as f:
        for number, raw in enumerate(f, start=1):
            if number == 1:
                raw = raw.removeprefix(b"\xef\xbb\xbf")
            if raw.strip():
                yield number, parse_line(raw)


def parse_line(raw: bytes) -> Any:
    """The JSON value of a line, or the ValueError that it gives."""
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError as exc:  # UnicodeDecodeError and JSONDecodeError are among them
        return exc
    except RecursionError:
        return ValueError("nested too deeply")
