"""HTTP/1.1 and server-sent events, as far as this client needs them: one request per connection."""
from __future__ import annotations

from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, Mapping, Optional, Union

from ._errors import TransportError
from ._net import AsyncConnection, BlockingConnection

LONGEST_LINE = 65536


def request_bytes(method: str, target: str, headers: Mapping[str, str], body: bytes) -> bytes:
    lines = [f"{method} {target} HTTP/1.1", *(f"{name}: {value}" for name, value in headers.items())]
    return "\r\n".join([*lines, "", ""]).encode("latin-1") + body


def seconds_of(retry_after: Optional[str]) -> Optional[float]:
    """The value of a `Retry-After` header in seconds from now: it is a number of them, or a date."""
    if retry_after is None:
        return None
    try:
        return max(0.0, float(retry_after))
    except ValueError:
        pass
    try:
        date = parsedate_to_datetime(retry_after)
        return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


class Reply:
    """A response, read from its connection piece by piece."""

    def __init__(self, connection: Union[BlockingConnection, AsyncConnection]) -> None:
        self.status = 0
        self.headers: Dict[str, str] = {}
        self._connection = connection
        # What has come and is not read yet, of the connection and of the body.
        self._raw = bytearray()
        self._text = bytearray()
        # What is left of the body, or of its current chunk; None: all until the connection ends.
        self._left: Optional[int] = None
        self._chunked = False
        self._over = False

    def close(self) -> None:
        self._connection.close()

    async def head(self) -> None:
        """Reads the status and the headers. An interim response (1xx) is not the one."""
        while self.status < 200:
            version, _, rest = (await self._line()).partition(" ")
            if not version.startswith("HTTP/1.") or not rest[:3].isdigit():
                raise TransportError(f"this is not an HTTP server: it answers {version[:40]!r}")
            self.status, self.headers = int(rest[:3]), {}
            while line := await self._line():
                name, _, value = line.partition(":")
                self.headers[name.strip().lower()] = value.strip()
        self._chunked = "chunked" in self.headers.get("transfer-encoding", "").lower()
        if self._chunked:
            self._left = 0
        elif (length := self.headers.get("content-length", "")).isdigit():
            self._left = int(length)
            self._over = self._left == 0

    async def body(self) -> bytes:
        while part := await self._part():
            self._text += part
        return bytes(self._text)

    async def event(self) -> Optional[str]:
        """The data of the next server-sent event; None at the end of the stream."""
        data = []
        while True:
            end = self._text.find(b"\n")
            if end < 0:
                part = await self._part()
                if not part:
                    return None  # An event without its empty line is not complete, and does not count.
                self._text += part
                continue
            line = self._text[:end].decode("utf-8", "replace").rstrip("\r")
            del self._text[: end + 1]
            if line.startswith("data:"):
                data.append(line[5:].removeprefix(" "))
            elif not line and data:
                return "\n".join(data)
            # Comments keep the connection alive. The name of an event is in its data too.

    async def _part(self) -> bytes:
        """The next bytes of the body; none at its end."""
        if self._chunked and self._left == 0 and not self._over:
            line = await self._line()
            # The line end after the chunk before.
            line = line or await self._line()
            try:
                self._left = int(line.partition(";")[0], 16)
            except ValueError:
                raise TransportError(f"the answer is garbled: {line[:40]!r} is not the size of a chunk") from None
            if self._left == 0:
                self._over = True
                while await self._line():
                    pass
        if self._over:
            return b""
        if not self._raw:
            self._raw += await self._connection.receive()
        if not self._raw:
            if self._left is None:
                self._over = True
                return b""
            raise TransportError("the server closed the connection in the middle of its answer")
        part = bytes(self._raw[: self._left])
        del self._raw[: len(part)]
        if self._left is not None:
            self._left -= len(part)
            self._over = self._left == 0 and not self._chunked
        return part

    async def _line(self) -> str:
        """A line of the head, or between chunks, without its end."""
        while (end := self._raw.find(b"\n")) < 0:
            if len(self._raw) > LONGEST_LINE:
                raise TransportError("the answer is garbled: a line of it has no end")
            data = await self._connection.receive()
            if not data:
                raise TransportError("the server closed the connection " + ("in the middle of its answer" if self.status else "without an answer"))
            self._raw += data
        line = self._raw[:end].decode("latin-1").rstrip("\r")
        del self._raw[: end + 1]
        return line
