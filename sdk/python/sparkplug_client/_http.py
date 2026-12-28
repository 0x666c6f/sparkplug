"""HTTP/1.1 and server-sent events, as far as this client needs them: one request at a time per connection."""
from __future__ import annotations

import contextlib
import math
import re
import threading
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Dict, List, Mapping, Optional, Union

from ._errors import TransportError
from ._net import AsyncConnection, BlockingConnection, Pool

LONGEST_LINE = 65536
#: Of the headers, and of the interim responses. A server that has more never comes to the answer.
MOST_LINES = 1000

_STATUS_LINE = re.compile(r"HTTP/1\.([0-9]) ([1-9][0-9]{2})( .*)?")
_CHUNK_SIZE = re.compile("[0-9a-fA-F]+")
#: Seconds to wait for the end of a body of which everything that counts has been read.
FOR_THE_END = 1.0


def request_bytes(method: str, target: str, headers: Mapping[str, str], body: bytes) -> bytes:
    lines = [f"{method} {target} HTTP/1.1", *(f"{name}: {value}" for name, value in headers.items())]
    return "\r\n".join([*lines, "", ""]).encode("latin-1") + body


def seconds_of(retry_after: Optional[str]) -> Optional[float]:
    """The value of a `Retry-After` header in seconds from now: it is a number of them, or a date."""
    if retry_after is None:
        return None
    try:
        seconds = float(retry_after)
        return None if math.isnan(seconds) else max(0.0, seconds)
    except ValueError:
        pass
    try:
        date = parsedate_to_datetime(retry_after)
        if date.tzinfo is None:  # The oldest form of a date does not say that it is UTC, as all of them are.
            date = date.replace(tzinfo=timezone.utc)
        return max(0.0, (date - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError, OverflowError):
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
        self._after_chunk = False
        self._over = False
        # Of a stream of events. It may begin with a byte order mark, and a line end may come in two parts.
        self._encoding = "utf-8-sig"
        self._after_cr = False
        #: Whether anything of it has arrived.
        self.begun = False
        #: Where the connection goes when all of the reply is read; None: nowhere, it is closed.
        self.pool: Optional[Pool] = None
        # The server goes on with the connection after this reply.
        self._goes_on = False
        self._given_back = False
        self._closing = threading.RLock()

    def close(self) -> None:
        """Closes the connection, or keeps it for the next request if the reply is read to its end and the server keeps
        it too. Of a reply that is not, as of a stream that is left in the middle, the connection is closed: that is
        how the server learns that nobody wants the rest."""
        with self._closing:
            if self._given_back:
                return  # Another request may have it by now.
            keep = self.pool is not None and self._goes_on and self._over and not self._raw and self._connection.intact
            self._given_back = keep
        if keep:
            self._connection.until = None
            self.pool.give(self._connection)  # type: ignore[union-attr]
        else:
            self._connection.close()

    async def end(self) -> None:
        """Reads up to the end of a body of which nothing more is expected, like the last line of a stream after its last
        event. Only then can the connection be kept. It is not waited for long, and if it does not come, so be it."""
        if self.pool is None or self._over:
            return
        until = time.monotonic() + FOR_THE_END
        self._connection.until = until if self._connection.until is None else min(until, self._connection.until)
        with contextlib.suppress(TransportError):
            for _ in range(4):
                if self._over or not await self._part():
                    break

    async def head(self) -> None:
        """Reads the status and the headers. An interim response (1xx) is not the one."""
        for _ in range(MOST_LINES):
            line = await self._line()
            if not (match := _STATUS_LINE.fullmatch(line)):
                raise TransportError(f"this is not an HTTP server: it answers {line[:40]!r}")
            self.status, self.headers = int(match[2]), {}
            for line in await self._lines():
                name, _, value = line.partition(":")
                name, value = name.strip().lower(), value.strip()
                if name == "content-length" and name in self.headers:
                    value = f"{self.headers[name]}, {value}"
                self.headers[name] = value
            if self.status >= 200:
                self._find_the_end()
                said = {word.strip().lower() for word in self.headers.get("connection", "").split(",")}
                self._goes_on = match[1] == "1" and "close" not in said
                return
        raise TransportError("the answer is garbled: it has interim responses without an end")

    def _find_the_end(self) -> None:
        """Says how long the body is. A wrong length is not to be passed over: then half an answer would look like a whole one."""
        codings = self.headers.get("transfer-encoding")
        lengths = self.headers.get("content-length")
        if self.status in (204, 304):
            self._over = True  # There is none, whatever length the headers have.
        elif codings is not None:
            self._chunked = codings.rpartition(",")[2].strip().lower() == "chunked"
            self._left = 0 if self._chunked else None
        elif lengths is not None:
            length, *others = {length.strip() for length in lengths.split(",")}
            if others or not re.fullmatch("[0-9]{1,18}", length):
                raise TransportError(f"the answer is garbled: {lengths[:40]!r} is not a length")
            self._left = int(length)
            self._over = self._left == 0

    async def body(self) -> bytes:
        while part := await self._part():
            self._text += part
        return bytes(self._text)

    async def explanation(self) -> bytes:
        """The body of an error, or as much of it as comes. That there is an error is said before it."""
        with contextlib.suppress(TransportError):
            await self.body()
        return bytes(self._text)

    async def event(self) -> Optional[str]:
        """The data of the next server-sent event; None at the end of the stream."""
        data: List[str] = []
        # How far there is no line end. An event may be long and come in many parts: none is looked through twice.
        searched = 0
        while True:
            end = self._text.find(b"\n", searched)
            if end < 0:
                searched = len(self._text)
                part = await self._part()
                if not part:
                    return None  # An event without its empty line is not complete, and does not count.
                # A line ends with CR, with LF or with both.
                text = part.removeprefix(b"\n") if self._after_cr else part
                self._text += text.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
                self._after_cr = part.endswith(b"\r")
                continue
            # A single data line and its empty line often arrive together. Decode just the payload.
            if not data and self._text.startswith(b"data: ") and self._text.startswith(b"\n", end + 1):
                event = self._text[6:end].decode("utf-8", "replace")
                self._encoding = "utf-8"
                del self._text[: end + 2]
                if event.strip():
                    return event
                searched = 0
                continue
            line = self._text[:end].decode(self._encoding, "replace")
            self._encoding = "utf-8"
            del self._text[: end + 1]
            searched = 0
            name, _, value = line.partition(":")
            if name == "data":
                data.append(value.removeprefix(" "))
            elif not line:
                event, data = "\n".join(data), []
                if event.strip():
                    return event
            # Comments keep the connection alive, and so do events without data. The name of an event is in its data too.

    async def _part(self) -> bytes:
        """The next bytes of the body; none at its end."""
        if self._chunked and self._left == 0 and not self._over:
            if self._after_chunk and (line := await self._line()):
                raise TransportError(f"the answer is garbled: {line[:40]!r} is where a chunk should end")
            self._after_chunk = True
            line = await self._line()
            size = line.partition(";")[0].strip()
            if not _CHUNK_SIZE.fullmatch(size):  # `int` takes `-5`, `0x5` and `1_0` too.
                raise TransportError(f"the answer is garbled: {line[:40]!r} is not the size of a chunk")
            self._left = int(size, 16)
            if self._left == 0:
                await self._lines()
                self._over = True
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

    async def _lines(self) -> List[str]:
        """The headers, or what may come after the last chunk: the lines up to an empty one."""
        lines: List[str] = []
        for _ in range(MOST_LINES):
            line = await self._line()
            if not line:
                return lines
            if line[0] in " \t" and lines:  # It goes on with the header before.
                lines[-1] += f" {line.strip()}"
            else:
                lines.append(line)
        raise TransportError("the answer is garbled: it has headers without an end")

    async def _line(self) -> str:
        """A line of the head, or between chunks, without its end."""
        while (end := self._raw.find(b"\n")) < 0:
            if len(self._raw) > LONGEST_LINE:
                raise TransportError("the answer is garbled: a line of it has no end")
            data = await self._connection.receive()
            if not data:
                raise TransportError("the server closed the connection " + ("in the middle of its answer" if self.status else "without an answer"))
            self.begun = True
            self._raw += data
        line = self._raw[:end].decode("latin-1").rstrip("\r")
        del self._raw[: end + 1]
        return line
