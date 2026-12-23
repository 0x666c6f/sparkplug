"""Connections, in two kinds: over sockets that block, and over asyncio.

Everything above this module is written once, as coroutines. Those of a blocking connection never
suspend: they are done when they return. So `run` gets through a whole call in one go, without an event
loop, and `Client` and `AsyncClient` do the same things in the same order.
"""
from __future__ import annotations

import asyncio
import socket
import ssl
import threading
import time
from typing import Any, Coroutine, NamedTuple, Optional, TypeVar

from ._errors import TimedOut, TransportError

T = TypeVar("T")
AT_ONCE = 65536


class Address(NamedTuple):
    host: str
    port: int
    # Of an https server; None for one without TLS.
    tls: Optional[ssl.SSLContext]
    connect_timeout: Optional[float]
    # How long to wait for the next bytes.
    timeout: Optional[float]

    def failed(self, what: str, error: BaseException) -> TransportError:
        """The exception for what a socket reports."""
        message = f"could not {what} {self.host}:{self.port}: "
        if isinstance(error, TimeoutError):
            seconds = self.connect_timeout if what == "connect to" else self.timeout
            return TimedOut(message + (f"nothing happened for {seconds:g} s" if seconds else "timed out"))
        return TransportError(message + (str(error) or type(error).__name__))


def run(coroutine: "Coroutine[Any, Any, T]") -> T:
    """The result of a coroutine that uses blocking connections only."""
    try:
        coroutine.send(None)
    except StopIteration as done:
        return done.value
    coroutine.close()
    raise RuntimeError("a coroutine over a blocking connection was suspended")


class BlockingConnection:
    def __init__(self, address: Address, sock: socket.socket) -> None:
        self._address = address
        self._socket = sock
        # For the two below and for closing the socket. A signal handler can take it while its own thread has it.
        self._lock = threading.RLock()
        self._reading = False
        self._closed = False

    @classmethod
    async def open(cls, address: Address) -> "BlockingConnection":
        sock = None
        try:
            sock = socket.create_connection((address.host, address.port), address.connect_timeout)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if address.tls:
                sock = address.tls.wrap_socket(sock, server_hostname=address.host)
            sock.settimeout(address.timeout)
        except OSError as e:
            if sock:
                sock.close()
            raise address.failed("connect to", e) from e
        return cls(address, sock)

    @staticmethod
    async def sleep(seconds: float) -> None:
        time.sleep(seconds)

    async def send(self, data: bytes) -> None:
        try:
            self._socket.sendall(data)
        except OSError as e:
            raise self._address.failed("send to", e) from e

    async def receive(self) -> bytes:
        """The next bytes, as they come; none when the server has closed the connection."""
        try:
            with self._lock:
                self._reading = True
            return self._socket.recv(AT_ONCE)
        except OSError as e:
            raise self._address.failed("read from", e) from e
        finally:
            with self._lock:
                self._reading = False
                if self._closed:  # During the call, which has left the rest to this thread.
                    self.close()
                    if self._address.tls:
                        # OpenSSL could not tell the server any more that this is the end. Python leaves that error behind in the
                        # thread, and the next TLS connection that waits there fails with it (bpo-37710). A new object clears it.
                        self._address.tls.wrap_bio(ssl.MemoryBIO(), ssl.MemoryBIO(), server_hostname=self._address.host)

    def close(self) -> None:
        """Closes the connection at once, also under a thread that waits for it: that one wakes up, and closes the socket itself.

        OpenSSL knows a socket by the number of its descriptor alone. Were that free while the thread is still in there, it
        would go on with whatever the program opens next: it would read from it, and write to it."""
        with self._lock:
            self._closed = True
            try:
                # Not `SSLSocket.shutdown`: that takes away what the thread is reading with.
                socket.socket.shutdown(self._socket, socket.SHUT_RDWR)
            except OSError:
                pass  # It is closed already, or the server was faster.
            if not self._reading:
                self._socket.close()


class AsyncConnection(asyncio.Protocol):
    """`asyncio.StreamReader` would be shorter, but it forgets what has arrived when the connection breaks. That can be
    the answer: a server that will not have a large request says so, and closes while the rest is on its way.

    `asyncio.wait_for` is not used either: before Python 3.12 it loses a cancellation now and then."""

    def __init__(self, address: Address) -> None:
        self._address = address
        self._transport: Any = None
        self._received = bytearray()
        # There is more in `_received` than has to be there: the other side is to wait.
        self._paused = False
        # The other side takes less than there is to send.
        self._behind = False
        # Nothing comes any more, because of an error if there is one.
        self._over = False
        self._error: Optional[Exception] = None
        self._waiter: "Optional[asyncio.Future[None]]" = None

    @classmethod
    async def open(cls, address: Address) -> "AsyncConnection":
        connection, loop = cls(address), asyncio.get_running_loop()
        opening = loop.create_task(loop.create_connection(lambda: connection, address.host, address.port, ssl=address.tls))
        try:
            await asyncio.wait([opening], timeout=address.connect_timeout)
            if not opening.done():
                raise TimeoutError
            opening.result()
        except BaseException as e:
            opening.cancel()
            connection.close()
            await asyncio.wait([opening])  # It closes what it has begun.
            if isinstance(e, OSError):
                raise address.failed("connect to", e) from e
            raise
        return connection

    @staticmethod
    async def sleep(seconds: float) -> None:
        await asyncio.sleep(seconds)

    async def send(self, data: bytes) -> None:
        self._transport.write(data)
        while self._behind and not self._over:
            await self._something("send to")
        if self._error:
            raise self._address.failed("send to", self._error) from self._error

    async def receive(self) -> bytes:
        while not self._received and not self._over:
            await self._something("read from")
        if self._error and not self._received:
            raise self._address.failed("read from", self._error) from self._error
        data = bytes(self._received)
        self._received.clear()
        if self._paused and not self._over:
            self._transport.resume_reading()
        self._paused = False
        return data

    def close(self) -> None:
        try:
            if self._transport:
                self._transport.abort()
        except RuntimeError:
            pass  # The event loop is closed, and the connection with it.

    async def _something(self, what: str) -> None:
        """Waits for something to happen."""
        loop = asyncio.get_running_loop()
        self._waiter = loop.create_future()
        timer = None if self._address.timeout is None else loop.call_later(self._address.timeout, self._wake, TimeoutError())
        try:
            await self._waiter
        except TimeoutError as e:
            raise self._address.failed(what, e) from e
        finally:
            self._waiter = None
            if timer:
                timer.cancel()

    def _wake(self, error: Optional[Exception] = None) -> None:
        if self._waiter and not self._waiter.done():
            if error:
                self._waiter.set_exception(error)
            else:
                self._waiter.set_result(None)

    # What the event loop reports.

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        self._transport = transport

    def data_received(self, data: bytes) -> None:
        self._received += data
        if len(self._received) > AT_ONCE and not self._paused:
            self._paused = True
            self._transport.pause_reading()
        self._wake()

    def pause_writing(self) -> None:
        self._behind = True

    def resume_writing(self) -> None:
        self._behind = False
        self._wake()

    def eof_received(self) -> None:
        self._over = True
        self._wake()

    def connection_lost(self, error: Optional[Exception]) -> None:
        self._over = True
        self._error = error
        self._wake()
