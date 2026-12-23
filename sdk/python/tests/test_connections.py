"""A stream of `Client` that is closed while a thread waits in it: by another thread, or by a signal handler of its own.

A descriptor is a number, and the next thing that the program opens gets the lowest one that is free. OpenSSL knows a
socket by that number alone. So it must not be free as long as a thread is in a call on the socket: that one would read
from a file or a connection that has nothing to do with it, and would write to it as well.
"""
import fcntl
import itertools
import os
import signal
import socket
import ssl
import subprocess
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Optional
from unittest import mock

from support import Stub, new_directory, stream, wait_until  # First: it says where the client is.

from sparkplug_client import Client, TimedOut, TransportError
from sparkplug_client._net import Address, BlockingConnection, run
from test_retries import MODEL, chunk
from test_streams import SECONDS, Silent

CONTENT = bytes(range(256)) * 16


def nothing() -> None:
    pass


class Observed(socket.socket):
    """A socket that is read as OpenSSL does it, by its number. A test says what happens when the thread is awake and has not read
    yet, and when it has and is not back yet."""

    before: Callable[[], Any] = staticmethod(nothing)
    after: Callable[[], Any] = staticmethod(nothing)

    def recv(self, size: int) -> bytes:
        number = self.fileno()
        self.before()
        data = os.read(number, size)
        self.after()
        return data


class ObservedTLS(ssl.SSLSocket):
    """A real one. Its `recv` makes sure that there is TLS, and then calls this `read`."""

    before: Callable[[], Any] = staticmethod(nothing)

    def read(self, *arguments: Any) -> Any:
        self.before()
        return super().read(*arguments)


class Closing(unittest.TestCase):
    def setUp(self) -> None:
        path = new_directory() / "file"
        path.write_bytes(CONTENT)
        self.file = open(path, "r+b", buffering=0)
        self.addCleanup(self.file.close)

    def close(self, connection: Any, sock: socket.socket) -> None:
        """Closes a connection and opens the file once more, which gets the number of the socket if that is free."""
        number = sock.fileno()
        connection.close()
        connection.close()  # As the end of a `with` block does it after a `close` inside.
        self.addCleanup(os.close, fcntl.fcntl(self.file, fcntl.F_DUPFD, number))

    def assert_untouched(self) -> None:
        self.assertEqual(self.file.tell(), 0, "nobody has read from the file")
        self.assertTrue(self.file.read() == CONTENT, "nor written to it")
        self.file.seek(0)


class InTheMiddleOfACall(Closing):
    """Every order in which a call and `close` can come, one after the other."""

    def setUp(self) -> None:
        super().setUp()
        ours, self.theirs = socket.socketpair()
        self.addCleanup(self.theirs.close)
        self.socket = Observed(fileno=ours.detach())
        self.addCleanup(self.socket.close)
        self.connection = BlockingConnection(Address("somewhere", 80, None, SECONDS, SECONDS), self.socket)

    def close_it(self, by_another_thread: bool) -> None:
        if by_another_thread:
            with ThreadPoolExecutor(1) as other:
                other.submit(self.close, self.connection, self.socket).result(SECONDS)  # It does not wait for the end of the call.
        else:
            self.close(self.connection, self.socket)
        self.assertEqual(self.theirs.recv(1), b"", "the server sees it at once")

    def test_every_moment(self):
        for by_another_thread, moment, sent in itertools.product((True, False), ("before", "after"), (b"", b"x")):
            if moment == "after" and not sent:
                continue  # It would not come back by itself.
            with self.subTest(by_another_thread=by_another_thread, moment=moment, sent=sent):
                self.setUp()
                self.theirs.sendall(sent)
                setattr(self.socket, moment, lambda: self.close_it(by_another_thread))
                self.assertIn(run(self.connection.receive()), (sent, b""), "what came from the server, and nothing else")
                self.assertEqual(self.socket.fileno(), -1, "it is closed when the call is over")
                self.assert_untouched()

    def test_a_call_that_ends_with_an_error(self):
        """Also with one that is none of the socket's, like Ctrl-C: what is closed then is closed, and the rest can be."""
        of_the_socket = ConnectionResetError("reset"), TransportError, "^could not read from somewhere:80: reset$"
        another = KeyboardInterrupt(), KeyboardInterrupt, ""
        for in_the_call, (error, raised, message) in itertools.product((True, False), (of_the_socket, another)):
            with self.subTest(in_the_call=in_the_call, error=error):
                self.setUp()

                def fails() -> None:
                    if in_the_call:
                        self.connection.close()
                    raise error

                self.socket.before = fails
                with self.assertRaisesRegex(raised, message):
                    run(self.connection.receive())
                self.assertEqual(self.socket.fileno() == -1, in_the_call)
                self.connection.close()
                self.assertEqual(self.socket.fileno(), -1)

    def test_a_call_that_ends_while_it_is_closed(self):
        """The thread is back when `close` is about to shut the connection down. That goes by the number as well, so it has to wait."""
        reads, go_on, numbers, shutdown = threading.Event(), threading.Event(), [], socket.socket.shutdown

        def slow(sock: socket.socket, how: int) -> None:
            if not go_on.is_set():
                go_on.set()
                time.sleep(0.05)  # Enough for the thread to close the socket, if it could.
            numbers.append(sock.fileno())
            shutdown(sock, how)

        self.theirs.sendall(b"x")
        self.socket.before = lambda: (reads.set(), go_on.wait(SECONDS))
        number = self.socket.fileno()
        with ThreadPoolExecutor(1) as other, mock.patch.object(socket.socket, "shutdown", slow):
            reading = other.submit(run, self.connection.receive())
            self.assertTrue(reads.wait(SECONDS))
            self.connection.close()
            self.assertEqual(reading.result(SECONDS), b"x")
        self.assertEqual(set(numbers), {number}, "it was the number of the socket each time")
        self.assertEqual(self.socket.fileno(), -1)

    def test_between_two_calls(self):
        """Nobody is there who could close it later."""
        self.theirs.sendall(b"x")
        self.assertEqual(run(self.connection.receive()), b"x")
        self.assertNotEqual(self.socket.fileno(), -1)
        self.close_it(by_another_thread=True)
        self.assertEqual(self.socket.fileno(), -1)
        with self.assertRaises(TransportError):
            run(self.connection.receive())
        self.assert_untouched()


class RealStreams(Closing):
    """Their readers wait for a server that says nothing more, without TLS and with it."""

    @classmethod
    def setUpClass(cls) -> None:
        directory = new_directory()
        key, certificate = directory / "key.pem", directory / "certificate.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", key, "-out", certificate,
                        "-days", "2", "-subj", "/CN=localhost"], check=True, capture_output=True)
        cls.tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        cls.tls.load_cert_chain(certificate, key)
        cls.trusting = ssl.create_default_context(cafile=str(certificate))
        cls.trusting.check_hostname = False  # The certificate is for a name, and a `Stub` has only an address.
        cls.trusting.sslsocket_class = ObservedTLS

    def check(self, test: Callable[[Any, Any], None], *kinds: Optional[ssl.SSLContext], times: int = 1) -> None:
        """Runs a test that closes a stream, given with its socket. The first piece of it has been read."""
        for tls in kinds:
            silent = Silent(stream(chunk("Hel")))
            with self.subTest(tls=bool(tls)), Stub(silent, tls=tls) as stub:
                client = Client(stub.url, model=MODEL, ssl_context=self.trusting, timeout=SECONDS)
                for _ in range(times):
                    silent.left.clear()
                    pieces = client.chat_stream("Hi")
                    self.assertEqual(next(pieces).text, "Hel")
                    sock = pieces._reply._connection._socket
                    test(pieces, sock)
                    self.assertTrue(silent.left.wait(SECONDS), "the server sees that nobody waits any more")
                    self.assertEqual(sock.fileno(), -1)
                    self.assertEqual((list(pieces), pieces.answer.text), ([], "Hel"))
                    self.assert_untouched()

    def close_as_it_reads(self, pieces: Any, sock: Any) -> None:
        sock.before = lambda: self.close(pieces, sock)
        self.assertEqual(list(pieces), [])

    def test_another_thread_closes_it(self):
        """Which of the two is the faster one then is up to the machine, so this comes a few times. One thread reads them all."""

        def test(pieces: Any, sock: Any) -> None:
            reading = other.submit(list, pieces)
            wait_until(lambda: pieces._waiting.locked() or reading.done())
            time.sleep(0.002)  # It waits for the server now.
            self.assertFalse(reading.done(), "it has no reason to end")
            self.close(pieces, sock)
            self.assertEqual(reading.result(SECONDS), [], "it is at its end, and that is no error")

        with ThreadPoolExecutor(1) as other:
            self.check(test, None, self.tls, times=30)

    def test_a_signal_handler_closes_it(self):
        """In the thread that reads, which goes on with its call after that."""

        def test(pieces: Any, sock: Any) -> None:
            before = signal.signal(signal.SIGUSR1, lambda *_: self.close(pieces, sock))
            timer = threading.Timer(0.05, signal.pthread_kill, (threading.get_ident(), signal.SIGUSR1))
            timer.start()
            try:
                self.assertEqual(list(pieces), [])
            finally:
                timer.join()
                signal.signal(signal.SIGUSR1, before)

        self.check(test, None, self.tls)

    def test_it_is_closed_when_it_is_about_to_read(self):
        """The TLS that `SSLSocket.recv` has found has to be there still when it reads."""
        self.check(self.close_as_it_reads, self.tls)

    def test_the_next_stream_of_the_same_thread(self):
        """OpenSSL keeps its errors by thread. One that is left there would end the next stream that has to wait."""
        with Stub(Silent(stream(chunk("Hel"))), tls=self.tls) as stub:
            with Client(stub.url, model=MODEL, ssl_context=self.trusting, timeout=SECONDS).chat_stream("Hi") as healthy:
                next(healthy)
                self.check(self.close_as_it_reads, self.tls)
                healthy._reply._connection._socket.settimeout(0.1)
                with self.assertRaises(TimedOut):
                    next(healthy)


if __name__ == "__main__":
    unittest.main()
