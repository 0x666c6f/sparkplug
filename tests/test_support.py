#!/usr/bin/env python3
"""What support.py gives the other tests: a server that leaves nothing behind and hides no mistake, programs and directories
that do not outlive their test, and a way to wait. If one of these is wrong, a test elsewhere fails now and then, and nobody
sees why.

    python3 -B -m unittest discover -s tests -p 'test_support.py'
"""
import errno
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import support
from support import PATIENCE, Mock, heed_signals, own_directory, program, size, until

POST = b"POST /x HTTP/1.1\r\nHost: x\r\nContent-Length: %b\r\n\r\n%b"


def ask(server, method="GET", path="/", body=None):
    """One request on a connection of its own: the status, the body, and whether the server ends the connection."""
    connection = http.client.HTTPConnection(*server.address, timeout=PATIENCE)
    try:
        connection.request(method, path, body)
        response = connection.getresponse()
        return response.status, response.read(), response.getheader("Connection") == "close"
    finally:
        connection.close()


class Case(unittest.TestCase):
    def connect(self, server, said=b""):
        """A connection on which `said` was sent."""
        connection = socket.create_connection(server.address, timeout=PATIENCE)
        self.addCleanup(connection.close)
        connection.sendall(said)
        return connection

    def everything(self, connection):
        """What comes on it until the server ends it."""
        return b"".join(iter(lambda: connection.recv(1 << 16), b""))


class Answers(Case):
    def test_what_a_request_says(self):
        deep = b"[" * 200_000
        bodies = {b"": None, b'{"a": [1, null]}': {"a": [1, None]}, b"0": 0, b'{"a": ': b'{"a": ', b"\xff\xfe": b"\xff\xfe", deep: deep}
        with Mock(lambda request: (200, request.method)) as server:
            for body in bodies:
                self.assertEqual(ask(server, "POST", "/a?b=c", body)[:2], (200, b"POST"))
            for method in ("GET", "PUT", "DELETE"):
                self.assertEqual(ask(server, method)[1], method.encode())
        self.assertEqual([request.body for request in server.seen], [*bodies.values(), None, None, None])
        self.assertEqual((server.paths()[0], server.seen[0].headers["content-length"]), ("/a?b=c", "0"))

    def test_what_can_be_said(self):
        said = {"/json": (201, {"ü": None}), "/text": (503, "ü"), "/none": (200, ""), "/raw": b"HTTP/1.1 299 x\r\n\r\nraw"}
        said["/pieces"] = (200, iter([b"one", b"", b"two"]))
        with Mock(lambda request: said[request.path]) as server:
            self.assertEqual(ask(server, path="/json"), (201, json.dumps({"ü": None}).encode(), False))
            self.assertEqual(ask(server, path="/text"), (503, "ü".encode(), False))
            self.assertEqual(ask(server, path="/none"), (200, b"", False))
            # An empty piece is not the end.
            self.assertEqual(ask(server, path="/pieces"), (200, b"onetwo", True))
            self.assertEqual(ask(server, path="/raw")[:2], (299, b"raw"))

    def test_an_answer_that_is_broken_off(self):
        def breaks():
            yield b"one"
            raise ConnectionAbortedError

        with Mock(lambda _: (200, breaks())) as server:
            with self.assertRaises(http.client.IncompleteRead) as caught:
                ask(server)
            self.assertEqual(caught.exception.partial, b"one")

    def test_a_connection_is_good_for_many_requests(self):
        with Mock(lambda request: (200, request.path)) as server:
            connection = http.client.HTTPConnection(*server.address, timeout=PATIENCE)
            self.addCleanup(connection.close)
            for path in ("/a", "/b", "/c"):
                connection.request("POST", path, "{}")
                self.assertEqual(connection.getresponse().read(), path.encode())
            self.assertEqual(len(server.open), 1)

    def test_a_body_that_is_too_large_gets_its_answer(self):
        # Some megabytes are more than what fits on the way: a server that just closed would reset the connection.
        with Mock(lambda request: (413 if request.body is Mock.TOO_LARGE else 200, "so"), most=10) as server:
            self.assertEqual(ask(server, "POST", body=b"0123456789"), (200, b"so", False))
            self.assertEqual(ask(server, "POST", body=b"0123456789a"), (413, b"so", True))
            self.assertEqual(ask(server, "POST", body=b"x" * (8 << 20)), (413, b"so", True))

    def test_a_length_that_is_none(self):
        with Mock(lambda _: (200, "")) as server:
            for length in (b"-5", b"five", b"1.5", b"0x10", b"\xb2"):
                answer = self.everything(self.connect(server, POST % (length, b"hello")))
                self.assertRegex(answer, rb"^HTTP/1.1 400 ")
            self.assertEqual(server.seen, [])

    def test_a_client_that_leaves_in_the_middle(self):
        ended = threading.Event()

        def endless():
            try:
                while True:
                    yield b"more"
            finally:
                ended.set()

        with Mock(lambda _: (200, endless())) as server:
            # Of its request: nobody has to answer that.
            connection = self.connect(server, POST % (b"100", b"hello"))
            until(lambda: server.open)
            connection.close()
            until(lambda: not any(thread.is_alive() for thread in server.open))
            self.assertEqual(server.seen, [])
            # And of its answer: the iterator hears of it at once.
            connection = self.connect(server, b"GET / HTTP/1.1\r\n\r\n")
            self.assertTrue(connection.recv(1))
            connection.close()
            self.assertTrue(ended.wait(PATIENCE))

    def test_many_at_once(self):
        # As they come after a barrier, more than one is there before the server has taken the first.
        clients, together, answers = 64, threading.Barrier(64), []

        def client(i):
            together.wait()
            answers.append(ask(server, "POST", "/", json.dumps(i))[:2])

        with Mock(lambda request: (200, request.body)) as server:
            threads = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(clients)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(PATIENCE)
        self.assertEqual(sorted(answers), sorted((200, b"%d" % i) for i in range(clients)))


class Ends(Case):
    def test_nothing_is_left_of_it(self):
        before = set(threading.enumerate())
        with Mock(lambda request: None if request.path == "/silence" else (200, "")) as server:
            idle = self.connect(server)
            half = self.connect(server, POST % (b"100", b"hello"))
            waiting = self.connect(server, b"GET /silence HTTP/1.1\r\n\r\n")
            kept = self.connect(server, b"GET / HTTP/1.1\r\n\r\n")
            until(lambda: len(server.open) == 4 and len(server.seen) == 2)
        self.assertEqual(set(threading.enumerate()) - before, set())
        for connection in (idle, half, waiting):
            self.assertEqual(self.everything(connection), b"")
        self.assertRegex(self.everything(kept), rb"^HTTP/1.1 200 ")
        with self.assertRaises(ConnectionRefusedError):
            self.connect(server)

    def test_an_answer_that_has_begun_is_given_to_its_end(self):
        begun = threading.Event()

        def answer():
            yield b"one"
            begun.set()
            server.over.wait()
            yield b"two"

        with Mock(lambda _: (200, answer())) as server:
            connection = self.connect(server, b"GET / HTTP/1.1\r\n\r\n")
            self.assertTrue(begun.wait(PATIENCE))
        self.assertTrue(self.everything(connection).endswith(b"3\r\none\r\n3\r\ntwo\r\n0\r\n\r\n"))

    def test_nobody_holds_it_for_ever(self):
        def endless():
            while True:
                yield b"x" * (1 << 20)

        with mock.patch.object(support, "PATIENCE", 4):
            with Mock(lambda _: (200, endless())) as server:
                self.connect(server, b"GET / HTTP/1.1\r\n\r\n")  # and takes nothing
                until(lambda: server.seen)
        # Not even one whose answer listens to nobody. That is a mistake, and is told as one.
        stuck = threading.Event()
        self.addCleanup(stuck.set)
        with mock.patch.object(support, "PATIENCE", 0.4):
            with self.assertRaisesRegex(AssertionError, "1 answers of a mock server have no end"):
                with Mock(lambda _: stuck.wait()) as server:
                    self.connect(server, b"GET / HTTP/1.1\r\n\r\n")
                    until(lambda: server.seen, 60)

    def test_a_mistake_in_the_answer_is_not_the_silence_of_a_server(self):
        for mistake in (ZeroDivisionError, FileNotFoundError, AssertionError):

            def answer(_):
                raise mistake("in the test")

            with self.assertRaisesRegex(mistake, "in the test"):
                with Mock(answer) as server:
                    with self.assertRaises(http.client.RemoteDisconnected):
                        ask(server)
            # What went wrong in the test itself comes first.
            with self.assertRaises(KeyError):
                with Mock(answer) as server:
                    with self.assertRaises(http.client.RemoteDisconnected):
                        ask(server)
                    raise KeyError

    def test_a_port_where_nobody_listens_is_nobody_elses(self):
        server = Mock(lambda _: (200, "now"), listening=False)
        with server:
            with self.assertRaises(ConnectionRefusedError):
                ask(server)
            with socket.socket() as other:
                other.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                with self.assertRaises(OSError) as caught:
                    other.bind(server.address)
                self.assertEqual(caught.exception.errno, errno.EADDRINUSE)
            server.listen()
            self.assertEqual(ask(server)[:2], (200, b"now"))


class Waiting(unittest.TestCase):
    def test_it_gives_what_came(self):
        looks = iter([None, [], 0, "it"])
        self.assertEqual(until(lambda: next(looks)), "it")

    def test_what_does_not_come(self):
        with self.assertRaisesRegex(AssertionError, r"^the bus did not come within 0.1 s$"):
            until(lambda: False, 0.1, what="the bus")

    def test_a_process_that_stood_still_looks_once_more(self):
        clock, looks = iter([0, 1, 1000]), iter([False, True])
        with mock.patch.object(support.time, "monotonic", lambda: next(clock)):
            self.assertTrue(until(lambda: next(looks), 5))


class Programs(unittest.TestCase):
    def test_none_outlives_its_test(self):
        started = []

        class Fails(unittest.TestCase):
            def runTest(self):
                started.append(program(self, ["cat"], stdin=subprocess.PIPE))
                started.append(program(self, ["true"]))
                started[1].wait()
                self.fail("before anybody has thought of them")

        result = unittest.TestResult()
        Fails().run(result)
        self.assertEqual((len(result.failures), result.errors), (1, []))
        self.assertEqual([each.returncode for each in started], [-signal.SIGKILL, 0])
        for each in started:
            self.assertTrue(each.stdout.closed and each.stderr.closed)

    def test_a_directory_goes_although_somebody_still_writes(self):
        remove, late, there = shutil.rmtree, iter(["one line", "another"]), []

        def removes(path, *arguments, **more):
            remove(path, *arguments, **more)
            for line in late:
                Path(path).mkdir()
                Path(path, "log").write_text(line, encoding="utf-8")
                break

        class Fails(unittest.TestCase):
            def runTest(self):
                there.append(own_directory(self, "sparkplug test "))
                self.assertEqual(list(there[0].iterdir()), [])
                self.fail("before anybody has thought of it")

        result = unittest.TestResult()
        with mock.patch.object(shutil, "rmtree", removes):
            Fails().run(result)
        self.assertEqual((len(result.failures), result.errors, next(late, None)), (1, [], None))
        self.assertFalse(there[0].exists())

    def test_a_signal_that_is_ignored_here_is_heeded_by_a_new_one(self):
        def ignored():
            code = "import signal; print(signal.getsignal(signal.SIGHUP) == signal.SIG_IGN)"
            return program(self, [sys.executable, "-c", code]).communicate(timeout=PATIENCE)[0].strip()

        self.addCleanup(signal.signal, signal.SIGHUP, signal.signal(signal.SIGHUP, signal.SIG_IGN))
        self.assertEqual(ignored(), "True")
        put_back = heed_signals()
        self.assertEqual(ignored(), "False")
        put_back()
        self.assertEqual(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)


class Promtool(unittest.TestCase):
    def test_it_is_the_one_that_was_named_or_the_one_on_the_path(self):
        directory = own_directory(self)
        for name in ("promtool", "another"):
            (directory / name).write_text("#!/bin/sh\n", encoding="utf-8")
            (directory / name).chmod(0o755)
        (directory / "empty").mkdir()
        on_the_path, another = str(directory / "promtool"), str(directory / "another")
        for path, named, found in (
            (directory, None, on_the_path),
            (directory, "", on_the_path),
            (directory, another, another),
            (directory, "another", another),
            (directory / "empty", another, another),
            (directory / "empty", None, None),
        ):
            with mock.patch.dict(os.environ, {"PATH": str(path)}):
                os.environ.pop("PROMTOOL", None)
                if named is not None:
                    os.environ["PROMTOOL"] = named
                self.assertEqual(support.promtool(), found, (path.name, named))

    def test_one_that_was_named_and_is_not_there_is_a_mistake(self):
        # Whoever names one wants the alerts played: a test that skipped them would say that all is well.
        directory = own_directory(self)
        (directory / "promtool").write_text("#!/bin/sh\n", encoding="utf-8")
        (directory / "promtool").chmod(0o755)
        (directory / "no-program").write_text("", encoding="utf-8")
        for named in (directory / "none", directory / "no-program", directory, "none-of-this-name"):
            with mock.patch.dict(os.environ, {"PATH": str(directory), "PROMTOOL": str(named)}):
                with self.assertRaisesRegex(AssertionError, r"^PROMTOOL=.* is no program$"):
                    support.promtool()


class Sizes(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual([size(text) for text in ("7", "2KiB", "3MiB", "4GiB", "1TiB")], [7, 2 << 10, 3 << 20, 4 << 30, 1 << 40])
        for wrong in ("", "GiB", "4GB", "4gib", "1.5GiB", "-1", "4 GiB"):
            with self.assertRaises(AttributeError, msg=wrong):
                size(wrong)


if __name__ == "__main__":
    unittest.main()
