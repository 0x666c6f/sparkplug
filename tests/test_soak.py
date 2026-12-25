#!/usr/bin/env python3
"""deploy/soak/soak.py: its parts against a server that says what the test wants, and whole soaks of a stand-in for
`sparkplug` (fake_sparkplug.py) that does well, does badly, or is interrupted.

crates/sparkplug-cli/tests/soak.rs runs it with the real program. These tests need no build.

    python3 -B -m unittest discover -s tests -p 'test_soak.py'
"""
import contextlib
import http.client
import io
import json
import os
import re
import resource
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from support import DEPLOY, PATIENCE, SERVE, SYSTEMD, TESTS, Mock, constant, flags, heed_signals, load, own_directory, program, read, rust, series, taken_by_another_thread, until

SCRIPT = DEPLOY / "soak/soak.py"
soak = load(SCRIPT, "soak")
KEY = "key-of-this-test"


def quietly(call, *arguments):
    """What `call` returns, and what it printed."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        try:
            code = call(*arguments)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue()


class Case(unittest.TestCase):
    def setUp(self):
        self.directory = own_directory(self)

    def server(self, answer, key=None):
        """A mock server, and what the soak knows of a server at its address."""
        there = Mock(answer)
        self.addCleanup(there.__exit__)
        there.__enter__()
        return there, self.api(there, key)

    def nobody(self):
        """What the soak knows of a server that is gone: nobody listens at its address, and nobody else will."""
        gone = Mock(None, listening=False)
        self.addCleanup(gone.__exit__)
        return self.api(gone)

    def api(self, there, key=None):
        api = soak.Api("server 1", there.address, key)
        api.model, api.letter = {"id": "tiny", "max_model_len": 4096}, 97
        return api

    def ended(self, thread):
        thread.join(PATIENCE)
        self.assertFalse(thread.is_alive())


# ---- the parts -----------------------------------------------------------------------------------


class Requests(Case):
    def test_a_call_gives_the_status_and_what_came(self):
        there, api = self.server(lambda r: {"/json": (200, {"a": 1}), "/text": (503, "no JSON"), "/number": (200, "7")}[r.path])
        self.assertEqual(api.call("GET", "/json"), (200, {"a": 1}))
        self.assertEqual(api.call("POST", "/text", {"b": "ü"}), (503, "no JSON"))
        first, second = there.seen
        self.assertEqual((first.method, first.body, second.method, second.body), ("GET", None, "POST", {"b": "ü"}))
        self.assertNotIn("authorization", first.headers)

    def test_a_call_that_gets_no_answer_ends(self):
        # The server says nothing for as long as this test runs: only the client can have ended it.
        _, api = self.server(lambda _: None)
        with self.assertRaises(socket.timeout):
            api.call("GET", "/healthz", timeout=0.3)

    def test_what_is_no_answer_is_an_error_that_the_soak_expects(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 9\r\n\r\n"
        for raw, error in (
            (b"", http.client.RemoteDisconnected),
            (b"220 no web server\r\n", http.client.BadStatusLine),
            (head + b'{"a": ', http.client.IncompleteRead),
            (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\n{", http.client.IncompleteRead),
        ):
            _, api = self.server(lambda _: raw)
            with self.assertRaises(error) as caught:
                api.call("GET", "/metrics")
            self.assertIsInstance(caught.exception, (OSError, http.client.HTTPException), "soak.py catches these two")
        # Headers that stop where the connection ends: for http.client that is a whole answer, a 200 that says nothing.
        for raw in (b"HTTP/1.1 200 OK", b"HTTP/1.1 200 OK\r\n", head[:-2], head[:-9], head[:-2].replace(b"9", b"0")):
            _, api = self.server(lambda _: raw)
            with self.assertRaisesRegex(http.client.RemoteDisconnected, "the headers of the answer end with the connection", msg=raw):
                api.call("GET", "/healthz")
        # Nothing is an answer as well, if the server says so, and what is no UTF-8 can still be shown.
        for raw, said in ((head.replace(b"9", b"0"), ""), (head + b"\xff no text", "\ufffd no text")):
            _, api = self.server(lambda _: raw)
            self.assertEqual(api.call("GET", "/metrics"), (200, said))

    def test_a_refusal_ends_the_soak_and_is_in_its_result(self):
        for status, code in ((400, "context_length_exceeded"), (413, "request_too_large"), (429, "queue_full"), (500, "device_fault")):
            _, api = self.server(lambda _: (status, {"error": {"message": "why", "param": None, "code": code}}))
            with self.assertRaisesRegex(soak.Stop, rf"^server 1 answers a request with {status}: .*{code}"):
                api.ask([], 1)

    def test_the_key_goes_with_every_request(self):
        def answer(request):
            if request.headers.get("authorization") != f"Bearer {KEY}":
                return 401, {"error": {"code": "invalid_api_key"}}
            return 200, {
                "/v1/models": {"data": [{"id": "tiny", "max_model_len": 64}]},
                "/tokenize": {"tokens": [5]},
                "/v1/chat/completions": {"choices": [{"message": {"content": "a"}}], "usage": {}},
            }[request.path]

        _, api = self.server(answer, KEY)
        api.meet()
        self.assertEqual((api.model["id"], api.letter), ("tiny", 5))
        self.assertEqual(api.ask([], 1), (("", "a"), {}))
        # One without it says what is wrong, and not that some key of the answer is missing.
        api.key = None
        with self.assertRaisesRegex(soak.Stop, r"server 1 answers /v1/models with 401: .*invalid_api_key"):
            api.meet()
        with self.assertRaisesRegex(soak.Stop, "server 1 answers a request with 401"):
            api.ask([], 1)

    def test_what_a_chat_request_asks_for(self):
        there, api = self.server(lambda _: (200, {"choices": [{"message": {"reasoning": "so", "content": None}}], "usage": {"prompt_tokens": 3}}))
        messages = [{"role": "user", "content": "hello"}]
        self.assertEqual(api.ask(messages, 24), (("so", ""), {"prompt_tokens": 3}))
        self.assertEqual(there.seen[0].body, {"model": "tiny", "messages": messages, "temperature": 0, "max_tokens": 24})
        # Without a number of tokens, nothing but the context ends the answer.
        body = api.chat(messages, stream=True)
        self.assertEqual((body["logit_bias"], body["stream"], "max_tokens" in body), ({"97": 100}, True, False))
        # The server has both names for it (--reasoning-field).
        for field in ("reasoning", "reasoning_content"):
            self.assertIn(field, rust()["crates/sparkplug-cli/src/cli/serve.rs"])

    def test_the_metrics(self):
        page = '# HELP sparkplug_a A.\n# TYPE sparkplug_a gauge\nsparkplug_a 1\nsparkplug_b{c="d e",f="}"} 2.5e3\n\nsparkplug_n NaN\n'
        _, api = self.server(lambda _: (200, page))
        values = api.metrics()
        self.assertEqual((soak.value(values, "a"), soak.value(values, 'b{c="d e",f="}"}'), len(values)), (1, 2500, 3))
        # A series that has another name now would be a 0 that passes every check.
        with self.assertRaisesRegex(soak.Stop, "/metrics has no sparkplug_c"):
            soak.value(values, "c")
        _, api = self.server(lambda _: (500, "broken"))
        with self.assertRaisesRegex(soak.Stop, "server 1 answers /metrics with 500: broken"):
            api.metrics()


class Streams(Case):
    def stream(self, *pieces, status=200, error=None):
        def answer(_):
            def send():
                yield from pieces
                if error:
                    raise error

            return (status, send()) if status == 200 else (status, *pieces)

        return self.read(answer)

    def read(self, answer):
        _, api = self.server(answer, KEY)
        stream = soak.Stream(api, [{"role": "user", "content": "hello"}])
        self.ended(stream)
        self.assertTrue(stream.begun.is_set(), "whoever waits for the beginning is not left waiting")
        return stream

    def test_one_that_is_complete(self):
        stream = self.stream(
            b": the comment of a server that is busy\n\n",
            b'data: {"choices":[{"delta":{"content":"a"},"finish_reason":null}]}\n\ndata: {"choi',
            b'ces":[{"delta":{},"finish_reason":"length"}]}\n\n',
            b'data: {"choices":[],"usage":{"prompt_tokens":3}}\n\n',
            b"data: [DONE]\n\n",
        )
        self.assertEqual((stream.status, stream.finish, stream.done, stream.error, stream.broke), (200, "length", True, None, None))
        self.assertTrue(stream.told())
        # A client whose connection was reset cannot rely on what it has.
        stream.broke = "ConnectionResetError()"
        self.assertFalse(stream.told())

    def test_one_that_the_server_cuts_off_and_says_so(self):
        stream = self.stream(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', b'data: {"error":{"code":"shutting_down"}}\n\n')
        self.assertEqual((stream.error, stream.done), ("shutting_down", False))
        self.assertTrue(stream.told())

    def test_one_that_just_ends(self):
        # In good order or broken off: without a reason and without [DONE], the client does not know what it has.
        for error in (None, ConnectionAbortedError()):
            stream = self.stream(b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', error=error)
            self.assertEqual((stream.status, stream.done, stream.error), (200, False, None))
            self.assertFalse(stream.told())
        # Nor when there was no server at all.
        stream = soak.Stream(self.nobody(), [], 1)
        self.ended(stream)
        self.assertIn("ConnectionRefusedError", stream.broke)
        self.assertFalse(stream.told())

    def test_one_that_is_refused(self):
        stream = self.stream({"error": {"code": "shutting_down"}}, status=503)
        self.assertEqual((stream.status, stream.error), (503, "shutting_down"))
        self.assertTrue(stream.told())

    def test_one_that_says_what_nobody_understands(self):
        self.assertIn("JSONDecodeError", self.stream("Bad Gateway", status=502).broke)
        self.assertIn("KeyError", self.stream({"detail": "?"}, status=500).broke)
        self.assertIn("KeyError", self.stream(b'data: {"object":"list"}\n\n').broke)

    # An answer as a proxy may pass it on: with a comment between two events, and with letters of more than one byte.
    WHOLE = (
        ": keep-alive\n\n"
        'data: {"choices":[{"delta":{"content":"ü"},"finish_reason":null}]}\n\n'
        ": keep-alive\n\n"
        'data: {"choices":[{"delta":{"content":"\U0001f511"},"finish_reason":null}]}\n\n'
        'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        'data: {"choices":[],"usage":{"prompt_tokens":3}}\n\n'
        "data: [DONE]\n\n"
    ).encode()

    def test_it_does_not_matter_where_the_pieces_end(self):
        # All events in one piece, and pieces that end within a word, a letter, and the line between two events.
        for text in (self.WHOLE, self.WHOLE.replace(b"\n", b"\r\n")):
            for length in (1, 2, 3, 7, 64, len(text)):
                stream = self.stream(*(text[i : i + length] for i in range(0, len(text), length)))
                self.assertEqual((stream.finish, stream.done, stream.error, stream.broke), ("stop", True, None, None), length)
                self.assertTrue(stream.told())

    def test_wherever_it_ends_too_early_nobody_was_told(self):
        # In good order and broken off, behind each line and in the middle of one. Of a last chunk that is missing
        # http.client says nothing if it stands between two others, so what counts is what the events say.
        lines = self.WHOLE.splitlines(True)
        cuts = {len(b"".join(lines[:i])) for i in range(len(lines) - 1)}
        for cut in sorted(cuts | {at + 9 for at in cuts}):
            for error in (None, ConnectionAbortedError()):
                stream = self.stream(self.WHOLE[:cut], error=error)
                self.assertEqual((stream.told(), stream.done, stream.error), (False, False, None), self.WHOLE[:cut])

    def test_the_end_has_two_signs_and_one_is_not_enough(self):
        last, done = b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n', b"data: [DONE]\n\n"
        for pieces, told in (((last, done), True), ((last,), False), ((done,), False), ((), False)):
            self.assertIs(self.stream(*pieces).told(), told, pieces)

    def test_an_error_in_the_middle_is_an_end_as_well(self):
        first, error = b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n', b'data: {"error":{"code":"device_fault"}}\n\n'
        # A server that says [DONE] after that has still said why the answer is not complete.
        for more in ((), (b"data: [DONE]\n\n",)):
            stream = self.stream(first, error, *more)
            self.assertEqual((stream.error, stream.finish, stream.broke, stream.told()), ("device_fault", None, None, True))

    def test_what_stands_between_the_events_says_nothing(self):
        others = (b"\n", b":\n\n", b"event: message\nid: 7\nretry: 10\n", b"data:\n\n", b"data: 7\n\n", b"data: [1]\n\n", b"nothing\n\n")
        stream = self.stream(*others, self.WHOLE, *others)
        self.assertEqual((stream.finish, stream.done, stream.error, stream.broke), ("stop", True, None, None))

    def test_an_event_that_is_malformed_breaks_it(self):
        for line, error in (
            (b'data: {"choices":[{"delta"', "JSONDecodeError"),
            (b'data: {"choices":[{"delta":{}}]} {}', "JSONDecodeError"),
            (b'data: {"choices":{"a":1}}', "KeyError"),
            (b'data: {"error":"a word"}', "TypeError"),
            (b'data: {"error":{"message":"without a code"}}', "KeyError"),
            # A choice that is no object, and brackets that go deeper than Python follows them.
            (b'data: {"choices":[7]}', "AttributeError"),
            (b'data: {"choices":[null]}', "AttributeError"),
            (b'data: {"choices":"ab"}', "AttributeError"),
            (b'data: {"choices":' + b"[" * 100_000, "RecursionError"),
        ):
            with self.subTest(line[:40]):
                stream = self.stream(line + b"\n\n", b"data: [DONE]\n\n")
                self.assertRegex(str(stream.broke), error)
                self.assertFalse(stream.told())

    def test_a_refusal_that_is_malformed_breaks_it(self):
        for said, error in (([7], "TypeError"), ({"error": [7]}, "TypeError"), ({"error": None}, "TypeError"), (7, "TypeError")):
            with self.subTest(said):
                stream = self.stream(said, status=503)
                self.assertRegex(str(stream.broke), error)
                self.assertFalse(stream.told())

    def test_what_is_no_http_breaks_it(self):
        ok = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        for raw, error in (
            (b"", "RemoteDisconnected"),
            (b"\x15\x03\x01 a handshake of something else\r\n\r\n", "BadStatusLine"),
            (b'HTTP/1.1 503 Service Unavailable\r\nContent-Length: 99\r\n\r\n{"error":', "IncompleteRead"),
        ):
            with self.subTest(raw):
                stream = self.read(lambda _: raw)
                self.assertRegex(stream.broke, error)
                self.assertFalse(stream.told())
        # Fewer bytes than were announced, and a chunk without a length. http.client may not mind, but nobody was told.
        for raw in (b"Content-Length: 9999\r\n\r\n" + self.WHOLE[:90], b"Transfer-Encoding: chunked\r\n\r\nno number\r\n" + self.WHOLE):
            self.assertFalse(self.read(lambda _: ok + raw).told(), raw)

    def test_it_begins_with_the_first_word_and_not_with_a_comment(self):
        # The soak ends its servers when all streams have begun: before that there would be nothing to cut off, and
        # nothing any more if it knew of the first word only when it has the last one.
        waits, go, on = (threading.Event() for _ in range(3))
        self.addCleanup(go.set)
        self.addCleanup(on.set)

        def answer():
            yield b": keep-alive\n\n"
            waits.set()
            go.wait()
            yield b'data: {"choices":[{"delta":{"content":"a"}}]}\n\n'
            on.wait()
            yield self.WHOLE

        _, api = self.server(lambda _: (200, answer()), KEY)
        stream = soak.Stream(api, [{"role": "user", "content": "hello"}])
        self.assertTrue(waits.wait(PATIENCE))
        self.assertFalse(stream.begun.wait(0.2))
        go.set()
        self.assertTrue(stream.begun.wait(PATIENCE))
        self.assertFalse(stream.told())
        on.set()
        self.ended(stream)
        self.assertTrue(stream.told())


class Surroundings(Case):
    def rude(self, api):
        rude = soak.Rude(api)
        self.addCleanup(rude.over.set)
        return rude

    def sampler(self, api):
        sampler = soak.Sampler(api, self.directory, 0.05)

        def end():
            sampler.over.set()
            self.ended(sampler)
            sampler.file.close()

        self.addCleanup(end)
        return sampler

    def collector(self):
        """In a soak its thread waits for connections until the process ends. Here it ends with the test."""
        collector, threads = soak.Collector(), []
        serve = collector.serve

        def until_it_is_closed():
            threads.append(threading.current_thread())
            with contextlib.suppress(OSError):
                serve()

        def close():
            with contextlib.suppress(OSError):  # it does not listen yet
                collector.socket.shutdown(socket.SHUT_RDWR)
            collector.socket.close()
            for thread in threads:
                self.ended(thread)

        collector.serve = until_it_is_closed
        self.addCleanup(close)
        return collector

    def test_rude_clients(self):
        there, api = self.server(lambda _: (200, iter([b'data: {"choices":[]}\n\n'] * 3)), KEY)
        rude = self.rude(api)
        until(lambda: rude.count > 9)
        rude.over.set()
        self.ended(rude)
        asked = [request for request in there.seen if request.method == "POST"]
        self.assertTrue(asked)
        for request in asked:
            self.assertEqual((request.headers["authorization"], request.body["max_tokens"]), (f"Bearer {KEY}", 200))
        # A server that is gone does not end them: the soak has other checks for that.
        rude = self.rude(self.nobody())
        until(lambda: rude.count > 2)
        self.assertTrue(rude.is_alive())
        rude.over.set()
        self.ended(rude)

    def test_the_collector(self):
        collector = self.collector()
        host, port = collector.address.split(":")

        def connect():
            connection = socket.create_connection((host, int(port)), timeout=PATIENCE)
            self.addCleanup(connection.close)
            return connection

        def post():
            connection.sendall(b"POST /v1/traces HTTP/1.1\r\ncontent-LENGTH: 7\r\n\r\n\r\nspans")
            return connection.recv(4096).split(b"\r\n")[0]

        with self.assertRaises(ConnectionRefusedError):
            connect()
        collector.become("hang")
        connection = connect()
        connection.settimeout(0.3)
        with self.assertRaises(socket.timeout):
            post()
        # Whoever still waits when it answers again gets that answer, and may go on with the same connection.
        collector.become(503)
        connection.settimeout(PATIENCE)
        self.assertTrue(connection.recv(4096).startswith(b"HTTP/1.1 503 "))
        self.assertEqual((post(), collector.answered), (b"HTTP/1.1 503 x", 0))
        collector.become(200)
        self.assertEqual([post(), post()], [b"HTTP/1.1 200 x"] * 2)
        until(lambda: collector.answered == 2)

    def test_a_disk_of_its_own_is_filled_to_the_last_block_and_emptied(self):
        room = left = (5 << 30) + 4096 * 3 + 17

        def fallocate(_, at, length):
            nonlocal left
            if length > left:
                raise OSError(28, "No space left on device")
            left -= length
            return at

        disk = soak.Disk(self.directory)
        kept = self.directory / "prefixes"
        kept.write_bytes(b"of the server")
        with mock.patch.object(soak.os, "posix_fallocate", fallocate):
            disk.full(None)
        self.assertLess(left, 4096, f"of {room}")
        self.assertTrue((self.directory / "filling").exists())
        for _ in range(2):  # the second time, as at the start of a soak, there is nothing to do
            disk.relieved()
            self.assertEqual(list(self.directory.iterdir()), [kept])

    def test_without_one_no_file_of_the_server_takes_a_byte(self):
        child = program(self, ["cat"], stdin=subprocess.PIPE)
        server = types.SimpleNamespace(process=child, alive=lambda: child.poll() is None)
        before = resource.prlimit(child.pid, resource.RLIMIT_FSIZE)
        disk = soak.Disk(None)
        disk.full(server)
        self.assertEqual(resource.prlimit(child.pid, resource.RLIMIT_FSIZE), (0, before[1]))
        disk.relieved(server)
        self.assertEqual(resource.prlimit(child.pid, resource.RLIMIT_FSIZE), (before[1], before[1]))
        disk.relieved()  # at the end nobody knows which server it was, and all are gone

    def test_the_samples(self):
        well = [True]
        page = 'sparkplug_process_memory_bytes{kind="committed"} 5\nsparkplug_queue_depth 3\n'
        _, api = self.server(lambda r: (200, page) if r.path == "/metrics" else (200 if well[0] else 500, {"status": "ready"}))
        api.started, api.alive = time.monotonic(), lambda: True
        sampler = self.sampler(api)
        until(lambda: len(sampler.samples) > 3)
        self.assertEqual(sampler.problems, [])
        well[0] = False
        until(lambda: sampler.problems)
        samples = sampler.finish()
        self.assertEqual(sampler.problems[0], "/healthz: 500 {'status': 'ready'}")
        self.assertEqual(samples[-1][1]["sparkplug_queue_depth"], 3, "the checks have the whole page")
        lines = [json.loads(line) for line in read(self.directory / "samples.jsonl").splitlines()]
        self.assertEqual(len(lines), len(samples))
        for line in lines:
            self.assertEqual(set(line), {"t", 'sparkplug_process_memory_bytes{kind="committed"}'})

    def test_a_200_is_no_health_without_the_word_of_a_server_that_is_ready(self):
        # Whoever else has the port may have a 200 as well, and a server that drains should not have one.
        said = [{"status": "ready", "state": "Busy", "queue_depth": 3}]
        _, api = self.server(lambda r: (200, "sparkplug_queue_depth 3\n") if r.path == "/metrics" else (200, said[0]))
        api.started, api.alive = time.monotonic(), lambda: True
        sampler = self.sampler(api)
        until(lambda: len(sampler.samples) > 3)
        self.assertEqual(sampler.problems, [])
        for other, told in (
            ({"status": "draining"}, "/healthz: 200 {'status': 'draining'}"),
            ({"state": "ready"}, "/healthz: 200 {'state': 'ready'}"),
            (["ready"], "/healthz: 200 ['ready']"),
            ("ready", "/healthz: 200 ready"),
            ("", "/healthz: 200 "),
            ("<html>" + "It works! " * 100, "/healthz: 200 <html>" + ("It works! " * 100)[:194]),
        ):
            del sampler.problems[:]
            said[0] = other
            until(lambda: len(sampler.problems) > 1)
            self.assertEqual(sampler.problems[-1], told)

    def test_the_samples_go_on_after_an_answer_that_no_parser_follows(self):
        # Brackets a hundred thousand deep. An error that the thread does not expect ends it without a word, and the soak
        # judges what it has up to there.
        deep = [True]
        _, api = self.server(lambda r: (200, "sparkplug_queue_depth 3\n") if r.path == "/metrics" else (200, "[" * 100_000 if deep[0] else {"status": "ready"}))
        api.started, api.alive = time.monotonic(), lambda: True
        died = []
        with mock.patch.object(threading, "excepthook", lambda given: died.append(given.exc_type.__name__)):
            sampler = self.sampler(api)
            until(lambda: sampler.problems or died)
            self.assertEqual(died, [], "the thread that takes the samples")
            self.assertRegex(sampler.problems[0], r"^/healthz or /metrics: RecursionError\(")
            deep[0], taken = False, len(sampler.samples)
            until(lambda: len(sampler.samples) > taken + 2)
            self.assertTrue(sampler.is_alive())

    def test_the_samples_of_a_server_that_is_gone(self):
        there, api = self.server(lambda _: (200, "sparkplug_queue_depth 3\n"))
        lives, asked = [True], []
        api.started, api.alive = time.monotonic(), lambda: asked.append(lives[-1]) or lives[-1]
        sampler = self.sampler(api)
        there.__exit__()
        until(lambda: sampler.problems)
        self.assertRegex(sampler.problems[0], r"^/healthz or /metrics: Connection\w+Error\(")
        # That a process has ended is told by its exit code, and not by each request that it does not answer.
        lives.append(False)
        until(lambda: asked.count(False) > 3)
        self.assertEqual(len(sampler.problems), asked.count(True))

    def test_what_does_not_come(self):
        looks = iter([False, False, True])
        self.assertTrue(soak.becomes(lambda: next(looks), PATIENCE))
        self.assertFalse(soak.becomes(lambda: False, 0.2))
        self.assertTrue(soak.becomes(lambda: True, 0), "it looks at least once")
        self.assertEqual((soak.ended(3), soak.ended(-9)), ("exit code 3", "signal 9"))


class Judging(Case):
    """What a check says to figures that are good or bad."""

    def memory(self, reference=True, minutes=30, committed=0, anonymous=0, late=0, available=0, without=None, graphs=None):
        """The verdicts on a server whose memory grew by so many MiB: to the peak, since the middle, and the machine's.
        `graphs`: what the step graphs take on each of the three pages."""
        plan = {"weights": 1000, "slots": 100, "checkpoints": 50, "ram_tier": 20, "ssd_cache": 10, "scratch": 20}

        def page(now, committed, anonymous, available):
            lines = {f'memory_plan_bytes{{part="{part}"}}': n for part, n in plan.items()}
            lines.update({'process_memory_bytes{kind="committed"}': 4000 + committed, 'process_memory_bytes{kind="anonymous"}': 1000 + anonymous})
            lines['unified_memory_bytes{kind="available"}'] = 60000 + available
            if graphs:
                lines["step_graph_host_bytes"] = graphs[now]
            return now, {f"sparkplug_{name}": n * soak.MIB for name, n in lines.items() if name != without}

        samples = [page(0, 0, 0, 0), page(1, committed, anonymous - late, 0), page(2, committed, anonymous, available)]
        result = soak.Result(self.directory)
        o = types.SimpleNamespace(reference=reference, minutes=minutes)
        quietly(soak.memory, o, result, None, samples, samples[0][1])
        return {check["check"]: check["verdict"] for check in result.checks}

    def test_memory(self):
        well = {"committed memory": "ok", "anonymous memory": "ok", "anonymous memory, second half": "ok", "the machine": "note"}
        self.assertEqual(self.memory(), well)
        # The reference backend touches the 200 MiB of its plan when they are first used; a device has them from the start,
        # but for the 10 MiB of the SSD prefix cache's buffers.
        self.assertEqual(self.memory(anonymous=400), well)
        self.assertEqual(self.memory(anonymous=460)["anonymous memory"], "FAIL")
        self.assertEqual(self.memory(anonymous=266, reference=False)["anonymous memory"], "ok")
        self.assertEqual(self.memory(anonymous=267, reference=False)["anonymous memory"], "FAIL")
        self.assertEqual(self.memory(committed=257)["committed memory"], "FAIL")
        self.assertEqual(self.memory(anonymous=70, late=65)["anonymous memory, second half"], "FAIL")
        # In a short soak of the reference backend everything is used for the first time.
        self.assertNotIn("anonymous memory, second half", self.memory(minutes=1))
        # A leak on the device shows in the machine's memory alone.
        self.assertEqual(self.memory(available=-513, reference=False)["the machine"], "FAIL")
        self.assertEqual(self.memory(available=-511, reference=False)["the machine"], "note")

    def test_the_step_graphs_are_no_growth(self):
        grown = {"committed": 600, "anonymous": 600, "late": 200, "reference": False}
        judged = ("committed memory", "anonymous memory", "anonymous memory, second half")
        verdicts = lambda **more: [self.memory(**grown, **more)[check] for check in judged]  # noqa: E731
        # All of it is theirs; a server that does not say so is judged as before.
        self.assertEqual(verdicts(graphs=(0, 400, 600)), ["ok"] * 3)
        self.assertEqual(verdicts(), ["FAIL"] * 3)
        # What they took before the first request is no growth either way, and what they do not explain is.
        self.assertEqual(verdicts(graphs=(300, 400, 600)), ["FAIL", "FAIL", "ok"])
        self.assertEqual(verdicts(graphs=(0, 500, 600)), ["ok", "ok", "FAIL"])
        # They come out of the machine's memory as well.
        self.assertEqual(self.memory(available=-600, reference=False, graphs=(0, 100, 200))["the machine"], "note")
        self.assertEqual(self.memory(available=-600, reference=False, graphs=(0, 100, 180))["the machine"], "FAIL")

    def test_memory_that_nobody_can_see_is_not_good(self):
        for without in ('memory_plan_bytes{part="slots"}', 'process_memory_bytes{kind="anonymous"}', 'unified_memory_bytes{kind="available"}'):
            with self.assertRaisesRegex(soak.Stop, re.escape(f"/metrics has no sparkplug_{without}")):
                self.memory(without=without)

    def test_the_result(self):
        result = soak.Result(self.directory)
        result.facts["minutes"] = 30
        _, said = quietly(lambda: (result.check("one", True, "1 of 1"), result.add("note", "two", "ä")))
        self.assertRegex(said, r"^ +0\.\d s  ok    one: 1 of 1\n +0\.\d s  note  two: ä\n$")
        self.assertEqual(quietly(result.close)[0], 0)
        quietly(result.check, "three", False, "why")
        code, said = quietly(result.close)
        self.assertEqual(code, 1)
        self.assertIn("FAILED: three\n", said)
        written = json.loads(read(self.directory / "soak.json"))
        self.assertEqual((written["ok"], written["minutes"], len(written["checks"])), (False, 30, 3))
        self.assertEqual(written["checks"][2], {"check": "three", "verdict": "FAIL", "detail": "why"})


class Options(Case):
    def setUp(self):
        super().setUp()
        self.artifact = self.directory / "a.splug"
        self.artifact.write_bytes(b"")

    def options(self, *words):
        with mock.patch.object(sys, "argv", ["soak.py", *map(str, words)]):
            return quietly(soak.options)

    def test_help(self):
        code, said = self.options("--help")
        self.assertEqual(code, 0)
        for word in ("ARTIFACT.splug", "--minutes", "--clients", "--out", "--disk", "--sparkplug", "FLAGS-OF-SERVE", "soak.json"):
            self.assertIn(word, said)

    def test_what_stands_behind_the_dashes_is_for_the_server(self):
        o, _ = self.options(self.artifact, "--sparkplug", "/bin/true", "--out", self.directory / "new/out", "--", "--clients", "9", "--api-key", KEY)
        self.assertEqual((o.minutes, o.clients, o.flags, o.key), (30, 8, ["--clients", "9", "--api-key", KEY], KEY))
        self.assertTrue(o.out.is_dir())

    def test_the_key_among_the_flags(self):
        for flags, key in (([], None), (["--api-key", "a"], "a"), (["--api-key=a=b"], "a=b"), (["--api-key"], None), (["--api-keys", "a"], None)):
            self.assertEqual(soak.flag(flags, "--api-key"), key, flags)

    def test_what_cannot_be_a_soak(self):
        good = (self.artifact, "--sparkplug", "/bin/true", "--out", self.directory / "out")
        for wrong, said in (
            ((*good, "--minutes", "0"), "--minutes"),
            ((*good, "--minutes", "-5"), "--minutes"),
            ((*good, "--minutes", "nan"), "--minutes"),
            ((*good, "--minutes", "inf"), "--minutes"),
            ((*good, "--clients", "0"), "--clients: 1 to 16"),
            ((*good, "--clients", "17"), "--clients: 1 to 16"),
            ((*good, "--disk", self.directory), "not a file system of its own"),
            ((*good, "--out", self.artifact / "out"), "--out: "),
            ((self.directory / "none", "--sparkplug", "/bin/true"), "there is no such artifact"),
            ((self.directory, "--sparkplug", "/bin/true"), "there is no such artifact"),
            ((self.artifact, "--sparkplug", self.directory / "none"), "there is no sparkplug binary"),
            ((), "artifact"),
        ):
            code, text = self.options(*wrong)
            self.assertEqual(code, 2, wrong)
            self.assertIn(said, text)
        self.assertEqual([path.name for path in self.directory.iterdir()], ["a.splug"], "and nothing is left of the try")


class Figures(unittest.TestCase):
    """What the script knows of the server without asking it. After a change there it would give up too early, or judge
    what it cannot see."""

    def test_the_times(self):
        def of(*names):
            return sum(constant("crates/sparkplug-cli/src/serve.rs", name) for name in names)

        self.assertGreaterEqual(soak.DRAIN_MARGIN, of("SAVE_GRACE", "CHECK_GRACE", "CLOSE_GRACE"))
        self.assertGreaterEqual(soak.GONE, of("FAULT_EXIT", "CLOSE_GRACE"))
        self.assertIn(f"\nTimeoutStartSec={soak.READY}\n", read(SYSTEMD / "sparkplug.service"))

    def test_the_room_that_the_prefix_cache_leaves_on_a_drive(self):
        (shift,) = re.findall(r"\bmin_free_bytes: 16 << (\d+),", rust()["crates/sparkplug-ssd-cache/src/store/mod.rs"])
        self.assertEqual(soak.CACHE_RESERVE, 16 << int(shift))

    def test_as_many_clients_as_the_server_has_slots(self):
        (slots,) = [flag for flag in flags()["--max-concurrency"] if flag.file.endswith("cli/serve.rs")]
        self.assertEqual(slots.range, (1, 16), "soak.py names it, in --clients")

    def test_the_report_of_its_clients(self):
        # crates/sparkplug-cli/src/bench/soak.rs writes it: what every report has, and what is the soak's own.
        source = rust()["crates/sparkplug-cli/src/bench/soak.rs"]
        fields = set(re.findall(r'\bsoak(?:\.get\(|\[)[\'"](\w+)[\'"]', read(SCRIPT))) | {"scenarios"}
        self.assertGreaterEqual(fields, {"requests", "tokens", "errors", "error_lines", "drift_pct"})
        for field in fields:
            self.assertRegex(source, rf'b\.insert\("{field}"\.into\(\), ', field)


# ---- whole soaks ---------------------------------------------------------------------------------


class Whole:
    """A soak of the stand-in, in a directory of its own, that runs while the test does something else."""

    def __init__(self, faults="", *own, flags=(), variables=None, constants=None, first="", before=None, through=()):
        # If something goes wrong before there is a process, it is gone with this object.
        self.temporary = tempfile.TemporaryDirectory(prefix="sparkplug-soak-test-")
        self.directory = Path(self.temporary.name)
        self.out = self.directory / "out"
        self.out.mkdir()
        if before:
            before(self)
        artifact = self.directory / "a.splug"
        artifact.write_bytes(b"")
        # Through a script of its own: in a checkout nobody has to be able to start the stand-in.
        program = self.directory / "sparkplug"
        stand_in = f"{shlex.quote(sys.executable)} -B {shlex.quote(str(TESTS / 'fake_sparkplug.py'))}"
        program.write_text(f'#!/bin/sh\nexec {stand_in} "$@"\n', encoding="utf-8")
        program.chmod(0o755)
        script = [str(SCRIPT)]
        if constants or first:
            # The same script with less patience, or with something that `first` does before it.
            code = f"import sys; sys.path.insert(0, {str(TESTS)!r}); import support; soak = support.load({str(SCRIPT)!r}, 'soak')"
            script = ["-c", f"{code}; vars(soak).update({constants or {}!r})\n{first}\nsys.exit(soak.main())"]
        command = [*through, sys.executable, "-B", *script, str(artifact), "--sparkplug", str(program), "--out", str(self.out)]
        env = {**os.environ, "FAKE": faults, "FAKE_CALLS": str(self.directory / "calls"), **(variables or {})}
        pipes = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        self.process = subprocess.Popen([*command, "--minutes", "0.1", *own, "--", *flags], env=env, text=True, **pipes)
        # It takes a quarter of a minute, and some minutes where many others want the processor.
        self.deadline = time.monotonic() + 300
        self.said = None

    def end(self):
        """Waits for its end: the exit code. One that hangs gets -9, which no test expects."""
        if self.said is None:
            try:
                said = self.process.communicate(timeout=max(1, self.deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                self.process.kill()
                said = self.process.communicate()
            self.said = "".join(filter(None, said))
        return self.process.returncode

    def calls(self):
        """How often the program was started, and with what."""
        file = self.directory / "calls"
        # A line without its end is still on its way.
        return [json.loads(line) for line in read(file).splitlines(True) if line.endswith("\n")] if file.exists() else []

    def started(self, times):
        """Waits until the program was started so often: 1 for the recorder, 2 for a server, 3 for the clients. A soak that
        has ended before starts nothing more, and the test will see what it said."""
        until(lambda: len(self.calls()) >= times or self.process.poll() is not None)

    def running(self):
        """What it has started and is still there, also what did not come as far as to `calls`: the directory stands in the
        command line of each."""
        found = []
        for process in Path("/proc").glob("[0-9]*"):
            with contextlib.suppress(OSError):  # it has ended in this moment
                if str(self.directory).encode() in (process / "cmdline").read_bytes():
                    found.append(int(process.name))
        return found

    def result(self):
        return json.loads(read(self.out / "soak.json"))

    def verdicts(self):
        return {check["check"]: check["verdict"] for check in self.result()["checks"]}

    def remove(self):
        if self.said is None:
            # It ends its own children, also one that has just been started.
            self.process.terminate()
            try:
                self.process.communicate(timeout=PATIENCE)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.communicate()
        for pid in self.running():
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        until(lambda: not self.running(), what="the end of what a soak has left behind")
        self.temporary.cleanup()


def left_by_another(whole):
    """What an earlier soak and somebody else have left in the directory."""
    for name in ("soak.json", "bench.json", "server-1.log", "server-9.log", "server-notes.log", "notes.txt"):
        (whole.out / name).write_text("old", encoding="utf-8")


LONG = {}


def setUpModule():
    """Starts the soaks that take ten seconds. They run side by side, and beside the tests that take none."""
    unittest.addModuleCleanup(heed_signals())

    def start(name, *arguments, **more):
        LONG[name] = Whole(*arguments, **more)
        unittest.addModuleCleanup(LONG[name].remove)

    # What the shell of the caller may have for a server of its own. Nothing of it is meant for these.
    shell = {"SPARKPLUG_API_KEY": "of-the-shell", "SPARKPLUG_MAX_CONCURRENCY": "77", "SPARKPLUG_CONFIG": "/nowhere"}
    # As many clients as a server has slots, and one.
    start("well", "", "--clients", "16", flags=["--api-key", KEY], variables=shell, before=left_by_another)
    start("alone", "", "--clients", "1")
    start("badly", "leaks,bad-bench,panics,forgets", "--clients", "2")
    start("worse", "wrong,fails,silent,cuts,takes-late,bad-exit,changes", "--clients", "2")
    start("dying", "dies", "--clients", "2")


class WholeSoaks(unittest.TestCase):
    def setUp(self):
        self.well, self.alone, self.badly, self.worse, self.dying = (LONG[name] for name in ("well", "alone", "badly", "worse", "dying"))

    def test_a_server_that_does_well(self):
        whole = self.well
        self.assertEqual(whole.end(), 0, whole.said)
        self.assertRegex(whole.said, r"everything held\n +[\d.]+ s  logs, samples and soak\.json: .*/out\n$")
        result, verdicts = whole.result(), whole.verdicts()
        self.assertEqual((result["ok"], result["minutes"], result["max_concurrency"], len(result["ready_s"])), (True, 0.1, 16, 4))
        self.assertGreater(result["clients"]["requests"], 0)
        # With less than 17 GiB free on this file system the soak does not judge the SSD prefix cache.
        by_room = {"the server saves when it is idle", "full disk", "prefix cache after a restart", "prefix cache after a kill"}
        self.assertEqual({name for name, verdict in verdicts.items() if verdict != "ok"} - by_room, {"speed", "the machine"})
        for name in ("errors", "invariants", "self-checks", "trace collector", "streams in a drain", "whoever comes in a drain", "log of server 4"):
            self.assertEqual(verdicts[name], "ok")

    def test_its_directory(self):
        self.assertEqual(self.well.end(), 0, self.well.said)
        # The files of the soak before it are gone, somebody else's are not, and the cache went with its servers.
        files = sorted(path.name for path in self.well.out.iterdir())
        logs = [f"server-{i}.log" for i in (1, 2, 3, 4)]
        self.assertEqual(files, sorted(["answers.json", "bench.json", "bench.log", "notes.txt", "samples.jsonl", "server-notes.log", "soak.json", *logs]))
        self.assertIn("listening on 127.0.0.1:", read(self.well.out / "server-1.log"))
        for line in read(self.well.out / "samples.jsonl").splitlines():
            for name in json.loads(line):
                self.assertTrue(name == "t" or soak.Sampler.KEPT.match(name), name)

    def test_nothing_of_the_callers_shell_reaches_the_server(self):
        self.assertEqual(self.well.end(), 0, self.well.said)
        recorder, *rest = self.well.calls()
        self.assertIn("--self-check-record", recorder["arguments"])
        self.assertEqual([call["arguments"][0] for call in rest], ["serve", "bench", "serve", "serve", "serve"])
        for call in self.well.calls():
            clients = call["arguments"][0] == "bench"
            # The clients have the key, and not where a list of processes shows it.
            self.assertEqual(call["variables"], {"SPARKPLUG_API_KEY": KEY} if clients else {})
            self.assertEqual(KEY in call["arguments"], not clients)

    def test_a_single_client(self):
        self.assertEqual(self.alone.end(), 0, self.alone.said)
        self.assertEqual(self.alone.verdicts()["streams in a drain"], "note", "there was none, and that is no success")

    def test_a_server_that_does_badly(self):
        whole = self.badly
        self.assertEqual(whole.end(), 1, whole.said)
        verdicts = whole.verdicts()
        by_room = [verdicts.pop(f"prefix cache after a {what}") for what in ("restart", "kill")]
        self.assertIn(by_room, (["FAIL"] * 2, ["note"] * 2))
        logs = {f"log of server {i}" for i in (1, 2, 3, 4)}
        failed = {name for name, verdict in verdicts.items() if verdict == "FAIL"}
        self.assertEqual(failed, {"errors", "invariants", "committed memory", "anonymous memory"} | logs)
        self.assertFalse(whole.result()["ok"])
        self.assertIn("stream 7: cut off", whole.said)
        self.assertIn("a token twice", whole.said)
        # The cache may say why: it stays, and the last line says where.
        (cache,) = whole.out.glob("prefixes-*")
        self.assertRegex(whole.said, rf"its SSD prefix cache, for whoever looks into it: {re.escape(str(cache))}\n$")

    def test_a_server_that_does_worse(self):
        # Each of these checks has seen a server that does not pass it.
        whole = self.worse
        self.assertEqual(whole.end(), 1, whole.said)
        failed = {check["check"]: check["detail"] for check in whole.result()["checks"] if check["verdict"] == "FAIL"}
        steady = {"self-check on request", "self-checks", "the server's own count", "trace collector"}
        stopped = {"drain of an idle server", "drain", "streams in a drain", "whoever comes in a drain", "last drain"}
        self.assertEqual(set(failed), steady | stopped | {"answers after a restart", "answers after a kill"})
        self.assertRegex(failed["self-check on request"], "^500 .*self_check_failed")
        self.assertRegex(failed["drain"], "^exit code 1 after")
        self.assertRegex(failed["whoever comes in a drain"], r"^[1-9]\d* times \[\(200, 'answered'\)\]$")
        self.assertEqual(failed["answers after a restart"], "0 of 1 are the same")

    def test_a_server_that_ends(self):
        whole = self.dying
        self.assertEqual(whole.end(), 1, whole.said)
        self.assertEqual(whole.verdicts()["the server lives"], "FAIL")
        self.assertIn("server 1, exit code 9: sparkplug: the self-check failed: the answer to the prompt", whole.said)

    def test_nobody_is_left(self):
        for whole in LONG.values():
            whole.end()
            self.assertEqual(whole.running(), [])

    def test_the_stand_in_shows_what_the_real_one_shows(self):
        # The soak ends when a series is missing. So this holds the names that it asks for to the source.
        fake = load(TESTS / "fake_sparkplug.py", "fake_sparkplug")
        source = "\n".join(rust().values())
        given = fake.arguments(["--otlp-endpoint", "", "--ssd-cache", str(self.well.out)], SERVE)
        names = re.findall(r"^sparkplug_(\w+)(?:\{(\w+)=\"(\w+)\"\})? ", fake.Server(given).page(), re.M)
        self.assertGreater(len(names), 15)
        for name, label, value in names:
            self.assertIn(name, series())
            if label:
                self.assertRegex(source, rf'\b{label}=\\"')
                self.assertRegex(source, rf'"{value}\\?"')


class Interrupted(unittest.TestCase):
    def soak(self, *arguments, **more):
        whole = Whole(*arguments, **more)
        self.addCleanup(whole.remove)
        return whole

    def test_a_signal_ends_everything_and_leaves_a_result(self):
        # While the answers are recorded, while the clients are there, and in the terminal that somebody closes.
        cases = [
            (signal.SIGTERM, self.soak("record-hangs"), 1),
            (signal.SIGINT, self.soak(), 3),
            (signal.SIGHUP, self.soak(), 3),
        ]
        for signum, whole, starts in cases:
            whole.started(starts)
            whole.process.send_signal(signum)
            self.assertEqual(whole.end(), 128 + signum, whole.said)
            self.assertEqual(whole.running(), [])
            (check,) = [check for check in whole.result()["checks"] if check["verdict"] == "FAIL"]
            self.assertEqual((check["check"], check["detail"]), ("the soak came to its end", f"{signal.Signals(signum).name} came first"))
            self.assertNotIn("Traceback", whole.said)
            self.assertEqual(list(whole.out.glob("prefixes-*")), [])

    def test_a_signal_that_wakes_nobody_ends_the_wait_for_the_recorder(self):
        # The recorder says nothing, and the soak would wait an hour for it.
        go = own_directory(self) / "go"
        whole = self.soak("record-hangs", constants={"READY": 3600}, first=taken_by_another_thread(go))
        whole.deadline = time.monotonic() + PATIENCE
        whole.started(1)
        go.touch()
        self.assertEqual(whole.end(), 128 + signal.SIGTERM, whole.said)
        self.assertEqual(whole.running(), [])
        (check,) = whole.result()["checks"]
        self.assertEqual(check["detail"], "SIGTERM came first")

    def test_a_signal_that_wakes_nobody_ends_the_wait_for_a_server(self):
        # One that never listens and says nothing, of which the script knows as a soak does.
        directory = own_directory(self)
        go = directory / "go"
        code = f"""
import sys
from pathlib import Path
sys.path.insert(0, {str(TESTS)!r})
import support
soak = support.load({str(SCRIPT)!r}, "soak")
soak.READY = 3600
soak.heed_signals()
{taken_by_another_thread(go)}
server = soak.Server(["sleep", "600"], Path({str(directory)!r}))
print("it waits", flush=True)
try:
    server.wait_ready()
    print("nobody comes here", flush=True)
except soak.Signalled as e:
    print(soak.end_children(), flush=True)
    sys.exit(e.code)
"""
        waiting = program(self, [sys.executable, "-B", "-c", code])
        self.assertEqual(waiting.stdout.readline(), "it waits\n")
        go.touch()
        try:
            said = waiting.communicate(timeout=PATIENCE)
        except subprocess.TimeoutExpired:
            self.fail("the signal was taken, and the wait for the server went on")
        self.assertEqual((waiting.returncode, *said), (128 + signal.SIGTERM, "[]\n", ""))

    def waits(self, what):
        """A script that knows of soak.py as a soak does, with two minutes that are an hour, and waits in `what` after it has
        said so. Meanwhile it gets a signal that wakes nobody: its exit code, and what it said after that."""
        directory = own_directory(self)
        go = directory / "go"
        code = f"""
import sys, threading, types
from pathlib import Path
sys.path.insert(0, {str(TESTS)!r})
import support
soak = support.load({str(SCRIPT)!r}, "soak")
soak.STUCK = 3600
soak.heed_signals()
{taken_by_another_thread(go)}
directory = Path({str(directory)!r})
try:
{what}
    print("nobody comes here", flush=True)
except soak.Signalled as e:
    sys.exit(e.code)
"""
        waiting = program(self, [sys.executable, "-B", "-c", code])
        while (line := waiting.stdout.readline()) not in ("it waits\n", ""):
            pass
        self.assertEqual((line, waiting.poll()), ("it waits\n", None), waiting.stderr.read() if not line else "")
        time.sleep(0.3)  # from the word to the wait
        go.touch()
        try:
            said = waiting.communicate(timeout=PATIENCE)
        except subprocess.TimeoutExpired:
            self.fail("the signal was taken, and the wait went on")
        return (waiting.returncode, *said)

    def test_a_signal_that_wakes_nobody_ends_the_wait_for_a_stream_to_begin(self):
        # Where a soak waits for it: a conversation in every slot, and half of them in the middle of an answer that no server
        # begins.
        ended = self.waits(
            """
    class Never(threading.Thread):
        def __init__(self, *_):
            super().__init__(daemon=True)
            self.begun = threading.Event()
            print("it waits", flush=True)

    soak.Stream = Never
    server = types.SimpleNamespace(end=lambda *_: (0, 0.0), model={"max_model_len": 64}, ask=lambda *_: (("", "a"), {}))
    soak.restarts(types.SimpleNamespace(clients=2), soak.Result(directory), server, lambda: server)
"""
        )
        self.assertEqual(ended, (128 + signal.SIGTERM, "", ""))

    def test_a_signal_that_wakes_nobody_ends_the_wait_for_an_answer(self):
        # Of a server that listens and says nothing.
        ended = self.waits(
            """
    with support.Mock(lambda _: None) as silent:
        api = soak.Api("server 1", silent.address)
        print("it waits", flush=True)
        api.call("GET", "/healthz", timeout=3600)
"""
        )
        self.assertEqual(ended, (128 + signal.SIGTERM, "", ""))

    def test_a_signal_that_wakes_nobody_ends_the_wait_for_a_thread(self):
        ended = self.waits(
            """
    thread = threading.Thread(target=threading.Event().wait, daemon=True)
    thread.start()
    print("it waits", flush=True)
    soak.joined(thread, soak.STUCK)
"""
        )
        self.assertEqual(ended, (128 + signal.SIGTERM, "", ""))

    def test_no_wait_of_two_minutes_is_in_one_piece(self):
        # A thread, an event and a server may let the soak wait for as long as that, and the signal that ends it comes when it
        # comes. `joined`, `comes` and Api.call wait in pieces.
        source = read(SCRIPT)
        self.assertEqual(re.findall(r"^.*\w\.(?:join\((?!piece\))\w*\)|wait\(STUCK\)).*$", source, re.M), [])
        thread = threading.Thread(target=lambda: None)
        thread.start()
        self.assertTrue(soak.joined(thread, PATIENCE))
        waits = threading.Thread(target=(over := threading.Event()).wait, daemon=True)
        waits.start()
        self.addCleanup(over.set)
        began = time.monotonic()
        self.assertFalse(soak.joined(waits, 0.2))
        event = threading.Event()
        self.assertFalse(soak.comes(event, 0.2))
        self.assertLess(time.monotonic() - began, PATIENCE)
        event.set()
        self.assertTrue(soak.comes(event, 0))

    def test_a_child_is_seen_to_end_although_a_signal_left_its_lock_taken(self):
        # The signal that ends a soak raises where Python happens to be. In Popen.wait that can be behind the line that takes
        # the lock of the Popen and before the `try` that gives it back, and poll() knows nothing from then on.
        child = program(self, ["sleep", "600"])
        lock = getattr(child, "_waitpid_lock", None)
        if lock is None:
            self.skipTest("the Popen of this Python has no lock that could be left taken")
        self.assertTrue(lock.acquire(False))
        self.addCleanup(lock.release)
        self.assertIsNone(child.poll())
        with mock.patch.object(soak, "CHILDREN", [child]), mock.patch.object(soak, "KILLED", 1):
            self.assertEqual(soak.end_children(), [], "it was killed, and it is gone")
        with self.assertRaises(ProcessLookupError):
            os.kill(child.pid, 0)

    def test_the_result_is_written_when_nobody_reads_any_more(self):
        # `soak.py | tee log`: Ctrl-C ends the `tee` as well.
        whole = self.soak()
        whole.started(3)
        whole.process.stdout.close()
        whole.process.stdout = None
        whole.process.send_signal(signal.SIGINT)
        self.assertEqual(whole.end(), 130)
        self.assertEqual(whole.said, "")
        self.assertEqual((whole.result()["ok"], whole.running()), (False, []))

    def test_nohup_is_respected(self):
        whole = self.soak(through=["nohup"])
        whole.started(3)
        whole.process.send_signal(signal.SIGHUP)
        # Of two signals the soak heeds the first, and ends with the number of that.
        whole.process.send_signal(signal.SIGTERM)
        self.assertEqual(whole.end(), 143, whole.said)

    def test_a_signal_waits_while_a_process_is_started(self):
        code = f"""
import os, signal, sys
sys.path.insert(0, {str(TESTS)!r})
import support
soak = support.load({str(SCRIPT)!r}, "soak")
soak.heed_signals()
try:
    with soak.signals_wait():
        os.kill(os.getpid(), signal.SIGTERM)
        print("the process is in the list", flush=True)
    print("nobody comes here", flush=True)
except soak.Signalled as e:
    sys.exit(e.code)
"""
        done = subprocess.run([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=PATIENCE)
        self.assertEqual((done.returncode, done.stdout, done.stderr), (143, "the process is in the list\n", ""))

    def test_no_server_no_soak(self):
        whole = self.soak("does-not-start", before=left_by_another)
        self.assertEqual(whole.end(), 2, whole.said)
        # The log ends before the process does, and the exit code says what kind of fault it is.
        self.assertIn("server 1 does not start (exit code 3):\nsparkplug: invalid artifact: bad magic", whole.said)
        # What an earlier soak has found is not the result of this one.
        self.assertFalse((whole.out / "soak.json").exists())
        whole = self.soak(flags=["--no-such-flag"])
        self.assertEqual(whole.end(), 2, whole.said)
        self.assertIn("(exit code 2):\nerror: unexpected argument '--no-such-flag' found", whole.said)

    def test_clients_that_fail_end_it_at_once(self):
        # The collector was never there, so the trace that the soak waits for two minutes for cannot come.
        whole = self.soak("no-bench", constants={"GONE": 0.2})
        self.assertEqual(whole.end(), 1, whole.said)
        (check,) = whole.result()["checks"]
        self.assertEqual(check["detail"], "the clients did not come to an end (exit code 1): see bench.log")
        self.assertIn("HTTP 401", read(whole.out / "bench.log"))
        self.assertEqual(whole.running(), [])

    def test_an_answer_that_nobody_expects_is_a_result(self):
        whole = self.soak("no-models", constants={"GONE": 0.2})
        self.assertEqual(whole.end(), 1, whole.said)
        (check,) = whole.result()["checks"]
        self.assertEqual(check["verdict"], "FAIL")
        self.assertRegex(check["detail"], r"^line \d+ of its script: IndexError\(")
        self.assertNotIn("Traceback", whole.said)
        self.assertEqual(whole.running(), [])


if __name__ == "__main__":
    unittest.main()
