#!/usr/bin/env python3
"""fake_sparkplug.py, the stand-in that the soaks of test_soak.py run with, as a process of its own: what it says to a
request that is wrong, how its streams end, what many clients at once do to it, and what is left of it after a signal.

A stand-in that is kinder than the real server hides a mistake in the soak, and one that loses count of its requests
fails a soak that is good. What it says is held to the Rust source.

    python3 -B -m unittest discover -s tests -p 'test_fake_sparkplug.py'
"""
import contextlib
import http
import http.client
import json
import os
import re
import signal
import socket
import struct
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path

from support import DEPLOY, PATIENCE, TESTS, Mock, load, own_directory, program, read, rust, until

STAND_IN = TESTS / "fake_sparkplug.py"
fake = load(STAND_IN, "fake_sparkplug_of_this_test")
soak = load(DEPLOY / "soak/soak.py", "soak_of_this_test")
KEY = "key-of-this-test"
HELLO = [{"role": "user", "content": "hello"}]


class StandIn(soak.Api):
    """`serve` in a process that ends with the test, and the requests of the soak to ask it with."""

    def __init__(self, test, *flags, faults="", key=None):
        super().__init__("the stand-in", key=key)
        self.directory, self.faults, self.test = own_directory(test), faults, test
        self.flags = [*flags, *(["--api-key", key] if key else [])]
        (self.directory / "answers.json").write_text("{}", encoding="utf-8")
        # Its traces go where nobody listens.
        collector = Mock(None, listening=False)
        test.addCleanup(collector.__exit__)
        self.flags += ["--otlp-endpoint", "%s:%d" % collector.address]
        self.start()

    def start(self):
        """Starts it, for a second time with the cache of the first."""
        directory = self.directory
        command = [sys.executable, "-B", STAND_IN, "serve", directory / "a.splug"]
        command += ["--self-check", directory / "answers.json", "--ssd-cache", directory / "cache"]
        env = {**{name: value for name, value in os.environ.items() if name != "FAKE_CALLS"}, "FAKE": self.faults}
        with open(directory / "log", "w", encoding="utf-8") as log:
            self.process = program(self.test, [*command, *self.flags], stderr=log, env=env)
        listens = re.compile(r"^listening on (.+):(\d+)\n", re.M)
        until(lambda: listens.search(self.log()) or self.process.poll() is not None)
        found = listens.search(self.log())
        assert found, f"it has ended with {self.process.poll()}: {self.log()}"
        self.address = (found[1], int(found[2]))
        self.model, self.letter = {"id": "tiny"}, 97

    def log(self):
        return read(self.directory / "log")

    def end(self):
        """The exit code after SIGTERM. As in a soak somebody comes meanwhile, or it would wait for that a while."""
        self.process.send_signal(signal.SIGTERM)
        with contextlib.suppress(OSError):  # it has not waited
            until(lambda: self.call("GET", "/healthz")[0] == 503)
            self.call("POST", "/v1/chat/completions", self.chat(HELLO, 1))
        return self.process.wait(PATIENCE)

    def active(self):
        return soak.value(self.metrics(), "active_requests")

    def raw(self, said):
        """What comes back for these bytes, up to the end of the connection; nothing if that is a reset."""
        with socket.create_connection(self.address, timeout=PATIENCE) as connection:
            connection.sendall(said)
            with contextlib.suppress(ConnectionResetError):
                with contextlib.suppress(OSError):  # the server has ended it already
                    connection.shutdown(socket.SHUT_WR)
                return b"".join(iter(lambda: connection.recv(1 << 16), b""))
        return b""

    def stream(self, tokens=None):
        stream = soak.Stream(self, HELLO, tokens)
        self.test.assertTrue(stream.begun.wait(PATIENCE))
        return stream


class Source(unittest.TestCase):
    def test_its_errors_are_those_of_the_real_one(self):
        source = rust()["crates/sparkplug-server/src/errors.rs"]
        number = {"PAYLOAD_TOO_LARGE": 413, **{status.name: status.value for status in http.HTTPStatus}}
        rows = re.findall(r'ApiError::new\(\s*StatusCode::(\w+),\s*"(\w+)",\s*"(\w+)",', source)
        table = {code: (number[status], kind) for status, kind, code in rows}
        table.update({code: (400, "invalid_request_error") for code in re.findall(r'ApiError::bad_request\("(\w+)",', source)})
        self.assertGreater(len(table), len(fake.ERRORS))
        for code, error in fake.ERRORS.items():
            self.assertEqual(error, table.get(code), code)
        body = fake.Refused("invalid_value", "why", "messages").body
        self.assertEqual(body, {"error": {"message": "why", "type": "invalid_request_error", "param": "messages", "code": "invalid_value"}})
        (fields,) = re.findall(r'json!\(\{"error": \{(.*?)\}\}\)', source)
        self.assertEqual(re.findall(r'"(\w+)":', fields), list(body["error"]))

    def test_its_paths_are_those_of_the_real_one(self):
        source = rust()["crates/sparkplug-server/src/lib.rs"]
        router = source[source.index("pub fn router_with(") :]
        with_key, without = router[: router.index("\n}\n")].split("authenticate));")
        routes = {path: method.upper() for path, method in re.findall(r'\.route\("([^"]+)", (get|post)\(', with_key + without)}
        self.assertGreater(len(routes), len(fake.ROUTES))
        for path, method in fake.ROUTES.items():
            self.assertEqual(routes.get(path), method, path)
            self.assertIn(f'.route("{path}"', without if path in fake.OPEN else with_key)

    def test_what_it_says_is_what_the_real_one_says(self):
        source = "".join(text for file, text in rust().items() if file.startswith("crates/sparkplug-server/"))
        for said in ("the server is shutting down", "missing or invalid bearer token", "unknown path", "body must be a JSON object", "`model` is required"):
            self.assertIn(said, source)
            self.assertIn(said, read(STAND_IN))
        self.assertIn('b": keep-alive\\n\\n"', source)
        self.assertIn('b"data: [DONE]\\n\\n"', source)

    def test_each_fault_is_named_done_and_tried(self):
        table = [line for line in fake.__doc__.splitlines() if line.startswith("    ")]  # in two columns
        named = {line[at:].split()[0] for line in table for at in (4, table[0].index("leaks"))}
        done = set(re.findall(r'"([a-z-]+)" (?:not )?in FAULTS', read(STAND_IN)))
        self.assertGreater(len(done), 12)
        self.assertEqual(named, done)
        tried = {fault for faults in re.findall(r'"([a-z,-]+)"', read(TESTS / "test_soak.py")) for fault in faults.split(",")}
        self.assertLessEqual(done, tried)


class Refusals(unittest.TestCase):
    """One server for all of them: it lives through each, and says so at the end."""

    @classmethod
    def setUpClass(cls):
        cls.server = StandIn(types.SimpleNamespace(addCleanup=cls.addClassCleanup), "--max-body-bytes", "1KiB", key=KEY)

    def refused(self, code, param, method, path, body=None, key=f"Bearer {KEY}"):
        """Asks, and holds the answer to the table."""
        headers = {} if key is None else {"Authorization": key}
        connection = http.client.HTTPConnection(*self.server.address, timeout=PATIENCE)
        try:
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            status, (error,) = response.status, json.loads(response.read()).values()
        finally:
            connection.close()
        what = f"{method} {path} {str(body)[:60]}"
        self.assertEqual((status, error["type"], error["code"], error["param"]), (*fake.ERRORS[code], code, param), what)
        self.assertTrue(error["message"], what)
        return error["message"]

    def tearDown(self):
        # Whatever it was, the next client finds a server that is well and counts nobody any more.
        self.assertEqual(self.server.call("GET", "/healthz"), (200, {"status": "ready"}))
        until(lambda: self.server.active() == 0)
        self.assertNotIn("Traceback", self.server.log())

    def test_the_key(self):
        for key in (None, "", "Bearer", "Bearer ", f"Bearer {KEY}x", f"Bearer {KEY[:-1]}", f"Bearer  {KEY}", f"Bearer {KEY.upper()}", f"Basic {KEY}", KEY):
            for method, path in (("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/tokenize"), ("POST", "/selfcheck")):
                self.refused("invalid_api_key", None, method, path, key=key)
            # Nor does anybody without it learn what is wrong with the rest of a request.
            self.refused("invalid_api_key", None, "DELETE", "/v1/models", key=key)
            self.refused("invalid_api_key", None, "POST", "/v1/chat/completions", b"no JSON", key=key)
        connection = http.client.HTTPConnection(*self.server.address, timeout=PATIENCE)
        self.addCleanup(connection.close)
        for scheme in ("Bearer", "bearer", "BEARER"):
            connection.request("GET", "/v1/models", headers={"Authorization": f"{scheme} {KEY}"})
            response = connection.getresponse()
            self.assertEqual((response.status, json.loads(response.read())["data"][0]["id"]), (200, "tiny"))

    def test_paths_and_methods(self):
        for key in (None, f"Bearer {KEY}"):
            for path in ("/", "/nothing", "/v1/chat", "/v1/models/", "/metrics/"):
                self.refused("not_found", None, "GET", path, key=key)
            for path in ("/healthz", "/metrics"):
                self.assertEqual(self.refused("method_not_supported", None, "POST", path, key=key), f"Not allowed to POST on {path}")
        self.refused("method_not_supported", None, "GET", "/v1/chat/completions")
        self.refused("method_not_supported", None, "GET", "/selfcheck")
        self.refused("method_not_supported", None, "DELETE", "/v1/models")
        self.refused("method_not_supported", None, "PUT", "/tokenize", b"{}")

    def test_bodies_that_are_no_request(self):
        for path in ("/v1/chat/completions", "/tokenize"):
            for body in (None, b"", b" ", b"no JSON", b'{"model": "tiny", ', b'{"a": 1} {"b": 2}', b'{"a": "\xff"}', b"[" * 1000):
                self.refused("invalid_json", None, "POST", path, body)
            for body in (b"[]", b'"text"', b"7", b"null"):
                self.refused("invalid_json", None, "POST", path, body)

    def test_fields_that_are_missing_or_wrong(self):
        def chat(**body):
            return json.dumps(body).encode()

        for param, body in {"model": chat(messages=HELLO), "messages": chat(model="tiny")}.items():
            self.refused("invalid_value", param, "POST", "/v1/chat/completions", body)
        self.refused("invalid_value", "messages", "POST", "/v1/chat/completions", chat(model="tiny", messages=[], stream=True))
        said = self.refused("model_not_found", "model", "POST", "/v1/chat/completions", chat(model="other", messages=HELLO))
        self.assertEqual(said, 'model "other" is not served; served: tiny')
        for prompt in (None, 7, ["a"]):
            self.refused("invalid_value", "prompt", "POST", "/tokenize", chat(prompt=prompt))

    def test_a_body_that_is_too_large(self):
        body = json.dumps(self.server.chat(HELLO, 1)).encode()
        connection = http.client.HTTPConnection(*self.server.address, timeout=PATIENCE)
        self.addCleanup(connection.close)
        # Up to the last byte that it may have it is a request like any other, and with one more it is none.
        connection.request("POST", "/v1/chat/completions", body.ljust(1024), self.server.headers())
        self.assertEqual(connection.getresponse().status, 200)
        for length in (1025, 5 << 20):
            said = self.refused("request_too_large", None, "POST", "/v1/chat/completions", body.ljust(length))
            self.assertEqual(said, "the body exceeds 1024 bytes: `--max-body-bytes` sets that")
        # Who has no key learns nothing about it, and the rest of the body does not become the next request.
        self.refused("invalid_api_key", None, "POST", "/v1/chat/completions", body.ljust(1025), key=None)

    def test_what_is_no_request_at_all(self):
        served = self.server.raw(b"GET /healthz HTTP/1.1\r\n\r\n")
        self.assertRegex(served, rb"^HTTP/1\.1 200 ")
        for said in (b"", b"\r\n\r\n", b"GET /heal", b"GET /v1/models HTTP/1.1\r\nAuthor"):
            self.assertNotRegex(self.server.raw(said), rb"^HTTP/1\.1 [23]", said)
        for head in (b"\xff\x00\x137", b"GET  HTTP/1.1 x y", b"GET / HTTP/one", b"POST /selfcheck HTTP/1.1\r\nContent-Length: -1"):
            self.assertRegex(self.server.raw(head + b"\r\n\r\n"), rb"HTTP/1\.1 4\d\d |Error code: 4\d\d", head)
        # Of a body that does not come to its end nobody makes an answer.
        chat = b"POST /v1/chat/completions HTTP/1.1\r\nAuthorization: Bearer %b\r\nContent-Length: 500\r\n\r\n{" % KEY.encode()
        self.assertEqual(self.server.raw(chat), b"")


class Answers(unittest.TestCase):
    def test_a_conversation_that_it_knows(self):
        server = StandIn(self)
        cached = lambda usage: usage["prompt_tokens_details"]["cached_tokens"]  # noqa: E731
        first, usage = server.ask(HELLO, 24)
        self.assertEqual(cached(usage), 0)
        again, usage = server.ask(HELLO, 24)
        self.assertEqual((again, cached(usage)), (first, usage["prompt_tokens"] - 1))
        self.assertNotEqual(server.ask([{"role": "user", "content": "hallo"}], 24)[0], first)
        # A kill takes nothing from it, for what it knows is in files.
        server.process.kill()
        server.process.wait()
        server.start()
        again, usage = server.ask(HELLO, 24)
        self.assertEqual((again, cached(usage)), (first, usage["prompt_tokens"] - 1))

    def test_the_letters_and_the_model_that_the_soak_asks_for(self):
        server = StandIn(self)
        server.model = server.letter = None
        server.meet()
        self.assertEqual((server.model, server.letter), ({"id": "tiny", "max_model_len": 4096}, 97))
        self.assertEqual(server.call("POST", "/tokenize", {"prompt": "aü"}), (200, {"count": 2, "max_model_len": 4096, "tokens": [97, 252]}))
        before = soak.value(server.metrics(), 'self_checks_total{result="passed"}')
        self.assertEqual(server.call("POST", "/selfcheck"), (200, {"status": "passed"}))
        self.assertEqual(soak.value(server.metrics(), 'self_checks_total{result="passed"}'), before + 3)

    def test_a_stream_ends_with_its_last_token(self):
        server = StandIn(self)
        connection = http.client.HTTPConnection(*server.address, timeout=PATIENCE)
        self.addCleanup(connection.close)
        connection.request("POST", "/v1/chat/completions", json.dumps(server.chat(HELLO, 3, stream=True)))
        response = connection.getresponse()
        comment, *events, nothing = response.read().split(b"\n\n")
        self.assertEqual((response.status, response.getheader("Content-Type"), comment, nothing), (200, "text/event-stream", b": keep-alive", b""))
        self.assertEqual(events.pop(), b"data: [DONE]")
        choices = [json.loads(event[len(b"data: ") :])["choices"][0] for event in events]
        self.assertEqual([choice["finish_reason"] for choice in choices], [None] * 3 + ["length"])
        self.assertEqual("".join(choice["delta"].get("content", "") for choice in choices), "aaa")
        until(lambda: server.active() == 0)

    def test_a_client_that_leaves_takes_its_answer_with_it(self):
        server = StandIn(self)
        whole = b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\n\r\n%b"
        body = json.dumps(server.chat(HELLO, stream=True)).encode()
        # In good order, and with a reset as one that was killed; before the first word, and after some.
        for reset in (False, True):
            for words in (0, 1, 3):
                with socket.create_connection(server.address, timeout=PATIENCE) as connection:
                    if reset:
                        connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    connection.sendall(whole % (len(body), body))
                    came = b""
                    while came.count(b"data: ") < words:
                        part = connection.recv(1 << 16)
                        self.assertTrue(part, f"stream ended before {words} events")
                        came += part
                    until(lambda: server.active() == 1)
                until(lambda: server.active() == 0)
        self.assertEqual((server.end(), "Traceback" in server.log()), (0, False))

    def test_many_clients_at_once(self):
        clients, rounds, wrong = 16, 6, []
        server = StandIn(self, key=KEY)
        together = threading.Barrier(clients)

        def leave(messages, words):
            """Asks for a stream without an end, and is gone after so many bytes of it."""
            with socket.create_connection(server.address, timeout=PATIENCE) as connection:
                body = json.dumps(server.chat(messages, stream=True)).encode()
                head = "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: %d\r\nAuthorization: Bearer %s\r\n\r\n" % (len(body), KEY)
                connection.sendall(head.encode() + body)
                connection.recv(words)

        def client(number):
            stranger = soak.Api("the stand-in", server.address, "another key")
            try:
                together.wait(PATIENCE)
                for i in range(rounds):
                    talk = [{"role": "user", "content": f"{number}, {i}"}]
                    leave(talk, 1 + 200 * i)
                    stream = soak.Stream(server, talk, 2)
                    # Half of the conversations are everybody's, so that they are saved from several threads.
                    asked = [{"role": "user", "content": f"number {i if number % 2 else (number, i)}"}]
                    answers = {server.ask(asked, 24)[0] for _ in range(2)}
                    refused = [stranger.call("GET", "/v1/models")[0], server.call("POST", "/tokenize", {})[0], server.call("GET", "/x")[0]]
                    health = server.call("GET", "/healthz")
                    stream.join(PATIENCE)
                    if (len(answers), refused, health[0], stream.finish, stream.told()) != (1, [401, 400, 404], 200, "length", True):
                        wrong.append((number, i, answers, refused, health, vars(stream)))
            except Exception as e:  # noqa: BLE001 (it would be lost with the thread)
                wrong.append((number, repr(e)))

        threads = [threading.Thread(target=client, args=(number,), daemon=True) for number in range(clients)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(PATIENCE)
            self.assertFalse(thread.is_alive())
        self.assertEqual(wrong, [])
        # Whoever counts has not lost one, or the soak would wait for the end of a request that is long over.
        until(lambda: server.active() == 0)
        page = server.metrics()
        # A file for each conversation: of the streams, of those with a number of their own, and of everybody's.
        conversations = clients * rounds + clients // 2 * rounds + rounds
        self.assertEqual(soak.value(page, "ssd_prefix_cache_live_checkpoints"), conversations)
        self.assertEqual((server.end(), "Traceback" in server.log()), (0, False))


class Drains(unittest.TestCase):
    def test_an_answer_is_given_to_its_end(self):
        server = StandIn(self, "--shutdown-grace", str(PATIENCE))
        stream = server.stream(8)
        self.assertEqual(server.end(), 0)
        stream.join(PATIENCE)
        self.assertEqual((stream.finish, stream.done, stream.error, stream.broke), ("length", True, None, None))

    def test_what_is_cut_off_is_told_so(self):
        server = StandIn(self, "--shutdown-grace", "0")
        streams = [server.stream() for _ in range(4)]
        self.assertEqual(server.end(), 0)
        for stream in streams:
            stream.join(PATIENCE)
            self.assertEqual((stream.finish, stream.done, stream.error, stream.broke), (None, False, "shutting_down", None))
            self.assertTrue(stream.told())

    def test_whoever_comes_is_refused(self):
        # An answer that goes on keeps it in its drain for as long as this asks.
        server = StandIn(self, "--shutdown-grace", str(PATIENCE), key=KEY)
        stream = server.stream()
        server.process.send_signal(signal.SIGTERM)
        until(lambda: server.call("GET", "/healthz") == (503, {"status": "draining"}))
        for path, body in (("/v1/chat/completions", server.chat(HELLO, 1)), ("/v1/chat/completions", "no request"), ("/selfcheck", None)):
            status, answer = server.call("POST", path, body)
            self.assertEqual((status, answer["error"]["code"]), (503, "shutting_down"), path)
        self.assertEqual(server.active(), 1)
        # A second signal changes nothing: what has begun goes on.
        server.process.send_signal(signal.SIGTERM)
        self.assertEqual(server.call("GET", "/healthz")[0], 503)
        self.assertTrue(stream.is_alive())

    def test_one_that_nobody_asks_ends_by_itself(self):
        server = StandIn(self)
        server.process.send_signal(signal.SIGTERM)
        self.assertEqual(server.process.wait(PATIENCE), 0)
        with self.assertRaises(ConnectionRefusedError):
            server.call("GET", "/healthz")


class CommandLine(unittest.TestCase):
    def run_it(self, *words, faults=""):
        done = program(self, [sys.executable, "-B", STAND_IN, *words], env={**os.environ, "FAKE": faults})
        said = "".join(done.communicate(timeout=PATIENCE))
        return done.returncode, said

    def test_what_the_real_one_does_not_take(self):
        for words, said in (
            (("serve", "a.splug", "--no-such-flag"), "error: unexpected argument '--no-such-flag' found"),
            (("serve", "a.splug", "--port"), "error: a value is required for '--port' but none was supplied"),
            (("serve", "a.splug", "--url", "http://127.0.0.1:1"), "error: unexpected argument '--url' found"),
            (("bench", "--self-check-record"), "error: unexpected argument '--self-check-record' found"),
        ):
            self.assertEqual(self.run_it(*words), (2, said + "\n"))

    def test_the_flags_and_their_defaults(self):
        given = fake.arguments(["--port=0", "--api-key", "a=b", "--self-check-record"], fake.SERVE)
        self.assertEqual((given["--port"], given["--api-key"], "--self-check-record" in given), ("0", "a=b", True))
        self.assertEqual((given["--shutdown-grace"], given["--host"], "--ssd-cache" in given), ("30", "127.0.0.1", False))

    def test_the_answers_are_recorded_first(self):
        with tempfile.TemporaryDirectory() as directory:
            command = ("serve", "a.splug", "--self-check", f"{directory}/answers.json")
            code, said = self.run_it(*command)
            self.assertEqual((code, said), (2, "sparkplug: --self-check: the answers were not recorded\n"))
            self.assertEqual(self.run_it(*command, "--self-check-record"), (0, ""))
            self.assertEqual(read(f"{directory}/answers.json"), "{}")

    def test_clients_whose_server_is_not_there(self):
        gone = Mock(None, listening=False)
        self.addCleanup(gone.__exit__)
        with tempfile.TemporaryDirectory() as directory:
            code, said = self.run_it("bench", "--url", "http://%s:%d" % gone.address, "--duration", "60", "--report", f"{directory}/report")
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(code, 1)
        self.assertIn("ConnectionRefusedError", said)


if __name__ == "__main__":
    unittest.main()
