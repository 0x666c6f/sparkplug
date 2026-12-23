#!/usr/bin/env python3
"""deploy/soak/soak.py: its parts against a server that says what the test wants, and whole soaks of a stand-in for
`sparkplug` (fake_sparkplug.py) that does well, does badly, or is interrupted.

crates/sparkplug-cli/tests/soak.rs runs it with the real program. These tests need no build.

    python3 -B -m unittest discover -s tests -p 'test_soak.py'
"""
import contextlib
import io
import json
import os
import re
import resource
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from support import DEPLOY, SYSTEMD, TESTS, Mock, constant, flags, free_port, heed_signals, load, read, rust, series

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


def until(so, limit=20):
    """Waits for something that comes in a moment."""
    end = time.monotonic() + limit
    while not so():
        if time.monotonic() > end:
            raise TimeoutError("it did not come")
        time.sleep(0.02)


class Case(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="sparkplug-soak-test-")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def server(self, answer, key=None):
        """A mock server, and what the soak knows of a server at its address."""
        there = Mock(answer)
        there.__enter__()
        self.addCleanup(there.__exit__)
        api = soak.Api("server 1", there.address, key)
        api.model, api.letter = {"id": "tiny", "max_model_len": 4096}, 97
        return there, api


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
        _, api = self.server(lambda _: None)
        began = time.monotonic()
        with self.assertRaises(OSError):
            api.call("GET", "/healthz", timeout=0.3)
        self.assertLess(time.monotonic() - began, 5)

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

        _, api = self.server(answer, KEY)
        stream = soak.Stream(api, [{"role": "user", "content": "hello"}])
        stream.join(20)
        self.assertFalse(stream.is_alive())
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
        api = soak.Api("gone", ("127.0.0.1", free_port()))
        api.model = {"id": "tiny"}
        stream = soak.Stream(api, [], 1)
        stream.join(20)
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


class Surroundings(Case):
    def test_rude_clients(self):
        there, api = self.server(lambda _: (200, iter([b'data: {"choices":[]}\n\n'] * 3)), KEY)
        rude = soak.Rude(api)
        until(lambda: rude.count > 9)
        rude.over.set()
        rude.join(10)
        self.assertFalse(rude.is_alive())
        asked = [request for request in there.seen if request.method == "POST"]
        self.assertTrue(asked)
        for request in asked:
            self.assertEqual((request.headers["authorization"], request.body["max_tokens"]), (f"Bearer {KEY}", 200))
        # A server that is gone does not end them: the soak has other checks for that.
        api = soak.Api("gone", ("127.0.0.1", free_port()))
        api.model, api.letter = {"id": "tiny"}, 97
        rude = soak.Rude(api)
        time.sleep(0.3)
        self.assertTrue(rude.is_alive())
        rude.over.set()
        rude.join(10)
        self.assertFalse(rude.is_alive())

    def test_the_collector(self):
        collector = soak.Collector()
        self.addCleanup(collector.socket.close)
        host, port = collector.address.split(":")

        def connect():
            connection = socket.create_connection((host, int(port)), timeout=10)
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
        connection.settimeout(10)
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
        child = subprocess.Popen(["cat"], stdin=subprocess.PIPE)
        self.addCleanup(child.communicate)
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
        sampler = soak.Sampler(api, self.directory, 0.05)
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


class Judging(Case):
    """What a check says to figures that are good or bad."""

    def memory(self, reference=True, minutes=30, committed=0, anonymous=0, late=0, available=0, without=None):
        """The verdicts on a server whose memory grew by so many MiB: to the peak, since the middle, and the machine's."""
        plan = {"weights": 1000, "slots": 100, "checkpoints": 50, "ram_tier": 30, "scratch": 20}

        def page(now, committed, anonymous, available):
            lines = {f'memory_plan_bytes{{part="{part}"}}': n for part, n in plan.items()}
            lines.update({'process_memory_bytes{kind="committed"}': 4000 + committed, 'process_memory_bytes{kind="anonymous"}': 1000 + anonymous})
            lines['unified_memory_bytes{kind="available"}'] = 60000 + available
            return now, {f"sparkplug_{name}": n * soak.MIB for name, n in lines.items() if name != without}

        samples = [page(0, 0, 0, 0), page(1, committed, anonymous - late, 0), page(2, committed, anonymous, available)]
        result = soak.Result(self.directory)
        o = types.SimpleNamespace(reference=reference, minutes=minutes)
        quietly(soak.memory, o, result, None, samples, samples[0][1])
        return {check["check"]: check["verdict"] for check in result.checks}

    def test_memory(self):
        well = {"committed memory": "ok", "anonymous memory": "ok", "anonymous memory, second half": "ok", "the machine": "note"}
        self.assertEqual(self.memory(), well)
        # The reference backend touches the 200 MiB of its plan when they are first used; a device has them from the start.
        self.assertEqual(self.memory(anonymous=400), well)
        self.assertEqual(self.memory(anonymous=460)["anonymous memory"], "FAIL")
        self.assertEqual(self.memory(anonymous=260, reference=False)["anonymous memory"], "FAIL")
        self.assertEqual(self.memory(committed=257)["committed memory"], "FAIL")
        self.assertEqual(self.memory(anonymous=70, late=65)["anonymous memory, second half"], "FAIL")
        # In a short soak of the reference backend everything is used for the first time.
        self.assertNotIn("anonymous memory, second half", self.memory(minutes=1))
        # A leak on the device shows in the machine's memory alone.
        self.assertEqual(self.memory(available=-513, reference=False)["the machine"], "FAIL")
        self.assertEqual(self.memory(available=-511, reference=False)["the machine"], "note")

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

    def __init__(self, faults="", *own, flags=(), variables=None, constants=None, before=None, through=()):
        self.directory = Path(tempfile.mkdtemp(prefix="sparkplug-soak-test-"))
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
        if constants:
            # The same script with less patience.
            code = f"import sys; sys.path.insert(0, {str(TESTS)!r}); import support; soak = support.load({str(SCRIPT)!r}, 'soak')"
            script = ["-c", f"{code}; vars(soak).update({constants!r}); sys.exit(soak.main())"]
        command = [*through, sys.executable, "-B", *script, str(artifact), "--sparkplug", str(program), "--out", str(self.out)]
        env = {**os.environ, "FAKE": faults, "FAKE_CALLS": str(self.directory / "calls"), **(variables or {})}
        pipes = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE}
        self.process = subprocess.Popen([*command, "--minutes", "0.1", *own, "--", *flags], env=env, text=True, **pipes)
        self.deadline = time.monotonic() + 60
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
        return [json.loads(line) for line in read(file).splitlines()] if file.exists() else []

    def started(self, times):
        """Waits until the program was started so often: 1 for the recorder, 2 for a server, 3 for the clients."""
        until(lambda: len(self.calls()) >= times)

    def running(self):
        """The processes it has started that are still there."""

        def ours(pid):
            try:
                # The number of a process that has ended may belong to somebody else now.
                return str(self.directory).encode() in Path(f"/proc/{pid}/cmdline").read_bytes()
            except OSError:
                return False

        return [call["pid"] for call in self.calls() if ours(call["pid"])]

    def result(self):
        return json.loads(read(self.out / "soak.json"))

    def verdicts(self):
        return {check["check"]: check["verdict"] for check in self.result()["checks"]}

    def remove(self):
        if self.said is None:
            # It ends its own children, also one that has just been started.
            self.process.terminate()
            try:
                self.process.communicate(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.communicate()
        for pid in self.running():
            os.kill(pid, signal.SIGKILL)
        shutil.rmtree(self.directory)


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
    start("well", "", "--clients", "4", flags=["--api-key", KEY], variables=shell, before=left_by_another)
    start("alone", "", "--clients", "1")
    start("badly", "leaks,bad-bench,panics,forgets", "--clients", "2")
    start("dying", "dies", "--clients", "2")


class WholeSoaks(unittest.TestCase):
    def setUp(self):
        self.well, self.alone, self.badly, self.dying = (LONG[name] for name in ("well", "alone", "badly", "dying"))

    def test_a_server_that_does_well(self):
        whole = self.well
        self.assertEqual(whole.end(), 0, whole.said)
        self.assertRegex(whole.said, r"everything held\n +[\d.]+ s  logs, samples and soak\.json: .*/out\n$")
        result, verdicts = whole.result(), whole.verdicts()
        self.assertEqual((result["ok"], result["minutes"], result["max_concurrency"], len(result["ready_s"])), (True, 0.1, 4, 4))
        self.assertGreater(result["clients"]["requests"], 10)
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
        given = {"--shutdown-grace": "1", "--otlp-endpoint": "", "--ssd-cache": str(self.well.out)}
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
        time.sleep(0.3)
        self.assertIsNone(whole.process.poll())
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
        done = subprocess.run([sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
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
