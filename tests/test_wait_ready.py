#!/usr/bin/env python3
"""deploy/systemd/sparkplug-wait-ready against a server that says what the test wants: when it ends, with which code, and
what stands in the journal then.

    python3 -B -m unittest discover -s tests -p 'test_wait_ready.py'
"""
import contextlib
import os
import re
import shutil
import signal
import socket
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from support import PATIENCE, SYSTEMD, Mock, own_directory, program, read, rust, serve_flags, until

SCRIPT = str(SYSTEMD / "sparkplug-wait-ready")
# As crates/sparkplug-server answers /healthz.
READY = (200, {"status": "ready", "state": "ready", "queue_depth": 0, "active": 0, "max_concurrency": 8, "uptime_s": 1.5})
STARTING = (503, {"status": "starting"})
FAILED = (503, {"status": "failed", "error": "device error: CUDA_ERROR_ECC_UNCORRECTABLE"})
# What the unit gives it, and more than a test waits: a probe that waits when it should not is an error here.
LONG = "290"


def in_turn(*answers):
    """One answer after the other, and the last one from then on. One that is a function is made when its turn comes."""
    left = list(answers)

    def answer(_):
        now = left.pop(0) if len(left) > 1 else left[0]
        return now() if callable(now) else now

    return answer


def have_ipv6():
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


@unittest.skipUnless(shutil.which("curl") and shutil.which("bash"), "no bash or no curl")
class WaitReady(unittest.TestCase):
    def start(self, *arguments, port=None, home="/nonexistent", script=(SCRIPT,), group=False, **variables):
        """Runs it as the unit does: with the variables that systemd gives it, and no terminal."""
        env = {"PATH": os.environ["PATH"], "HOME": home, **{k: str(v) for k, v in variables.items()}}
        if port is not None:
            env["SPARKPLUG_PORT"] = str(port)
        return program(self, [*script, *arguments], env=env, start_new_session=group)

    def end(self, probe):
        """Its exit code, and what it said."""
        out, err = probe.communicate(timeout=PATIENCE)
        self.assertFalse(out and err, "either it is ready or it says why not")
        for line in (out + err).splitlines():
            self.assertTrue(line.startswith("sparkplug-wait-ready: "), line)
        return probe.returncode, (out + err)[len("sparkplug-wait-ready: ") :].rstrip("\n")

    def probe(self, *arguments, **more):
        return self.end(self.start(*arguments, **more))

    def curl(self, *lines):
        """A PATH on which `curl` is a script of these lines, and the file "$CALLS" that it tells the test something with."""
        directory = own_directory(self)
        script, calls = directory / "curl", directory / "calls"
        script.write_text("\n".join(("#!/bin/sh", f"CALLS='{calls}'", *lines, "")), encoding="utf-8")
        script.chmod(0o755)
        calls.touch()
        return f"{directory}:{os.environ['PATH']}", calls

    def patient_curl(self):
        """The real one, and the exit code of each call. It has more than the two seconds of the script for one, or a busy
        machine would decide what comes of it."""
        return self.curl(f"'{shutil.which('curl')}' \"$@\" --max-time 100", "code=$?", 'echo $code >> "$CALLS"', "exit $code")

    def ready(self, said, url):
        self.assertRegex(said, rf"^ready after \d+ s \({re.escape(url)}\)$")

    def test_a_server_that_is_ready(self):
        path, calls = self.patient_curl()
        with Mock(in_turn(READY)) as server:
            code, said = self.probe(LONG, port=server.port, SPARKPLUG_HOST="127.0.0.1", MAINPID=os.getpid(), PATH=path)
        self.assertEqual(code, 0, said)
        self.ready(said, f"http://127.0.0.1:{server.port}/healthz")
        self.assertEqual(read(calls), "0\n", "it is asked once")
        (request,) = server.seen
        self.assertEqual((request.method, request.path), ("GET", "/healthz"))
        # Nobody has to give it the key, which a process list would show.
        self.assertNotIn("authorization", request.headers)

    def test_a_server_that_gets_ready(self):
        path, calls = self.patient_curl()
        began = time.monotonic()
        with Mock(in_turn(STARTING, STARTING, READY)) as server:
            code, said = self.probe(LONG, port=server.port, PATH=path)
        self.assertEqual(code, 0, said)
        self.assertRegex(said, r"^ready after [1-9]\d* s \(")
        self.assertEqual((server.paths(), read(calls)), (["/healthz"] * 3, "0\n" * 3))
        self.assertGreater(time.monotonic() - began, 1.5, "it pauses between two looks")

    def test_a_server_that_does_not_listen_yet(self):
        path, calls = self.patient_curl()
        with Mock(in_turn(READY), listening=False) as server:
            probe = self.start(LONG, port=server.port, PATH=path)
            until(lambda: "7\n" in read(calls), what="a call that nobody takes")
            server.listen()
            code, said = self.end(probe)
        self.assertEqual(code, 0, said)
        self.assertRegex(read(calls), r"^(7\n)+0\n$")

    def test_whatever_is_not_ready_yet_is_waited_for(self):
        def breaks_off():
            yield b'{"status": "ready"}'
            raise ConnectionAbortedError

        def goes_on():
            yield b'{"status": "ready"}'
            while True:
                yield b" "
                time.sleep(0.1)

        well = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        cases = {
            "an error of a proxy": (502, "<html>Bad Gateway</html>"),
            "a key is asked for": (401, {"error": {"code": "invalid_api_key"}}),
            "another server": (404, "no such page"),
            "no content": (204, ""),
            "a body that looks like the status": (503, "ready\n200"),
            "a word about an earlier failure": (503, {"status": "starting", "note": "the last start failed"}),
            "a redirection, which is not followed": b"HTTP/1.1 302 Found\r\nLocation: /elsewhere\r\nContent-Length: 0\r\n\r\n",
            # curl 8.5 takes each of these three for an answer with the status 200 that is complete.
            "headers that stop where the connection ends": well,
            "a status line and no more": b"HTTP/1.1 200 OK\r\n",
            "a header that stops in its name": well + b"Content-Le",
            "a 200 that says nothing": (200, ""),
            "a 200 of another server": (200, "OK"),
            "a 200 that says something else": (200, {"status": "starting", "note": "ready"}),
            "a body that ends too early": well + b'Content-Length: 500\r\n\r\n{"status": "ready"',
            "a stream that breaks off": lambda: (200, breaks_off()),
            "a body that goes on for ever": lambda: (200, goes_on()),
            "nothing at all": None,
            "an end without a word": b"",
            "what is no HTTP": b"\x15\x03\x01\x00\x02\x02\x46\r\n\r\n",
        }
        # Side by side, for each takes some seconds.
        probes = []
        for what, first in cases.items():
            server = Mock(in_turn(first, READY))
            self.addCleanup(server.__exit__)
            server.__enter__()
            probes.append((what, server, self.start(LONG, port=server.port)))
        for what, server, probe in probes:
            with self.subTest(what):
                code, said = self.end(probe)
                self.assertEqual(code, 0, said)
                self.assertRegex(said, r"^ready after [1-9]\d* s \(")
                self.assertGreater(len(server.seen), 1)
                self.assertEqual(set(server.paths()), {"/healthz"})

    def test_it_is_ready_as_the_server_says_it(self):
        # However the words are set: the server writes them without a blank, and this test's with one.
        path, _ = self.patient_curl()
        for said in ('{"status":"ready"}', '{"active": 0, "status" :\n"ready"}', b'HTTP/1.0 200 OK\r\n\r\n{"status":"ready"}'):
            with Mock(in_turn(said if isinstance(said, bytes) else (200, said))) as server:
                code, text = self.probe(LONG, port=server.port, PATH=path)
            self.assertEqual(code, 0, text)
            self.assertEqual(len(server.seen), 1, said)
        # What the script looks for is what the source has, with the status that goes with each.
        source = rust()["crates/sparkplug-server/src/lib.rs"]
        self.assertRegex(source, r'StatusCode::OK,\s*json!\(\{"status": "ready"')
        self.assertRegex(source, r'StatusCode::SERVICE_UNAVAILABLE, json!\(\{"status": "failed"')

    def test_a_200_that_never_says_ready_is_named_when_the_time_is_up(self):
        path, _ = self.patient_curl()
        with Mock(in_turn((200, "OK"))) as server:
            code, said = self.probe("0", port=server.port, PATH=path)
        self.assertEqual(code, 1)
        self.assertRegex(said, r"^not ready after 0 s \(last status: 200 without the word of a server that is ready, http://")

    def test_an_answer_that_is_slow_is_one(self):
        def slowly():
            for piece in (b'{"status":', b' "ready"', b"}"):
                yield piece
                time.sleep(0.1)

        with Mock(lambda _: (200, slowly())) as server:
            code, said = self.probe(LONG, port=server.port)
        self.assertEqual(code, 0, said)

    def test_a_start_that_failed_is_not_waited_for(self):
        with Mock(in_turn(STARTING, FAILED)) as server:
            code, said = self.probe(LONG, port=server.port)
        self.assertEqual(code, 1)
        self.assertRegex(said, r'^the server failed to start: \{.*"failed".*CUDA_ERROR_ECC_UNCORRECTABLE.*\}$')

    def test_a_server_that_is_gone_is_not_waited_for(self):
        gone = program(self, ["true"])
        gone.wait()
        with Mock(None, listening=False) as nobody:
            code, said = self.probe(LONG, port=nobody.port, MAINPID=gone.pid)
        self.assertEqual((code, said), (1, f"the server (pid {gone.pid}) exited before it was ready"))

    def test_a_server_that_goes_while_it_is_waited_for(self):
        main = program(self, ["cat"], stdin=subprocess.PIPE)
        with Mock(in_turn(STARTING)) as server:
            probe = self.start(LONG, port=server.port, MAINPID=main.pid)
            until(lambda: server.seen)
            self.assertIsNone(probe.poll())
            main.kill()
            main.wait()
            self.assertEqual(self.end(probe), (1, f"the server (pid {main.pid}) exited before it was ready"))

    def test_when_the_time_is_up(self):
        path, _ = self.patient_curl()
        for status in (503, 401, 500):
            with Mock(in_turn((status, {"status": "starting"}))) as server:
                url = f"http://127.0.0.1:{server.port}/healthz"
                for limit in ("0", "1") if status == 503 else ("0",):
                    code, said = self.probe(limit, port=server.port, PATH=path)
                    self.assertEqual((code, said), (1, f"not ready after {limit} s (last status: {status}, {url})"))
        with Mock(None, listening=False) as nobody:
            code, said = self.probe("0", port=nobody.port)
        self.assertEqual((code, said), (1, f"not ready after 0 s (last status: none, http://127.0.0.1:{nobody.port}/healthz)"))

    def test_a_server_that_takes_the_call_and_says_nothing(self):
        # If the call itself had no limit, neither would this.
        with Mock(lambda _: None) as server:
            code, said = self.probe("1", port=server.port)
        self.assertEqual(code, 1)
        self.assertIn("last status: none", said)

    def left_of(self, group):
        """The processes of the group that run. One that has ended may stand there until somebody asks for its exit code."""
        found = []
        for stat in Path("/proc").glob("[0-9]*/stat"):
            with contextlib.suppress(OSError):
                state, _, its = stat.read_bytes().rpartition(b")")[2].split()[:3]
                if int(its) == group and state != b"Z":
                    found.append(stat.parent.name)
        return found

    def test_a_signal_ends_it_and_what_it_has_started(self):
        # systemd sends it to all processes of the unit, and whoever does it by hand to this one alone.
        for send in (os.killpg, os.kill):
            with Mock(lambda _: None) as server:
                probe = self.start(LONG, port=server.port, group=True)
                until(lambda: server.seen)
                self.assertTrue(self.left_of(probe.pid))
                send(probe.pid, signal.SIGTERM)
                self.assertEqual(self.end(probe), (-signal.SIGTERM, ""))
                # The call that nobody answers may go on without it, but not for long.
                until(lambda: not self.left_of(probe.pid), what="the end of what it has started")

    def test_what_is_no_number_of_seconds(self):
        with Mock(in_turn(READY)) as server:
            for wrong in ("abc", "-1", "1.5", "5m", "0x10", " 5", "5 ", "+5", "1e3", "\u0665", "9999999999", "$(id)"):
                code, said = self.probe(wrong, port=server.port)
                self.assertEqual((code, said), (2, f"SECONDS is a whole number, not '{wrong}' (usage: sparkplug-wait-ready [SECONDS])"))
            self.assertEqual(self.probe("1", "2", port=server.port)[0], 2)
            self.assertEqual(server.seen, [])
            # Not the octal numbers that these would be to a shell, and the default for none.
            for right in (["089"], ["0100"], [""], []):
                self.assertEqual(self.probe(*right, port=server.port)[0], 0, right)

    def test_the_machine_itself_is_asked_and_no_proxy(self):
        with tempfile.TemporaryDirectory() as home, Mock(in_turn(READY)) as server, Mock(None, listening=False) as nobody:
            proxy = "http://%s:%d" % nobody.address
            Path(home, ".curlrc").write_text(f'proxy = "{proxy}"\nfail\n', encoding="utf-8")
            proxies = {name: proxy for name in ("http_proxy", "HTTP_PROXY", "ALL_PROXY", "all_proxy")}
            code, said = self.probe("60", port=server.port, home=home, **proxies)
        self.assertEqual(code, 0, said)

    def test_a_server_for_all_addresses_is_asked_at_this_one(self):
        with Mock(in_turn(READY)) as server:
            for host in ("0.0.0.0", "localhost", ""):
                code, said = self.probe("60", port=server.port, SPARKPLUG_HOST=host)
                self.assertEqual(code, 0, f"{host}: {said}")

    @unittest.skipUnless(have_ipv6(), "no IPv6")
    def test_addresses_of_ipv6(self):
        with Mock(in_turn(READY), host="::1") as server:
            for host in ("::", "[::]", "::1", "[::1]"):
                code, said = self.probe("60", port=server.port, SPARKPLUG_HOST=host)
                self.assertEqual(code, 0, said)
                self.ready(said, f"http://[::1]:{server.port}/healthz")
            # Whatever else is written for the same two is an address as well, and gets its brackets.
            for host in ("0:0:0:0:0:0:0:1", "::0"):
                code, said = self.probe("60", port=server.port, SPARKPLUG_HOST=host)
                self.assertEqual(code, 0, said)
                self.ready(said, f"http://[{host}]:{server.port}/healthz")
        with Mock(in_turn(READY)) as server:
            code, said = self.probe("60", port=server.port, SPARKPLUG_HOST="::ffff:127.0.0.1")
            self.assertEqual(code, 0, said)
            self.ready(said, f"http://[::ffff:127.0.0.1]:{server.port}/healthz")

    def test_what_it_asks_without_any_variables(self):
        # There may be a server on this machine, and it is no part of this: curl is another one here.
        path, calls = self.curl('printf "%s\\n" "$@" > "$CALLS"', "printf '{\"status\":\"ready\"}\\n200'")
        code, said = self.probe(PATH=path)
        self.assertEqual(code, 0, said)
        url = "http://{}:{}/healthz".format(*(serve_flags()[f"SPARKPLUG_{name}"].default for name in ("HOST", "PORT")))
        self.ready(said, url)
        words = read(calls).splitlines()
        self.assertEqual((words[0], words[-1]), ("-q", url), "-q does nothing in another place")
        self.assertEqual([words[words.index(flag) + 1] for flag in ("--noproxy", "--max-time")], ["*", "2"])

    def test_a_value_is_never_a_command(self):
        path, calls = self.curl('printf "%s\\n" "$@" >> "$CALLS"', "exit 3")
        trap = calls.with_name("trap")
        for text in (f"$(touch {trap})", f"`touch {trap}`", f"1; touch {trap}", f"1 & touch {trap}", f"a[$(touch {trap})]", "*", "a b", '"', "\\"):
            calls.write_text("", encoding="utf-8")
            self.assertEqual(self.probe("0", PATH=path, SPARKPLUG_PORT=text), (2, f"SPARKPLUG_PORT is a port from 1 to 65535, not '{text}'"))
            self.assertEqual(read(calls), "", "a port that is none is refused before anybody is asked")
            url = f"http://{text}:1/healthz"
            code, said = self.probe("0", PATH=path, SPARKPLUG_PORT=1, SPARKPLUG_HOST=text)
            self.assertEqual((code, said), (1, f"not ready after 0 s (last status: none, {url})"))
            self.assertEqual(read(calls).splitlines()[-1], url, "one word, as it stands")
            self.assertEqual(self.probe("0", PATH=path, MAINPID=text), (2, f"MAINPID is the number of a process, not '{text}'"))
            self.assertEqual(self.probe(text, PATH=path)[0], 2)
        self.assertFalse(trap.exists())

    def test_a_port_that_is_none(self):
        # The script refuses these itself, before curl is asked.
        for port in ("http", "70000", "-1", "80:80", "1.5", "0", "65536"):
            self.assertEqual(self.probe("0", port=port), (2, f"SPARKPLUG_PORT is a port from 1 to 65535, not '{port}'"))

    def test_without_curl_it_says_so(self):
        with tempfile.TemporaryDirectory() as empty:
            code, said = self.probe(LONG, script=(shutil.which("bash"), SCRIPT), PATH=empty)
        self.assertEqual((code, said), (1, "curl is not installed"))


if __name__ == "__main__":
    unittest.main()
