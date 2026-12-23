#!/usr/bin/env python3
"""deploy/systemd/sparkplug-wait-ready against a server that says what the test wants: when it ends, with which code, and
what stands in the journal then.

    python3 -B -m unittest discover -s tests -p 'test_wait_ready.py'
"""
import os
import re
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

from support import SYSTEMD, Mock, free_port

SCRIPT = str(SYSTEMD / "sparkplug-wait-ready")
# As crates/sparkplug-server answers /healthz.
READY = (200, {"status": "ready", "state": "ready", "queue_depth": 0, "active": 0, "max_concurrency": 8, "uptime_s": 1.5})
STARTING = (503, {"status": "starting"})
FAILED = (503, {"status": "failed", "error": "device error: CUDA_ERROR_ECC_UNCORRECTABLE"})


def in_turn(*answers):
    """One answer after the other, and the last one from then on."""
    left = list(answers)
    return lambda _: left.pop(0) if len(left) > 1 else left[0]


def have_ipv6():
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


@unittest.skipUnless(shutil.which("curl") and shutil.which("bash"), "no bash or no curl")
class WaitReady(unittest.TestCase):
    def probe(self, *arguments, port=None, home="/nonexistent", script=(SCRIPT,), **variables):
        """Runs it as the unit does: with the variables that systemd gives it, and no terminal. Gives the exit code, what it
        said, and the seconds that it took."""
        env = {"PATH": os.environ["PATH"], "HOME": home, **{k: str(v) for k, v in variables.items()}}
        if port is not None:
            env["SPARKPLUG_PORT"] = str(port)
        began = time.monotonic()
        done = subprocess.run([*script, *arguments], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)
        self.assertFalse(done.stdout and done.stderr, "either it is ready or it says why not")
        for line in (done.stdout + done.stderr).splitlines():
            self.assertTrue(line.startswith("sparkplug-wait-ready: "), line)
        return done.returncode, (done.stdout + done.stderr)[len("sparkplug-wait-ready: ") :].rstrip("\n"), time.monotonic() - began

    def ready_at_once(self, said, url):
        # It counts whole seconds: the first one may end between two looks at the clock.
        self.assertRegex(said, rf"^ready after [01] s \({re.escape(url)}\)$")

    def test_a_server_that_is_ready(self):
        with Mock(in_turn(READY)) as server:
            code, said, took = self.probe("290", port=server.port, SPARKPLUG_HOST="127.0.0.1", MAINPID=os.getpid())
        self.assertEqual(code, 0, said)
        self.ready_at_once(said, f"http://127.0.0.1:{server.port}/healthz")
        self.assertLess(took, 5)
        (request,) = server.seen
        self.assertEqual((request.method, request.path), ("GET", "/healthz"))
        # Nobody has to give it the key, which a process list would show.
        self.assertNotIn("authorization", request.headers)

    def test_a_server_that_gets_ready(self):
        with Mock(in_turn(STARTING, STARTING, READY)) as server:
            code, said, took = self.probe("20", port=server.port)
        self.assertEqual(code, 0, said)
        self.assertRegex(said, r"^ready after [1-9] s \(")
        self.assertEqual(server.paths(), ["/healthz"] * 3)
        self.assertGreater(took, 1.5)

    def test_a_server_that_does_not_listen_yet(self):
        port, came = free_port(), []

        def late():
            time.sleep(1.2)
            server = Mock(in_turn(READY), port=port)
            came.append(server.__enter__())

        coming = threading.Thread(target=late)
        coming.start()
        code, said, _ = self.probe("20", port=port)
        coming.join()
        came[0].__exit__()
        self.assertEqual(code, 0, said)

    def test_a_start_that_failed_is_not_waited_for(self):
        with Mock(in_turn(STARTING, FAILED)) as server:
            code, said, took = self.probe("290", port=server.port)
        self.assertEqual(code, 1)
        self.assertRegex(said, r'^the server failed to start: \{.*"failed".*CUDA_ERROR_ECC_UNCORRECTABLE.*\}$')
        self.assertLess(took, 10)

    def test_a_server_that_is_gone_is_not_waited_for(self):
        gone = subprocess.Popen(["true"])
        gone.wait()
        code, said, took = self.probe("290", port=free_port(), MAINPID=gone.pid)
        self.assertEqual((code, said), (1, f"the server (pid {gone.pid}) exited before it was ready"))
        self.assertLess(took, 5)

    def test_when_the_time_is_up(self):
        with Mock(in_turn(STARTING)) as server:
            url = f"http://127.0.0.1:{server.port}/healthz"
            code, said, took = self.probe("1", port=server.port)
            self.assertEqual((code, said), (1, f"not ready after 1 s (last status: 503, {url})"))
            self.assertLess(took, 6)
        port = free_port()
        code, said, _ = self.probe("0", port=port)
        self.assertEqual((code, said), (1, f"not ready after 0 s (last status: none, http://127.0.0.1:{port}/healthz)"))

    def test_a_server_that_takes_the_call_and_says_nothing(self):
        with Mock(lambda _: None) as server:
            code, said, took = self.probe("1", port=server.port)
        self.assertEqual(code, 1)
        self.assertIn("last status: none", said)
        self.assertLess(took, 8, "one call may take two seconds")

    def test_what_is_no_number_of_seconds(self):
        with Mock(in_turn(READY)) as server:
            for wrong in ("abc", "-1", "1.5", "5m", "0x10", " 5", "9999999999", "$(id)"):
                code, said, took = self.probe(wrong, port=server.port)
                self.assertEqual((code, said), (2, f"SECONDS is a whole number, not '{wrong}' (usage: sparkplug-wait-ready [SECONDS])"))
                self.assertLess(took, 5)
            self.assertEqual(self.probe("1", "2", port=server.port)[0], 2)
            self.assertEqual(server.seen, [])
            # Not the octal numbers that these would be to a shell, and the default for none.
            for right in (["08"], ["010"], [""], []):
                self.assertEqual(self.probe(*right, port=server.port)[0], 0, right)

    def test_the_machine_itself_is_asked_and_no_proxy(self):
        nobody = f"http://127.0.0.1:{free_port()}"
        with tempfile.TemporaryDirectory() as home, Mock(in_turn(READY)) as server:
            Path(home, ".curlrc").write_text(f'proxy = "{nobody}"\nfail\n', encoding="utf-8")
            proxies = {name: nobody for name in ("http_proxy", "HTTP_PROXY", "ALL_PROXY", "all_proxy")}
            code, said, _ = self.probe("0", port=server.port, home=home, **proxies)
        self.assertEqual(code, 0, said)

    def test_a_server_for_all_addresses_is_asked_at_this_one(self):
        with Mock(in_turn(READY)) as server:
            for host in ("0.0.0.0", "localhost", ""):
                code, said, _ = self.probe("0", port=server.port, SPARKPLUG_HOST=host)
                self.assertEqual(code, 0, f"{host}: {said}")

    @unittest.skipUnless(have_ipv6(), "no IPv6")
    def test_addresses_of_ipv6(self):
        with Mock(in_turn(READY), host="::1") as server:
            for host in ("::", "[::]", "::1", "[::1]"):
                code, said, _ = self.probe("0", port=server.port, SPARKPLUG_HOST=host)
                self.assertEqual(code, 0, said)
                self.ready_at_once(said, f"http://[::1]:{server.port}/healthz")

    def test_without_curl_it_says_so(self):
        with tempfile.TemporaryDirectory() as empty:
            code, said, _ = self.probe("290", script=(shutil.which("bash"), SCRIPT), PATH=empty)
        self.assertEqual((code, said), (1, "curl is not installed"))


if __name__ == "__main__":
    unittest.main()
