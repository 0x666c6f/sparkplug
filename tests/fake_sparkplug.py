"""A stand-in for the program `sparkplug`, as deploy/soak/soak.py uses it: `serve` and `bench`, without an engine.

It takes only flags that the real one has (from the Rust source), and its answers look like the real ones. It can also
do what a real one should not: $FAKE lists the faults, separated by commas.

    record-hangs    `serve --self-check-record` never ends       leaks       it takes 1 GiB more once it has clients
    does-not-start  `serve` ends with 3                          panics      a line of its log says so
    dies            the self-check fails while clients are there forgets     nothing is known after a restart
    no-models       /v1/models has none                          bad-bench   the clients report errors and violations
    no-bench        the clients end with 1 at once

$FAKE_CALLS names a file that gets a line of JSON for each start: the arguments, the process, the SPARKPLUG_* variables.
"""
import hashlib
import http.client
import json
import os
import signal
import sys
import threading
import time
import urllib.parse
from pathlib import Path

from support import SERVE, Mock, flags

FAULTS = set(filter(None, os.environ.get("FAKE", "").split(",")))
GIB = 1 << 30


def say(line):
    print(line, file=sys.stderr, flush=True)


def arguments(words, files):
    """The flags and their values. The real one ends with 2, too, at a flag that the command does not have."""
    known = {name: flag for name, ways in flags().items() for flag in ways if flag.file.endswith(files)}
    found, i = {}, 0
    while i < len(words):
        name, equals, value = words[i].partition("=")
        if name not in known:
            say(f"error: unexpected argument '{name}' found")
            sys.exit(2)
        if known[name].kind != "bool" and not equals:
            i += 1
            value = words[i]
        found[name] = value
        i += 1
    return found


class Server:
    def __init__(self, given):
        self.key = given.get("--api-key")
        self.grace = float(given["--shutdown-grace"])
        self.collector = given["--otlp-endpoint"]
        self.cache = Path(given["--ssd-cache"])
        self.cache.mkdir(exist_ok=True)
        self.state, self.active, self.served = "ready", 0, 0
        self.cut = threading.Event()  # the grace is over
        self.failures = self.accepted = self.write_errors = 0
        self.checks = 1
        self.end = None  # the exit code, once it is to end

    def page(self):
        grown = GIB if "leaks" in FAULTS and self.served > 2 else 0
        memory = {"committed": 4 * GIB + grown, "anonymous": GIB + grown}
        lines = {
            "active_requests": self.active,
            "queue_depth": 0,  # no check looks at it, so it is not in samples.jsonl either
            'requests_total{outcome="failed"}': 0,
            'unified_memory_bytes{kind="available"}': 60 * GIB,
            'self_checks_total{result="passed"}': self.checks,
            'self_checks_total{result="wrong"}': 0,
            'trace_export_spans_total{result="accepted"}': self.accepted,
            'trace_export_spans_total{result="dropped"}': 0,
            "trace_export_failures_total": self.failures,
            "ssd_prefix_cache_unsaved_slots": 0,
            "ssd_prefix_cache_live_checkpoints": len(list(self.cache.iterdir())),
            "ssd_prefix_cache_write_errors_total": self.write_errors,
            "ssd_prefix_cache_txns_refused_total": 0,
            "ssd_prefix_cache_writes_disabled": int(self.write_errors > 0),
            **{f'process_memory_bytes{{kind="{kind}"}}': n for kind, n in memory.items()},
            **{f'memory_plan_bytes{{part="{part}"}}': 1 << 20 for part in ("weights", "slots", "checkpoints", "ram_tier", "scratch")},
        }
        return "# HELP sparkplug_active_requests Requests that run.\n" + "".join(f"sparkplug_{name} {value}\n" for name, value in lines.items())

    def answer(self, request):
        if request.path == "/healthz":
            return (200 if self.state == "ready" else 503), {"status": self.state}
        if request.path == "/metrics":
            return 200, self.page()
        if self.key and request.headers.get("authorization") != f"Bearer {self.key}":
            return 401, {"error": {"code": "invalid_api_key", "message": "no or a wrong API key"}}
        if request.path == "/v1/models":
            return 200, {"data": [] if "no-models" in FAULTS else [{"id": "tiny", "max_model_len": 4096}]}
        if request.path == "/tokenize":
            return 200, {"tokens": [97]}
        if request.path == "/selfcheck":
            self.checks += 3
            return 200, {"status": "passed"}
        if self.state != "ready":
            return 503, {"error": {"code": "shutting_down", "message": "the server is shutting down"}}
        self.served += 1
        answer = self.chat(request.body["messages"])
        return 200, self.stream() if request.body.get("stream") else answer

    def chat(self, messages):
        """The same answer to the same messages, and in the cache a file for each conversation."""
        said = json.dumps(messages)
        name = hashlib.sha256(said.encode()).hexdigest()
        known = (self.cache / name).exists() and "forgets" not in FAULTS
        if not known and not self.write_errors:
            try:
                (self.cache / name).write_bytes(b"saved")
            except OSError:  # a limit on the size of files, or a full disk
                self.write_errors += 1
        tokens = len(said) // 4
        usage = {"prompt_tokens": tokens, "prompt_tokens_details": {"cached_tokens": tokens - 1 if known else 0}}
        return {"choices": [{"message": {"reasoning": name, "content": None}, "finish_reason": "length"}], "usage": usage}

    def stream(self):
        """An answer that goes on until it is cut off."""
        self.active += 1
        try:
            yield b": the first word comes later\n\n"
            while not self.cut.wait(0.05):
                yield b'data: {"choices":[{"delta":{"content":"a"},"finish_reason":null}]}\n\n'
            yield b'data: {"error":{"code":"shutting_down","message":"cut off"}}\n\ndata: [DONE]\n\n'
        finally:
            self.active -= 1

    def export(self):
        """A trace now and then, to whoever is at the address of the collector."""
        while True:
            try:
                connection = http.client.HTTPConnection(self.collector, timeout=0.5)
                connection.request("POST", "/v1/traces", b"{}")
                if connection.getresponse().status != 200:
                    raise OSError("refused")
                self.accepted += 5
            except (OSError, http.client.HTTPException):
                self.failures += 1
            time.sleep(0.1)

    def run(self):
        if "does-not-start" in FAULTS:
            say("sparkplug: invalid artifact: bad magic")
            # Its log ends before it does, as that of a process with much memory to give back.
            os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
            time.sleep(0.3)
            return 3
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "state", "draining"))
        with Mock(self.answer) as mock:
            threading.Thread(target=self.export, daemon=True).start()
            say("ready in 0.01 s (backend reference, a stand-in)")
            say("listening on %s:%d" % mock.address)
            if "panics" in FAULTS:
                say("thread 'http' panicked at a place in the source")
            while self.state == "ready":
                time.sleep(0.02)
                if "dies" in FAULTS and self.served > 2:
                    say("sparkplug: the self-check failed: the answer to the prompt is another one")
                    return 9
            until = time.monotonic() + self.grace
            while self.active and time.monotonic() < until:
                time.sleep(0.02)
            self.cut.set()
            # Somebody has to find it draining; the real one saves in this time.
            time.sleep(0.4)
        return 0


def serve(words):
    given = arguments(words[1:], SERVE)
    if "--self-check-record" in given:
        while "record-hangs" in FAULTS:
            time.sleep(1)
        Path(given["--self-check"]).write_text("{}", encoding="utf-8")
        return 0
    if not Path(given["--self-check"]).exists():
        say("sparkplug: --self-check: the answers were not recorded")
        return 2
    return Server(given).run()


def bench(words):
    """Asks now and then until the time is over, or the server is gone."""
    given, requests = arguments(words, ("cli/bench.rs", "cli/mod.rs")), 0
    url = urllib.parse.urlsplit(given["--url"])
    headers = {"Authorization": f"Bearer {os.environ['SPARKPLUG_API_KEY']}"} if "SPARKPLUG_API_KEY" in os.environ else {}
    until = time.monotonic() + float(given["--duration"])
    while time.monotonic() < until:
        try:
            if "no-bench" in FAULTS:
                raise OSError("HTTP 401")
            connection = http.client.HTTPConnection(url.hostname, url.port, timeout=5)
            body = {"messages": [{"role": "user", "content": f"number {requests % 3}"}]}
            connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            status = connection.getresponse().status
            if status != 200:
                raise OSError(f"HTTP {status}")
        except (OSError, http.client.HTTPException) as e:
            say(f"sparkplug: {e!r}")
            return 1
        requests += 1
        time.sleep(0.05)
    bad = "bad-bench" in FAULTS
    report = {"requests": requests, "tokens": 16 * requests, "invariant_checks": 5 * requests, "drift_pct": -0.5, "scenarios": {}}
    report.update(errors=2 * bad, error_lines=["stream 7: cut off"] * bad, invariant_violations=int(bad), violation_lines=["a token twice"] * bad)
    Path(given["--report"]).write_text(json.dumps(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    if "FAKE_CALLS" in os.environ:
        variables = {name: value for name, value in os.environ.items() if name.startswith("SPARKPLUG_")}
        with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as calls:
            calls.write(json.dumps({"arguments": sys.argv[1:], "pid": os.getpid(), "variables": variables}) + "\n")
    sys.exit({"serve": serve, "bench": bench}[sys.argv[1]](sys.argv[2:]))
