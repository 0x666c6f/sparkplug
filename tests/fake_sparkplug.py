"""A stand-in for the program `sparkplug`, as deploy/soak/soak.py uses it: `serve` and `bench`, without an engine.

It takes only flags that the real one has (from the Rust source), and its answers look like the real ones, those to a
request that is wrong as well. It can also do what a real one should not: $FAKE lists the faults, separated by commas.

    record-hangs    `serve --self-check-record` never ends       leaks       it takes 1 GiB more once it has clients
    does-not-start  `serve` ends with 3                          panics      a line of its log says so
    dies            the self-check fails while clients are there forgets     nothing is known after a restart
    no-models       /v1/models has none                          changes     it has other answers after a restart
    no-bench        the clients end with 1 at once               wrong       a self-check finds a wrong answer
    bad-bench       the clients report errors and violations     fails       it counts a request that failed
    takes-late      it answers while it drains                   silent      no trace that is lost is counted
    bad-exit        it ends with 1 after a drain                 cuts        what a drain cuts off is not told so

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

from support import SERVE, Mock, flags, size

FAULTS = set(filter(None, os.environ.get("FAKE", "").split(",")))
GIB = 1 << 30
MODEL, CONTEXT = "tiny", 4096
# As the real one has it, and test_fake_sparkplug.py holds this to its source: the status and the type of an error by its
# code, the method of a path, and the paths for which nobody needs the key.
ERRORS = {
    "invalid_json": (400, "invalid_request_error"),
    "invalid_value": (400, "invalid_request_error"),
    "invalid_api_key": (401, "authentication_error"),
    "model_not_found": (404, "invalid_request_error"),
    "not_found": (404, "invalid_request_error"),
    "method_not_supported": (405, "invalid_request_error"),
    "request_too_large": (413, "invalid_request_error"),
    "self_check_failed": (500, "server_error"),
    "shutting_down": (503, "server_error"),
}
ROUTES = {
    "/healthz": "GET",
    "/metrics": "GET",
    "/v1/models": "GET",
    "/tokenize": "POST",
    "/selfcheck": "POST",
    "/v1/chat/completions": "POST",
}
OPEN = ("/healthz", "/metrics")


def say(line):
    print(line, file=sys.stderr, flush=True)


def arguments(words, files):
    """The flags and their values, or their defaults. The real one ends with 2, too, at a flag that the command does not
    have, and at one whose value is missing."""
    known = {name: flag for name, ways in flags().items() for flag in ways if flag.file.endswith(files)}
    found, left = {name: flag.default for name, flag in known.items() if flag.default is not None}, iter(words)
    for word in left:
        name, equals, value = word.partition("=")
        if name not in known:
            say(f"error: unexpected argument '{name}' found")
            sys.exit(2)
        if known[name].kind != "bool" and not equals:
            value = next(left, None)
            if value is None:
                say(f"error: a value is required for '{name}' but none was supplied")
                sys.exit(2)
        found[name] = value
    return found


class Refused(Exception):
    """What a request gets instead of an answer."""

    def __init__(self, code, message, param=None):
        super().__init__(message)
        self.status, kind = ERRORS[code]
        self.body = {"error": {"message": message, "type": kind, "param": param, "code": code}}


def shutting_down():
    return Refused("shutting_down", "the server is shutting down")


def fields(body):
    if not isinstance(body, dict):
        raise Refused("invalid_json", "body must be a JSON object")
    return body


def event(data):
    return b"data: %b\n\n" % json.dumps(data).encode()


class Server:
    def __init__(self, given):
        self.key = given.get("--api-key")
        self.grace = float(given["--shutdown-grace"])
        self.most = size(given["--max-body-bytes"])
        self.collector = given["--otlp-endpoint"]
        self.cache = Path(given["--ssd-cache"])
        self.cache.mkdir(exist_ok=True)
        self.state = "ready"
        self.cut = threading.Event()  # the grace is over
        self.lock = threading.Lock()
        self.active = self.served = self.late = self.accepted = self.failures = self.write_errors = self.wrong = 0
        self.checks = 1

    def count(self, what, by=1):
        """Each request has a thread of its own, and between the reading and the writing of `+=` another one may count."""
        with self.lock:
            setattr(self, what, getattr(self, what) + by)

    def page(self):
        grown = GIB if "leaks" in FAULTS and self.served > 2 else 0
        memory = {"committed": 4 * GIB + grown, "anonymous": GIB + grown}
        lines = {
            "active_requests": self.active,
            "queue_depth": 0,  # no check looks at it, so it is not in samples.jsonl either
            'requests_total{outcome="failed"}': int("fails" in FAULTS and self.served > 2),
            'unified_memory_bytes{kind="available"}': 60 * GIB,
            'self_checks_total{result="passed"}': self.checks,
            'self_checks_total{result="wrong"}': self.wrong,
            'trace_export_spans_total{result="accepted"}': self.accepted,
            'trace_export_spans_total{result="dropped"}': 0,
            "trace_export_failures_total": 0 if "silent" in FAULTS else self.failures,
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
        try:
            return self.look_at(request)
        except Refused as refused:
            return refused.status, refused.body

    def look_at(self, request):
        """In the order of the real one: whoever has no key learns only that a path does not exist, and in a drain nobody
        learns what else is wrong with a request."""
        path, method = request.path, request.method
        if path not in ROUTES:
            raise Refused("not_found", "unknown path")
        scheme, _, key = request.headers.get("authorization", "").partition(" ")
        if self.key and path not in OPEN and (scheme.lower(), key) != ("bearer", self.key):
            raise Refused("invalid_api_key", "missing or invalid bearer token")
        if method != ROUTES[path]:
            raise Refused("method_not_supported", f"Not allowed to {method} on {path}")
        if path == "/healthz":
            return (200 if self.state == "ready" else 503), {"status": self.state}
        if path == "/metrics":
            return 200, self.page()
        if path == "/v1/models":
            return 200, {"object": "list", "data": [] if "no-models" in FAULTS else [{"id": MODEL, "max_model_len": CONTEXT}]}
        if path == "/selfcheck":
            return self.check()
        if request.body is Mock.TOO_LARGE:
            raise Refused("request_too_large", f"the body exceeds {self.most} bytes")
        if path == "/tokenize":
            return self.tokenize(fields(request.body))
        if self.state != "ready":
            self.count("late")
            if "takes-late" not in FAULTS:
                raise shutting_down()
        return self.chat(fields(request.body))

    def check(self):
        if self.state != "ready":
            raise shutting_down()
        self.count("checks", 3)
        if "wrong" in FAULTS:
            self.count("wrong")
            raise Refused("self_check_failed", "the answer to the prompt is another one")
        return 200, {"status": "passed"}

    def tokenize(self, body):
        """A token for each letter, the number of which is that of the letter."""
        if not isinstance(body.get("prompt"), str):
            raise Refused("invalid_value", "`prompt` or `messages` is required", "prompt")
        tokens = [ord(letter) for letter in body["prompt"]]
        return 200, {"count": len(tokens), "max_model_len": CONTEXT, "tokens": tokens}

    def chat(self, body):
        if "model" not in body:
            raise Refused("invalid_value", "`model` is required", "model")
        if body["model"] != MODEL:
            raise Refused("model_not_found", f"model {json.dumps(body['model'])} is not served; served: {MODEL}", "model")
        if not body.get("messages"):
            raise Refused("invalid_value", "`messages` is required", "messages")
        self.count("served")
        answer = self.complete(body["messages"])
        return 200, self.stream(body.get("max_tokens")) if body.get("stream") else answer

    def complete(self, messages):
        """The same answer to the same messages, and in the cache a file for each conversation."""
        said = json.dumps(messages)
        name = hashlib.sha256(said.encode()).hexdigest()
        known = (self.cache / name).exists() and "forgets" not in FAULTS
        if not known and not self.write_errors:
            try:
                (self.cache / name).write_bytes(b"saved")
            except OSError:  # a limit on the size of files, or a full disk
                self.count("write_errors")
        tokens = len(said) // 4
        usage = {"prompt_tokens": tokens, "prompt_tokens_details": {"cached_tokens": tokens - 1 if known else 0}}
        said = f"{name} of {os.getpid()}" if "changes" in FAULTS else name
        return {"choices": [{"message": {"reasoning": said, "content": None}, "finish_reason": "length"}], "usage": usage}

    def stream(self, tokens):
        """An answer that goes on until it has as many `tokens`, if somebody has said how many, or until it is cut off."""
        self.count("active")
        try:
            yield b": keep-alive\n\n"
            while not self.cut.wait(0.05):
                yield event({"choices": [{"delta": {"content": "a"}, "finish_reason": None}]})
                tokens = tokens and tokens - 1
                if tokens == 0:
                    yield event({"choices": [{"delta": {}, "finish_reason": "length"}]}) + b"data: [DONE]\n\n"
                    return
            if "cuts" in FAULTS:
                raise ConnectionAbortedError
            yield event(shutting_down().body)
        finally:
            self.count("active", -1)

    def export(self):
        """A trace now and then, to whoever is at the address of the collector."""
        while not self.cut.wait(0.1):
            connection = http.client.HTTPConnection(self.collector, timeout=0.5)
            try:
                connection.request("POST", "/v1/traces", b"{}")
                if connection.getresponse().status != 200:
                    raise OSError("refused")
                self.count("accepted", 5)
            except (OSError, http.client.HTTPException):
                self.count("failures")
            finally:
                connection.close()

    def run(self):
        if "does-not-start" in FAULTS:
            say("sparkplug: invalid artifact: bad magic")
            # Its log ends before it does, as that of a process with much memory to give back.
            os.dup2(os.open(os.devnull, os.O_WRONLY), 2)
            time.sleep(0.3)
            return 3
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "state", "draining"))
        with Mock(self.answer, most=self.most) as mock:
            threading.Thread(target=self.export, daemon=True).start()
            say("ready in 0.01 s (backend reference, a stand-in)")
            say("listening on %s:%d" % mock.address)
            if "panics" in FAULTS:
                say("thread 'http' panicked at a place in the source")
            while self.state == "ready":
                time.sleep(0.02)
                if "dies" in FAULTS and self.served > 2:
                    say("sparkplug: the self-check failed: the answer to the prompt is another one")
                    self.cut.set()
                    return 9
            self.drain(mock)
        return int("bad-exit" in FAULTS)

    def drain(self, mock):
        until = time.monotonic() + self.grace
        while self.active and time.monotonic() < until:
            time.sleep(0.02)
        self.cut.set()
        # Somebody has to find it draining and to be refused; the real one saves in this time. An idle server has no visitor,
        # so this waits until none has come for so many looks. It counts them because a clock does not know whether the
        # visitor had the time to come: on a machine that is busy the looks take longer as well.
        quiet, seen = 0, len(mock.seen)
        while quiet < 50 and not self.late:
            time.sleep(0.02)
            quiet, seen = 0 if len(mock.seen) > seen else quiet + 1, len(mock.seen)


def serve(words):
    given = arguments(words[1:], SERVE)
    if "--self-check-record" in given:
        while "record-hangs" in FAULTS:
            # The soak waits for this without a limit, and may get a signal in the moment before it goes to sleep. Python looks
            # for one between two of its steps, so there has to be a next one.
            say("another prompt")
            time.sleep(0.1)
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
        connection = http.client.HTTPConnection(url.hostname, url.port, timeout=60)
        try:
            if "no-bench" in FAULTS:
                raise OSError("HTTP 401")
            body = {"model": MODEL, "messages": [{"role": "user", "content": f"number {requests % 3}"}]}
            connection.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            status = connection.getresponse().status
            if status != 200:
                raise OSError(f"HTTP {status}")
        except (OSError, http.client.HTTPException) as e:
            say(f"sparkplug: {e!r}")
            return 1
        finally:
            connection.close()
        requests += 1
        time.sleep(0.05)
    bad = "bad-bench" in FAULTS
    report = {"requests": requests, "tokens": 16 * requests, "invariant_checks": 5 * requests, "drift_pct": -0.5, "scenarios": {}}
    report.update(errors=2 * bad, error_lines=["stream 7: cut off"] * bad, invariant_violations=int(bad), violation_lines=["a token twice"] * bad)
    Path(given["--report"]).write_text(json.dumps(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    # If whoever would end it is gone, it goes as well.
    signal.alarm(600)
    if "FAKE_CALLS" in os.environ:
        variables = {name: value for name, value in os.environ.items() if name.startswith("SPARKPLUG_")}
        with open(os.environ["FAKE_CALLS"], "a", encoding="utf-8") as calls:
            calls.write(json.dumps({"arguments": sys.argv[1:], "pid": os.getpid(), "variables": variables}) + "\n")
    sys.exit({"serve": serve, "bench": bench}[sys.argv[1]](sys.argv[2:]))
