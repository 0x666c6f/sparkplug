#!/usr/bin/env python3
"""Runs `sparkplug serve` under mixed traffic while things go wrong around it, and holds it to gate G-S1
(docs/SPEC.md): no error, no broken invariant, no memory beyond the start-up plan, no loss of speed.

    deploy/soak/soak.py ARTIFACT.splug [--minutes 30] [--out DIR] [--disk DIR] [-- FLAGS-OF-SERVE]

First the steady part, --minutes long, on one server. Its clients are those of `sparkplug bench --suite soak`, which
check every answer; beside them others leave in the middle of a request or stop reading. Meanwhile the trace
collector is out of reach, hangs, refuses and recovers.

Then what needs a pause, about a minute: the disk of the SSD prefix cache takes no more bytes when a conversation is to
be saved (the engine saves only while it has nothing else to do); a drain with a conversation in every slot, half of
them in the middle of an answer; and a kill. The next server has to know the conversations.

The exit code is 0 if everything held, 1 if something did not, and 2 if there was no soak. The logs, the samples of
/metrics and the result (soak.json) are in DIR. docs/OPS_DEPLOY.md says how to read them. Ctrl-C, SIGTERM and a terminal
that closes end the soak with 128 and the number of the signal; its servers are gone then, and soak.json has what was
found so far.

A server that asks for a key gets it as one of its flags: -- --api-key KEY.
"""
import argparse
import http.client
import json
import os
import random
import re
import resource
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from contextlib import contextmanager, suppress
from pathlib import Path

MIB = 1 << 20
GIB = 1 << 30

GRACE = 3  # --shutdown-grace of the servers, in seconds: not enough for an answer that fills the context
DRAIN_MARGIN = 30  # what a drain may take beyond it: 20 s to save, 5 for the self-check, 5 for connections and traces
READY = 300  # until a server listens, as TimeoutStartSec of the unit
SAVED = 180  # until an idle server has saved what is in its slots, at the rate it keeps to
STUCK = 120  # until a request counts as lost
GONE = 15  # a server that ends itself takes 12 s at most, and the first request may fail at the beginning of that
KILLED = 60  # a process that was killed is gone long before that, unless a driver holds it
PIECE = 0.5  # of a long wait, see `pieces`

# What a process may take that the plan does not name: stacks and heaps of its threads, buffers of connections.
COMMITTED_SLACK = 256 * MIB
# The same over the second half, when everything has been used once: what still grows then is a leak.
LATE_SLACK = 64 * MIB
# How far the machine's available memory may move over the second half. A leak on the device shows nowhere else.
MACHINE_SLACK = 512 * MIB
DRIFT_PERCENT = 2.0
# The SSD prefix cache writes nothing while less than this is free on its file system (ADR-008).
CACHE_RESERVE = 16 * GIB

WORDS = """harbour ledger salt winter engine copper letter market orchard signal bridge kettle island paper candle river
station velvet garden thunder pocket mirror ladder compass meadow anchor basket lantern quarry timber""".split()


class Stop(Exception):
    """The soak cannot go on."""


class Signalled(BaseException):
    """Somebody wants the soak to end. Not an Exception, so that nothing on the way takes it for a server that fails."""

    def __init__(self, signum):
        super().__init__(signal.Signals(signum).name)
        self.code = 128 + signum


SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


def heed_signals():
    def end(signum, _):
        ignore_signals()
        raise Signalled(signum)

    for each in SIGNALS:
        # `nohup` has taken SIGHUP out, and so it stays.
        if signal.getsignal(each) != signal.SIG_IGN:
            signal.signal(each, end)


def ignore_signals():
    """While everything is put away: once is enough."""
    for each in SIGNALS:
        signal.signal(each, signal.SIG_IGN)


@contextmanager
def signals_wait():
    """A signal that comes now is heeded at the end of this, and interrupts nothing."""
    came, handlers = [], {each: signal.getsignal(each) for each in SIGNALS}
    for each, handler in handlers.items():
        if callable(handler):
            signal.signal(each, lambda signum, _: came.append(signum))
    try:
        yield
    finally:
        for each, handler in handlers.items():
            signal.signal(each, handler)
        if came:
            signal.raise_signal(came[0])


# ---- the server ------------------------------------------------------------------------------

# All that was started, so that none of it outlives the soak: a server of a real model holds 44 GB or more.
CHILDREN = []


def spawn(command, env=None, **more):
    """A process without the SPARKPLUG_* variables of the caller: the soak is what its command line says."""
    clean = {k: v for k, v in os.environ.items() if not k.startswith("SPARKPLUG_")}
    # In the middle of this a signal would leave a process that the list does not know.
    with signals_wait():
        CHILDREN.append(subprocess.Popen(command, env={**clean, **(env or {})}, stdin=subprocess.DEVNULL, **more))
    return CHILDREN[-1]


def end_children():
    """Kills what is left of them, and returns the process ids of those that are there all the same."""
    left = [child for child in CHILDREN if not over(child)]
    for child in left:
        child.kill()
    becomes(lambda: all(over(child) for child in left), KILLED)
    return [child.pid for child in left if not over(child)]


def over(child):
    """Whether a process has ended. The signal that ends the soak raises where Python happens to be. In Popen.wait that can
    be behind the line that takes the lock of the Popen and before the `try` that gives it back: poll() knows nothing from
    then on, and the system is asked instead."""
    if child.poll() is not None:
        return True
    try:
        return os.waitpid(child.pid, os.WNOHANG)[0] == child.pid
    except ChildProcessError:  # somebody else has asked for its exit code
        return True


class Lines:
    """The beginning of an answer as http.client reads it, line by line, and the last line that it got."""

    def __init__(self, file):
        self.file, self.last = file, b""

    def readline(self, *limit):
        self.last = self.file.readline(*limit)
        return self.last

    def close(self):
        self.file.close()


class Answer(http.client.HTTPResponse):
    """An answer whose headers end with an empty line. For http.client they end with the connection as well: a server
    that goes down in the middle of its answer has then said 200, and nothing else."""

    def begin(self):
        whole = self.fp
        self.fp = lines = Lines(whole)
        try:
            super().begin()
        finally:
            # Unless http.client has closed it: with a first line that is no HTTP.
            if self.fp is lines:
                self.fp = whole
        if lines.last not in (b"\r\n", b"\n"):
            raise http.client.RemoteDisconnected("the headers of the answer end with the connection")


class Api:
    """What the soak asks of a server at `address`, with its API key if it has one."""

    def __init__(self, name, address=None, key=None):
        self.name, self.address, self.key = name, address, key

    def headers(self):
        return {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}

    def call(self, method, path, body=None, timeout=STUCK):
        """One request on a connection of its own: the status, and the JSON or the text that came.

        For the main thread another one asks, and it waits for that one in pieces. The signal that ends the soak is its
        own: one that it took in the moment before it went to sleep would be heeded when the answer is there, and a server
        may take two minutes for that."""
        if threading.current_thread() is not threading.main_thread():
            return self.request(method, path, body, timeout)
        came = []

        def ask():
            try:
                came.append((self.request(method, path, body, timeout), None))
            except BaseException as e:  # noqa: BLE001 (whatever it is, it is raised where somebody asked)
                came.append((None, e))

        asking = threading.Thread(target=ask, daemon=True)
        asking.start()
        joined(asking, float("inf"))
        answer, error = came.pop()
        if error:
            raise error
        return answer

    def request(self, method, path, body, timeout):
        connection = http.client.HTTPConnection(*self.address, timeout=timeout)
        connection.response_class = Answer
        try:
            data = None if body is None else json.dumps(body)
            connection.request(method, path, data, {**self.headers(), "Connection": "close"})
            response = connection.getresponse()
            text = response.read().decode("utf-8", "replace")
        finally:
            connection.close()
        try:
            return response.status, json.loads(text)
        except ValueError:
            return response.status, text

    def meet(self):
        """What the requests need to know: the model, and a letter of its vocabulary."""
        status, models = self.call("GET", "/v1/models")
        if status != 200:
            raise Stop(f"{self.name} answers /v1/models with {status}: {models}")
        self.model = models["data"][0]
        self.letter = self.call("POST", "/tokenize", {"prompt": "a", "add_special_tokens": False})[1]["tokens"][0]

    def metrics(self):
        status, text = self.call("GET", "/metrics", timeout=30)
        if status != 200:
            raise Stop(f"{self.name} answers /metrics with {status}: {text}")
        values = {}
        for line in text.splitlines():
            if line and not line.startswith("#"):
                series, _, value = line.rpartition(" ")
                values[series] = float(value)
        return values

    def chat(self, messages, tokens=None, **more):
        """The body of a chat request. Without a number of `tokens` the answer fills the context: there is one letter it
        may say, so that nothing ends it before."""
        length = {"logit_bias": {str(self.letter): 100}} if tokens is None else {"max_tokens": tokens}
        return {"model": self.model["id"], "messages": messages, "temperature": 0, **length, **more}

    def ask(self, messages, tokens):
        """The answer to a chat request, all of it, and its usage."""
        status, answer = self.call("POST", "/v1/chat/completions", self.chat(messages, tokens))
        if status != 200:
            raise Stop(f"{self.name} answers a request with {status}: {answer}")
        message, usage = answer["choices"][0]["message"], answer["usage"]
        return (message.get("reasoning") or message.get("reasoning_content") or "", message.get("content") or ""), usage


class Server(Api):
    """One `sparkplug serve`. Its log comes through this process, so that it is there however the server ends."""

    count = 0

    def __init__(self, command, out, key=None):
        Server.count += 1
        super().__init__(f"server {Server.count}", key=key)
        self.told_to_end = False
        self.lines = []
        self.listening = threading.Event()
        self.started = time.monotonic()
        log = open(out / f"server-{Server.count}.log", "w", encoding="utf-8")
        # Python ignores SIGXFSZ, and with restore_signals off so does the server: `Disk` needs that.
        self.process = spawn(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, encoding="utf-8", errors="replace", restore_signals=False)
        self.reader = threading.Thread(target=self.read, args=(log,), daemon=True)
        self.reader.start()

    def read(self, log):
        with suppress(OSError), log:
            for line in self.process.stderr:
                self.lines.append(line.rstrip("\n"))
                if found := re.match(r"listening on (.+):(\d+)$", line):
                    self.address = (found[1], int(found[2]))
                    self.listening.set()
                # Also without room for the log: a server that nobody reads any more stops at one of its next lines.
                with suppress(OSError):
                    log.write(line)
                    log.flush()
        self.listening.set()

    def wait_ready(self):
        """Seconds from its start until it listens."""
        for piece in pieces(READY):
            if self.listening.wait(piece):
                break
        if not self.address:
            # Its log ends a moment before the process does.
            code = self.gone(GONE)
            what = f"does not listen after {READY} s" if code is None else f"does not start ({ended(code)})"
            raise Stop(f"{self.name} {what}:\n" + "\n".join(self.lines[-15:]))
        took = time.monotonic() - self.started
        self.meet()
        return took

    def alive(self):
        return self.process.poll() is None

    def gone(self, limit):
        """Its exit code; None if it is still there after `limit` seconds."""
        try:
            return self.process.wait(limit)
        except subprocess.TimeoutExpired:
            return None

    def said(self, text):
        return [line for line in self.lines if text in line]

    def end(self, signum, limit):
        """Sends the signal and returns the exit code, and the seconds it took; None if it is still there after `limit`."""
        began = time.monotonic()
        self.told_to_end = True
        self.process.send_signal(signum)
        code = self.gone(limit)
        if code is None:
            self.process.kill()
            self.gone(KILLED)
        took = time.monotonic() - began
        joined(self.reader, 10)
        return code, took

    def fate(self):
        """How it ended, if it did so by itself."""
        code = None if self.told_to_end else self.gone(GONE)
        if code is None:
            return None
        joined(self.reader, 10)
        return f"{self.name}, {ended(code)}: {(self.said('sparkplug: ') or ['no reason given'])[-1]}"


def ended(code):
    return f"exit code {code}" if code >= 0 else f"signal {-code}"


def text(seed, words):
    draw = random.Random(seed)
    return " ".join(draw.choice(WORDS) for _ in range(words))


def talk(server, seed):
    """A conversation, long enough to be worth saving."""
    return [{"role": "user", "content": text(seed, max(20, min(2000, server.model["max_model_len"] // 64)))}]


def becomes(so, limit):
    """Looks until it is so, or until `limit` seconds are over: whether it is so."""
    until = time.monotonic() + limit
    while not so():
        if time.monotonic() > until:
            return False
        time.sleep(0.1)
    return True


def pieces(limit):
    """The seconds to wait at a time, until `limit` of them are over: for a wait that nothing may end for minutes. Python
    looks for a signal between two of its steps. One that comes in the moment before it goes to sleep is taken and wakes
    nobody, and is heeded when the piece is over, not the wait. `comes` and `joined` wait so for an event and a thread."""
    until = time.monotonic() + limit
    while (left := until - time.monotonic()) > 0:
        yield min(left, PIECE)


def comes(event, limit):
    """Waits for an event, in pieces: whether it came within `limit` seconds."""
    return any(event.wait(piece) for piece in pieces(limit)) or event.is_set()


def joined(thread, limit):
    """Waits for the end of a thread, in pieces: whether it ended within `limit` seconds."""
    for piece in pieces(limit):
        thread.join(piece)
        if not thread.is_alive():
            break
    return not thread.is_alive()


class Stream(threading.Thread):
    """A streamed answer, read to its end."""

    def __init__(self, server, messages, tokens=None):
        super().__init__(daemon=True)
        self.server, self.body = server, server.chat(messages, tokens, stream=True)
        self.begun = threading.Event()
        self.status = self.finish = self.error = self.broke = None
        self.done = False
        self.start()

    def run(self):
        connection = http.client.HTTPConnection(*self.server.address, timeout=STUCK)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(self.body), self.server.headers())
            response = connection.getresponse()
            self.status = response.status
            if self.status != 200:
                self.error = json.loads(response.read())["error"]["code"]
                return
            for line in response:
                data = line.decode("utf-8", "replace").strip().removeprefix("data: ")
                if data == "[DONE]":
                    self.done = True
                elif data.startswith("{"):
                    event = json.loads(data)
                    if "error" in event:
                        self.error = event["error"]["code"]
                    elif event["choices"]:
                        self.finish = event["choices"][0].get("finish_reason") or self.finish
                        self.begun.set()
        # Whatever an event is made of: `{"choices":[7]}` has no finish_reason to ask for, and brackets a hundred thousand
        # deep are more than the parser follows. One that is not caught here would end the thread without a word.
        except (OSError, http.client.HTTPException, ValueError, LookupError, TypeError, AttributeError, RecursionError) as e:
            self.broke = repr(e)
        finally:
            connection.close()
            self.begun.set()

    def told(self):
        """Whether the client knows how its answer ended: it is complete, or the server has said why it is not."""
        return not self.broke and ((self.done and self.finish is not None) or self.error is not None)


# ---- what goes wrong ---------------------------------------------------------------------------


class Rude(threading.Thread):
    """Clients that do not keep to the rules, one after the other. What they get is nobody's concern: the server has
    to live with them, and to serve the others."""

    def __init__(self, server):
        super().__init__(daemon=True)
        self.server, self.over, self.count = server, threading.Event(), 0
        self.start()

    def run(self):
        body = json.dumps(self.server.chat([{"role": "user", "content": text(1, 12)}], 200, stream=True)).encode()
        headers = "".join(f"{name}: {value}\r\n" for name, value in self.server.headers().items()).encode()
        whole = b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n%bContent-Length: %d\r\n\r\n%b" % (headers, len(body), body)
        # What is sent, and for how many seconds nothing is read of the answer before the connection is gone.
        ways = [
            (b"", 0),
            (b"GET /heal", 0),
            (b"GET /healthz HTTP/1.1\r\nHost: x\r\n", 1),
            (whole[:-20], 0.2),
            (b"\xff\x00\x137\r\n\r\n", 0),
            (whole, 0),
            (whole, 0.3),
            (whole, 2),
        ]
        while not self.over.is_set():
            send, wait = ways[self.count % len(ways)]
            self.count += 1
            try:
                with socket.create_connection(self.server.address, timeout=5) as s:
                    if self.count % 3 == 0:
                        # Closed with a reset, as a client that was killed.
                        s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                    s.sendall(send)
                    self.over.wait(wait)
            except OSError:
                pass
            self.over.wait(0.1)


class Collector:
    """The trace collector of the servers, on a port of its own: `refuse` (nobody listens), `hang` (it takes
    connections and never answers), or the HTTP status it answers with."""

    def __init__(self):
        self.behaviour, self.answered = "refuse", 0
        self.socket = socket.socket()
        self.socket.bind(("127.0.0.1", 0))
        self.address = "127.0.0.1:%d" % self.socket.getsockname()[1]

    def become(self, behaviour):
        before, self.behaviour = self.behaviour, behaviour
        if before == "refuse":
            self.socket.listen(16)
        if behaviour != "hang" and before in ("refuse", "hang"):
            threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while self.socket.fileno() >= 0:
            try:
                connection, _ = self.socket.accept()
            except OSError:  # whoever called has left again, or there are too many open files
                time.sleep(0.1)
                continue
            threading.Thread(target=self.answer, args=(connection,), daemon=True).start()

    def answer(self, connection):
        try:
            with connection, connection.makefile("rb") as request:
                connection.settimeout(30)
                while request.readline().strip():
                    length = 0
                    while header := request.readline().strip():
                        name, _, value = header.partition(b":")
                        length = int(value) if name.lower() == b"content-length" else length
                    request.read(length)
                    status = self.behaviour  # once: it may be another one by the time the answer is counted
                    connection.sendall(b"HTTP/1.1 %d x\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}" % status)
                    self.answered += status == 200
        except OSError:
            pass


class Disk:
    """The disk that takes no more bytes. With a file system of its own the soak fills it. Without one the server's
    files get a size limit of nothing, so that every write to them fails (with EFBIG, where a full disk has ENOSPC)."""

    def __init__(self, directory):
        self.filling = directory and directory / "filling"

    def how(self):
        return f"{self.filling} takes what is left" if self.filling else "every write to a file fails"

    def full(self, server):
        if not self.filling:
            _, hard = resource.prlimit(server.process.pid, resource.RLIMIT_FSIZE)
            resource.prlimit(server.process.pid, resource.RLIMIT_FSIZE, (0, hard))
            return
        with open(self.filling, "wb") as file:
            piece = 1 << 40
            while piece >= 4096:
                try:
                    os.posix_fallocate(file.fileno(), os.fstat(file.fileno()).st_size, piece)
                except OSError:
                    piece //= 2

    def relieved(self, server=None):
        if self.filling:
            self.filling.unlink(missing_ok=True)
        elif server and server.alive():
            _, hard = resource.prlimit(server.process.pid, resource.RLIMIT_FSIZE)
            resource.prlimit(server.process.pid, resource.RLIMIT_FSIZE, (hard, hard))


# ---- the soak ----------------------------------------------------------------------------------


class Result:
    """What was looked at, and what came of it."""

    def __init__(self, out):
        self.out, self.checks, self.facts, self.began = out, [], {}, time.monotonic()

    def say(self, line):
        try:
            print(f"{time.monotonic() - self.began:7.1f} s  {line}", flush=True)
        except OSError:
            # The terminal is closed, or Ctrl-C has ended a `tee` as well. soak.json is still to come.
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())

    def add(self, verdict, name, detail):
        self.checks.append({"check": name, "verdict": verdict, "detail": detail})
        self.say(f"{verdict:4}  {name}: {detail}")

    def check(self, name, held, detail):
        self.add("ok" if held else "FAIL", name, detail)

    def close(self):
        failed = [c["check"] for c in self.checks if c["verdict"] == "FAIL"]
        (self.out / "soak.json").write_text(json.dumps({"ok": not failed, "checks": self.checks, **self.facts}, indent=1) + "\n", encoding="utf-8")
        self.say(f"FAILED: {', '.join(failed)}" if failed else "everything held")
        self.say(f"logs, samples and soak.json: {self.out}")
        return 1 if failed else 0


class Sampler(threading.Thread):
    """Reads /healthz and /metrics as Prometheus would, and keeps the pages."""

    KEPT = re.compile(r"sparkplug_((process_memory|unified_memory|state|memory_plan|step_graph_host)_bytes|self_check|ssd_prefix_cache|trace_export|requests_total)")

    def __init__(self, server, out, every):
        super().__init__(daemon=True)
        self.server, self.every, self.over = server, every, threading.Event()
        self.samples, self.problems = [], []
        self.file = open(out / "samples.jsonl", "w", encoding="utf-8")
        self.take()
        self.start()

    def take(self):
        page = self.server.metrics()
        self.samples.append((time.monotonic(), page))
        kept = {series: value for series, value in page.items() if self.KEPT.match(series)}
        self.file.write(json.dumps({"t": round(time.monotonic() - self.server.started, 1), **kept}) + "\n")
        self.file.flush()

    def run(self):
        while not self.over.wait(self.every):
            try:
                status, health = self.server.call("GET", "/healthz", timeout=30)
                # The status alone is not enough: whoever else has the port may have a 200 as well.
                if status != 200 or not isinstance(health, dict) or health.get("status") != "ready":
                    self.problems.append(f"/healthz: {status} {str(health)[:200]}")
                self.take()
            # RecursionError: brackets that go deeper than the parser follows them. An error that is not caught here ends
            # the thread without a word, and the soak judges the samples that it has up to there.
            except (OSError, http.client.HTTPException, ValueError, RecursionError, Stop) as e:
                if self.server.alive() and not self.over.is_set():
                    self.problems.append(f"/healthz or /metrics: {e!r}")

    def finish(self):
        self.over.set()
        joined(self, 60)
        self.take()
        self.file.close()
        return self.samples


ACCEPTED = 'trace_export_spans_total{result="accepted"}'


def value(page, series):
    """Of a series that has to be there: one that has another name now would pass every check as a 0."""
    try:
        return page[f"sparkplug_{series}"]
    except KeyError:
        raise Stop(f"/metrics has no sparkplug_{series}") from None


def steady(o, result, server, collector):
    """The long part, on one server."""
    seconds = max(6, round(o.minutes * 60))
    first = server.metrics()
    sampler = Sampler(server, o.out, min(15, max(0.5, seconds / 200)))
    rude = Rude(server)
    url = "http://%s:%d" % server.address
    bench = [o.sparkplug, "bench", "--suite", "soak", "--url", url, "--duration", str(seconds), "--max-concurrency", str(o.clients)]
    with open(o.out / "bench.log", "w", encoding="utf-8") as log:
        # The key by its variable: a command line is there for everybody to read.
        clients = spawn([*bench, "--report", o.out / "bench.json"], env={"SPARKPLUG_API_KEY": o.key} if o.key else {}, stdout=log, stderr=log)
    began = time.monotonic()

    def until(moment):
        while (left := moment - time.monotonic()) > 0:
            if not server.alive() or clients.poll() is not None:
                return
            time.sleep(min(left, 0.2))

    check = ["no answer"]

    def ask():
        try:
            check[:] = server.call("POST", "/selfcheck")
        except (OSError, http.client.HTTPException) as e:
            check[:] = [repr(e)]

    # Beside everything else: on a busy machine it waits for a check that has begun, and takes its time.
    asker = threading.Thread(target=ask, daemon=True)

    try:
        # The first and the last sixth are the windows whose speed is compared. Nothing changes in them.
        for at, what, act in [
            (0.20, "the trace collector takes connections and never answers", lambda: collector.become("hang")),
            (0.40, "somebody asks for a self-check", asker.start),
            (0.50, "the trace collector answers 503", lambda: collector.become(503)),
            (0.60, "the trace collector is back", lambda: collector.become(200)),
        ]:
            until(began + at * seconds)
            if not server.alive() or clients.poll() is not None:
                break
            result.say(what)
            act()
        # Not only for the clients: they go on to the end of their time when the server is gone.
        until(began + seconds + 180)
        code = "none: it did not end" if clients.poll() is None else clients.returncode
    finally:
        clients.kill()
        clients.wait()
        rude.over.set()
        joined(rude, 10)
    if not server.alive():
        raise Stop("there is nothing left to look at")
    # 8: they came to the end, and found something. What that was is in their report, and is judged from it below.
    if code not in (0, 8):
        # Then most of the steps above are missing, and to wait for what they bring would be in vain.
        raise Stop(f"the clients did not come to an end (exit code {code}): see bench.log")
    if asker.ident:
        joined(asker, STUCK)
    result.check("self-check on request", check[0] == 200, " ".join(str(part) for part in check))
    # The exporter comes back to a collector that has failed it after a pause, which may be 24 s after five times.
    becomes(lambda: value(server.metrics(), ACCEPTED) > 0, STUCK)
    samples = sampler.finish()
    last = samples[-1][1]

    soak = json.loads((o.out / "bench.json").read_text(encoding="utf-8"))
    result.facts["clients"] = {k: soak.get(k) for k in ("requests", "tokens", "errors", "invariant_checks", "invariant_violations", "drift_pct", "scenarios")}
    lines = (soak["error_lines"] + soak["violation_lines"])[:3]
    detail = f"{soak['requests']} requests, {soak['tokens']} tokens, {rude.count} rude clients"
    result.check("errors", soak["errors"] == 0, f"{soak['errors']} in {detail}" + "".join(f"\n{'':18}{line}" for line in lines))
    result.check("invariants", soak["invariant_violations"] == 0, f"{soak['invariant_violations']} broken in {soak['invariant_checks']} checks")
    failed = value(last, 'requests_total{outcome="failed"}')
    detail = f"{failed:.0f} requests failed; /healthz and /metrics gave no answer {len(sampler.problems)} times {sampler.problems[:2]}"
    result.check("the server's own count", failed == 0 and not sampler.problems, detail)

    memory(o, result, server, samples, first)

    drift = soak["drift_pct"]
    speed = "no figure" if drift is None else f"{drift:+.2f} % from the first sixth to the last"
    if o.reference or o.minutes < 30:
        result.add("note", "speed", f"{speed}; judged on a device, after 30 minutes")
    else:
        result.check("speed", drift is not None and abs(drift) <= DRIFT_PERCENT, f"{speed}, {DRIFT_PERCENT} % at most")

    passed, wrong = (value(last, f'self_checks_total{{result="{r}"}}') for r in ("passed", "wrong"))
    result.check("self-checks", passed >= 3 and wrong == 0, f"{passed:.0f} passed, {wrong:.0f} wrong")

    accepted, failures = value(last, ACCEPTED), value(last, "trace_export_failures_total")
    dropped = value(last, 'trace_export_spans_total{result="dropped"}')
    detail = f"{failures:.0f} failed attempts, then {accepted:.0f} spans accepted; {dropped:.0f} dropped meanwhile"
    result.check("trace collector", failures > 0 and accepted > 0 and collector.answered > 0, detail)


def memory(o, result, server, samples, first):
    """G-S1: "no growth of committed memory beyond the start-up plan"."""
    # The graphs of the step programs come as batches take new shapes. There are only so many, so what they take is no
    # leak. A server that does not have the series yet is judged with them.
    graphs = lambda page: page.get("sparkplug_step_graph_host_bytes", 0)  # noqa: E731
    of = lambda page, kind: value(page, f'process_memory_bytes{{kind="{kind}"}}') - graphs(page)  # noqa: E731
    plan = {part: value(first, f'memory_plan_bytes{{part="{part}"}}') for part in ("weights", "slots", "checkpoints", "ram_tier", "ssd_cache", "scratch")}
    half = samples[len(samples) // 2][1]
    last = samples[-1][1]
    peak = {kind: max(of(page, kind) for _, page in samples) - of(first, kind) for kind in ("committed", "anonymous")}
    late = of(last, "anonymous") - of(half, "anonymous")
    free = lambda page: value(page, 'unified_memory_bytes{kind="available"}') + graphs(page)  # noqa: E731
    available = free(half) - free(last)
    result.facts["memory"] = {"plan": plan, "growth": peak, "anonymous_second_half": late, "available_second_half": -available, "step_graphs": graphs(last)}
    # Everything is allocated before the first request. The pages of host memory come when they are first written to: on
    # a device those of the SSD prefix cache's buffers, and with the reference backend all but the weights.
    grown = f"{mib(peak['committed'])} since the first request, {mib(COMMITTED_SLACK)} at most"
    result.check("committed memory", peak["committed"] <= COMMITTED_SLACK, grown)
    planned = sum(plan[part] for part in ("slots", "checkpoints", "ram_tier", "ssd_cache", "scratch") if o.reference or part == "ssd_cache")
    limit = planned + COMMITTED_SLACK
    result.check("anonymous memory", peak["anonymous"] <= limit, f"{mib(peak['anonymous'])} since the first request, {mib(limit)} at most")
    if o.minutes >= 4 or not o.reference:
        result.check("anonymous memory, second half", late <= LATE_SLACK, f"{mib(late)}, {mib(LATE_SLACK)} at most")
    detail = f"{mib(-available)} available over the second half"
    if o.reference or available <= MACHINE_SLACK:
        result.add("note", "the machine", detail)
    else:
        result.check("the machine", False, f"{detail}: a leak on the device, or another process")


def mib(size):
    return f"{size / MIB:+.1f} MiB"


def full_disk(o, result, server, disk):
    """The disk takes no more bytes when conversations are to be saved. They are answered all the same."""
    cache = lambda series: value(server.metrics(), f"ssd_prefix_cache_{series}")  # noqa: E731
    # A slot waits to be saved once its request has ended, which can be after the answer.
    saved = becomes(lambda: value(server.metrics(), "active_requests") == 0 and cache("unsaved_slots") == 0, SAVED)
    if o.cache_has_room:
        detail = f"{cache('unsaved_slots'):.0f} slots unsaved, {cache('live_checkpoints'):.0f} restore points on the drive"
        result.check("the server saves when it is idle", saved and cache("live_checkpoints") > 0, detail)
    result.say(f"the disk is full: {disk.how()}")
    signs = ("write_errors_total", "txns_refused_total", "writes_disabled")
    before = {sign: cache(sign) for sign in signs}
    disk.full(server)
    try:
        for i in range(3):
            server.ask(talk(server, 100 + i), 24)
        noticed = becomes(lambda: any(cache(sign) > before[sign] for sign in signs), SAVED if o.cache_has_room else 1)
        server.ask(talk(server, 100), 24)
        status, _ = server.call("GET", "/healthz")
    finally:
        disk.relieved(server)
    seen = ", ".join(f"{sign} +{n:.0f}" for sign in signs if (n := cache(sign) - before[sign]) > 0)
    if noticed:
        result.check("full disk", status == 200, f"{seen}; 4 requests answered, /healthz {status}")
    else:
        result.add("FAIL" if o.cache_has_room else "note", "full disk", "the SSD prefix cache wrote nothing in that time")
    # A write that fails ends the saving until a restart. A file system without room does not: the cache looks first.
    if disk.filling and o.cache_has_room:
        began = time.monotonic()
        again = becomes(lambda: cache("unsaved_slots") == 0, SAVED)
        detail = f"{cache('unsaved_slots'):.0f} slots unsaved {time.monotonic() - began:.0f} s later, writes_disabled {cache('writes_disabled'):.0f}"
        result.check("room again", again and cache("writes_disabled") == 0 and cache("live_checkpoints") > 0, detail)


def restarts(o, result, server, start):
    """A server is stopped, starts again, and nobody loses more than the answer that was cut off."""
    code, took = server.end(signal.SIGTERM, GRACE + DRAIN_MARGIN)
    result.check("drain of an idle server", code == 0, f"exit code {code} after {took:.1f} s")

    # A conversation in every slot. The answers of one half are complete, the others go on until they are cut off.
    server = start()
    talks = [talk(server, 200 + i) for i in range(o.clients)]
    half = (o.clients + 1) // 2
    before = [server.ask(messages, 24)[0] for messages in talks[:half]]
    streams = [Stream(server, messages) for messages in talks[half:]]
    for s in streams:
        comes(s.begun, STUCK)
    hello = server.chat([{"role": "user", "content": "hello"}], 1)
    ended, late = [], []
    ending = threading.Thread(target=lambda: ended.append(server.end(signal.SIGTERM, GRACE + DRAIN_MARGIN)), daemon=True)
    ending.start()
    while ending.is_alive():
        try:
            # Not before the signal has arrived: a request that is answered takes a slot from a conversation.
            if late or server.call("GET", "/healthz", timeout=30)[0] == 503:
                status, answer = server.call("POST", "/v1/chat/completions", hello, timeout=GRACE + DRAIN_MARGIN)
                late.append((status, answer["error"]["code"] if status != 200 else "answered"))
        except (OSError, http.client.HTTPException):
            break  # it has closed its socket
        time.sleep(0.05)
    joined(ending, float("inf"))
    code, took = ended[0]
    for s in streams:
        joined(s, STUCK)
    # A drive that is too slow, or full, shows in the prefix cache of the next server. This is the reason.
    unsaved = "".join(f"; {line.split('--ssd-cache: ')[-1]}" for line in server.said("is not saved"))
    result.check("drain", code == 0, f"exit code {code} after {took:.1f} s, with {len(streams)} streams open and {GRACE} s for them{unsaved}")
    ends = [str(s.broke or s.error or s.finish) for s in streams]
    detail = ", ".join(f"{ends.count(end)} times {end}" for end in sorted(set(ends)))
    if streams:
        result.check("streams in a drain", all(s.told() for s in streams), detail)
    else:
        result.add("note", "streams in a drain", "the one client has its answer, so none was open")
    result.check("whoever comes in a drain", set(late) == {(503, "shutting_down")}, f"{len(late)} times {sorted(set(late))}")

    server = start()
    resumed(o, result, server, "after a restart", talks, before)

    streams = [Stream(server, talk(server, 300 + i)) for i in range(o.clients)]
    for s in streams:
        comes(s.begun, STUCK)
    server.end(signal.SIGKILL, 30)
    server = start()
    resumed(o, result, server, "after a kill", talks, before)
    code, took = server.end(signal.SIGTERM, GRACE + DRAIN_MARGIN)
    result.check("last drain", code == 0, f"exit code {code} after {took:.1f} s")


def resumed(o, result, server, when, talks, before):
    """The conversations go on where they were: with the same answers, and without computing their prompts again."""
    answers = [server.ask(messages, 24) for messages in talks]
    same = sum(answer == old for (answer, _), old in zip(answers, before))
    result.check(f"answers {when}", same == len(before), f"{same} of {len(before)} are the same")
    cached = [(usage["prompt_tokens_details"]["cached_tokens"], usage["prompt_tokens"]) for _, usage in answers]
    detail = ", ".join(f"{c} of {n}" for c, n in cached) + " prompt tokens"
    if o.cache_has_room:
        result.check(f"prefix cache {when}", all(c >= n / 2 for c, n in cached), detail)
    else:
        result.add("note", f"prefix cache {when}", f"{detail}; the SSD prefix cache writes nothing where less than 16 GiB are free")


def flag(flags, name):
    """The value that is given to a flag of `serve`; None without it."""
    for i, word in enumerate(flags):
        if word == name:
            return flags[i + 1] if i + 1 < len(flags) else None
        if word.startswith(name + "="):
            return word[len(name) + 1 :]
    return None


def on_one_disk(a, b):
    """Whether they are on the same file system. What is not there yet will be on that of the directory above it."""
    there = lambda path: next(p for p in (path, *path.parents) if p.exists())  # noqa: E731
    return there(Path(a).resolve()).stat().st_dev == there(Path(b).resolve()).stat().st_dev


def options():
    own, flags = sys.argv[1:], []
    if "--" in own:
        at = own.index("--")
        own, flags = own[:at], own[at + 1 :]
    usage = "%(prog)s ARTIFACT.splug [options] [-- FLAGS-OF-SERVE]"
    p = argparse.ArgumentParser(usage=usage, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("artifact", type=Path)
    p.add_argument("--sparkplug", metavar="BIN", help="the binary (default: target/release/sparkplug of this repository, or the one on PATH)")
    p.add_argument("--minutes", type=float, default=30, help="how long the steady part takes; G-S1 asks for 30")
    p.add_argument("--clients", type=int, default=8, help="clients at a time, and slots of the server: 1 to 16")
    p.add_argument("--out", type=Path, metavar="DIR", help="where the logs go (default: a new directory for temporary files)")
    disk = "the root of a file system that nobody else uses: the SSD prefix cache goes there, and the soak fills it to the last byte"
    p.add_argument("--disk", type=Path, metavar="DIR", help=disk)
    o = p.parse_args(own)
    o.flags, o.key, o.cache = flags, flag(flags, "--api-key"), None
    if not 0 < o.minutes < float("inf"):
        p.error("--minutes: how long is that?")
    if not 1 <= o.clients <= 16:
        p.error("--clients: 1 to 16, as --max-concurrency")
    built = Path(__file__).resolve().parents[2] / "target/release/sparkplug"
    o.sparkplug = shutil.which(o.sparkplug or (built if built.exists() else "sparkplug"))
    if not o.sparkplug or not o.artifact.is_file():
        p.error("there is no such artifact" if o.sparkplug else "there is no sparkplug binary: name it with --sparkplug")
    if o.disk and (not os.path.ismount(o.disk) or on_one_disk(o.disk, "/")):
        p.error(f"--disk {o.disk}: not a file system of its own. The soak would fill the disk for everybody")
    try:
        if o.disk and on_one_disk(o.disk, o.out or tempfile.gettempdir()):
            p.error("--out: not on the file system of --disk. The soak fills it, and its logs would find no room")
        o.out = o.out or Path(tempfile.mkdtemp(prefix="sparkplug-soak-"))
        o.out.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        p.error(f"--out: {e}")
    return o


def forget(out):
    """Removes what an earlier soak has left in the directory. If this one does not get far, that is not its result."""
    for file in out.iterdir():
        if re.fullmatch(r"(soak|bench|answers)\.json|samples\.jsonl|(bench|server-\d+)\.log", file.name):
            file.unlink()


def run(o, result, collector, disk, servers):
    """All of it, one part after the other."""
    forget(o.out)
    disk.relieved()
    # Of this soak alone. The conversations are the same each time: what an earlier one has saved would pass for its own.
    o.cache = Path(tempfile.mkdtemp(prefix="prefixes-", dir=o.disk or o.out))
    answers = o.out / "answers.json"
    command = [o.sparkplug, "serve", str(o.artifact), *o.flags, "--self-check", str(answers)]
    # What this machine says now is what it has to say after the soak. The artifact's own answers are better.
    beside = o.artifact.with_suffix(".selfcheck.json")
    if beside.exists():
        shutil.copy(beside, answers)
    else:
        recorder = spawn([*command, "--self-check-record"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, encoding="utf-8", errors="replace")
        for piece in pieces(READY):
            # While it loads the model it may say nothing, and what it has said so far is kept from one try to the next.
            with suppress(subprocess.TimeoutExpired):
                said = recorder.communicate(timeout=piece)[1]
                break
        else:
            raise Stop(f"the answers for the self-check are not recorded after {READY} s")
        if recorder.returncode != 0:
            raise Stop(f"the answers for the self-check could not be recorded (exit code {recorder.returncode}):\n{said[-2000:]}")
    command += ["--host", "127.0.0.1", "--port", "0", "--log-level", "info", "--max-concurrency", str(o.clients)]
    command += ["--shutdown-grace", str(GRACE), "--ssd-cache", str(o.cache), "--otlp-endpoint", collector.address]

    def start(interval=0):
        server = Server([*command, "--self-check-interval", str(interval)], o.out, o.key)
        servers.append(server)
        took = server.wait_ready()
        result.say(f"{server.name} is ready after {took:.2f} s, process {server.process.pid}")
        result.facts.setdefault("ready_s", []).append(round(took, 3))
        return server

    # The servers after it check themselves at the start and at the end only: a check takes a slot, and theirs
    # have a conversation each.
    server = start(max(1, round(o.minutes * 60 / 12)))
    result.facts.update(minutes=o.minutes, max_concurrency=o.clients)
    o.reference = bool(server.said("backend reference"))
    free = os.statvfs(o.cache)
    o.cache_has_room = free.f_bavail * free.f_frsize > CACHE_RESERVE + GIB
    steady(o, result, server, collector)
    full_disk(o, result, server, disk)
    restarts(o, result, server, start)
    for s in servers:
        result.check(f"log of {s.name}", not s.said("panicked"), f"{len(s.lines)} lines, {len(s.said('panicked'))} panics")


def main():
    o = options()
    # A log line that the terminal cannot show is no reason to stop.
    for stream in filter(None, (sys.stdout, sys.stderr)):
        stream.reconfigure(errors="replace")
    result, collector, disk, servers, code = Result(o.out), Collector(), Disk(o.disk), [], None
    try:
        heed_signals()
        try:
            run(o, result, collector, disk, servers)
        except Exception as e:  # noqa: BLE001 (whatever it is, the soak has a result)
            if any(s.address for s in servers):
                # Mostly it is the server that is gone.
                for fate in filter(None, [s.fate() for s in servers]):
                    result.check("the server lives", False, fate)
                known = isinstance(e, (Stop, OSError, http.client.HTTPException))
                line = traceback.extract_tb(e.__traceback__)[-1].lineno
                result.check("the soak came to its end", False, (str(e) or repr(e)) if known else f"line {line} of its script: {e!r}")
            else:
                print(e, file=sys.stderr)
                code = 2
        ignore_signals()
    except Signalled as e:
        code = e.code
        result.check("the soak came to its end", False, f"{e} came first")
    finally:
        for pid in end_children():
            result.say(f"process {pid} was killed and is still there: a driver holds it")
        disk.relieved()
        for s in servers:
            joined(s.reader, 10)
    failed = code != 2 and result.close()
    if failed and code is None:
        result.say(f"its SSD prefix cache, for whoever looks into it: {o.cache}")
    elif o.cache:
        shutil.rmtree(o.cache, ignore_errors=True)
    return int(failed) if code is None else code


if __name__ == "__main__":
    sys.exit(main())
