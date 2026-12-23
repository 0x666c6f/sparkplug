"""What the tests of this directory share: what the Rust source declares, the scripts of deploy/ as modules, programs that
do not outlive their test, and a server that says what a test tells it to.

    python3 -B -m unittest discover -s tests

They need Python 3.9 and nothing else: no GPU, no model, no build. What only another program can judge (bash, curl,
systemd-analyze, promtool, PyYAML) is skipped, with a reason, where it is missing. The promtool is the one on the path, or
the one that $PROMTOOL names.

No test counts on a time in which something has to be there: `until` waits for the thing itself. A port that nobody is to
listen on is that of a `Mock` which does not listen: one that is only free may be another program's a moment later.
"""
import contextlib
import functools
import http.server
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple

sys.dont_write_bytecode = True

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
DEPLOY = ROOT / "deploy"
SYSTEMD = DEPLOY / "systemd"
OBSERVABILITY = DEPLOY / "observability"
# Seconds for what takes a moment, on a machine that has a lot else to do. Only a test that fails waits for so long.
PATIENCE = 120


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path, name):
    """The script at `path` as a module, whatever its name ends with."""
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


def heed_signals():
    """For tests that send a signal to a process they have started. What this one ignores, a new one ignores as well: SIGINT
    in a job that a script has put into the background, SIGHUP under `nohup`. A signal that is caught, and be it to do
    nothing, is back to normal in a new process. Returns what puts everything back."""
    ignored = [each for each in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP) if signal.getsignal(each) == signal.SIG_IGN]
    for each in ignored:
        signal.signal(each, lambda *_: None)
    return lambda: [signal.signal(each, signal.SIG_IGN) for each in ignored]


def taken_by_another_thread(go):
    """Code for a script: once the file `go` is there, it gets a SIGTERM that wakes nobody. Python looks for a signal between
    two of its steps, so one that comes in the moment before it goes to sleep is taken, and the sleep goes on. Nobody can aim
    at that moment. Here another thread takes the signal, and for the one that waits it is the same: nothing interrupts it."""
    return f"""
import os, signal, threading, time

def late():
    while not os.path.exists({str(go)!r}):
        time.sleep(0.02)
    signal.raise_signal(signal.SIGTERM)

threading.Thread(target=late, daemon=True).start()
"""


# ---- the Rust source ---------------------------------------------------------------------------


# A module of tests: in a file of its own, or up to the brace that closes it.
TEST_MODULE = re.compile(
    r"^( *)#\[cfg\((?:test|all\(test, .*\))\)\]\n(?: *#\[.*\]\n)*\1(?:pub(?:\(\w+\))? )?mod (\w+)(;| \{\n(?:.*\n)*?\1\}$)", re.M
)


@functools.lru_cache(maxsize=None)
def rust():
    """The source of the crates without their tests: path from the root to text."""
    files, tests = {}, set()
    for path in sorted(ROOT.glob("crates/*/src/**/*.rs")):
        text = read(path)
        beside = path.parent if path.stem in ("lib", "main", "mod") else path.with_suffix("")
        tests |= {beside / name for _, name, body in TEST_MODULE.findall(text) if body == ";"}
        files[path] = TEST_MODULE.sub("", text)
    return {path.relative_to(ROOT).as_posix(): text for path, text in files.items() if tests.isdisjoint([path.with_suffix(""), *path.parents])}


def constant(file, name):
    """The number that `const NAME: … = …;` gives in a file of the source, or its seconds."""
    found = re.search(rf"const {name}: \w+ = (?:Duration::from_secs\()?([\d_]+)\)?;", rust()[file])
    assert found, f"{file} has no const {name} any more: look for where it went"
    return int(found[1].replace("_", ""))


def size(text):
    """Bytes for `4GiB`, as `parse_size` has it."""
    number, suffix = re.fullmatch(r"(\d+)([KMGT]iB)?", text).groups()
    return int(number) << {None: 0, "KiB": 10, "MiB": 20, "GiB": 30, "TiB": 40}[suffix]


class Flag(NamedTuple):
    """A flag of the command line, as `#[arg(…)]` declares it."""

    name: str
    variable: Optional[str]
    default: Optional[str]
    range: Optional[Tuple[int, int]]
    kind: str
    file: str


# Where the flags of `sparkplug serve` are: its own, those of every command, and what it takes from others.
SERVE = ("cli/serve.rs", "cli/serve/guard.rs", "cli/engine.rs", "cli/mod.rs", "wire/drafter.rs", "sparkplug-ssd-cache/src/flags.rs")


@functools.lru_cache(maxsize=None)
def flags():
    """All flags of all commands: `--name` to the ways it is declared."""
    found: Dict[str, list] = {}
    for file, text in rust().items():
        for attribute, field, kind in re.findall(r"#\[arg\((.*?)\)\]\s*pub (\w+): ([^\n]+),\n", text, re.S):
            if long := re.search(r'\blong\b(?: = "([\w-]+)")?', attribute):
                name = "--" + (long[1] or field.replace("_", "-"))
                variable = re.search(r'\benv = "(\w+)"', attribute)
                default = re.search(r'\bdefault_value(?:_t)? = ("[^"]*"|[\w.:-]+)', attribute)
                between = re.search(r"\brange\((\d+)\.\.=(\d+)\)", attribute)
                flag = Flag(
                    name,
                    variable and variable[1],
                    default and default[1].strip('"'),
                    between and (int(between[1]), int(between[2])),
                    kind,
                    file,
                )
                found.setdefault(name, []).append(flag)
    return found


@functools.lru_cache(maxsize=None)
def serve_flags():
    """The flags of `sparkplug serve`, by the variable that sets them."""
    of_serve = [flag for ways in flags().values() for flag in ways if flag.file.endswith(SERVE)]
    return {flag.variable: flag for flag in of_serve}


@functools.lru_cache(maxsize=None)
def series():
    """The series that the source writes to /metrics, without `sparkplug_`: name to counter, gauge or histogram."""
    call = r'\b(series|counter|gauge|histogram|histogram_header|set_gauge|drafts)\(\s*(?:out,\s*)?"([a-z]\w*)",(?:\s*"(\w+)",)?'
    kinds = {"counter": "counter", "drafts": "counter", "gauge": "gauge", "set_gauge": "gauge", "histogram": "histogram", "histogram_header": "histogram"}
    found = {}
    for file, text in rust().items():
        if file.startswith("crates/sparkplug-live/"):
            continue  # no command starts it yet, so nobody finds its series on /metrics
        for function, name, kind in re.findall(call, text):
            found[name] = kinds.get(function, kind)
        for name in re.findall(r'let name = "(\w+)";\s*histogram_header\(out, name,', text):
            found[name] = "histogram"
        # Tables of (name, help, value), whose names get a prefix when they are written.
        for prefix in re.findall(r"# TYPE sparkplug_(\w+_)\{name\}|let name = format!\(\"sparkplug_(\w+_)\{name\}\"\)", text):
            for kind, table in re.findall(r"let (gauge|counter)s = \[(.*?)\n        \];", text, re.S):
                for name in re.findall(r'^\s*\(?\s*"([a-z]\w*)",', table, re.M):
                    found["".join(prefix) + name] = kind
    return found


# ---- waiting, programs and directories -----------------------------------------------------------


def until(so, limit=PATIENCE, what="what the test waits for"):
    """Looks until `so()` gives something, and returns that."""
    end = time.monotonic() + limit
    while True:
        # Before the look: a process that did not run for a while has one more, and not only the news that it is late.
        late = time.monotonic() > end
        found = so()
        if found:
            return found
        if late:
            raise AssertionError(f"{what} did not come within {limit} s")
        time.sleep(0.02)


def program(test, command, **more):
    """Starts a program that does not outlive `test`, however that ends: it is killed then, waited for, and its pipes are
    closed. Nothing is typed into it, and what it says is text."""
    pipes = {"stdin": subprocess.DEVNULL, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True}
    process = subprocess.Popen([str(word) for word in command], **{**pipes, **more})

    def put_away():
        with process:
            process.kill()  # which does nothing to one that has ended

    test.addCleanup(put_away)
    return process


def promtool():
    """The program that plays the alerts: the one that $PROMTOOL names, or the promtool on the path. None where there is
    neither, and what needs it is skipped. One that was named and is not there is a mistake, and no reason to skip."""
    named = os.environ.get("PROMTOOL")
    found = shutil.which(named or "promtool")
    assert found or not named, f"PROMTOOL={named} is no program"
    return found


def own_directory(test, prefix="sparkplug-test-"):
    """A directory that goes with `test`, however often that takes: what a program has started that is ended by now may still
    write its line, and whoever removes a directory in this moment is told that it is not empty."""
    temporary = tempfile.TemporaryDirectory(prefix=prefix)
    path = Path(temporary.name)

    def gone():
        with contextlib.suppress(OSError):
            temporary.cleanup()
        shutil.rmtree(path, ignore_errors=True)
        return not path.exists()

    test.addCleanup(until, gone, what=f"the end of {path}")
    return path


# ---- a server ------------------------------------------------------------------------------------


class Mock:
    """An HTTP server on a port of its own, for `with`.

    `answer(request)` gives the status and what is said: a value for JSON, a str as it stands, or an iterator of bytes,
    each of which is sent as it comes. The iterator ends the connection; one that raises ConnectionAbortedError breaks it
    off. Bytes in the place of both are all that is sent, the line with the status too, and end the connection as well.
    None says nothing at all until the server closes. `seen` has the requests.

    Without `listening` it refuses every call until `listen()`. Its port is its own before that: nobody else gets it.

    When it closes, an answer that has begun is given to its end, and no thread and no connection is left. What `answer`
    has raised is raised then, or a test would only see a connection that ends."""

    # The body of a request that has more than `most` bytes: nobody has looked at it.
    TOO_LARGE = object()

    class Request(NamedTuple):
        method: str
        path: str
        headers: Dict[str, str]
        body: Optional[object]  # what the JSON says, None without a body, and the bytes themselves if they are no JSON

    def __init__(self, answer, host="127.0.0.1", listening=True, most=float("inf")):
        self.answer, self.listening, self.most = answer, listening, most
        self.seen, self.wrong = [], []
        self.over, self.thread = threading.Event(), None
        self.open: Dict[threading.Thread, socket.socket] = {}  # who answers, and on which connection
        mock = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # Headers and body go out in two writes: Nagle's algorithm would hold the second one back.
            disable_nagle_algorithm = True

            def handle_one_request(self):
                try:
                    super().handle_one_request()
                except ConnectionError:  # the client has left
                    self.close_connection = True
                if mock.over.is_set():
                    self.close_connection = True

            def reply(self):
                length = self.headers.get("Content-Length") or "0"
                if not length.isdecimal():
                    self.send_error(400)
                    self.forget()
                    return
                body = Mock.TOO_LARGE
                if int(length) <= mock.most:
                    data = self.rfile.read(int(length))
                    if len(data) < int(length):  # the client has left in the middle of its request
                        self.close_connection = True
                        return
                    body = self.json(data)
                headers = {name.lower(): value for name, value in self.headers.items()}
                request = Mock.Request(self.command, self.path, headers, body)
                mock.seen.append(request)
                self.close_connection |= body is Mock.TOO_LARGE
                self.say(mock.answer(request))
                if body is Mock.TOO_LARGE:
                    self.forget()

            def json(self, data):
                try:
                    return json.loads(data) if data else None
                except (ValueError, RecursionError):
                    return data

            def forget(self):
                """Ends the connection of a request that nobody has read to its end. If it were closed with the rest of that
                still on its way, the client would get a reset, and might lose the answer to it."""
                self.close_connection = True
                with contextlib.suppress(OSError):
                    self.connection.shutdown(socket.SHUT_WR)
                    while self.rfile.read1(1 << 16):
                        pass

            def say(self, said):
                if said is None:
                    mock.over.wait()
                    self.close_connection = True
                    return
                if isinstance(said, bytes):
                    self.close_connection = True
                    self.wfile.write(said)
                    return
                status, content = said
                self.close_connection |= hasattr(content, "__next__")
                self.send_response(status)
                if self.close_connection:
                    self.send_header("Connection", "close")
                if hasattr(content, "__next__"):
                    self.stream(content)
                    return
                data = content.encode() if isinstance(content, str) else json.dumps(content).encode()
                self.send_header("Content-Type", "text/plain" if isinstance(content, str) else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def stream(self, pieces):
                try:
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    for piece in filter(None, pieces):  # an empty one would say that this is the end
                        self.wfile.write(b"%x\r\n%b\r\n" % (len(piece), piece))
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                except ConnectionAbortedError:
                    pass  # the server breaks it off: no last chunk
                finally:
                    # So the iterator hears of a client that has left now, and not whenever somebody clears it away.
                    getattr(pieces, "close", lambda: None)()

            do_DELETE = do_GET = do_POST = do_PUT = reply

            def log_message(self, *_):
                pass

        class Server(http.server.ThreadingHTTPServer):
            address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
            # With it another program could take the port of one that does not listen yet.
            allow_reuse_address = False

            def server_bind(self):
                # HTTPServer asks a name server here who 127.0.0.1 is, and would wait for one that does not answer.
                socketserver.TCPServer.server_bind(self)

            def server_activate(self):
                pass  # that is for listen()

            def process_request(self, connection, address):
                thread = threading.Thread(target=self.process_request_thread, args=(connection, address), daemon=True)
                mock.open = {**{each: its for each, its in mock.open.items() if each.is_alive()}, thread: connection}
                thread.start()

            def handle_error(self, connection, address):
                mock.wrong.append(sys.exc_info()[1])

        self.server = Server((host, 0), Handler)
        self.host, self.port = self.address = (host, self.server.server_address[1])

    def __enter__(self):
        if self.listening:
            self.listen()
        return self

    def listen(self):
        # Of more than the five that socketserver lets wait here, some would be dropped whenever this process does not run
        # for a moment, and their clients try again later and later.
        self.server.socket.listen(128)
        self.thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def __exit__(self, kind=None, *_):
        self.over.set()
        if self.thread:
            self.server.shutdown()
            self.thread.join()
        self.server.server_close()
        # Who waits for another request hears that there will be none, and who is in the middle of an answer goes on with it.
        # Only one whose client does not take the answer is still there the second time.
        for direction in (socket.SHUT_RD, socket.SHUT_RDWR):
            for connection in self.open.values():
                with contextlib.suppress(OSError):
                    connection.shutdown(direction)
            end = time.monotonic() + PATIENCE / 4
            for thread in self.open:
                thread.join(max(0, end - time.monotonic()))
        if kind is None:
            for wrong in self.wrong:
                raise wrong
            left = sum(thread.is_alive() for thread in self.open)
            assert not left, f"{left} answers of a mock server have no end"

    def paths(self):
        return [request.path for request in self.seen]
