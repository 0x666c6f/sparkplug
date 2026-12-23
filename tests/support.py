"""What the tests of this directory share: what the Rust source declares, the scripts of deploy/ as modules, and a server
that says what a test tells it to.

    python3 -B -m unittest discover -s tests

They need Python 3.9 and nothing else: no GPU, no model, no build. What only another program can judge (bash, curl,
systemd-analyze, promtool, PyYAML) is skipped, with a reason, where it is missing.
"""
import functools
import http.server
import importlib.machinery
import importlib.util
import json
import re
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import Dict, NamedTuple, Optional, Tuple

sys.dont_write_bytecode = True

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parent
DEPLOY = ROOT / "deploy"
SYSTEMD = DEPLOY / "systemd"
OBSERVABILITY = DEPLOY / "observability"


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


# ---- a server ------------------------------------------------------------------------------------


class Mock:
    """An HTTP server on a port of its own, for `with`.

    `answer(request)` gives the status and what is said: a value for JSON, a str as it stands, or an iterator of bytes,
    each of which is sent as it comes. The iterator ends the connection; one that raises breaks it off. None says nothing
    at all until the server closes. `seen` has the requests."""

    class Request(NamedTuple):
        method: str
        path: str
        headers: Dict[str, str]
        body: Optional[object]

    def __init__(self, answer, host="127.0.0.1", port=0):
        self.answer, self.seen, self.over = answer, [], threading.Event()
        mock = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # Headers and body go out in two writes: Nagle's algorithm would hold the second one back.
            disable_nagle_algorithm = True

            def handle_one_request(self):
                try:
                    super().handle_one_request()
                except OSError:  # the client has left
                    self.close_connection = True

            def reply(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length)
                if len(body) < length:  # the client has left in the middle of its request
                    self.close_connection = True
                    return
                headers = {name.lower(): value for name, value in self.headers.items()}
                request = Mock.Request(self.command, self.path, headers, json.loads(body) if body else None)
                mock.seen.append(request)
                said = mock.answer(request)
                if said is None:
                    mock.over.wait()
                    self.close_connection = True
                    return
                status, content = said
                self.send_response(status)
                if hasattr(content, "__next__"):
                    self.stream(content)
                    return
                data = content.encode() if isinstance(content, str) else json.dumps(content).encode()
                self.send_header("Content-Type", "text/plain" if isinstance(content, str) else "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def stream(self, pieces):
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                self.close_connection = True
                try:
                    for piece in pieces:
                        self.wfile.write(b"%x\r\n%b\r\n" % (len(piece), piece))
                        self.wfile.flush()
                    self.wfile.write(b"0\r\n\r\n")
                except ConnectionAbortedError:
                    pass  # the server breaks it off: no last chunk

            do_GET = do_POST = reply

            def log_message(self, *_):
                pass

        class Server(http.server.ThreadingHTTPServer):
            address_family = socket.AF_INET6 if ":" in host else socket.AF_INET
            daemon_threads = True
            # Not a thread for each connection that server_close() waits for.
            block_on_close = False

        self.server = Server((host, port), Handler)
        self.host, self.port = host, self.server.server_address[1]
        self.address = (host, self.port)

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.over.set()
        self.server.shutdown()
        self.server.server_close()

    def paths(self):
        return [request.path for request in self.seen]


def free_port():
    """A port on which nobody listens. (Another process may take it at any time; none does, as a rule.)"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
