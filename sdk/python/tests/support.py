"""What the tests need around them: the real server with a model in it, and one that does as it is told.

Importing this module also makes the client importable from this checkout.
"""
from __future__ import annotations

import asyncio
import atexit
import functools
import inspect
import json
import os
import re
import select
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Union
from urllib.parse import urlsplit

PYTHON = Path(__file__).resolve().parents[1]
REPOSITORY = PYTHON.parents[1]
sys.path.insert(0, str(PYTHON))

import scripted  # noqa: E402
from sparkplug_client import AsyncClient, AsyncStream, Client, Stream  # noqa: E402

DESCRIPTION = REPOSITORY / "sdk/openapi.json"
# The client and the file are for a server that has the chat formats of Muse-Glimmer and Qwen4. In a checkout
# with an older one, what that one cannot do is skipped.
# The repository CI stage always tests its own server, regardless of the source layout.
NEW = os.environ.get("SPARKPLUG_TEST_CURRENT_SERVER") == "1" or (REPOSITORY / "crates/sparkplug-cli/src/chat_format.rs").exists()
needs_the_new_server = unittest.skipUnless(NEW, "the server of this checkout is older than this")
_directory = tempfile.mkdtemp(prefix="sparkplug-sdk-")
atexit.register(shutil.rmtree, _directory, ignore_errors=True)


@functools.lru_cache(maxsize=None)
def built() -> Dict[str, str]:
    """The programs of this checkout, by name: `sparkplug`, and those that write the models of the Rust tests."""
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo/bin/cargo")
    command = [cargo, "build", "--locked", "-p", "sparkplug-cli", "-p", "sparkplug-format", "--bin", "sparkplug", "--example", "loadprobe"]
    command += ["--example", "fixture_checkpoint"] if NEW else []
    if os.environ.get("SPARKPLUG_TEST_QUICK") == "1":
        command += ["--profile", "quick"]
    done = subprocess.run([*command, "--message-format=json"], cwd=REPOSITORY, stdout=subprocess.PIPE, text=True, check=True)
    messages = map(json.loads, done.stdout.splitlines())
    return {m["target"]["name"]: m["executable"] for m in messages if m.get("executable")}


def new_directory() -> Path:
    return Path(tempfile.mkdtemp(dir=_directory))


@functools.lru_cache(maxsize=None)
def tiny_fixture() -> Path:
    """The model of the Rust tests: a mixture of experts of a few megabytes. Its weights are random, and so is what it says."""
    artifact = new_directory() / "tiny.splug"
    subprocess.run([built()["loadprobe"], "make", artifact, "--index-mib", "1", "--sections", "0"], stdout=subprocess.DEVNULL, check=True)
    return artifact


@functools.lru_cache(maxsize=None)
def small_model(kind: str) -> Path:
    """The model of the Rust tests that is built like Muse-Glimmer (`muse`) or Qwen4 (`qwen4-fp8`), with the chat format of that and a
    small tokenizer. What it says is random as well."""
    directory = new_directory()
    made = subprocess.run([built()["fixture_checkpoint"], kind, "7", directory], stdout=subprocess.PIPE, text=True, check=True)
    return scripted.convert(Path(built()["sparkplug"]), Path(made.stdout.strip()), directory / "model.splug")


def scripted_model(user: Sequence[str], tool: Sequence[str] = (), **more: Sequence[str]) -> Path:
    """A model that says what it is told to; see `scripted`."""
    directory = new_directory()
    scripted.write_checkpoint(directory / "checkpoint", user, tool, **more)
    return scripted.convert(Path(built()["sparkplug"]), directory / "checkpoint", directory / "model.splug")


class Server:
    """`sparkplug serve` at a port of its own, on the CPU."""

    def __init__(self, artifact: Path, *flags: str) -> None:
        env = {name: value for name, value in os.environ.items() if not name.startswith("SPARKPLUG_")}
        env.update(SPARKPLUG_LOG_LEVEL="info", CUDA_VISIBLE_DEVICES="")
        command = [built()["sparkplug"], "serve", str(artifact), "--port", "0", "--checkpoint-budget", "64MiB", "--max-context", "4096", *flags]
        self.process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        self.log: List[str] = []
        self.url = ""
        watchdog = threading.Timer(60, self.process.kill)
        watchdog.start()
        for line in self.process.stderr:
            self.log.append(line)
            if line.startswith("listening on "):
                self.url = f"http://{line.split()[-1]}"
                break
        watchdog.cancel()
        self._reader = threading.Thread(target=lambda: self.log.extend(self.process.stderr), daemon=True)
        self._reader.start()
        if not self.url:
            self.wait()
            raise RuntimeError(f"the server did not start:\n{''.join(self.log)}")

    def terminate(self) -> None:
        """Tells it to shut down, and does not wait for that."""
        self.process.terminate()

    def wait(self, seconds: float = 30) -> int:
        """Waits for it to end, and returns its exit code."""
        try:
            return self.process.wait(seconds)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise
        finally:
            self._reader.join()
            self.process.stderr.close()

    def stop(self) -> None:
        """Shuts it down. That it is still there, and ends well, is part of every test."""
        if self.process.returncode is not None:
            return  # The test has waited for its end.
        crashed = self.process.poll() is not None
        self.terminate()
        code = self.wait()
        if crashed or code != 0:
            raise RuntimeError(f"the server ended with {code}:\n{''.join(self.log[-30:])}")

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *_: Any) -> None:
        self.stop()


# -- The clients --------------------------------------------------------------------------------------

CLIENTS = (Client, AsyncClient)


def call(client: Union[Client, AsyncClient], method: str, *args: Any, **options: Any) -> Any:
    """What a method of either client gives; of one that streams, the list of its pieces and the whole answer."""
    result = getattr(client, method)(*args, **options)
    if isinstance(result, Stream):
        return list(result), result.answer
    if isinstance(result, AsyncStream):

        async def read() -> Any:
            return [piece async for piece in result], result.answer

        return asyncio.run(read())
    return asyncio.run(result) if inspect.iscoroutine(result) else result


def for_each_client(test: Callable[[Any, Any], None]) -> Callable[[Any], None]:
    """Runs a test twice: with `Client`, and with `AsyncClient`."""

    @functools.wraps(test)
    def both(self: Any) -> None:
        for kind in CLIENTS:
            with self.subTest(kind.__name__):
                test(self, kind)

    return both


def wait_until(condition: Callable[[], Any], seconds: float = 10) -> Any:
    """The first true value of `condition`."""
    end = time.monotonic() + seconds
    while not (value := condition()):
        if time.monotonic() > end:
            raise AssertionError(f"this did not come true within {seconds} s")
        time.sleep(0.005)
    return value


# -- A server that does as it is told -----------------------------------------------------------------


class Received(NamedTuple):
    """A request as the stub got it."""

    at: float
    head: str
    body: bytes

    @property
    def path(self) -> str:
        return self.head.split()[1]

    @property
    def json(self) -> Any:
        return json.loads(self.body)


Answer = Union[bytes, Callable[[socket.socket, Received], None]]


def reply(status: int, body: Any = b"", **headers: Any) -> bytes:
    """A whole response. `Retry_After` stands for `Retry-After`."""
    content = body if isinstance(body, bytes) else json.dumps(body).encode()
    lines = [f"HTTP/1.1 {status} Whatever", f"Content-Length: {len(content)}", *(f"{n.replace('_', '-')}: {v}" for n, v in headers.items())]
    return "\r\n".join([*lines, "", ""]).encode() + content


def stream(*events: Union[str, Dict[str, Any]]) -> bytes:
    """The beginning of a stream, with some events. It has no length: it ends with the connection."""
    data = (event if isinstance(event, str) else json.dumps(event) for event in events)
    return b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n" + b"".join(f"data: {d}\n\n".encode() for d in data)


class Stub:
    """Answers one connection after the other as it is told to: with bytes, or by what a function does with
    the connection. The last answer is given to all that come after it."""

    def __init__(self, *answers: Answer, tls: Optional[ssl.SSLContext] = None) -> None:
        self.received: List[Received] = []
        self._answers = answers
        self._tls = tls
        self._listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"{'https' if tls else 'http'}://127.0.0.1:{self._listener.getsockname()[1]}"
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while True:
            try:
                connection, _ = self._listener.accept()
            except OSError:
                return  # The test is over.
            connection.settimeout(10)
            try:
                with self._tls.wrap_socket(connection, server_side=True) if self._tls else connection as connection:
                    self._answer(connection)
            except OSError:
                pass  # The client has gone, which is what some tests are about.
            finally:
                connection.close()

    def _answer(self, connection: socket.socket) -> None:
        def more() -> bytes:
            if data := connection.recv(65536):
                return data
            raise ConnectionError("the client has gone")

        head = b""
        while b"\r\n\r\n" not in head:
            head += more()
        head, _, body = head.partition(b"\r\n\r\n")
        length = re.search(rb"(?i)\ncontent-length: *(\d+)", head)
        while length and len(body) < int(length[1]):
            body += more()
        received = Received(time.monotonic(), head.decode(), body)
        answer = self._answers[min(len(self.received), len(self._answers) - 1)]
        self.received.append(received)
        if callable(answer):
            answer(connection, received)
        else:
            connection.sendall(answer)

    def __enter__(self) -> Stub:
        return self

    def __exit__(self, *_: Any) -> None:
        # Without this the thread would stay in its `accept`.
        self._listener.shutdown(socket.SHUT_RDWR)
        self._listener.close()
        self._thread.join()


def forward(server: Server) -> Answer:
    """Makes a stub hand its requests on to a server: `received` then has what a program asks for.

    How long an answer may take is for the program to say. A stub that gave up before it would close the
    connection, and the program would report a server that did."""

    def answer(connection: socket.socket, received: Received) -> None:
        with socket.create_connection(urlsplit(server.url).netloc.split(":")) as onward:
            onward.sendall(received.head.encode() + b"\r\n\r\n" + received.body)
            while True:
                ready = select.select([onward, connection], [], [])[0][0]
                data = ready.recv(65536)
                if not data:
                    return  # The server is done, or the program has gone: the server is to see that too.
                if ready is onward:
                    connection.sendall(data)

    return answer
