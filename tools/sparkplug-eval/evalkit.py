"""What the sparkplug-eval tools share: the HTTP client, the stream reader, the statistics, the reports.

Only the standard library is used, so the harness runs wherever Python 3.10 or later does. The
definitions are those of ``tools/prod_bench``: when a request's clock starts, which chunks carry
text, what breaks the silence of a stream, what an exit code means. A number from one tool can
therefore stand next to a number from the other.
"""

from __future__ import annotations

import argparse
import codecs
import contextlib
import functools
import io
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from http.client import HTTPConnection, HTTPException, HTTPResponse, HTTPSConnection, IncompleteRead
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

TOOL = "sparkplug-eval"
VERSION = "0.1.0"

# Exit codes, as prod-bench's.
OK, RUN_FAILED, USAGE, NOT_JUDGED, GATE_FAILED = 0, 1, 2, 4, 8

CHAT = "/v1/chat/completions"
CONNECT_TIMEOUT = 30.0
LONGEST_WAIT = 1e6
"""In seconds. A socket cannot wait for more than 2³¹ ms: a wait of 2³² ms and a few is over at once."""
END_TIMEOUT = 10.0
"""How long a stream may take to end once it has said [DONE]."""
EARLY_LEAVE = 0.01
"""When a client that leaves before the first token hangs up. Sooner, the server may not have read the request."""
OWN_FIELDS = frozenset(("model", "messages", "stream"))
"""What no ``--extra-body`` may set. The report would name another model, or the questions would not be the tool's."""
MAX_REFUSALS = 120
"""How often one request is sent again after a 429 before it counts as failed."""
GAVE_UP = ("abort", "error")
"""A ``finish_reason`` that is the server's doing, and not that of the model or of its budget."""
BUDGET_ENDED = "max_tokens ended the reply"
DEEPEST = 256
"""How many levels JSON may have, as sparkplug has it (docs/API_AND_CLI.md §6.4). A model that repeats a bracket writes
more, and Python runs out of stack where it reads that or walks through it."""


class RunFailed(Exception):
    """The server could not be reached, or did not answer as an API server does. Exit code 1."""


class UsageError(Exception):
    """The run was asked for something it cannot do. Exit code 2."""


def shorten(text, limit: int = 240) -> str:
    """One line of at most ``limit`` characters, for messages."""
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def explain(error: BaseException) -> str:
    """A connection's exception in words."""
    if isinstance(error, TimeoutError):
        return "no answer within the timeout"
    if isinstance(error, IncompleteRead):
        return "the connection closed before the reply ended"
    return shorten(str(error) or type(error).__name__)


def log(message: str) -> None:
    """Progress goes to stderr, so that stdout is the report and nothing else. A run goes on when nobody reads it."""
    if sys.stderr is None:
        return  # It was closed, and print() would take stdout instead.
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        mute(sys.stderr)


def say(text: str, end: str = "\n") -> None:
    """Prints a part of the result. That the reader has seen enough, as ``head`` has, is no failure."""
    try:
        print(text, end=end, flush=True)
    except OSError as e:
        mute(sys.stdout)
        if not isinstance(e, BrokenPipeError):
            raise RunFailed(f"the result could not be printed: {e}") from e


def mute(stream) -> None:
    """Sends the rest of a standard stream nowhere. What it still holds would fail again when Python exits, and change
    the exit code."""
    with contextlib.suppress(OSError), open(os.devnull, "wb") as nowhere:
        os.dup2(nowhere.fileno(), stream.fileno())


# --- JSON ---------------------------------------------------------------------------------------


def read_json(text: str | bytes, **hooks):
    """Reads JSON as the standard has it, without NaN and Infinity unless a hook takes them. What is wrong with a text
    is in a ``ValueError``, also if it has more than ``DEEPEST`` levels."""

    def refuse(name: str):
        raise ValueError(f"{name} is not JSON")

    with contextlib.suppress(RecursionError):
        value = json.loads(text, **{"parse_constant": refuse, **hooks})
        if levels(value) <= DEEPEST:
            return value
    raise ValueError(f"it has more than {DEEPEST} levels")


def unique(pairs: list[tuple]) -> dict:
    """An ``object_pairs_hook`` that refuses a name that occurs twice in one object: such an object has two answers."""
    if len({name for name, _ in pairs}) < len(pairs):
        raise ValueError("a name occurs twice in an object")
    return dict(pairs)


def levels(value) -> int:
    """How deep a value is nested. It is counted level by level, since a function that calls itself would not get to
    the bottom of a deep one."""
    count, level = 0, [value]
    while level := [one for one in level if isinstance(one, (dict, list))]:
        count += 1
        level = [inner for one in level for inner in (one.values() if isinstance(one, dict) else one)]
    return count


def writable(value):
    """The same value as JSON can have it: null for a number that is none, or that is not finite."""
    if isinstance(value, dict):
        return {key: writable(inner) for key, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [writable(inner) for inner in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def count_of(value, *path: str) -> int | None:
    """The count at a path in a server's JSON; ``None`` where it says nothing, or something that is no count."""
    for name in path:
        value = value.get(name) if isinstance(value, dict) else None
    return value if type(value) is int and value >= 0 else None


# --- HTTP ---------------------------------------------------------------------------------------


def encode(body) -> bytes | None:
    """A request body as bytes: JSON, unless it is bytes already."""
    if body is None or isinstance(body, bytes):
        return body
    return json.dumps(body, ensure_ascii=False, allow_nan=False).encode()


@dataclass(frozen=True)
class Reply:
    """A whole reply. Header names are lower case."""

    status: int
    headers: dict[str, str]
    body: bytes
    seconds: float

    def json(self, read=read_json):
        """What the body says. ``read`` may be less strict than the standard."""
        try:
            return read(self.body)
        except ValueError:
            body = shorten(self.body) or "an empty body"
            raise RunFailed(f"the reply (HTTP {self.status}) is not JSON: {body}") from None

    def error(self) -> dict:
        """The OpenAI error object, or an empty dict if the reply does not carry one."""
        try:
            found = read_json(self.body)["error"]
        except (ValueError, KeyError, TypeError):
            return {}
        return found if isinstance(found, dict) else {}

    def describe(self) -> str:
        error = self.error()
        said = [str(part) for part in (error.get("code") or error.get("type"), error.get("message")) if part]
        return f"HTTP {self.status} {shorten(': '.join(said) or self.body)}".rstrip()


def failure(answer, what: str = "the reply") -> str | None:
    """What went wrong with a request though its status is 200: the reply, or a chunk of the stream, carries an error,
    or says that the server gave the request up. A stream's status is sent before its first token, and vLLM ends what
    it still has when it shuts down like anything else: 200, the text so far, ``abort`` as the ``finish_reason``."""
    if not isinstance(answer, dict):
        return None
    if answer.get("error") is not None:
        return f"{what} carried an error: {shorten(json.dumps(answer['error'], ensure_ascii=False))}"
    choices = answer.get("choices")
    ends = [one.get("finish_reason") for one in choices if isinstance(one, dict)] if isinstance(choices, list) else []
    given_up = next((end for end in ends if end in GAVE_UP), None)
    return given_up and f"the server gave the request up (finish_reason `{given_up}`)"


def cut_off(finish_reason: str | None, tokens: int | None, max_tokens: int | None) -> str | None:
    """What a server that says ``length`` tells of the end of a reply; ``None`` if it does not. After fewer tokens than
    were asked for it was not ``max_tokens``. It may have been the context or what else the server has too little of."""
    if finish_reason != "length":
        return None
    if tokens is not None and max_tokens is not None and tokens < max_tokens:
        return f"the server ended the reply after {tokens:,} of {max_tokens:,} tokens"
    return BUDGET_ENDED


class TidyResponse(HTTPResponse):
    """Closes its half of the socket when the status line never comes. The standard one leaves that to chance."""

    def begin(self) -> None:
        try:
            super().begin()
        except BaseException:
            self.close()
            raise


class Client:
    """One OpenAI-compatible server. Every request has its own connection, as separate users would."""

    def __init__(self, url: str, api_key: str | None = None, timeout: float = 900.0):
        # The messages never show the address or the key: both may be secrets.
        try:
            parts = urlsplit(url if "://" in url else f"http://{url}")
        except ValueError:
            raise UsageError("--url is not a valid address") from None
        try:
            port = parts.port
        except ValueError:
            raise UsageError("--url has a port that is not a number up to 65535") from None
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise UsageError("--url must be an http:// or https:// address")
        if parts.username or parts.password:
            raise UsageError("--url carries credentials; give the key with --api-key")
        if port == 0:
            raise UsageError("--url has port 0, on which no server listens")
        self.tls = parts.scheme == "https"
        self.host = parts.hostname
        self.port = port or (443 if self.tls else 80)
        self.prefix = parts.path.rstrip("/").removesuffix("/v1")
        self.api_key = api_key or None
        self.timeout = min(timeout, LONGEST_WAIT)
        # What http.client cannot send it refuses only later, with exceptions that are no HTTPException.
        if not is_host(self.host):
            raise UsageError("--url has a host name that cannot be one")
        if not re.fullmatch("[!-~]*", self.prefix):
            raise UsageError("--url has a character in its path that must be percent-encoded")
        if self.api_key and not re.fullmatch(r"[\t -~\x80-\xff]+", self.api_key):
            raise UsageError("the API key has a character that no header can carry, such as a line break")
        host = f"[{self.host}]" if ":" in self.host else self.host
        self.url = f"{parts.scheme}://{host}:{self.port}{self.prefix}"

    def connect(self, timeout: float | None = None) -> HTTPConnection:
        """An open connection on which a read may stay silent for ``timeout`` seconds."""
        timeout = timeout or self.timeout
        kind = HTTPSConnection if self.tls else HTTPConnection
        conn = kind(self.host, self.port, timeout=min(CONNECT_TIMEOUT, timeout))
        conn.response_class = TidyResponse
        conn.connect()
        conn.sock.settimeout(timeout)
        return conn

    def headers(self, accept: str = "application/json") -> dict[str, str]:
        headers = {"Accept": accept, "Content-Type": "application/json", "Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def request(self, method: str, path: str, body=None, timeout: float | None = None) -> Reply:
        """Sends a request and reads the whole reply, whatever its status."""
        data = encode(body)
        started = time.perf_counter()
        conn = resp = None
        try:
            conn = self.connect(timeout)
            conn.request(method, self.prefix + path, body=data, headers=self.headers())
            resp = conn.getresponse()
            payload = resp.read()
        except (OSError, HTTPException) as e:
            raise RunFailed(f"{method} {self.url}{path}: {explain(e)}") from e
        finally:
            for opened in (resp, conn):
                if opened is not None:
                    opened.close()
        return Reply(resp.status, header_dict(resp), payload, time.perf_counter() - started)

    def get(self, path: str, timeout: float = 30.0) -> Reply:
        return self.request("GET", path, timeout=timeout)

    def post(self, path: str, body) -> Reply:
        return self.request("POST", path, body)

    def post_patiently(self, path: str, body) -> tuple[Reply, int]:
        """The same, but a 429 is waited out as long as the server asks for. Also says how many there were."""
        refusals = 0
        while (reply := self.post(path, body)).status == 429 and refusals < MAX_REFUSALS:
            refusals += 1
            time.sleep(retry_after(reply))
        return reply, refusals

    def stream(self, path: str, body) -> "SseStream":
        return SseStream(self, path, body)


def is_host(name: str) -> bool:
    """Whether a name can be looked up: no blank in it, and no part that is empty or longer than 63 characters."""
    try:
        return bool(name.encode("idna")) and not re.search(r"[\x00-\x20\x7f]", name)
    except UnicodeError:
        return False


def header_dict(resp) -> dict[str, str]:
    return {name.lower(): value for name, value in resp.getheaders()}


def retry_after(reply: Reply) -> float:
    """The seconds a 429 asks to wait, within reason."""
    try:
        seconds = float(reply.headers.get("retry-after", 1))
    except ValueError:
        return 1.0
    return 1.0 if math.isnan(seconds) else min(max(seconds, 0.0), 30.0)


# --- Server-sent events -------------------------------------------------------------------------


class SseEvent(NamedTuple):
    name: str
    data: str


class SseParser:
    """Cuts a byte stream into server-sent events, however the bytes were split on the way.

    Lines end in LF, CRLF or CR, several ``data:`` lines join with a line feed, and a line that starts
    with a colon is a comment (servers send those to keep a connection open). A byte order mark may come first.
    """

    def __init__(self):
        self._begun = False
        self._tail = b""
        self._after_cr = False
        self._name = ""
        self._data: list[bytes] = []

    def feed(self, chunk: bytes) -> list[SseEvent]:
        """The events that ``chunk`` completes."""
        if self._after_cr and chunk[:1] == b"\n":
            chunk = chunk[1:]
            self._after_cr = False
        if not chunk:
            return []
        self._after_cr = chunk.endswith(b"\r")
        *lines, self._tail = re.split(rb"\r\n|\r|\n", self._tail + chunk)
        return [event for event in map(self._line, lines) if event]

    def _line(self, line: bytes) -> SseEvent | None:
        if not self._begun:
            self._begun, line = True, line.removeprefix(codecs.BOM_UTF8)
        if not line:
            event = SseEvent(self._name or "message", b"\n".join(self._data).decode()) if self._data else None
            self._name, self._data = "", []
            return event
        # A comment has an empty name, so it is passed over like any field that is not ours.
        name, _, value = line.partition(b":")
        value = value.removeprefix(b" ")
        if name == b"data":
            self._data.append(value)
        elif name == b"event":
            self._name = value.decode()
        return None


class SseStream:
    """A streamed POST. The connection opens at once, so that a barrier can release many requests together.

    Iterating yields ``(event, at)``, where ``at`` is the ``time.perf_counter()`` reading taken as soon
    as the bytes that completed the event were read. A reply that is not an event stream yields nothing
    and is in ``reply``.

    A stream may stay silent for the client's timeout, and only an event breaks the silence. The
    ``: keep-alive`` comments a server sends while a request waits do not, so a request that it never
    starts ends in an error, however alive its connection looks.
    """

    def __init__(self, client: Client, path: str, body):
        self.where = f"POST {client.url}{path}"
        self.sent: float | None = None
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.reply: Reply | None = None
        self.parser = SseParser()
        self._request = (client.prefix + path, encode(body), client.headers("text/event-stream"))
        self._resp = None
        self._limit = client.timeout
        """How long the stream may stay silent, in seconds."""
        try:
            self._conn = client.connect()
        except (OSError, HTTPException) as e:
            raise RunFailed(f"{self.where}: {explain(e)}") from e
        # getresponse() drops the connection's own reference to its socket.
        self._sock = self._conn.sock

    def __enter__(self) -> "SseStream":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def send(self) -> None:
        path, data, headers = self._request
        try:
            self._conn.request("POST", path, body=data, headers=headers)
        except (OSError, HTTPException) as e:
            raise RunFailed(f"{self.where}: {explain(e)}") from e
        self.sent = time.perf_counter()

    def __iter__(self):
        if self.sent is None:
            self.send()
        try:
            self._resp = resp = self._conn.getresponse()
            self.status, self.headers = resp.status, header_dict(resp)
            kind = self.headers.get("content-type", "").lower()
            if resp.status != 200 or not kind.startswith("text/event-stream"):
                self.reply = Reply(resp.status, self.headers, resp.read(), time.perf_counter() - self.sent)
                return
            silent_since = self.sent  # the headers of a reply are no event
            while data := self._read(resp, silent_since):
                at = time.perf_counter()
                for event in self.parser.feed(data):
                    silent_since = at
                    yield event, at
        except (OSError, HTTPException) as e:
            raise RunFailed(f"{self.where}: {explain(e)}") from e
        except UnicodeDecodeError:
            raise RunFailed(f"{self.where}: an event is not UTF-8") from None

    def _read(self, resp: HTTPResponse, silent_since: float) -> bytes:
        """The next bytes, empty at the end. They are waited for as long as the silence may still last."""
        if resp.isclosed():
            return b""  # A reply of known length closes itself, and its socket, with its last byte.
        left = silent_since + self._limit - time.perf_counter()
        try:
            if left <= 0:
                raise TimeoutError
            self._sock.settimeout(left)
            return resp.read1(65536)
        except TimeoutError as e:
            silence = f"no event for {self._limit:g} s, keep-alive comments aside"
            raise RunFailed(f"{self.where}: {explain(e)}: {silence}") from e

    def expect_end(self) -> None:
        """Nothing more is due: a server that leaves the reply open is not waited for as long as a slow one."""
        self._limit = END_TIMEOUT

    def close(self) -> None:
        """Hangs up, whether or not the reply was read to its end."""
        try:
            self._sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # The server hung up first.
        if self._resp is not None:
            self._resp.close()
        self._conn.close()


# --- Chat streams -------------------------------------------------------------------------------


def carries_text(delta) -> bool:
    """Whether a delta holds something generated. The role chunk does not: servers send it before the first token."""
    if not isinstance(delta, dict):
        return False
    return any(delta.get(key) for key in ("content", "reasoning", "reasoning_content", "refusal", "tool_calls"))


def reasoning_of(message: dict) -> str:
    """The reasoning of a message or a delta. Servers name the field differently, and some send it under both names."""
    return message.get("reasoning_content") or message.get("reasoning") or ""


class ChunkAssembler:
    """Puts a chat completion back together from its chunks, as OpenAI's SDKs do.

    ``problems`` collects where the chunks break the streaming protocol. A client that concatenates
    deltas blindly, as the SDKs do, would misread such a stream.
    """

    def __init__(self):
        self.usage: dict | None = None
        self.has_usage_chunk = False
        """Whether the usage came as it should, in a chunk without choices."""
        self.problems: list[str] = []
        self._head: dict = {}
        self._choices: dict[int, dict] = {}

    def problem(self, text: str) -> None:
        if text not in self.problems:
            self.problems.append(text)

    def add(self, chunk) -> bool:
        """Merges one chunk; true if it carried text."""
        if not isinstance(chunk, dict) or not isinstance(chunk.get("choices"), list):
            self.problem(f"a chunk without `choices`: {shorten(json.dumps(chunk), 120)}")
            return False
        if self.has_usage_chunk:
            self.problem("a chunk came after the usage chunk")
        if chunk.get("object") != "chat.completion.chunk":
            self.problem(f"a chunk's `object` is {chunk.get('object')!r}, not \"chat.completion.chunk\"")
        for key in ("id", "created", "model"):
            if self._head.setdefault(key, chunk.get(key)) != chunk.get(key):
                self.problem(f"`{key}` changes from chunk to chunk")
        if isinstance(chunk.get("usage"), dict):
            self.usage = chunk["usage"]
            if not chunk["choices"]:
                self.has_usage_chunk = True
        # Every choice is merged, so this is a list and not a generator that any() would leave early.
        return any([self._add_choice(choice) for choice in chunk["choices"]])

    def _add_choice(self, choice) -> bool:
        index, delta = count_of(choice, "index"), choice.get("delta")
        if index is None or not isinstance(delta, dict):
            self.problem("a choice has no integer `index` or no `delta`")
            return False
        state = self._choices.get(index)
        if state is None:
            state = self._choices[index] = {
                "role": None, "content": "", "reasoning": "", "calls": {}, "logprobs": [], "finish_reason": None,
            }
            if delta.get("role") != "assistant":
                self.problem(f"choice {index} does not start with the role \"assistant\"")
        if delta.get("role"):
            state["role"] = delta["role"]
        if state["finish_reason"] and (carries_text(delta) or choice.get("finish_reason")):
            self.problem(f"choice {index} goes on after its finish_reason")
        state["content"] += delta.get("content") or ""
        state["reasoning"] += reasoning_of(delta)
        for call in delta.get("tool_calls") or []:
            self._add_call(index, state["calls"], call)
        state["logprobs"] += (choice.get("logprobs") or {}).get("content") or []
        state["finish_reason"] = state["finish_reason"] or choice.get("finish_reason")
        return carries_text(delta)

    def _add_call(self, choice: int, calls: dict[int, dict], delta: dict) -> None:
        index, function = count_of(delta, "index"), delta.get("function") or {}
        if index is None:
            self.problem(f"choice {choice}: a tool call delta has no `index`, which clients merge by")
            index = max(calls, default=0) if not delta.get("id") else len(calls)
        call = calls.get(index)
        if call is None:
            if index != len(calls):
                self.problem(f"choice {choice}: tool call {index} starts before tool call {len(calls)}")
            head = {"id": delta.get("id"), "type": delta.get("type"), "name": function.get("name")}
            for name in (name for name, value in head.items() if not value):
                self.problem(f"choice {choice}: the first delta of tool call {index} has no `{name}`")
            call = calls[index] = {
                "id": head["id"],
                "type": head["type"],
                "function": {"name": head["name"], "arguments": ""},
            }
        elif delta.get("id") or function.get("name"):
            self.problem(f"choice {choice}: tool call {index} repeats its id or name, which the SDKs concatenate")
        arguments = function.get("arguments")
        if arguments is not None and not isinstance(arguments, str):
            self.problem(f"choice {choice}: tool call {index} streams its `arguments` as something else than text")
            arguments = json.dumps(arguments)
        call["function"]["arguments"] += arguments or ""

    def completion(self) -> dict:
        """The completion in the shape a non-streaming reply has."""
        choices = []
        for index in sorted(self._choices):
            state = self._choices[index]
            message = {"role": state["role"], "content": state["content"]}
            if state["reasoning"]:
                message["reasoning"] = state["reasoning"]
            if state["calls"]:
                message["tool_calls"] = [state["calls"][i] for i in sorted(state["calls"])]
                message["content"] = message["content"] or None
            choices.append({
                "index": index,
                "message": message,
                "logprobs": {"content": state["logprobs"]} if state["logprobs"] else None,
                "finish_reason": state["finish_reason"],
            })
        return {**self._head, "object": "chat.completion", "choices": choices, "usage": self.usage}


@dataclass
class ChatStream:
    """One streamed chat completion as the client saw it. Times are ``time.perf_counter()`` readings."""

    sent: float | None = None
    end: float | None = None
    text_at: list[float] = field(default_factory=list)
    """When each chunk that carried text arrived."""
    status: int | None = None
    headers: dict[str, str] = field(default_factory=dict)
    reply: Reply | None = None
    """The whole reply, if it was not an event stream."""
    error: str | None = None
    left: bool = False
    """The client hung up on purpose."""
    chunks: ChunkAssembler = field(default_factory=ChunkAssembler)

    @property
    def completion(self) -> dict:
        return self.chunks.completion()

    @property
    def message(self) -> dict:
        """The first choice's message, empty if the stream had none."""
        choices = self.completion["choices"]
        return choices[0]["message"] if choices else {}

    @property
    def finish_reason(self) -> str | None:
        choices = self.completion["choices"]
        return choices[0]["finish_reason"] if choices else None

    @property
    def text(self) -> str:
        """Everything the first choice generated, to compare two streams by."""
        message = self.message
        calls = [call["function"] for call in message.get("tool_calls", [])]
        return "\n".join([message.get("reasoning", ""), message.get("content") or "", json.dumps(calls)])

    def usage(self, key: str) -> int | None:
        return count_of(self.chunks.usage, key)

    @property
    def cached_tokens(self) -> int | None:
        return count_of(self.chunks.usage, "prompt_tokens_details", "cached_tokens")

    @property
    def tokens(self) -> int:
        """Completion tokens by the server's count, else the text chunks, which are a lower bound."""
        counted = self.usage("completion_tokens")
        return len(self.text_at) if counted is None else counted

    @property
    def ttft_ms(self) -> float | None:
        """From the request being written to the first chunk with text."""
        return (self.text_at[0] - self.sent) * 1000 if self.text_at else None

    @property
    def tpot_ms(self) -> float | None:
        """Time per output token after the first."""
        if len(self.text_at) < 2 or self.tokens < 2:
            return None
        return (self.text_at[-1] - self.text_at[0]) * 1000 / (self.tokens - 1)

    @property
    def decode_tok_s(self) -> float | None:
        return 1000 / self.tpot_ms if self.tpot_ms else None


def stream_chat(client: Client, body: dict, ready=None, leave_after: int | None = None) -> ChatStream:
    """Runs one streamed chat completion. What goes wrong is in the result's ``error``; nothing is raised.

    ``ready`` is called once the connection is open, or has failed to open: a barrier there releases
    many streams together and never waits for one that could not connect. With ``leave_after`` the
    client hangs up after that many text chunks; 0 means shortly after asking, without reading a thing.
    """
    out = ChatStream()
    stream = None
    done = False
    try:
        try:
            stream = client.stream(CHAT, body)
        finally:
            if ready is not None:
                ready()
        stream.send()
        out.sent = stream.sent
        if leave_after == 0:
            time.sleep(EARLY_LEAVE)
            out.left = True
            return out
        for event, at in stream:
            if done:
                out.chunks.problem("an event came after [DONE]")
            elif event.data == "[DONE]":
                done, out.end = True, at
                stream.expect_end()
            elif _add_event(out, event.data):
                out.text_at.append(at)
                if len(out.text_at) == leave_after and not out.error:
                    out.left = True
                    return out
            if out.error:
                return out
        out.reply = stream.reply
        if out.reply is not None:
            out.error = out.reply.describe()
        elif not done:
            out.error = "the stream ended without [DONE]"
    except RunFailed as e:
        if done:
            out.chunks.problem(f"the reply did not end properly after [DONE]: {e}")
        else:
            out.error = str(e)
    finally:
        if stream is not None:
            out.status, out.headers = stream.status, stream.headers
            stream.close()
        out.end = out.end or time.perf_counter()
    return out


def _add_event(out: ChatStream, data: str) -> bool:
    """Merges one event into ``out``; true if it carried text."""
    try:
        chunk = read_json(data)
        out.error = failure(chunk, "the stream")
        if isinstance(chunk, dict) and chunk.get("error") is not None:
            return False
        # The last chunk of a request that was given up is a chunk like any other, up to its finish_reason.
        return out.chunks.add(chunk)
    except ValueError:
        out.error = f"an event is not JSON: {shorten(data)}"
    except (AttributeError, KeyError, TypeError):
        out.error = f"a chunk is not shaped as one: {shorten(data)}"
    return False


# --- Statistics ---------------------------------------------------------------------------------


def mcnemar_exact(b: int, c: int) -> float:
    """The exact two-sided McNemar test on ``b`` and ``c`` discordant pairs.

    ``min(1, 2 · Σ_{k ≤ min(b, c)} C(b + c, k) / 2^(b + c))``, summed in integers. Each term comes from the one before:
    with thousands of pairs it would take minutes to work each out from nothing.
    """
    n = b + c
    ways = total = 1
    for k in range(1, min(b, c) + 1):
        ways = ways * (n - k + 1) // k
        total += ways
    return min(1.0, 2 * total / 2**n)


POWER = 0.8


@functools.lru_cache(maxsize=None)
def fewest_lost(gained: int, alpha: float) -> int:
    """How many lost items it takes, beside so many gained ones, until ``mcnemar_exact`` is below ``alpha``."""
    too_few, enough = gained, 2 * gained + 8
    while mcnemar_exact(enough, gained) >= alpha:
        too_few, enough = enough, 2 * enough
    while enough - too_few > 1:
        middle = (too_few + enough) // 2
        if mcnemar_exact(middle, gained) < alpha:
            enough = middle
        else:
            too_few = middle
    return enough


def chance_of(k: int, n: int, p: float) -> float:
    """The probability of exactly ``k`` hits in ``n`` tries."""
    if not 0 < p < 1:
        return float(k == (n if p >= 1 else 0))
    ways = math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
    return math.exp(ways + k * math.log(p) + (n - k) * math.log1p(-p))


def chance_of_at_least(k: int, n: int, p: float) -> float:
    """The probability of ``k`` hits or more in ``n`` tries."""
    if k <= 0 or p >= 1:
        return float(k <= n)
    if k > n or p <= 0:
        return 0.0
    if k < n * p:
        # The other side of the peak has the smaller numbers, so nothing is lost to rounding.
        return 1 - chance_of_at_least(n - k + 1, n, 1 - p)
    total, term = 0.0, chance_of(k, n, p)
    while term > total * 1e-17:
        total += term
        term *= (n - k) / (k + 1) * p / (1 - p)
        k += 1
    return total


def chance_to_see(loss: float, items: int, churn: float, alpha: float) -> float:
    """The probability that ``items`` pairs show a loss: more lost than gained, and ``mcnemar_exact`` below ``alpha``.

    An item is lost with probability ``churn + loss`` and gained with probability ``churn``. So ``churn`` is what
    changes sides for no reason, as often one way as the other, and ``loss`` is what is gone for good.
    """
    seen = 0.0
    for gained in range(items):
        chance = chance_of(gained, items, churn)
        if chance > 1e-12:
            lost = min(1.0, (churn + loss) / (1 - churn))  # of the items that are not gained
            seen += chance * chance_of_at_least(fewest_lost(gained, alpha), items - gained, lost)
    return seen


def detectable_loss(items: int, churn: float, alpha: float) -> float | None:
    """The smallest loss that ``items`` pairs show in 80 % of runs, as a share of the items. ``None`` if they are too
    few to show any.

    ``chance_to_see`` only grows with the loss, since one more lost item never turns "worse" into "no difference". So
    the answer is found by halving.
    """
    low, high = 0.0, 1 - 2 * churn
    if high <= 0 or chance_to_see(high, items, churn, alpha) < POWER:
        return None
    while high - low > 1e-5:
        middle = (low + high) / 2
        if chance_to_see(middle, items, churn, alpha) < POWER:
            low = middle
        else:
            high = middle
    return high


# --- Prometheus ---------------------------------------------------------------------------------

SAMPLE = re.compile(r"([A-Za-z_:][\w:]*)(?:\{((?:[^\"}]|\"(?:[^\"\\]|\\.)*\")*)\})?[ \t]+(\S+)")
LABEL = re.compile(r"(\w+)=\"((?:[^\"\\]|\\.)*)\"")


class Metrics:
    """The samples of a Prometheus exposition."""

    def __init__(self, text: str):
        self.samples: list[tuple[str, dict[str, str], float]] = []
        for line in text.split("\n"):  # splitlines() would also cut at a form feed, which a label may hold.
            match = SAMPLE.match(line)
            if match:
                try:
                    value = float(match[3])
                except ValueError:
                    continue
                self.samples.append((match[1], dict(LABEL.findall(match[2] or "")), value))

    def total(self, name: str, /, **labels: str) -> float | None:
        """The sum of a family's samples that have ``labels``; ``None`` if there are none."""
        found = [v for n, have, v in self.samples if n == name and labels.items() <= have.items()]
        return sum(found) if found else None

    def labels(self, name: str) -> list[dict[str, str]]:
        return [have for n, have, _ in self.samples if n == name]


STEPS, LANES = "sparkplug_batch_size_count", "sparkplug_batch_size_sum"
DRAFTS = (
    ("vllm:spec_decode_num_accepted_tokens_total", "vllm:spec_decode_num_draft_tokens_total"),
    ("sparkplug_mtp_accepted_total", "sparkplug_mtp_drafted_total"),
    # The drafts of the host drafter too. A server that never drafted does not have these yet.
    ("sparkplug_draft_tokens_accepted_total", "sparkplug_draft_tokens_total"),
)
POOL_PAGES, POOL_ENDED = "sparkplug_kv_pool_pages", "sparkplug_kv_pool_ended_total"
REQUESTS, BY_MODE = "sparkplug_requests_total", "sparkplug_requests_by_mode_total"
COUNTERS = frozenset((STEPS, LANES, *(name for pair in DRAFTS for name in pair), REQUESTS, BY_MODE))
"""What ``counted`` reads."""


def grown(before: Metrics, after: Metrics, name: str, /, **labels: str) -> float | None:
    """By how much a counter went up between two scrapes. ``None`` if they cannot tell: it is absent, it is no finite
    number, or it went down, because the server started anew in between."""
    new = after.total(name, **labels)
    more = math.nan if new is None else new - (before.total(name, **labels) or 0.0)
    return more if 0 <= more < math.inf else None


def credible(before: Metrics | None, after: Metrics | None) -> bool:
    """Whether the counters of two scrapes can be those of one server that ran all the while: none of them went down, is
    gone, or is no finite number. If one did, the others count from zero too, whether it shows or not."""
    return before is None or after is None or not any(
        name in COUNTERS and grown(before, after, name, **labels) is None
        for name, labels, _ in (*before.samples, *after.samples)
    )


def pool_ended(before: Metrics | None, after: Metrics | None) -> int | None:
    """How many replies a full KV pool (``--kv-pool``) ended between two scrapes, of whichever client. ``None`` if they
    cannot tell. Sparkplug counts one before it sends its end, so a reply is not among those that were counted before it
    was asked for or after it came. What a server without a pool ends is no pool's doing."""
    if before is None or after is None:
        return None
    pages, ended = ([page.total(name) for page in (before, after)] for name in (POOL_PAGES, POOL_ENDED))
    if pages == [0, 0] and ended in ([0, 0], [None, None]):
        return 0
    if None in pages or None in ended or not credible(before, after):
        return None
    more = ended[1] - ended[0]
    return math.ceil(more) if 0 <= more < math.inf else None


def counted(before: Metrics | None, after: Metrics | None) -> dict:
    """What the server's own counters say happened between two scrapes. What one of them cannot tell is left out."""
    if before is None or after is None:
        return {}
    delta = functools.partial(grown, before, after)
    out = {}
    steps, batched = delta(STEPS), delta(LANES)
    if steps and batched is not None:
        out["mean_batch"] = batched / steps
    for accepted, drafted in DRAFTS:
        tokens, taken = delta(drafted), delta(accepted)
        if tokens is not None:
            out["drafted"] = int(tokens)
        # A server that never took a draft does not have the counter yet.
        if tokens and (taken is not None or after.total(accepted) is None):
            out["acceptance"] = (taken or 0.0) / tokens
    cancelled = delta(REQUESTS, outcome="cancelled")
    if cancelled is not None:
        out["cancelled"] = int(cancelled)
    modes = {have.get("mode") for have in after.labels(BY_MODE)}
    ran = sorted(mode for mode in modes if mode and delta(BY_MODE, mode=mode))
    if ran:
        out["modes"] = ran
    return out


# --- The server under test ----------------------------------------------------------------------


class Target:
    """A server, the model on it that a run measures, and the fields every request to it carries."""

    def __init__(self, client: Client, entry: dict, extra: dict | None = None):
        self.client = client
        self.entry = entry
        self.model: str = entry["id"]
        self.extra = extra or {}

    @property
    def x_sparkplug(self) -> dict:
        found = self.entry.get("x_sparkplug")
        return found if isinstance(found, dict) else {}

    @property
    def server(self) -> str:
        """``sparkplug``, ``vllm``, or whatever the model says it is owned by."""
        return "sparkplug" if self.x_sparkplug else str(self.entry.get("owned_by") or "unknown")

    @property
    def is_sparkplug(self) -> bool:
        return self.server == "sparkplug"

    @property
    def max_model_len(self) -> int | None:
        return count_of(self.entry, "max_model_len")

    @property
    def max_concurrency(self) -> int | None:
        return count_of(self.x_sparkplug, "max_concurrency")

    def body(self, **fields) -> dict:
        return {"model": self.model, **fields, **self.extra}

    def metrics(self) -> Metrics | None:
        """The server's counters, if it has any."""
        try:
            reply = self.client.get("/metrics")
        except RunFailed:
            return None
        return Metrics(reply.body.decode("utf-8", "replace")) if reply.status == 200 else None

    def health(self) -> dict | None:
        """``/healthz`` of a sparkplug server."""
        try:
            reply = self.client.get("/healthz")
            found = reply.json()
        except RunFailed:
            return None
        return found if reply.status == 200 and isinstance(found, dict) else None

    def describe(self) -> dict:
        """What a report says about the server: never the key."""
        metrics = self.metrics()
        build = metrics.labels("sparkplug_build_info") if metrics else []
        return {
            "url": self.client.url,
            "model": self.model,
            "server": self.server,
            "max_model_len": self.max_model_len,
            "mtp_k": self.x_sparkplug.get("mtp_k"),
            "x_sparkplug": self.x_sparkplug or None,
            "build_info": build[0] if build else {},
        }


def connect(client: Client, model: str | None = None, extra: dict | None = None) -> Target:
    """Asks ``/v1/models`` what the server serves: ``model`` if it is listed, else the first."""
    reply = client.get("/v1/models")
    if reply.status != 200:
        raise RunFailed(f"{client.url}/v1/models: {reply.describe()}")
    # A server that says NaN of itself is odd, and can be tested all the same.
    listed = reply.json(functools.partial(read_json, parse_constant=float))
    data = listed.get("data") if isinstance(listed, dict) else None
    data = data if isinstance(data, list) else []
    entries = {e["id"]: e for e in data if isinstance(e, dict) and isinstance(e.get("id"), str)}
    if not entries:
        raise RunFailed(f"{client.url}/v1/models lists no model")
    if model is not None and model not in entries:
        raise UsageError(f"--model {model}: the server serves {', '.join(entries)}")
    return Target(client, entries[model or next(iter(entries))], extra)


# --- Prompts ------------------------------------------------------------------------------------

# The delivery export of the study of the baseline, from which its bench and Needle prompts are cut.
REGIONS = ("Lyon", "Paris", "Nantes", "Genève")
STATUSES = ("timeout", "ok", "retry", "blocked", "ok")
NOTES = ("échéance dépassée", "en cours", "à vérifier")


def delivery_row(block: int, row: int) -> str:
    k = (37 * row + 13 * block) % 101
    record = {
        "id": f"D-{block + 1}{row:03}",
        "region": REGIONS[k % 4],
        "status": STATUSES[k % 5],
        "attempts": k % 4 + 1,
        "latency_ms": 80 + k * 47,
        "amount_eur": k * 31,
        "note": NOTES[k % 3],
    }
    return json.dumps(record, ensure_ascii=False)


def delivery_rows(count: int) -> list[str]:
    """The first ``count`` rows of the export: 90 + 6 i rows of block i, for i = 0, 1, …

    The first 888 are the rows of the study's eight prompts. The study repeated those to fill 32K
    tokens; here the blocks go on, so no two rows are the same at any length.
    """
    rows: list[str] = []
    block = 0
    while len(rows) < count:
        rows += (delivery_row(block, row) for row in range(90 + 6 * block))
        block += 1
    return rows[:count]


# --- Gates and reports --------------------------------------------------------------------------

PASS, FAIL, UNJUDGED = "pass", "fail", "not judged"


@dataclass(frozen=True)
class Gate:
    """A criterion and what the run says about it, in prod-bench's form."""

    id: str
    criterion: str
    value: str
    verdict: str
    reason: str | None = None

    def line(self) -> str:
        reason = f" ({self.reason})" if self.reason else ""
        return f"- **{self.id}: {self.verdict}**: {self.value}. Criterion: {self.criterion}{reason}"


def exit_code(gates: list[Gate], strict: bool) -> int:
    """8 if a judged criterion failed; 4 if ``strict`` and one could not be judged, or there was none."""
    verdicts = {gate.verdict for gate in gates}
    if FAIL in verdicts:
        return GATE_FAILED
    if strict and (UNJUDGED in verdicts or not verdicts):
        return NOT_JUDGED
    return OK


def git_revision() -> str:
    """The harness's own commit, with ``-dirty`` if its files differ from it."""
    here = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        # Without the optional locks, a report never gets in the way of another git command.
        command = ["git", "--no-optional-locks", "-C", str(here), *args]
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", check=True, timeout=10)
        return done.stdout.strip()

    try:
        return git("rev-parse", "--short=12", "HEAD") + ("-dirty" if git("status", "--porcelain", "--", ".") else "")
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def load_1m() -> float | None:
    """The host's load average. Client and server share the host, so a busy one makes a run slower."""
    try:
        return os.getloadavg()[0]
    except OSError:
        return None


def write_all(texts: dict[Path, str]) -> None:
    """Writes files that nobody ever finds half written: each is written beside its place first, and moved there once
    all are complete. Half a surrogate pair, which a model may well write, is written as its escape sequence."""
    ready = []
    try:
        for path, text in texts.items():
            place = Path(os.path.realpath(path))
            beside = place.with_name(f".{place.name}.{os.getpid()}")
            with open(beside, "w", encoding="utf-8", errors="backslashreplace") as file:
                ready.append((beside, place))
                file.write(text)
            if place.exists():
                shutil.copymode(place, beside)
        for beside, place in ready:
            os.replace(beside, place)
    finally:
        for beside, _ in ready:
            beside.unlink(missing_ok=True)


class Report:
    """One run's result: prod-bench's JSON envelope and a Markdown page, printed and optionally saved."""

    def __init__(self, kind: str, args: argparse.Namespace):
        self.kind = kind
        self.label = args.label
        self.out_dir = Path(args.out_dir) if args.out_dir else None
        self._started = time.time()
        self._clock = time.perf_counter()
        self._load = load_1m()
        if self.out_dir is None:
            log("nothing will be saved: pass --out-dir to keep the results")
            return
        try:
            taken = [p.name for p in (self.path("json"), self.path("md"), self.path("jsonl")) if p.exists()]
            if taken and not args.overwrite:
                raise UsageError(f"{self.out_dir} already holds {', '.join(taken)}: choose another or pass --overwrite")
            self.out_dir.mkdir(parents=True, exist_ok=True)
            # A folder that takes no files is found now, and not after hours of questions.
            tempfile.TemporaryFile(dir=self.out_dir).close()
        except OSError as e:
            raise UsageError(f"--out-dir {self.out_dir}: {e.strerror}") from e

    def path(self, suffix: str) -> Path:
        return self.out_dir / f"{self.kind}.{suffix}"

    def finish(self, target: dict, config: dict, results: dict, gates: list[Gate], markdown: str) -> None:
        """Writes both files and prints the Markdown page, which is printed whatever becomes of the files."""
        envelope = {
            "tool": TOOL,
            "version": VERSION,
            "git_sha": git_revision(),
            "kind": self.kind,
            "label": self.label or "-".join(filter(None, (target.get("server"), target.get("model")))),
            "started_unix": int(self._started),
            "elapsed_s": time.perf_counter() - self._clock,
            "host": {"load_1m_before": self._load, "load_1m_after": load_1m(), "cpus": os.cpu_count()},
            "target": target,
            "config": config,
            "results": results,
            "gates": [asdict(gate) for gate in gates],
        }
        page = "\n".join([f"# {envelope['label']}: {self.kind}", "", self._about(envelope), "", markdown.strip()])
        if gates:
            page += "\n\n" + "\n".join(gate.line() for gate in gates)
        page += "\n"
        try:
            if self.out_dir is not None:
                text = json.dumps(writable(envelope), ensure_ascii=False, indent=1)
                write_all({self.path("json"): text + "\n", self.path("md"): page})
                log(f"wrote {self.path('json')} and {self.path('md')}")
        except OSError as e:
            raise RunFailed(f"the results could not be written: {e}") from e
        finally:
            say(page, end="")

    @staticmethod
    def _about(envelope: dict) -> str:
        target, host = envelope["target"], envelope["host"]
        when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(envelope["started_unix"]))
        loads = [f"{load:.1f}" for load in (host["load_1m_before"], host["load_1m_after"]) if load is not None]
        about = "saved results"
        if target.get("url"):
            about = f"{target['server']} serving `{target['model']}` at {target['url']}"
        about += f" · {when}, {envelope['elapsed_s']:.0f} s · {TOOL} {VERSION} ({envelope['git_sha']})"
        if loads:
            about += f" · host load {' → '.join(loads)} on {host['cpus']} CPUs"
        return about


def number(value, digits: int = 1) -> str | None:
    """A number as a table shows it; the table writes ``None`` as a dash."""
    return None if value is None else f"{value:,.{digits}f}"


def table(header: list[str], rows: list[list]) -> str:
    def text(cell) -> str:
        return "–" if cell is None else str(cell).replace("|", "\\|").replace("\n", " ")

    def line(cells) -> str:
        return "| " + " | ".join(map(text, cells)) + " |"

    return "\n".join([line(header), "|" + "---|" * len(header), *map(line, rows)])


# --- Command line -------------------------------------------------------------------------------


def json_object(text: str) -> dict:
    try:
        value = read_json(text)
        encode(value)  # 1e999 and half a surrogate pair can be read, but not be sent.
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"not JSON: {e}") from None
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("not a JSON object")
    return value


def positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f"{text!r} is not a positive integer")
    return value


def above_zero(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0.0
    if not 0 < value < math.inf:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number above 0")
    return value


def seconds(text: str) -> float:
    """So many seconds, as far as a socket can wait."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of seconds") from None
    if not 0 < value <= LONGEST_WAIT:
        raise argparse.ArgumentTypeError(f"{value:g} is not between 0 and {LONGEST_WAIT:,.0f} seconds")
    return value


def list_of(kind):
    """An argparse type for a comma-separated list of ``kind``."""

    def parse(text: str) -> list:
        items = [kind(item.strip()) for item in text.split(",") if item.strip()]
        if not items:
            raise argparse.ArgumentTypeError("an empty list")
        return list(dict.fromkeys(items))

    return parse


def parser(description: str) -> argparse.ArgumentParser:
    """A parser with the options every tool has. The names are prod-bench's."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--url", "--base-url", default="http://127.0.0.1:8000", help="the server (default: %(default)s)")
    p.add_argument("--model", help="a model the server lists (default: the first)")
    p.add_argument("--api-key", help="bearer token (default: $SPARKPLUG_API_KEY); never written to a report")
    p.add_argument("--label", help="this side's name in the report (default: <server>-<model>)")
    p.add_argument(
        "--request-timeout", type=seconds, default=900.0, metavar="S",
        help="seconds a request may stay silent, keep-alive comments aside (default: %(default)g)",
    )
    p.add_argument("--extra-body", type=json_object, default={}, metavar="JSON", help="fields added to every request")
    p.add_argument("--out-dir", metavar="DIR", help="where to write the JSON and Markdown reports")
    p.add_argument("--overwrite", action="store_true", help="replace an earlier run's files in --out-dir")
    p.add_argument("--gate", action="store_true", help="exit 4 if a criterion could not be judged")
    return p


def target_of(args: argparse.Namespace) -> Target:
    """The server the command line names. Fails if it does not answer."""
    if own := OWN_FIELDS & args.extra_body.keys():
        raise UsageError(f"--extra-body: {', '.join(sorted(own))} is set by the tool itself")
    client = Client(args.url, args.api_key or os.environ.get("SPARKPLUG_API_KEY"), args.request_timeout)
    target = connect(client, args.model, args.extra_body)
    log(f"{target.server} at {client.url} serves {target.model}")
    return target


def cli(main):
    """Turns what a tool's ``main`` raises into a message and an exit code."""

    @functools.wraps(main)
    def wrapped(argv: list[str] | None = None) -> int:
        if isinstance(sys.stdout, io.TextIOWrapper):
            # Where the locale's encoding has no "→" or "é", a report shows them escaped.
            sys.stdout.reconfigure(errors="backslashreplace")
        try:
            return main(argv)
        except UsageError as e:
            log(f"error: {e}")
            return USAGE
        except RunFailed as e:
            log(f"error: {e}")
            return RUN_FAILED
        except KeyboardInterrupt:
            log("interrupted")
            return 130

    return wrapped
