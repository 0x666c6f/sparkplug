"""A mock of sparkplug's HTTP server, for the tests and for dry runs without a model or a GPU.

It answers every endpoint the harness uses in the shapes of docs/API_AND_CLI.md §6, with a toy model that
knows a handful of answers (the planets, the weather, a sum, a needle) and makes up words for the rest,
always the same ones for the same request. Told to, it also knows the answers of ``suites.py``.

It can also be told to misbehave. Each name in ``FAULTS`` breaks one promise of the API, or makes the answers
worse under one condition, so that a test can show that the harness notices. ``without`` takes whole features
away, as an older server lacks them.

    python3 mock_openai.py --port 18999 --step-ms 8
    python3 mock_openai.py --port 18999 --step-ms 1 --suites --wrong 10
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import random
import re
import select
import socket
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

CHAT, COMPLETIONS, RESPONSES = "/v1/chat/completions", "/v1/completions", "/v1/responses"

FAULTS = frozenset("""
    content_type model_listed_twice model_page_differs model_unchecked
    null_finish usage_sum ignores_budget budget_says_stop ignores_max_completion_tokens parts_differ
    developer_dropped conversation_forgotten stop_included stop_streamed seed_ignored temperature_ignored
    logprobs_short logprobs_unsorted
    no_done event_after_done chunk_ids stream_head no_role finish_twice no_finish usage_unasked usage_missing
    usage_with_choices stream_differs
    tool_name_wrong tool_index_missing tool_id_repeated arguments_object arguments_broken tools_despite_none
    call_not_made two_calls tool_finish_stop tool_result_ignored choice_unchecked
    format_ignored format_extra_key format_unchecked format_text_differs
    n_ignored n_index_zero n_prompt_counted_each n_same n_unchecked
    prediction_echoed prediction_param
    completion_default_long completion_order echo_ignored tokens_miscounted columns_uneven
    response_sequence response_event_name response_done_marker response_text_differs response_says_completed
    response_pieces_differ response_no_text previous_ignored instructions_dropped input_unchecked response_call_missing
    response_format_ignored
    tokenize_count detokenize_lossy detokenize_unchecked chat_count
    error_plain error_200 error_param error_stream_200 key_unchecked no_allow context_unchecked json_unchecked
    messages_unchecked path_unchecked
    cut_streams leaks_slots abort_breaks_others abort_breaks_later abort_changes_text needle_missed
    drafts_hurt batch_hurts cache_hurts constraint_hurts drafts_reword batch_rewords cache_rewords
    k_ignored bypass_ignored strict_ignored silent
""".split())

FEATURES = frozenset("model_page n format prediction completions responses tokenize error_bodies".split())
MAIN_LACKS = FEATURES
"""What the server did not have at eb5799b. It has ``format`` since adef490, and the others since Wave 6."""

KEPT_ALIVE_S = 10.0
"""How long the mock keeps a stream alive that gets no slot. sparkplug has no such limit; here it makes a client that
would wait for ever fail its test instead of hanging it."""


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, param: str | None = None, headers: dict | None = None):
        super().__init__(message)
        self.status = status
        self.headers = headers or {}
        kind = {401: "authentication_error", 429: "rate_limit_error"}.get(status, "invalid_request_error")
        self.body = {"error": {"message": message, "type": kind, "param": param, "code": code}}


def invalid(param: str, message: str) -> ApiError:
    return ApiError(400, "invalid_value", message, param)


class Gone(Exception):
    """The client hung up."""


# --- The toy model ------------------------------------------------------------------------------

WORDS = """delivery shipment region delay cost client dispute refund carrier route parcel depot audit ledger report
    invoice threshold incident retry timeout queue manifest schedule warehouse customs tariff margin quarter""".split()
CITIES = ("Paris", "Tokyo", "Lyon")


def pieces(text: str) -> list[str]:
    """The tokens of a text. Joined, they are the text again."""
    return re.findall(r" ?\w+|\s|[^\w\s]", text)


def text_of(content) -> str:
    """A message's content as text, whether it came as a string or in parts."""
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content)
    return content or ""


@dataclass
class Request:
    """What every generating endpoint boils down to."""

    messages: list[dict]
    prompt: str
    """The whole prompt as rendered."""
    budget: int
    temperature: float = 0.0
    seed: int | None = None
    n: int = 1
    stops: list[str] = field(default_factory=list)
    tools: list[dict] = field(default_factory=list)
    tool_choice: object = "auto"
    parallel: bool = True
    form: dict | None = None
    reasons: bool = True
    k: int = 2
    """How many tokens are drafted in each step."""
    cache: str = "use_and_store"
    prompt_ids: list[int] = field(default_factory=list)
    """The tokens already counted when checking the length of a chat prompt."""
    cached: int = 0
    """How many tokens of the prompt were found in the prefix cache."""

    @property
    def strict(self) -> bool:
        return any(tool.get("strict") for tool in self.tools)

    @property
    def question(self) -> tuple:
        """What tells one of the suites' questions from the others."""
        last = text_of(self.messages[-1].get("content")) if self.messages else ""
        return last, *(tool["name"] for tool in self.tools)


@dataclass
class Choice:
    """A finished answer: one ``(kind, call, piece)`` for each token."""

    tokens: list[tuple[str, int, str]]
    names: list[str]
    finish: str

    def text(self, kind: str, call: int = 0) -> str:
        return "".join(piece for k, c, piece in self.tokens if (k, c) == (kind, call))

    @property
    def calls(self) -> int:
        """How many calls were begun before the budget ran out."""
        return sum(kind == "call" for kind, _, _ in self.tokens)


def made_up(request: Request, index: int) -> str:
    """Words without meaning, the same for the same request; sampled ones depend on the seed and the choice."""
    salt = f"{request.seed}/{index}" if request.temperature else ""
    chance = random.Random(hashlib.sha256(f"{request.prompt}\0{salt}".encode()).digest())
    return " ".join(chance.choice(WORDS) for _ in range(400)) + "."


def says(request: Request, index: int) -> str:
    """The toy model's answer in words."""
    last = request.messages[-1] if request.messages else {"role": "user"}
    question = text_of(last.get("content")) if request.messages else request.prompt
    if last["role"] == "tool":
        return f"The tool says: {question}"
    if needle := re.search(r"identifier for project Willow is (\w+)\.", question):
        return needle[1]
    if total := re.search(r"(\d+) and (\d+) more", question):
        return f"{total[1]} + {total[2]} makes the total.\n#### {int(total[1]) + int(total[2])}"
    if question.startswith("Name the planets"):
        return "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune"
    if question.startswith("Count from 1"):
        return " ".join(map(str, range(1, 101)))
    if question == "What is my name?":
        names = re.findall(r"My name is (\w+)", request.prompt)
        return names[-1] if names else "I do not know."
    if question == "Say hello.":
        return "Hello."
    return made_up(request, index)


def fill(schema: dict, text: str):
    """A value for a JSON schema, with what the text offers."""
    kind = schema.get("type")
    kind = kind[0] if isinstance(kind, list) else kind
    if "enum" in schema:
        return schema["enum"][0]
    if kind == "object":
        return {name: fill(inner, text) for name, inner in schema.get("properties", {}).items()}
    if kind in ("integer", "number"):
        return int((re.findall(r"\d+", text) or ["7"])[0])
    if kind in ("array", "boolean"):
        return [fill(schema["items"], text)] if kind == "array" else True
    return next((word for word in (*CITIES, "Ada") if word in text), "Europe/Paris")


def luck(question: tuple) -> int:
    """A number below 100 that depends on the question alone."""
    return int(hashlib.sha256(json.dumps(question).encode()).hexdigest()[:8], 16) % 100


def misread(value, schema: dict):
    """The value with one text in it wrong. It still conforms to the schema."""
    if schema["type"] == "string" and "enum" not in schema:
        return "misread"
    for name, inner in schema.get("properties", {}).items():
        if value[name] is not None and (wrong := misread(value[name], inner)) != value[name]:
            return {**value, name: wrong}
    return value


def steps(tokens: list, k: int = 2) -> list[list]:
    """The tokens each decode step commits: one, and with drafted tokens up to ``k`` more."""
    out, at = [], 0
    for size in itertools.cycle(range(1, k + 2)):
        if at >= len(tokens):
            return out
        out.append(tokens[at:at + size])
        at += size


# --- The server ---------------------------------------------------------------------------------


class MockServer(ThreadingHTTPServer):
    """Runs in a thread of the test's own process: ``with MockServer() as server: … server.url``."""

    daemon_threads = False
    request_queue_size = 128

    def __init__(
        self, port: int = 0, *, model: str = "mock", api_key: str | None = None, max_concurrency: int = 8,
        max_model_len: int = 131072, step_s: float = 0.0, prefill_s: float = 0.0, owner: str = "sparkplug",
        faults=(), without=(), answers: dict[str, str] | None = None, gather: int = 0, refuse: int = 0,
        arch: str = "mock", recipe: str = "mock", mtp_k: int | str = 2, git_sha: str = "mock", items=(), wrong: int = 0,
    ):
        assert FAULTS.issuperset(faults) and FEATURES.issuperset(without), (faults, without)
        super().__init__(("127.0.0.1", port), Handler)
        self.model, self.api_key, self.owner = model, api_key, owner
        self.max_concurrency, self.max_model_len = max_concurrency, max_model_len
        self.step_s, self.prefill_s = step_s, prefill_s
        self.gather = gather
        """No request starts before this many have been active at once, so that a test need not race for it."""
        self.refuse = refuse
        """How many requests still get a 429."""
        self.faults, self.without = frozenset(faults), frozenset(without)
        self.answers = answers or {}
        """Answers for questions the toy model does not know, by a part of the question."""
        self.arch, self.recipe, self.mtp_k, self.git_sha = arch, recipe, mtp_k, git_sha
        self.items = {(item.messages[-1]["content"], *(tool["name"] for tool in item.tools)): item for item in items}
        """Questions of ``suites.py`` whose answers the toy model knows."""
        self.wrong = wrong
        """How many of those it gets wrong all the same, in percent."""
        self.kv_pool_pages = 0
        """The pages of the KV pool that the requests share; 0 without one. Whoever tests a full one counts
        ``pool_ended`` too."""
        self.histories: list[list[int]] = []
        """The prompts whose state is kept, the one used last at the end. Only a server with ``items`` keeps any."""
        self.lock = threading.RLock()
        self.turn = threading.Condition(self.lock)
        self.active = self.queued = 0
        self.peak = 0
        self.counters: Counter = Counter()
        self.seen: list[dict] = []
        """Every JSON body that was POSTed."""
        self.crashes: list[BaseException] = []
        self.serial = itertools.count(1)
        self.words = ["<unk>", "<s>", "</s>"]
        self.ids = {word: i for i, word in enumerate(self.words)}

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def __enter__(self) -> "MockServer":
        self.thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01})
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join()
        if self.crashes:
            raise AssertionError("the mock itself failed") from self.crashes[0]

    def handle_error(self, _request, _address) -> None:
        error = sys.exc_info()[1]
        if not isinstance(error, (ConnectionError, Gone)):
            self.crashes.append(error)

    def has(self, feature: str) -> bool:
        return feature not in self.without

    # The engine.

    def tokenize(self, text: str) -> list[int]:
        with self.lock:
            out = []
            for piece in pieces(text):
                if piece not in self.ids:
                    self.ids[piece] = len(self.words)
                    self.words.append(piece)
                out.append(self.ids[piece])
            return out

    @contextlib.contextmanager
    def slot(self, gone):
        """One of the ``max_concurrency`` lanes, after a wait in the queue if they are all taken."""
        with self.turn:
            if self.refuse:
                self.refuse -= 1
                self.counters["rejected"] += 1
                raise ApiError(429, "queue_full", "the queue is full", headers={"Retry-After": "0.01"})
            self.queued += 1
            try:
                while self.active >= self.max_concurrency:
                    self.turn.wait(0.02)
                    if gone():
                        self.counters["cancelled"] += 1
                        raise Gone
            finally:
                self.queued -= 1
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.turn.notify_all()
            self.turn.wait_for(lambda: self.peak >= self.gather, timeout=10)
        leaks = False
        try:
            yield
        except (Gone, ConnectionError):
            leaks = "leaks_slots" in self.faults
            with self.lock:
                self.counters["cancelled"] += 1
            raise Gone from None
        finally:
            if not leaks:
                with self.turn:
                    self.active -= 1
                    self.turn.notify()

    def count_step(self, committed: int, k: int) -> None:
        with self.lock:
            self.counters["steps"] += 1
            self.counters["lanes"] += self.active
            self.counters["drafted"] += k
            self.counters["accepted"] += committed - 1

    def look_up(self, request: Request) -> int:
        """Finds the prompt in the prefix cache and stores it there. It can be resumed where sparkplug keeps a state:
        before its last token, at the last multiple of 64, and at every multiple of 4,096 (docs/ARCHITECTURE.md §8.2).
        """
        if not self.items or (request.cache == "bypass" and "bypass_ignored" not in self.faults):
            return 0
        prompt, found = request.prompt_ids, 0
        with self.lock:
            for history in self.histories:
                kept = {len(history) - 1, len(history) // 64 * 64, *range(4096, len(history), 4096)}
                for at in sorted((at for at in kept if found < at < len(prompt)), reverse=True):
                    if prompt[:at] == history[:at]:
                        found = at
                        break
            if request.cache != "use_only":
                kept = [history for history in self.histories if history != prompt]
                self.histories = [*kept, prompt][-self.max_concurrency:]
        return found

    def has_company(self) -> bool:
        """Whether another request is running. One that is only just coming in is waited for."""
        with self.turn:
            return self.turn.wait_for(lambda: self.active > 1, timeout=0.05)

    def suffers(self, request: Request, hurt: str) -> bool:
        """Whether a fault of the ``…_hurt`` or ``…_reword`` kind applies to a request, and this is one of the
        questions it strikes."""
        if luck(request.question) < 70:
            return False
        here = {
            "drafts": lambda: request.k > 0, "batch": self.has_company, "cache": lambda: request.cached > 0,
            "constraint": lambda: bool(request.form or request.strict),
        }
        found = (fault.partition("_") for fault in self.faults)
        return any(name in here and what.startswith(hurt) and here[name]() for name, _, what in found)

    def recall(self, item, request: Request) -> tuple[str, list[tuple[str, str]]]:
        """The answer to a question of ``suites.py``: the right one, or now and then a wrong one."""
        solution = item.solution()
        content, calls = solution["content"] or "", [(call["name"], call["arguments"]) for call in solution["calls"]]
        if luck(request.question) >= self.wrong and not self.suffers(request, "hurt"):
            return content, calls
        if item.schema:
            return json.dumps(misread(item.expected, item.schema)), []
        if item.tools and not calls:
            return "", [(item.tools[0]["name"], json.dumps(fill(item.tools[0]["parameters"], "")))]
        return "I do not know.", []

    def choose(self, request: Request, index: int) -> Choice:
        """The answer to a request, cut where a stop string or the budget ends it."""
        reasoning = "Let me think about that. " if request.reasons else ""
        if self.suffers(request, "reword"):
            reasoning = "Hm. " + reasoning
        content, calls = "", []
        if item := self.items.get(request.question):
            content, calls = self.recall(item, request)
        elif request.form:
            schema = request.form.get("json_schema", {}).get("schema", {"type": "object", "properties": {}})
            value = fill(schema, request.prompt)
            if "format_extra_key" in self.faults:
                value["extra"] = 1
            content = json.dumps(value)
        else:
            calls = self.calls(request)
            if not calls:
                content = next((a for q, a in self.answers.items() if q in request.prompt), None)
                content = says(request, index) if content is None else content
        if "needle_missed" in self.faults and re.fullmatch(r"[0-9a-f]{12}", content):
            content = f"It is {content}."
        if "silent" in self.faults:
            content = ""
        finish = "tool_calls" if calls and "tool_finish_stop" not in self.faults else "stop"
        at = min((content.index(stop) for stop in request.stops if stop in content), default=None)
        if at is not None and "stop_included" not in self.faults:
            content = content[:at]
        tokens = [("reasoning", 0, piece) for piece in pieces(reasoning)]
        tokens += [("content", 0, piece) for piece in pieces(content)]
        for number, (name, arguments) in enumerate(calls):
            tokens += [("call", number, name), *(("arguments", number, piece) for piece in pieces(arguments))]
        if len(tokens) >= request.budget and "ignores_budget" not in self.faults:
            tokens = tokens[:request.budget]
            # Of a reply that is held to its tools, `tool_calls` says that every call is there.
            if request.strict or not any(kind == "call" for kind, _, _ in tokens):
                finish = "stop" if "budget_says_stop" in self.faults else "length"
        return Choice(tokens, [name for name, _ in calls], finish)

    def calls(self, request: Request) -> list[tuple[str, str]]:
        """The calls the toy model makes: the ones it is made to, or one for each city whose weather is asked."""
        choice = request.tool_choice
        if not request.tools or (choice == "none" and "tools_despite_none" not in self.faults):
            return []
        if request.messages[-1]["role"] == "tool" or "call_not_made" in self.faults:
            return []
        functions = {tool["name"]: tool.get("parameters") or {} for tool in request.tools}
        question = text_of(request.messages[-1].get("content"))
        if asked := re.fullmatch(r"Call `(\w+)` with the colour (\w+)\.", question):
            held = request.strict and "strict_ignored" not in self.faults
            allowed = functions[asked[1]]["properties"]["colour"]["enum"]
            return [(asked[1], json.dumps({"colour": allowed[0] if held else asked[2]}))]
        if isinstance(choice, dict):
            cities, name = [question], choice["name"]
        else:
            cities, name = [city for city in CITIES if city in question], next(iter(functions))
            if choice == "required":
                cities = cities or [question]
            if not request.parallel and "two_calls" not in self.faults:
                cities = cities[:1]
        found = [(name, json.dumps(fill(functions[name], city))) for city in cities]
        if "tool_name_wrong" in self.faults:
            found = [("get_lost", arguments) for _, arguments in found]
        if "arguments_broken" in self.faults:
            found = [(name, arguments[:-1]) for name, arguments in found]
        return found

    def metrics(self) -> str:
        with self.lock:
            c, active, queued = Counter(self.counters), self.active, self.queued
        outcomes = ("stop", "length", "tool_calls", "cancelled", "rejected", "failed")
        lines = [
            "# TYPE sparkplug_build_info gauge",
            f'sparkplug_build_info{{version="0.0.0",git_sha="{self.git_sha}",arch="{self.arch}",'
            f'recipe="{self.recipe}"}} 1',
            f"sparkplug_active_requests {active}",
            f"sparkplug_queue_depth {queued}",
            *(f'sparkplug_requests_total{{outcome="{o}"}} {c[o]}' for o in outcomes),
            f"sparkplug_batch_size_sum {c['lanes']}",
            f"sparkplug_batch_size_count {c['steps']}",
            f'sparkplug_mtp_drafted_total{{position="1"}} {c["drafted"]}',
            f'sparkplug_mtp_accepted_total{{position="1"}} {c["accepted"]}',
            f'sparkplug_requests_by_mode_total{{mode="speculative"}} {c["finished"]}',
            f'sparkplug_requests_by_mode_total{{mode="lossless_k0"}} {c["finished_k0"]}',
            'sparkplug_requests_by_mode_total{mode="lossy"} 0',
            f"sparkplug_kv_pool_pages {self.kv_pool_pages}",
            f"sparkplug_kv_pool_ended_total {c['pool_ended']}",
        ]
        return "\n".join(lines) + "\n"


# --- HTTP ---------------------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    server: MockServer

    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        self.dispatch("GET")

    def do_POST(self) -> None:
        self.dispatch("POST")

    def bad(self, fault: str) -> bool:
        return fault in self.server.faults

    def dispatch(self, method: str) -> None:
        self.begun = None  # When the reply began as an event stream.
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        path = unquote(urlsplit(self.path).path)
        try:
            key = self.server.api_key
            if key and self.headers.get("Authorization") != f"Bearer {key}" and not self.bad("key_unchecked"):
                raise ApiError(401, "invalid_api_key", "missing or invalid bearer token")
            self.route(method, path, raw)
        except ApiError as e:
            self.send_problem(e)

    def route(self, method: str, path: str, raw: bytes) -> None:
        server = self.server
        pages = {"/healthz": self.health, "/metrics": self.metrics, "/v1/models": self.models}
        actions = {CHAT: self.chat}
        if server.has("completions"):
            actions[COMPLETIONS] = self.completions
        if server.has("responses"):
            actions[RESPONSES] = self.respond
        if server.has("tokenize"):
            actions.update({"/tokenize": self.tokenize, "/detokenize": self.detokenize})
        if path.startswith("/v1/models/") and server.has("model_page"):
            pages[path] = lambda: self.model_page(path.removeprefix("/v1/models/"))
        wanted = "GET" if path in pages else "POST"
        if path not in pages and path not in actions:
            if self.bad("path_unchecked"):
                return self.send_json({"ok": True})
            raise ApiError(404, "not_found", "unknown path")
        if method != wanted:
            allow = {} if self.bad("no_allow") else {"Allow": wanted}
            if not server.has("error_bodies"):
                return self.send_body(405, b"", "text/plain", allow)
            raise ApiError(405, "method_not_supported", f"Not allowed to {method} on {path}", headers=allow)
        if path in pages:
            return pages[path]()
        try:
            body = json.loads(raw)
        except ValueError as e:
            if not self.bad("json_unchecked"):
                raise ApiError(400, "invalid_json", f"body is not JSON: {e}") from None
            body = {"model": server.model, "messages": [{"role": "user", "content": "?"}]}
        with server.lock:
            server.seen.append(body)
        actions[path](body)

    # Replies.

    def send_body(self, status: int, body: bytes, kind: str, headers: dict | None = None) -> None:
        self.send_response(status)
        for name, value in {"Content-Type": kind, "Content-Length": str(len(body)), **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, body, status: int = 200, headers: dict | None = None) -> None:
        kind = "text/plain" if self.bad("content_type") else "application/json"
        self.send_body(status, json.dumps(body, ensure_ascii=False).encode(), kind, headers)

    def send_problem(self, e: ApiError) -> None:
        if self.bad("error_plain"):
            return self.send_body(e.status, str(e).encode(), "text/plain", e.headers)
        if self.bad("error_param"):
            e.body["error"]["param"] = None
        self.send_json(e.body, 200 if self.bad("error_200") else e.status, e.headers)

    def begin_events(self) -> None:
        if self.begun is not None:
            return  # It began in the queue.
        self.begun = time.perf_counter()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        self.write_chunk(b": ready\n\n")

    def write_chunk(self, data: bytes) -> None:
        if self.gone():
            raise Gone
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")

    def event(self, data, name: str | None = None) -> None:
        text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        self.write_chunk((f"event: {name}\n" if name else "").encode() + f"data: {text}\n\n".encode())

    def end_events(self) -> None:
        self.wfile.write(b"0\r\n\r\n")

    def gone(self) -> bool:
        """Whether the client hung up. It sends nothing after its request, so a readable socket is a closed one."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and not self.connection.recv(1, socket.MSG_PEEK)
        except (OSError, ValueError):
            return True

    def waits(self) -> bool:
        """``gone`` for a stream in the queue. As on sparkplug, it begins before it has a slot, and comments keep it
        alive until then (docs/API_AND_CLI.md §6.3)."""
        try:
            self.begin_events()
            self.write_chunk(b": keep-alive\n\n")
        except (Gone, OSError):
            return True
        return time.perf_counter() - self.begun > KEPT_ALIVE_S

    def slot(self, body: dict):
        """A lane of the engine for a request."""
        return self.server.slot(self.waits if body.get("stream") else self.gone)

    # Pages.

    def health(self) -> None:
        s = self.server
        with s.lock:
            self.send_json({
                "status": "ready", "state": "Ready", "active": s.active, "queue_depth": s.queued,
                "max_concurrency": s.max_concurrency, "uptime_s": 1.0,
            })

    def metrics(self) -> None:
        self.send_body(200, self.server.metrics().encode(), "text/plain; version=0.0.4")

    def entry(self) -> dict:
        s = self.server
        entry = {
            "id": s.model, "object": "model", "created": int(time.time()), "owned_by": s.owner,
            "max_model_len": s.max_model_len,
        }
        if s.owner == "sparkplug":
            entry["x_sparkplug"] = {
                "arch": s.arch, "recipe": s.recipe, "mtp_k": s.mtp_k, "max_concurrency": s.max_concurrency,
            }
        return entry

    def models(self) -> None:
        listed = [self.entry()] * (2 if self.bad("model_listed_twice") else 1)
        self.send_json({"object": "list", "data": listed})

    def model_page(self, name: str) -> None:
        self.know(name)
        entry = self.entry()
        if self.bad("model_page_differs"):
            entry["max_model_len"] = 1
        self.send_json(entry)

    def know(self, name) -> None:
        if name is None:
            raise invalid("model", "`model` is required")
        if name != self.server.model and not self.bad("model_unchecked"):
            raise ApiError(404, "model_not_found", f"model \"{name}\" is not served", "model")

    # Reading requests.

    def number(self, body: dict, name: str, low: float, high: float, default=None, whole: bool = True):
        value = body.get(name)
        if value is None:
            return default
        if type(value) not in ((int,) if whole else (int, float)) or not low <= value <= high:
            raise invalid(name, f"`{name}` must be {'an integer' if whole else 'a number'} in [{low}, {high}]")
        return value

    def fit(self, count: int, param: str) -> None:
        limit = self.server.max_model_len
        if count >= limit and not self.bad("context_unchecked"):  # One token of an answer has to fit too.
            message = f"prompt is {count} tokens; the context limit is {limit}"
            raise ApiError(400, "context_length_exceeded", message, param)

    def render(self, messages: list[dict], tools: list[dict]) -> str:
        out = ["<s>", *(json.dumps(tool) for tool in tools)]
        for message in messages:
            role = message["role"]
            if role == "developer":
                if self.bad("developer_dropped"):
                    continue
                role = "system"
            said = text_of(message.get("content"))
            if isinstance(message.get("content"), list) and self.bad("parts_differ"):
                said = f"[parts] {said}"
            calls = "".join(json.dumps(call["function"]) for call in message.get("tool_calls") or [])
            out.append(f"[{role}]{said}{calls}")
        return "".join(out)

    def read_chat(self, body: dict, param: str = "messages") -> Request:
        self.know(body.get("model"))
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            if not self.bad("messages_unchecked"):
                raise invalid(param, f"`{param}` is required and must not be empty")
            messages = [{"role": "user", "content": "?"}]
        if self.bad("conversation_forgotten"):
            messages = messages[-1:]
        if self.bad("tool_result_ignored") and messages[-1]["role"] == "tool":
            messages = [{"role": "user", "content": "?"}]
        if self.bad("format_text_differs") and body.get("response_format"):
            messages = [{"role": "system", "content": "Answer in text."}, {"role": "user", "content": "?"}]
        budget = self.number(body, "max_tokens", 1, 10**9, 4096)
        if not self.bad("ignores_max_completion_tokens"):
            budget = self.number(body, "max_completion_tokens", 1, 10**9, budget)
        stops = body.get("stop") or []
        tools = [tool["function"] for tool in body.get("tools") or []]
        prompt = self.render(messages, tools)
        prompt_ids = self.server.tokenize(prompt)
        self.fit(len(prompt_ids), param)
        # As sparkplug does: an answer gets what the context has left, and nobody is told that it is less.
        budget = min(budget, max(1, self.server.max_model_len - len(prompt_ids)))
        temperature = self.number(body, "temperature", 0, 2, 0.0, whole=False)
        return Request(
            messages=messages,
            prompt=prompt,
            prompt_ids=prompt_ids,
            budget=budget,
            temperature=0.0 if self.bad("temperature_ignored") else temperature,
            seed=next(self.server.serial) if self.bad("seed_ignored") else body.get("seed"),
            n=self.read_n(body),
            stops=[stops] if isinstance(stops, str) else stops,
            tools=tools,
            tool_choice=self.read_choice(body, tools),
            parallel=body.get("parallel_tool_calls") is not False,
            form=self.read_form(body.get("response_format"), "response_format"),
            reasons=body.get("reasoning_effort") != "none",
            k=self.read_k(body),
            cache=body.get("x_cache") or "use_and_store",
        )

    def read_k(self, body: dict) -> int:
        own = 2 if self.server.mtp_k == "auto" else self.server.mtp_k
        asked = self.number(body, "x_mtp_k", 0, 2, own)
        return own if self.bad("k_ignored") else asked

    def read_n(self, body: dict) -> int:
        if not self.server.has("n"):
            if body.get("n") not in (None, 1):
                raise ApiError(400, "n_not_supported", "only n = 1 is supported", "n")
            return 1
        n = self.number(body, "n", 0 if self.bad("n_unchecked") else 1, 128, 1)
        return 1 if self.bad("n_ignored") else max(n, 1)

    def read_choice(self, body: dict, tools: list[dict]):
        choice = body.get("tool_choice", "auto")
        if not isinstance(choice, dict):
            return choice
        function = choice.get("function", choice)
        if function["name"] not in [tool["name"] for tool in tools]:
            if self.bad("choice_unchecked"):
                return "auto"
            raise invalid("tool_choice", f"`tool_choice` names the function \"{function['name']}\", not in `tools`")
        return function

    def read_form(self, form, param: str) -> dict | None:
        if form is None or form == {"type": "text"}:
            return None
        if not isinstance(form, dict) or form.get("type") not in ("json_object", "json_schema"):
            if self.bad("format_unchecked"):
                return None
            raise invalid(param, f"`{param}` must be an object with a `type`")
        if not self.server.has("format"):
            raise ApiError(400, "unsupported_parameter", f"{param} type \"{form['type']}\" is not supported", param)
        ignored = self.bad("format_ignored") or (param == "text.format" and self.bad("response_format_ignored"))
        return None if ignored else form

    # Generating.

    def run_step(self, group: list, k: int = 2) -> None:
        if self.server.step_s:
            time.sleep(self.server.step_s)
        self.server.count_step(len(group), k)

    def count_finished(self, choices: list[Choice], k: int = 2) -> None:
        with self.server.lock:
            for choice in choices:
                self.server.counters[choice.finish] += 1
                self.server.counters["finished" if k else "finished_k0"] += 1

    def usage(self, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> dict:
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens + self.bad("usage_sum"),
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": 0},
        }

    def new_id(self, prefix: str) -> str:
        return f"{prefix}{next(self.server.serial):012}"

    def token(self, piece: str, best: int) -> dict:
        def one(text: str, logprob: float) -> dict:
            return {"token": text, "logprob": logprob, "bytes": list(text.encode())}

        others = [one(word, -1.0 - i) for i, word in enumerate(WORDS)]
        tops = [one(piece, -0.25), *others][:best]
        return {**one(piece, -0.25), "top_logprobs": tops[::-1] if self.bad("logprobs_unsorted") else tops}

    def message(self, choice: Choice) -> dict:
        message = {"role": "assistant", "content": choice.text("content")}
        if reasoning := choice.text("reasoning"):
            message["reasoning"] = reasoning
        if choice.calls:
            message["content"] = message["content"] or None
            message["tool_calls"] = []
            for number, name in enumerate(choice.names[:choice.calls]):
                arguments = choice.text("arguments", number)
                message["tool_calls"].append({
                    "id": self.new_id("call"), "type": "function",
                    "function": {"name": name, "arguments": {} if self.bad("arguments_object") else arguments},
                })
        return message

    def chat(self, body: dict) -> None:
        try:
            request = self.read_chat(body)
            predicted = self.read_prediction(body)
        except ApiError as e:
            if body.get("stream") and self.bad("error_stream_200"):
                self.begin_events()
                self.event(e.body)
                return self.end_events()
            raise
        server = self.server
        with self.slot(body):
            if server.prefill_s:
                time.sleep(server.prefill_s)
            request.cached = server.look_up(request)
            choices = [server.choose(request, 0 if self.bad("n_same") else index) for index in range(request.n)]
            if predicted is not None and self.bad("prediction_echoed"):
                choices[0].tokens = [("content", 0, piece) for piece in pieces(predicted)]
            head = {"id": self.new_id("chatcmpl-"), "created": int(time.time()), "model": body["model"]}
            times = request.n if self.bad("n_prompt_counted_each") else 1
            usage = self.usage(
                len(request.prompt_ids) * times, sum(len(choice.tokens) for choice in choices),
                request.cached,
            )
            best = (body.get("top_logprobs") or 0) if body.get("logprobs") else None
            if body.get("stream"):
                self.stream_chat(body, head, choices, usage, best, request)
            else:
                for choice in choices:
                    for group in steps(choice.tokens, request.k):
                        self.run_step(group, request.k)
                self.send_json({
                    **head, "object": "chat.completion", "system_fingerprint": "spk-mock", "usage": usage,
                    "choices": [{
                        "index": 0 if self.bad("n_index_zero") else index,
                        "message": self.message(choice),
                        "logprobs": None if best is None else {"content": self.logprobs(choice, best)},
                        "finish_reason": None if self.bad("null_finish") else choice.finish,
                    } for index, choice in enumerate(choices)],
                })
        self.count_finished(choices, request.k)

    def logprobs(self, choice: Choice, best: int) -> list[dict]:
        entries = [self.token(piece, best) for kind, _, piece in choice.tokens if kind == "content"]
        return entries[1:] if self.bad("logprobs_short") else entries

    def read_prediction(self, body: dict) -> str | None:
        prediction = body.get("prediction")
        if prediction is None or not self.server.has("prediction"):
            return None
        if prediction.get("type") != "content":
            param = "prediction" if self.bad("prediction_param") else "prediction.type"
            raise invalid(param, "`prediction.type` must be \"content\"")
        return text_of(prediction.get("content"))

    def stream_chat(self, body: dict, head: dict, choices: list[Choice], usage: dict, best, request: Request) -> None:
        server = self.server
        cancelled = server.counters["cancelled"]

        def chunk(index: int, delta: dict, finish: str | None = None, logprobs=None, **more) -> None:
            if self.bad("chunk_ids"):
                head["id"] = self.new_id("chatcmpl-")
            choice = {"index": index, "delta": delta, "finish_reason": finish}
            if logprobs is not None:
                choice["logprobs"] = {"content": logprobs}
            self.event({**head, "object": "chat.completion.chunk", "choices": [choice], **more})

        if self.bad("stream_head"):
            head["created"] = 0
        asked = (body.get("stream_options") or {}).get("include_usage")
        self.begin_events()
        for index, choice in enumerate(choices):
            role = {} if self.bad("no_role") else {"role": "assistant"}
            chunk(index, {**role, "content": ""})
            groups = steps(choice.tokens, request.k)
            for number, group in enumerate(groups):
                self.run_step(group, request.k)
                cut = self.bad("cut_streams") or (self.bad("abort_breaks_later") and cancelled)
                left = self.bad("abort_breaks_others") and server.counters["cancelled"] > cancelled
                if left or (cut and number == len(groups) // 2):
                    with contextlib.suppress(OSError):  # The client may have hung up in the meantime.
                        self.connection.shutdown(socket.SHUT_RDWR)
                    return
                for (kind, call), tokens in itertools.groupby(group, key=lambda token: token[:2]):
                    words = [piece for _, _, piece in tokens]
                    shown = best is not None and kind == "content"
                    entries = [self.token(word, best) for word in words] if shown else None
                    chunk(index, self.delta(kind, call, "".join(words), choice), logprobs=entries)
            if self.bad("stop_streamed") and request.stops and choice.finish == "stop":
                chunk(index, {"content": request.stops[0]})
            if self.bad("stream_differs") or (self.bad("abort_changes_text") and server.counters["cancelled"]):
                chunk(index, {"content": " etc."})
            finish = None if self.bad("no_finish") else choice.finish
            with_usage = {"usage": usage} if asked and self.bad("usage_with_choices") else {}
            for _ in range(2 if self.bad("finish_twice") else 1):
                chunk(index, {}, finish, **with_usage)
        missing = self.bad("usage_missing") or self.bad("usage_with_choices")
        if (asked and not missing) or self.bad("usage_unasked"):
            self.event({**head, "object": "chat.completion.chunk", "choices": [], "usage": usage})
        if not self.bad("no_done"):
            self.event("[DONE]")
        if self.bad("event_after_done"):
            self.event({**head, "object": "chat.completion.chunk", "choices": []})
        self.end_events()

    def delta(self, kind: str, call: int, text: str, choice: Choice) -> dict:
        if kind in ("content", "reasoning"):
            return {kind: text}
        if kind == "call":
            function = {"name": choice.names[call], "arguments": {} if self.bad("arguments_object") else ""}
            delta = {"index": call, "id": self.new_id("call"), "type": "function", "function": function}
        else:
            delta = {"index": call, "function": {"arguments": text}}
            if self.bad("tool_id_repeated"):
                delta["id"] = "call-again"
        if self.bad("tool_index_missing"):
            del delta["index"]
        return {"tool_calls": [delta]}

    # Text completions.

    def completions(self, body: dict) -> None:
        self.know(body.get("model"))
        prompt = body.get("prompt")
        if prompt is None:
            raise invalid("prompt", "`prompt` is required")
        listed = isinstance(prompt, list) and prompt and not isinstance(prompt[0], int)
        texts = [self.as_text(one) for one in (prompt if listed else [prompt])]
        budget = self.number(body, "max_tokens", 1, 10**9, 64 if self.bad("completion_default_long") else 16)
        temperature = self.number(body, "temperature", 0, 2, 0.0, whole=False)
        n = self.number(body, "n", 1, 128, 1)
        counts = [len(self.server.tokenize(text)) + 1 for text in texts]
        for count in counts:
            self.fit(count, "prompt")
        order = [(text, index) for text in texts for index in range(n)]
        if self.bad("completion_order"):
            order.sort(key=lambda one: one[1])
        with self.slot(body):
            choices = []
            for text, index in order:
                request = Request([], text, budget, temperature, body.get("seed"), reasons=False)
                choices.append((text, self.server.choose(request, index)))
            prompt_tokens = sum(counts) - self.bad("tokens_miscounted")
            usage = self.usage(prompt_tokens, sum(len(choice.tokens) for _, choice in choices))
            head = {
                "id": self.new_id("cmpl-"), "object": "text_completion", "created": int(time.time()),
                "model": body["model"],
            }
            if body.get("stream"):
                self.stream_completions(body, head, choices, usage)
            else:
                echo = body.get("echo") and not self.bad("echo_ignored")
                self.send_json({**head, "usage": usage, "choices": [{
                    "index": index,
                    "text": (text if echo else "") + choice.text("content"),
                    "logprobs": None if body.get("logprobs") is None else self.columns(choice, body["logprobs"]),
                    "finish_reason": choice.finish,
                } for index, (text, choice) in enumerate(choices)]})
        self.count_finished([choice for _, choice in choices])

    def as_text(self, prompt) -> str:
        if isinstance(prompt, str):
            return prompt
        return "".join(self.server.words[token] for token in prompt[1:])

    def columns(self, choice: Choice, best: int) -> dict:
        words = [piece for _, _, piece in choice.tokens]
        ends = list(itertools.accumulate(map(len, words)))
        tops = [self.token(word, best)["top_logprobs"] for word in words]
        return {
            "tokens": words[1:] if self.bad("columns_uneven") else words,
            "token_logprobs": [-0.25] * len(words),
            "top_logprobs": [{top["token"]: top["logprob"] for top in best_of} for best_of in tops],
            "text_offset": [0, *ends[:-1]],
        }

    def stream_completions(self, body: dict, head: dict, choices: list, usage: dict) -> None:
        self.begin_events()
        for index, (_, choice) in enumerate(choices):
            for group in steps(choice.tokens):
                self.run_step(group)
                piece = {"index": index, "text": "".join(piece for _, _, piece in group)}
                self.event({**head, "choices": [{**piece, "logprobs": None, "finish_reason": None}]})
            last = {"index": index, "text": "", "logprobs": None, "finish_reason": choice.finish}
            self.event({**head, "choices": [last]})
        if (body.get("stream_options") or {}).get("include_usage"):
            self.event({**head, "choices": [], "usage": usage})
        if not self.bad("no_done"):
            self.event("[DONE]")
        self.end_events()

    # Responses.

    def respond(self, body: dict) -> None:
        param = "previous_response_id"
        if body.get(param) and not self.bad("previous_ignored"):
            raise ApiError(400, "unsupported_parameter", f"`{param}` is not supported", param)
        given = body.get("input")
        if given is None and not self.bad("input_unchecked"):
            raise invalid("input", "`input` is required")
        form = (body.get("text") or {}).get("format")
        if isinstance(form, dict) and form.get("type") == "json_schema":
            form = {"type": "json_schema", "json_schema": form}
        self.read_form(form, "text.format")
        messages = self.conversation(given or "?")
        if body.get("instructions") and not self.bad("instructions_dropped"):
            messages.insert(0, {"role": "system", "content": body["instructions"]})
        budget = self.number(body, "max_output_tokens", 1, 10**9, 4096)
        request = self.read_chat({
            "model": body.get("model"), "messages": messages, "max_tokens": budget,
            "temperature": body.get("temperature"), "seed": body.get("seed"),
            "tools": [{"type": "function", "function": tool} for tool in body.get("tools") or []],
            "tool_choice": body.get("tool_choice", "auto"),
            "response_format": None if self.bad("response_format_ignored") else form,
            "reasoning_effort": (body.get("reasoning") or {}).get("effort"),
        }, "input")
        with self.slot(body):
            choice = self.server.choose(request, 0)
            for group in steps(choice.tokens):
                self.run_step(group)
            cut = len(choice.tokens) >= budget
            status = "incomplete" if cut and not self.bad("response_says_completed") else "completed"
            used = self.usage(len(request.prompt_ids), len(choice.tokens))
            response = {
                "id": self.new_id("resp_"), "object": "response", "created_at": int(time.time()), "status": status,
                "error": None, "model": body["model"], "output": self.items(choice, status),
                "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None,
                "usage": {
                    "input_tokens": used["prompt_tokens"], "output_tokens": used["completion_tokens"],
                    "total_tokens": used["total_tokens"],
                },
            }
            if body.get("stream"):
                self.stream_response(response)
            else:
                self.send_json(response)
        self.count_finished([choice])

    def conversation(self, given) -> list[dict]:
        """Response input as chat messages."""
        if isinstance(given, str):
            return [{"role": "user", "content": given}]
        messages = []
        for item in given:
            if item.get("type") == "function_call":
                call = {"function": {"name": item["name"], "arguments": item["arguments"]}}
                messages.append({"role": "assistant", "content": None, "tool_calls": [call]})
            elif item.get("type") == "function_call_output":
                messages.append({"role": "tool", "content": item["output"]})
            else:
                messages.append({"role": item["role"], "content": item["content"]})
        return messages

    def items(self, choice: Choice, status: str) -> list[dict]:
        items = []
        if text := choice.text("reasoning"):
            items.append({
                "id": self.new_id("rs_"), "type": "reasoning", "summary": [],
                "content": [{"type": "reasoning_text", "text": text}],
            })
        if (text := choice.text("content")) and not self.bad("response_no_text"):
            part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
            items.append({
                "id": self.new_id("msg_"), "type": "message", "status": status, "role": "assistant", "content": [part],
            })
        if not self.bad("response_call_missing"):
            for number, name in enumerate(choice.names[:choice.calls]):
                items.append({
                    "id": self.new_id("fc_"), "type": "function_call", "status": status,
                    "call_id": self.new_id("call"), "name": name, "arguments": choice.text("arguments", number),
                })
        return items

    def stream_response(self, response: dict) -> None:
        numbers = itertools.count(1 if self.bad("response_sequence") else 0)

        def event(kind: str, **fields) -> None:
            name = "message" if self.bad("response_event_name") else f"response.{kind}"
            self.event({"type": f"response.{kind}", "sequence_number": next(numbers), **fields}, name)

        started = {**response, "status": "in_progress", "output": [], "usage": None, "incomplete_details": None}
        self.begin_events()
        event("created", response=started)
        event("in_progress", response=started)
        for index, item in enumerate(response["output"]):
            at = {"item_id": item["id"], "output_index": index}
            empty = {"arguments": ""} if item["type"] == "function_call" else {"content": []}
            event("output_item.added", output_index=index, item={**item, **empty, "status": "in_progress"})
            if item["type"] == "function_call":
                self.pour(event, "function_call_arguments", at, "arguments", item["arguments"])
            else:
                part = item["content"][0]
                at["content_index"] = 0
                event("content_part.added", **at, part={**part, "text": ""})
                self.pour(event, part["type"], at, "text", part["text"])
                event("content_part.done", **at, part=part)
            event("output_item.done", output_index=index, item=item)
        event(response["status"], response=response)
        if self.bad("response_done_marker"):
            self.event("[DONE]")
        self.end_events()

    def pour(self, event, kind: str, at: dict, key: str, text: str) -> None:
        text += "?" * self.bad("response_pieces_differ")  # the deltas and their end agree, and the item has another text
        for group in steps(pieces(text)):
            event(f"{kind}.delta", **at, delta="".join(group))
        event(f"{kind}.done", **at, **{key: text + "!" * self.bad("response_text_differs")})

    # Tokens.

    def tokenize(self, body: dict) -> None:
        self.know(body.get("model"))
        if body.get("messages") is not None:
            tools = [tool["function"] for tool in body.get("tools") or []]
            tokens = self.server.tokenize(self.render(body["messages"], tools))
            tokens += [0] * self.bad("chat_count")
        elif body.get("prompt") is not None:
            tokens = self.server.tokenize(body["prompt"])
            if body.get("add_special_tokens", True):
                tokens.insert(0, 1)
        else:
            raise invalid("prompt", "`prompt` or `messages` is required")
        words = [self.server.words[token] for token in tokens] if body.get("return_token_strs") else None
        self.send_json({
            "count": len(tokens) + self.bad("tokenize_count"), "max_model_len": self.server.max_model_len,
            "tokens": tokens, "token_strs": words,
        })

    def detokenize(self, body: dict) -> None:
        self.know(body.get("model"))
        words = self.server.words
        if any(token >= len(words) for token in body["tokens"]) and not self.bad("detokenize_unchecked"):
            raise invalid("tokens", f"`tokens` has an id that is not below {len(words)}")
        text = "".join(words[token] for token in body["tokens"] if token < len(words))
        self.send_json({"prompt": " ".join(text.split()) if self.bad("detokenize_lossy") else text})


def main() -> None:
    def names(text: str) -> list[str]:
        return [name for name in text.split(",") if name]

    p = argparse.ArgumentParser(description="A mock OpenAI server for dry runs of the harness.")
    p.add_argument("--port", type=int, default=18999)
    p.add_argument("--api-key")
    p.add_argument("--max-concurrency", type=int, default=8)
    p.add_argument("--step-ms", type=float, default=0.0, help="time of a decode step (default: none)")
    p.add_argument("--prefill-ms", type=float, default=0.0, help="time before the first token (default: none)")
    p.add_argument("--faults", type=names, default=[], help="how to misbehave, comma-separated")
    p.add_argument("--without", type=names, default=[], help="features to lack, comma-separated")
    p.add_argument("--suites", action="store_true", help="know the answers of suites.py")
    p.add_argument("--wrong", type=int, default=0, metavar="PERCENT", help="how many of those to get wrong")
    p.add_argument("--seed", type=int, help="the seed of the suites (default: theirs)")
    p.add_argument("--items", type=int, help="how many questions of each suite to know (default: as many as they ask)")
    args = p.parse_args()
    if unknown := {*args.faults} - FAULTS | {*args.without} - FEATURES:
        p.error(f"unknown: {', '.join(sorted(unknown))}")
    items = []
    if args.suites:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import suites

        seed, count = suites.SEED if args.seed is None else args.seed, args.items or suites.ITEMS
        items = [item for suite in suites.SUITES for item in suites.build(suite, seed, count)]
    with MockServer(
        args.port, api_key=args.api_key, max_concurrency=args.max_concurrency, step_s=args.step_ms / 1000,
        prefill_s=args.prefill_ms / 1000, faults=args.faults, without=args.without, items=items, wrong=args.wrong,
        mtp_k="auto" if items else 2,
    ) as server:
        print(server.url, flush=True)
        with contextlib.suppress(KeyboardInterrupt):
            threading.Event().wait()


if __name__ == "__main__":
    main()
