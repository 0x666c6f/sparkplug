#!/usr/bin/env python3
"""End-to-end conformance to OpenAI's HTTP API, checked from the outside as a client would see it.

It covers ``/v1/models``, ``/v1/models/{id}``, ``/v1/chat/completions`` (whole and streamed, tool calls,
``response_format``, ``n``, ``prediction``), ``/v1/completions``, ``/v1/responses``, ``/tokenize``,
``/detokenize`` and the error objects of all of them.

A check ends in one of five outcomes:

- ``pass``;
- ``fail``: a reply breaks the API's contract;
- ``unsupported``: the server says itself that it does not have the feature, by an unknown path or by an
  error that names the parameter. The core of the API may not be refused that way: that is a failure;
- ``not judged``: the model's answer left nothing to judge;
- ``not applicable``: for example the key checks, on a server without a key.

What OpenAI's reference leaves open, a sparkplug server promises: which error code and which ``param``
(docs/API_AND_CLI.md §6), and the same tokens for the same request, streamed or not, alone or not
(invariant I8). Those are failures on sparkplug and only notes on any other server.

    openai_parity.py --out-dir results/parity
    openai_parity.py --only 'chat.*,errors.*'
    openai_parity.py --list
"""

from __future__ import annotations

import fnmatch
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.parse import quote

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as kit  # noqa: E402

COMPLETIONS, RESPONSES = "/v1/completions", "/v1/responses"
UNSUPPORTED, NOT_APPLICABLE = "unsupported", "not applicable"


class Note(str):
    """Something a check found that is worth telling and is no failure."""


class Unsupported(Exception):
    """The server says itself that it does not have what the check needs."""


class Unjudged(Exception):
    """The model's answer leaves nothing to judge."""


class NotApplicable(Exception):
    """The check does not concern this server as it is set up."""


MISSHAPEN = (AttributeError, IndexError, KeyError, OverflowError, TypeError, ValueError)
"""What reading a reply raises when it is not shaped as it should be, or has a number that no float can hold."""


# --- Shapes -------------------------------------------------------------------------------------


def mismatches(value, spec, at: str):
    """Where ``value`` differs from ``spec``, in words.

    A dict wants an object with those keys (``"key?"`` may be missing; others are ignored), ``[spec]`` an
    array of such elements, a set one of its members, a tuple any of its specs, a type an instance of it, a
    function a true answer. Anything else wants an equal value.
    """
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            yield f"{at} is {shown(value)}, not an object"
            return
        for key, inner in spec.items():
            name = key.removesuffix("?")
            if name in value:
                yield from mismatches(value[name], inner, f"{at}.{name}")
            elif name == key:
                yield f"{at}.{name} is missing"
    elif isinstance(spec, list):
        if not isinstance(value, list):
            yield f"{at} is {shown(value)}, not an array"
            return
        for index, element in enumerate(value):
            yield from mismatches(element, spec[0], f"{at}[{index}]")
    elif isinstance(spec, tuple):
        if all(any(mismatches(value, option, at)) for option in spec):
            yield f"{at} is {shown(value)}"
    elif isinstance(spec, set):
        if not isinstance(value, str) or value not in spec:
            yield f"{at} is {shown(value)}, not one of {', '.join(sorted(spec))}"
    elif isinstance(spec, type):
        if not isinstance(value, spec) or (isinstance(value, bool) and spec is not bool):
            yield f"{at} is {shown(value)}, not {spec.__name__}"
    elif callable(spec):
        if not spec(value):
            yield f"{at} is {shown(value)}, not {spec.__name__.replace('_', ' ')}"
    elif value != spec or type(value) is not type(spec):
        yield f"{at} is {shown(value)}, not {shown(spec)}"


def shown(value) -> str:
    return kit.shorten(json.dumps(value, ensure_ascii=False), 80)


def a_count(value) -> bool:
    return type(value) is int and value >= 0


def some_text(value) -> bool:
    return isinstance(value, str) and value != ""


def a_log_probability(value) -> bool:
    return type(value) in (int, float) and -math.inf < value <= 1e-4


def a_recent_time(value) -> bool:
    return type(value) in (int, float) and abs(value - time.time()) < 86400


MODEL = {"id": some_text, "object": "model", "created": int, "owned_by": str}
FINISH = {"stop", "length", "tool_calls", "content_filter"}
USAGE = {"prompt_tokens": a_count, "completion_tokens": a_count, "total_tokens": a_count}
CALL = {"id": some_text, "type": "function", "function": {"name": some_text, "arguments": str}}
CHAT_COMPLETION = {
    "id": some_text,
    "object": "chat.completion",
    "created": a_recent_time,
    "model": str,
    "choices": [{
        "index": a_count,
        "message": {"role": "assistant", "content": (str, None), "tool_calls?": [CALL]},
        "finish_reason": FINISH,
    }],
    "usage": USAGE,
}
STREAM_HEAD = {"id": some_text, "created": a_recent_time, "model": str}
TEXT_COMPLETION = {
    "id": some_text,
    "object": "text_completion",
    "created": a_recent_time,
    "model": str,
    "choices": [{"index": a_count, "text": str, "logprobs": (dict, None), "finish_reason": FINISH}],
    "usage": USAGE,
}
TOKEN = {"token": str, "logprob": a_log_probability, "bytes": ([a_count], None)}
RESPONSE = {
    "id": some_text,
    "object": "response",
    "created_at": a_recent_time,
    "status": {"completed", "incomplete"},
    "error": None,
    "incomplete_details": ({"reason": some_text}, None),
    "model": str,
    "output": [{"id": some_text, "type": some_text}],
    "usage": {"input_tokens": a_count, "output_tokens": a_count, "total_tokens": a_count},
}
MESSAGE_ITEM = {"role": "assistant", "content": [{"type": "output_text", "text": str, "annotations": list}]}
CALL_ITEM = {"call_id": some_text, "name": some_text, "arguments": str}
ERROR = {"error": {"message": some_text, "type": some_text, "param": (str, None), "code": (str, int, None)}}


# --- The requests -------------------------------------------------------------------------------

PLANETS = "Name the planets of the solar system in order, separated by commas."
COUNT = "Count from 1 to 100, separated by spaces."
WEATHER = "What is the weather in Paris right now?"
STORY = "Write the opening of a short story about a lighthouse keeper."
OPENING = "The planets of the solar system, in order from the sun, are Mercury,"


def user(text) -> list[dict]:
    return [{"role": "user", "content": text}]


def function(name: str, description: str, argument: str) -> dict:
    parameters = {"type": "object", "properties": {argument: {"type": "string"}}, "required": [argument]}
    return {"name": name, "description": description, "parameters": parameters}


GET_WEATHER = function("get_weather", "The current weather in a city.", "city")
GET_TIME = function("get_time", "The current time in a time zone.", "zone")
TOOLS = [{"type": "function", "function": f} for f in (GET_WEATHER, GET_TIME)]
NAMED = {"type": "function", "function": {"name": "get_weather"}}

PERSON = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name", "age"],
    "additionalProperties": False,
}
ABOUT_ADA = "Ada is 36 years old. Give her name and age as JSON with the keys `name` and `age`."


class Suite:
    """The server under test, and the requests the checks have in common."""

    def __init__(self, target: kit.Target, judge_answers: bool = True):
        self.target = target
        self.client = target.client
        self.exact = target.is_sparkplug
        """Whether the exact error codes and the same tokens for the same request are promised."""
        self.judge_answers = judge_answers
        """False with --wire-only: the model may answer anything at all."""
        self.brief: dict = {}
        self.room = 64
        self._find_short_answers()
        self.call_room = max(self.room, 256)
        """For calls the model writes by itself: two of them, in a wordy format, with a word to the user before them.
        One that is cut off would look like a server's mistake."""

    def _find_short_answers(self) -> None:
        """A model that reasons first can spend a small budget before it says a word, so reasoning is turned off
        where the server lets us, and answers get more room where it does not."""
        for fields in ({"reasoning_effort": "none"}, {}):
            ask = {"messages": user("Say hello."), "temperature": 0.0, "max_tokens": self.room, **fields}
            try:
                said = content(self.post(kit.CHAT, **ask))
            except (Unsupported, kit.RunFailed, *MISSHAPEN):
                continue  # The checks will say what is wrong.
            self.brief = fields
            if not said:
                self.room = 1024
            return

    def said_nothing(self, problem: str) -> str:
        """An answer without a word is a failure, unless the model may say anything at all: random weights can fill it
        with tokens that its chat format does not show."""
        if self.judge_answers:
            return problem
        raise Unjudged(problem)

    def promise(self, problem: str) -> str:
        """A failure on a server that promises better, else a note."""
        return problem if self.exact else Note(problem)

    # Requests that must succeed.

    def accept(self, where: str, reply: kit.Reply) -> dict:
        if reply.status == 200:
            kind = reply.headers.get("content-type", "")
            if not kind.startswith("application/json"):
                raise kit.RunFailed(f"{where}: the Content-Type is {shown(kind)}, so SDKs would not parse the reply")
            return reply.json()
        code = reply.error().get("code")
        missing = reply.status in (404, 405, 501) and code != "model_not_found"
        if missing or code in ("unsupported_parameter", "unsupported_content", "n_not_supported"):
            raise Unsupported(f"{where}: {reply.describe()}")
        raise kit.RunFailed(f"{where}: {reply.describe()}")

    def get(self, path: str) -> dict:
        return self.accept(f"GET {path}", self.client.get(path))

    def post(self, path: str, **fields) -> dict:
        return self.accept(f"POST {path}", self.client.post(path, self.target.body(**fields)))

    def chat_fields(self, fields: dict) -> dict:
        return {"messages": user(PLANETS), "temperature": 0.0, "max_tokens": self.room, **self.brief, **fields}

    def chat(self, **fields) -> dict:
        return self.post(kit.CHAT, **self.chat_fields(fields))

    def stream(self, **fields) -> kit.ChatStream:
        body = self.target.body(**self.chat_fields({**fields, "stream": True}))
        stream = kit.stream_chat(self.client, body)
        if stream.reply is not None:
            self.accept(f"POST {kit.CHAT} with stream", stream.reply)
        return stream

    def complete(self, **fields) -> dict:
        return self.post(COMPLETIONS, **{"prompt": OPENING, "temperature": 0.0, "max_tokens": 16, **fields})

    def respond(self, **fields) -> dict:
        return self.post(RESPONSES, **self.response_fields(fields))

    def response_fields(self, fields: dict) -> dict:
        brief = {"reasoning": {"effort": "none"}} if self.brief else {}
        return {"input": PLANETS, "temperature": 0.0, "max_output_tokens": self.room, **brief, **fields}

    def events(self, path: str, fields: dict) -> list[kit.SseEvent]:
        with self.client.stream(path, self.target.body(**fields, stream=True)) as stream:
            found = [event for event, _ in stream]
            if stream.reply is not None:
                self.accept(f"POST {path} with stream", stream.reply)
            return found

    # What a check says about replies.

    def refused(self, reply: kit.Reply, status: int, code: str | None = None, param: str | None = None):
        """An invalid request must get this status and an OpenAI error object. The code and the parameter are exact
        on sparkplug."""
        if reply.status != status:
            yield f"HTTP {reply.status} instead of {status}: {kit.shorten(reply.body, 120) or 'an empty body'}"
            return
        found = list(mismatches(reply.json(), ERROR, "reply"))
        yield from found
        if not found:
            error = reply.error()
            if code and error["code"] != code:
                yield self.promise(f"the error code is {shown(error['code'])}, not {shown(code)}")
            if param and error["param"] != param:
                yield self.promise(f"the error's `param` is {shown(error['param'])}, not {shown(param)}")

    def rejects(self, path: str, status: int, code: str, param: str | None, **fields):
        reply = self.client.post(path, self.target.body(**fields))
        yield from self.refused(reply, status, code, param)

    def same(self, one: dict, other: dict, what: str):
        """Two completions of one request at temperature 0 or with one seed."""
        a, b = answer(one), answer(other)
        if a != b:
            yield self.promise(f"{what}, the answer differs: {shown(b)} instead of {shown(a)}")

    def chat_shape(self, reply: dict, budget: int | None = None):
        yield from mismatches(reply, CHAT_COMPLETION, "reply")
        yield from adds_up(reply["usage"], "prompt_tokens", "completion_tokens")
        if budget and reply["usage"]["completion_tokens"] > budget * len(reply["choices"]):
            yield f"{reply['usage']['completion_tokens']} completion tokens for a budget of {budget}"

    def stream_shape(self, stream: kit.ChatStream):
        if stream.error:
            yield stream.error
        yield from stream.chunks.problems
        yield from mismatches(stream.completion, STREAM_HEAD, "the chunk")
        for choice in stream.completion["choices"]:
            yield from mismatches(choice["finish_reason"], FINISH, f"choice {choice['index']}'s finish_reason")


def content(reply: dict) -> str:
    return reply["choices"][0]["message"]["content"] or ""


def answer(reply: dict, choice: int = 0) -> list:
    """What a choice says, without the ids that are new in every reply."""
    chosen = reply["choices"][choice]
    if "text" in chosen:
        return [chosen["text"], chosen["finish_reason"]]
    message = chosen["message"]
    calls = [[call["function"]["name"], call["function"]["arguments"]] for call in message.get("tool_calls") or []]
    return [message["content"] or "", kit.reasoning_of(message), calls, chosen["finish_reason"]]


def adds_up(usage: dict, *parts: str):
    if usage["total_tokens"] != sum(usage[part] for part in parts):
        yield f"usage.total_tokens is {usage['total_tokens']}, not {' + '.join(str(usage[part]) for part in parts)}"


def json_object(text: str, what: str) -> dict:
    """The JSON object a text must be. Raises what the runner reports as a failure."""
    try:
        value = kit.read_json(text)
    except ValueError:
        raise kit.RunFailed(f"{what} is not JSON: {shown(text)}") from None
    if not isinstance(value, dict):
        raise kit.RunFailed(f"{what} is not a JSON object: {shown(text)}")
    return value


# --- The checks ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Check:
    name: str
    about: str
    run: Callable
    core: bool
    """Part of the API that no server may refuse as unsupported."""
    needs_model: bool
    """Judges what the model says, so it needs one that follows instructions. Left out by --wire-only."""


CHECKS: list[Check] = []


def check(name: str, core: bool = False, needs_model: bool = False):
    """Registers a generator that yields what is wrong with the server, and nothing if all is well."""

    def register(run):
        CHECKS.append(Check(name, " ".join(run.__doc__.split()), run, core, needs_model))
        return run

    return register


# Models


@check("models.list", core=True)
def models_list(s: Suite):
    """The list of models has the model under test, once."""
    listed = s.get("/v1/models")
    yield from mismatches(listed, {"object": "list", "data": [MODEL]}, "reply")
    names = [model["id"] for model in listed["data"]]
    if names.count(s.target.model) != 1:
        yield f"{s.target.model} is listed {names.count(s.target.model)} times"


@check("models.retrieve")
def models_retrieve(s: Suite):
    """A model's own page says what the list says."""
    entry = s.get(f"/v1/models/{quote(s.target.model, safe='')}")
    yield from mismatches(entry, MODEL, "reply")
    # `created` is left out: sparkplug gives the time of the request there, so it changes with every call.
    for key in sorted((entry.keys() | s.target.entry.keys()) - {"created"}):
        if entry.get(key) != s.target.entry.get(key):
            yield f"`{key}` is {shown(entry.get(key))} here and {shown(s.target.entry.get(key))} in the list"


@check("models.unknown")
def models_unknown(s: Suite):
    """An unknown model's page is a 404 with an OpenAI error."""
    s.get(f"/v1/models/{quote(s.target.model, safe='')}")
    yield from s.refused(s.client.get("/v1/models/no-such-model"), 404, "model_not_found", "model")


# Chat completions


@check("chat.sync", core=True)
def chat_sync(s: Suite):
    """A completion has OpenAI's shape, one choice, and a usage that adds up."""
    reply = s.chat()
    yield from s.chat_shape(reply, s.room)
    if [choice["index"] for choice in reply["choices"]] != [0]:
        yield f"{len(reply['choices'])} choices, not the one asked for"
    if reply["model"] != s.target.model:
        yield s.promise(f"`model` is {shown(reply['model'])}, not the model asked for")
    if reply["choices"][0].get("logprobs") is not None:
        yield "logprobs came without being asked for"
    if "tool_calls" in reply["choices"][0]["message"]:
        yield s.promise("the message has `tool_calls` without a call, which clients take for one")
    if s.judge_answers and "Jupiter" not in content(reply):
        yield f"the answer to a simple question is {shown(content(reply))}"


@check("chat.budget", core=True)
def chat_budget(s: Suite):
    """max_tokens and max_completion_tokens cap the answer, and finish_reason says that they did."""
    for name in ("max_tokens", "max_completion_tokens"):
        reply = s.post(kit.CHAT, messages=user(COUNT), temperature=0.0, **s.brief, **{name: 5})
        tokens, reason = reply["usage"]["completion_tokens"], reply["choices"][0]["finish_reason"]
        if tokens > 5:
            yield f"`{name}: 5` gave {tokens} tokens"
        elif (tokens == 5) != (reason == "length"):
            yield f"`{name}: 5` gave {tokens} tokens and the finish_reason {shown(reason)}"


@check("chat.parts")
def chat_parts(s: Suite):
    """Content given as text parts means what the string means."""
    whole, parts = s.chat(), s.chat(messages=user([{"type": "text", "text": PLANETS}]))
    as_text, as_parts = whole["usage"]["prompt_tokens"], parts["usage"]["prompt_tokens"]
    if as_text != as_parts:
        yield s.promise(f"the prompt is {as_parts} tokens in parts and {as_text} as text")
    yield from s.same(whole, parts, "with the content in parts")


@check("chat.roles")
def chat_roles(s: Suite):
    """A conversation with a system message is understood, and `developer` is another name for `system`."""
    turns = [
        {"role": "user", "content": "My name is Ada."},
        {"role": "assistant", "content": "Hello Ada."},
        {"role": "user", "content": "What is my name?"},
    ]
    replies = [
        s.chat(messages=[{"role": role, "content": "Answer in one word."}, *turns]) for role in ("system", "developer")
    ]
    for reply in replies:
        yield from s.chat_shape(reply)
        if s.judge_answers and "ada" not in content(reply).lower():
            yield f"asked for the name in the conversation, the model says {shown(content(reply))}"
    system, developer = (reply["usage"]["prompt_tokens"] for reply in replies)
    if developer != system:
        yield s.promise(f"the prompt is {developer} tokens with the role `developer` and {system} with `system`")


@check("chat.stop")
def chat_stop(s: Suite):
    """A stop string ends the answer just before it, streamed or not, even where it spans tokens."""
    text = content(s.chat())
    stop = a_piece_of(text)
    expected = text[: text.index(stop)]
    for given in (stop, [stop, "\u2063never\u2063"]):
        reply = s.chat(stop=given)
        stream = s.stream(stop=given)
        yield from s.stream_shape(stream)
        for how, one in (("", reply), (" when streamed", stream.completion)):
            if one["choices"][0]["finish_reason"] != "stop":
                yield f"finish_reason{how} is {shown(one['choices'][0]['finish_reason'])} at a stop string"
            if stop in content(one):
                yield f"the answer{how} has the stop string {shown(stop)} in it"
            elif content(one) != expected:
                yield s.promise(f"the answer{how} is {shown(content(one))}, not the text before {shown(stop)}")


def a_piece_of(text: str) -> str:
    """Seven characters from inside an answer, to stop at. They start in the middle of a word."""
    for match in re.finditer(r"(?<=[A-Za-z])[ -~]{7}", text):
        if match.start() >= 8 and text.index(match[0]) == match.start() and not match[0].endswith(" "):
            return match[0]
    raise Unjudged(f"no usable stop string in the answer {shown(text)}")


@check("chat.sampling")
def chat_sampling(s: Suite):
    """The same seed gives the same answer, and other seeds other answers."""
    ask = {"messages": user(STORY), "temperature": 1.0}
    first, again, *others = [s.chat(**ask, seed=seed) for seed in (1, 1, 2, 3, 4)]
    yield from s.same(first, again, "with the same seed")
    if all(answer(other) == answer(first) for other in others):
        yield f"four seeds at temperature 1 all gave {shown(content(first))}"


@check("chat.logprobs")
def chat_logprobs(s: Suite):
    """logprobs lists every token of the answer with its best alternatives, streamed or not."""
    ask = {"logprobs": True, "top_logprobs": 3}
    reply, stream = s.chat(**ask), s.stream(**ask)
    yield from s.stream_shape(stream)
    found = reply["choices"][0].get("logprobs")
    yield from mismatches(found, {"content": [{**TOKEN, "top_logprobs": [TOKEN]}]}, "logprobs")
    entries = found["content"]
    if not 0 < len(entries) <= reply["usage"]["completion_tokens"]:
        yield f"{len(entries)} entries for {reply['usage']['completion_tokens']} tokens"
    for entry in entries:
        best = [top["logprob"] for top in entry["top_logprobs"]]
        if len(best) > 3 or best != sorted(best, reverse=True):
            yield f"the alternatives of {shown(entry['token'])} are not the three best in order"
        elif best and entry["logprob"] < best[0] - 1e-3:
            yield s.promise(f"at temperature 0 the token {shown(entry['token'])} is not the most likely one")
    if all(entry["bytes"] is not None for entry in entries):
        said = b"".join(bytes(entry["bytes"]) for entry in entries).decode("utf-8", "replace")
        if "\ufffd" not in said + content(reply) and said != content(reply):
            yield f"the tokens' bytes read {shown(said)}, the answer {shown(content(reply))}"
    streamed = (stream.completion["choices"][0]["logprobs"] or {}).get("content")
    if [e["token"] for e in streamed or []] != [e["token"] for e in entries]:
        yield s.promise("the streamed logprobs are of other tokens")


@check("chat.stream", core=True)
def chat_stream(s: Suite):
    """A stream follows the chunk protocol, ends with [DONE], and sends usage only when asked."""
    stream = s.stream()
    yield from s.stream_shape(stream)
    if stream.chunks.usage is not None:
        yield "usage came without stream_options.include_usage"
    if not stream.text_at:
        yield s.said_nothing("no chunk carried any text")


@check("chat.stream_usage")
def chat_stream_usage(s: Suite):
    """include_usage adds one last chunk that has the usage and no choices."""
    stream = s.stream(stream_options={"include_usage": True})
    yield from s.stream_shape(stream)
    if stream.chunks.usage is None:
        yield "no chunk has the usage"
        return
    if not stream.chunks.has_usage_chunk:
        yield "the usage came with a choice, not in a chunk of its own"
    yield from mismatches(stream.chunks.usage, USAGE, "usage")
    yield from adds_up(stream.chunks.usage, "prompt_tokens", "completion_tokens")


@check("chat.stream_equals_sync")
def chat_stream_equals_sync(s: Suite):
    """Streamed, the same request gives the same answer and counts the same tokens."""
    whole, stream = s.chat(), s.stream(stream_options={"include_usage": True})
    yield from s.stream_shape(stream)
    yield from s.same(whole, stream.completion, "when streamed")
    for key in ("prompt_tokens", "completion_tokens"):
        if stream.usage(key) != whole["usage"][key]:
            yield s.promise(f"usage.{key} is {stream.usage(key)} when streamed and {whole['usage'][key]} otherwise")


# Tool calls


def calls_of(reply: dict) -> list[dict]:
    return reply["choices"][0]["message"].get("tool_calls") or []


def called(s: Suite, calls: list[dict], names: set[str]):
    """Calls must be to declared functions, with arguments that are a JSON object holding what is required."""
    yield from mismatches(calls, [CALL], "tool_calls")
    if len({call["id"] for call in calls}) < len(calls):
        yield "two calls have the same id"
    for call in calls:
        name = call["function"]["name"]
        if name not in names:
            yield f"the call is to {shown(name)}, not to {' or '.join(sorted(names))}"
        elif s.judge_answers:
            arguments = json_object(call["function"]["arguments"], f"the arguments of {name}")
            yield from mismatches(arguments, {"city" if name == "get_weather" else "zone": str}, "arguments")


@check("tools.named")
def tools_named(s: Suite):
    """A tool_choice that names a function gets a call to that function."""
    reply = s.chat(messages=user(WEATHER), tools=TOOLS, tool_choice=NAMED)
    yield from s.chat_shape(reply, s.room)
    calls = calls_of(reply)
    if not calls:
        yield "no call"
        return
    yield from called(s, calls, {"get_weather"})
    # OpenAI ends a call it was made to make with "stop".
    reason = reply["choices"][0]["finish_reason"]
    if reason not in ("tool_calls", "stop", "length") or (s.exact and reason == "stop"):
        yield f"finish_reason is {shown(reason)}"
    if s.judge_answers and "paris" not in calls[0]["function"]["arguments"].lower():
        yield f"asked about Paris, the arguments are {shown(calls[0]['function']['arguments'])}"
    cut = s.chat(messages=user(WEATHER), tools=TOOLS, tool_choice=NAMED, max_tokens=2)
    if calls_of(cut) and cut["choices"][0]["finish_reason"] != "length":
        yield Note(
            f"when max_tokens cuts a call off, finish_reason is {shown(cut['choices'][0]['finish_reason'])}, "
            "where OpenAI says \"length\""
        )


@check("tools.stream")
def tools_stream(s: Suite):
    """A streamed call comes in deltas that clients can put together, and is the call of the whole reply."""
    ask = {"messages": user(WEATHER), "tools": TOOLS, "tool_choice": NAMED}
    whole, stream = s.chat(**ask), s.stream(**ask)
    yield from s.stream_shape(stream)
    calls = calls_of(stream.completion)
    if not calls:
        yield "no call"
        return
    yield from called(s, calls, {"get_weather"})
    yield from s.same(whole, stream.completion, "when streamed")


@check("tools.none")
def tools_none(s: Suite):
    """With tool_choice "none" no call is made."""
    reply = s.chat(messages=user(WEATHER), tools=TOOLS, tool_choice="none")
    yield from s.chat_shape(reply, s.room)
    if calls_of(reply) or reply["choices"][0]["finish_reason"] == "tool_calls":
        yield f"the reply calls {shown([call['function']['name'] for call in calls_of(reply)])}"


@check("tools.required", needs_model=True)
def tools_required(s: Suite):
    """With tool_choice "required" there is a call, to one of the functions declared."""
    # Left to choose, a model would just say it. The city gives it something to call either function with.
    ask = {"messages": user("Say hello to Paris."), "tools": TOOLS, "tool_choice": "required"}
    reply = s.chat(**ask, max_tokens=s.call_room)
    if not calls_of(reply):
        yield f"no call: {shown(content(reply))}"
    yield from called(s, calls_of(reply), {"get_weather", "get_time"})


@check("tools.auto", needs_model=True)
def tools_auto(s: Suite):
    """Left to choose, the model calls the function a question needs, and finish_reason is "tool_calls"."""
    reply = s.chat(messages=user(WEATHER), tools=TOOLS, max_tokens=s.call_room)
    if not calls_of(reply):
        raise Unjudged(f"the model answered without a call: {shown(content(reply))}")
    yield from called(s, calls_of(reply), {"get_weather"})
    if reply["choices"][0]["finish_reason"] != "tool_calls":
        yield f"finish_reason is {shown(reply['choices'][0]['finish_reason'])}"


@check("tools.parallel", needs_model=True)
def tools_parallel(s: Suite):
    """One reply can make several calls, and parallel_tool_calls: false allows only one."""
    both = "What is the weather in Paris, and what is it in Tokyo? Look up both."
    ask = {"messages": user(both), "tools": TOOLS, "max_tokens": s.call_room}
    single = calls_of(s.chat(**ask, parallel_tool_calls=False))
    if len(single) > 1:
        yield f"parallel_tool_calls: false gave {len(single)} calls"
    several = calls_of(s.chat(**ask))
    yield from called(s, several, {"get_weather"})
    if len(several) < 2:
        raise Unjudged(f"the model made {len(several)} calls where it could have made two")
    stream = s.stream(**ask)
    yield from s.stream_shape(stream)
    if len(calls_of(stream.completion)) != len(several):
        yield s.promise(f"{len(calls_of(stream.completion))} calls when streamed, {len(several)} otherwise")


@check("tools.roundtrip", needs_model=True)
def tools_roundtrip(s: Suite):
    """A call and its result, sent back, lead to an answer that uses the result."""
    call = calls_of(s.chat(messages=user(WEATHER), tools=TOOLS, tool_choice=NAMED))[0]
    turns = [
        *user(WEATHER),
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call["id"], "content": '{"temperature_celsius": 21, "sky": "clear"}'},
    ]
    reply = s.chat(messages=turns, tools=TOOLS)
    if "21" not in content(reply):
        yield f"told that it is 21 degrees, the model says {shown(content(reply))}"


@check("tools.unknown_choice")
def tools_unknown_choice(s: Suite):
    """A tool_choice that names a function nobody declared is refused."""
    s.chat(messages=user(WEATHER), tools=TOOLS, max_tokens=1)
    choice = {"type": "function", "function": {"name": "get_lost"}}
    ask = s.chat_fields({"messages": user(WEATHER), "tools": TOOLS, "tool_choice": choice})
    yield from s.rejects(kit.CHAT, 400, "invalid_value", "tool_choice", **ask)


# response_format


@check("format.text")
def format_text(s: Suite):
    """The response_format "text" changes nothing."""
    yield from s.same(s.chat(), s.chat(response_format={"type": "text"}), "with the format \"text\"")


@check("format.json_object", needs_model=True)
def format_json_object(s: Suite):
    """The response_format "json_object" makes the content a JSON object."""
    reply = s.chat(messages=user(ABOUT_ADA), response_format={"type": "json_object"})
    yield from mismatches(json_object(content(reply), "the content"), {}, "content")


@check("format.json_schema", needs_model=True)
def format_json_schema(s: Suite):
    """A strict JSON schema holds: the keys it wants, with their types, and no others. Streamed too."""
    schema = {"name": "person", "strict": True, "schema": PERSON}
    ask = {"messages": user(ABOUT_ADA), "response_format": {"type": "json_schema", "json_schema": schema}}
    reply, stream = s.chat(**ask), s.stream(**ask)
    yield from s.stream_shape(stream)
    for one in (reply, stream.completion):
        person = json_object(content(one), "the content")
        yield from mismatches(person, {"name": str, "age": int}, "content")
        if extra := sorted(person.keys() - PERSON["properties"].keys()):
            yield f"the content has the keys {', '.join(extra)}, which the schema does not allow"


@check("format.invalid")
def format_invalid(s: Suite):
    """An unknown response_format is refused, not ignored."""
    ask = s.chat_fields({"response_format": {"type": "yaml"}})
    yield from s.rejects(kit.CHAT, 400, "invalid_value", "response_format", **ask)


# n


@check("n.sync")
def n_sync(s: Suite):
    """n: 3 gives three choices, in order, and counts the prompt once."""
    one, three = s.chat(), s.chat(n=3)
    yield from s.chat_shape(three, s.room)
    indexes = [choice["index"] for choice in three["choices"]]
    if indexes != [0, 1, 2]:
        yield f"the choices are {indexes}, not [0, 1, 2]"
        return
    once, thrice = one["usage"], three["usage"]
    if thrice["prompt_tokens"] != once["prompt_tokens"]:
        yield f"the prompt counts {thrice['prompt_tokens']} tokens, and {once['prompt_tokens']} with n: 1"
    if any(answer(three, choice) != answer(one) for choice in range(3)):
        yield s.promise("at temperature 0 a choice differs from the answer to n: 1")
    elif thrice["completion_tokens"] != 3 * once["completion_tokens"]:
        yield f"three times the same {once['completion_tokens']} tokens count as {thrice['completion_tokens']}"


@check("n.sampled")
def n_sampled(s: Suite):
    """At temperature 1 the choices differ, and the first is the answer to n: 1 with that seed."""
    ask = {"messages": user(STORY), "temperature": 1.0}
    one, four = s.chat(**ask, seed=5), s.chat(**ask, seed=5, n=4)
    yield from s.same(one, four, "with n: 4")
    if all(answer(four, choice) == answer(four) for choice in range(len(four["choices"]))):
        yield f"all choices are {shown(content(four))}"


@check("n.stream")
def n_stream(s: Suite):
    """A stream with n: 2 carries both choices whole."""
    whole, stream = s.chat(n=2), s.stream(n=2, stream_options={"include_usage": True})
    yield from s.stream_shape(stream)
    streamed = stream.completion
    if [choice["index"] for choice in streamed["choices"]] != [0, 1]:
        yield f"the stream has {len(streamed['choices'])} choices, not two"
        return
    if any(answer(streamed, choice) != answer(whole, choice) for choice in range(2)):
        yield s.promise("a choice differs from the one of the whole reply")
    if stream.usage("completion_tokens") != whole["usage"]["completion_tokens"]:
        yield s.promise("the usage differs from the one of the whole reply")


@check("n.invalid")
def n_invalid(s: Suite):
    """n: 0 is refused."""
    reply = s.client.post(kit.CHAT, s.target.body(**s.chat_fields({"n": 0})))
    if reply.error().get("code") == "n_not_supported":
        raise Unsupported(reply.describe())
    yield from s.refused(reply, 400, "invalid_value", "n")


# prediction


def ask_nonsense(s: Suite) -> kit.Reply:
    """The refusal of a prediction of an unknown type. A server that accepts one does not read the field at all."""
    ask = s.chat_fields({"prediction": {"type": "nonsense", "content": "x"}, "max_tokens": 1})
    reply = s.client.post(kit.CHAT, s.target.body(**ask))
    if reply.status == 200 and not reply.error():
        raise Unsupported("the server ignores `prediction`: it accepts one of an unknown type")
    return reply


@check("prediction.same_answer")
def prediction_same_answer(s: Suite):
    """A prediction never changes the answer: not a right one, not a wrong one, not one in parts."""
    ask_nonsense(s)
    plain = s.chat()
    text = content(plain)
    if not text:
        raise Unjudged("the answer is empty, so there is nothing to predict")
    for what, predicted in (
        ("right", text), ("wrong", "Forty-two, and nothing else."), ("right", [{"type": "text", "text": text}]),
    ):
        reply = s.chat(prediction={"type": "content", "content": predicted})
        yield from s.chat_shape(reply, s.room)
        yield from s.same(plain, reply, f"with a {what} prediction")
    details = reply["usage"].get("completion_tokens_details") or {}
    if "accepted_prediction_tokens" not in details:
        yield Note("usage does not say how much of the prediction was accepted (`accepted_prediction_tokens`)")


@check("prediction.invalid")
def prediction_invalid(s: Suite):
    """A prediction of an unknown type is refused."""
    yield from s.refused(ask_nonsense(s), 400, "invalid_value", "prediction.type")


# Completions


@check("completions.sync")
def completions_sync(s: Suite):
    """A text completion has OpenAI's shape and a usage that adds up."""
    reply = s.complete()
    yield from mismatches(reply, TEXT_COMPLETION, "reply")
    yield from adds_up(reply["usage"], "prompt_tokens", "completion_tokens")
    if [choice["index"] for choice in reply["choices"]] != [0]:
        yield f"{len(reply['choices'])} choices, not the one asked for"
    if reply["choices"][0]["logprobs"] is not None:
        yield "logprobs came without being asked for"


@check("completions.default_budget")
def completions_default_budget(s: Suite):
    """Without max_tokens a completion ends after 16 tokens, as OpenAI's does."""
    tokens = s.post(COMPLETIONS, prompt=OPENING, temperature=0.0)["usage"]["completion_tokens"]
    if tokens > 16:
        yield f"{tokens} tokens"


@check("completions.stream")
def completions_stream(s: Suite):
    """Streamed, a text completion is the same text in pieces, then the usage, then [DONE]."""
    ask = {"prompt": OPENING, "temperature": 0.0, "max_tokens": 16}
    whole = s.complete(**ask)
    events = s.events(COMPLETIONS, {**ask, "stream_options": {"include_usage": True}})
    if not events or events[-1].data != "[DONE]":
        yield "the stream does not end with [DONE]"
    chunks = [kit.read_json(event.data) for event in events if event.data != "[DONE]"]
    if any(chunk.get("object") != "text_completion" for chunk in chunks):
        yield "a chunk's `object` is not \"text_completion\""
    if len({chunk.get("id") for chunk in chunks}) != 1:
        yield "the id changes from chunk to chunk"
    choices = [choice for chunk in chunks for choice in chunk["choices"]]
    reasons = [choice["finish_reason"] for choice in choices if choice["finish_reason"]]
    if len(reasons) != 1 or not choices[-1]["finish_reason"]:
        yield f"the stream has the finish reasons {reasons}, not one at its end"
    streamed = {"choices": [{"text": "".join(choice["text"] for choice in choices), "finish_reason": reasons[-1]}]}
    yield from s.same(whole, streamed, "when streamed")
    if not chunks[-1].get("usage") or chunks[-1]["choices"]:
        yield "the last chunk is not the usage alone"
    elif chunks[-1]["usage"]["completion_tokens"] != whole["usage"]["completion_tokens"]:
        yield s.promise("the usage differs from the one of the whole reply")


@check("completions.list")
def completions_list(s: Suite):
    """Two prompts with n: 2 give four choices, the first prompt's first."""
    prompts = [OPENING, "The first ten prime numbers are 2, 3, 5,"]
    alone = [s.complete(prompt=prompt) for prompt in prompts]
    reply = s.complete(prompt=prompts, n=2)
    indexes = [choice["index"] for choice in reply["choices"]]
    if indexes != [0, 1, 2, 3]:
        yield f"the choices are {indexes}, not [0, 1, 2, 3]"
        return
    if [answer(reply, i) for i in range(4)] != [answer(alone[i // 2]) for i in range(4)]:
        yield s.promise("at temperature 0 the choices are not each prompt's own answer, twice")


@check("completions.tokens")
def completions_tokens(s: Suite):
    """A prompt given as token ids is the prompt those tokens are."""
    tokens = s.post("/tokenize", prompt=OPENING)["tokens"]
    text, ids = s.complete(), s.complete(prompt=tokens)
    if ids["usage"]["prompt_tokens"] != len(tokens):
        yield f"{len(tokens)} token ids count as {ids['usage']['prompt_tokens']} prompt tokens"
    yield from s.same(text, ids, "with the prompt as token ids")


@check("completions.echo")
def completions_echo(s: Suite):
    """echo puts the prompt before the completion."""
    plain, echoed = s.complete(), s.complete(echo=True)
    text = echoed["choices"][0]["text"]
    if not text.startswith(OPENING):
        yield f"the text starts with {shown(text[:40])}, not with the prompt"
    elif text[len(OPENING):] != plain["choices"][0]["text"]:
        yield s.promise("what follows the prompt is not the completion without echo")


@check("completions.logprobs")
def completions_logprobs(s: Suite):
    """logprobs are four columns of one length, one row for each token."""
    reply = s.complete(logprobs=2)
    columns = reply["choices"][0]["logprobs"]
    yield from mismatches(columns, {
        "tokens": [str], "token_logprobs": [a_log_probability], "top_logprobs": [dict], "text_offset": [a_count],
    }, "logprobs")
    lengths = {name: len(columns[name]) for name in ("tokens", "token_logprobs", "top_logprobs", "text_offset")}
    if len(set(lengths.values())) != 1 or not 0 < lengths["tokens"] <= reply["usage"]["completion_tokens"]:
        yield f"the columns have {lengths} rows for {reply['usage']['completion_tokens']} tokens"
    if columns["text_offset"] != sorted(columns["text_offset"]):
        yield "text_offset goes backwards"
    # Besides the best two, OpenAI lists the token chosen if it was not among them.
    if any(len(best) > 3 for best in columns["top_logprobs"]):
        yield "more alternatives than asked for"


# Responses


def said(response: dict) -> str:
    """The text of a response, as the SDKs' ``output_text`` puts it together."""
    messages = [item for item in response["output"] if item["type"] == "message"]
    return "".join(part["text"] for item in messages for part in item["content"] if part["type"] == "output_text")


def response_shape(response: dict, budget: int):
    yield from mismatches(response, RESPONSE, "response")
    yield from adds_up(response["usage"], "input_tokens", "output_tokens")
    for item in response["output"]:
        spec = {"message": MESSAGE_ITEM, "function_call": CALL_ITEM}.get(item["type"], {})
        yield from mismatches(item, spec, f"the {item['type']} item")
    reason = (response["incomplete_details"] or {}).get("reason")
    used = response["usage"]["output_tokens"]
    if used > budget:
        yield f"{used} output tokens for a budget of {budget}"
    if (response["status"] == "incomplete") != (reason is not None):
        yield f"the status is {shown(response['status'])} and incomplete_details.reason {shown(reason)}"
    if reason == "max_output_tokens" and used < budget:
        yield f"cut off by max_output_tokens after {used} of {budget} tokens"


@check("responses.sync")
def responses_sync(s: Suite):
    """A response has OpenAI's shape, an output message, and a usage that adds up."""
    response = s.respond()
    yield from response_shape(response, s.room)
    if not said(response):
        yield s.said_nothing("no output text")
    if s.judge_answers and "Jupiter" not in said(response):
        yield f"the answer to a simple question is {shown(said(response))}"


@check("responses.incomplete")
def responses_incomplete(s: Suite):
    """A response that max_output_tokens cut off is incomplete and says why."""
    response = s.respond(input=COUNT, max_output_tokens=16)
    yield from response_shape(response, 16)
    if response["usage"]["output_tokens"] < 16:
        raise Unjudged(f"the model stopped by itself after {response['usage']['output_tokens']} tokens")
    if response["status"] != "incomplete":
        yield f"16 of 16 tokens and the status {shown(response['status'])}"


@check("responses.stream")
def responses_stream(s: Suite):
    """A streamed response sends typed, numbered events whose pieces add up to the final response."""
    whole = s.respond()
    final, problems = replay(s.events(RESPONSES, s.response_fields({})))
    yield from problems
    if final is not None:
        yield from response_shape(final, s.room)
        if (said(final), final["status"]) != (said(whole), whole["status"]):
            yield s.promise(f"when streamed, the answer differs: {shown(said(final))} instead of {shown(said(whole))}")


def replay(events: list[kit.SseEvent]) -> tuple[dict | None, list[str]]:
    """The response at the end of an event stream, and where the events before it do not lead there."""
    problems: list[str] = []
    bodies = []
    for number, event in enumerate(events):
        if event.data == "[DONE]":
            problems.append("[DONE] ends chat streams, not these")
            continue
        body = kit.read_json(event.data)
        bodies.append(body)
        if event.name != body.get("type"):
            problems.append(f"event {number} is named {shown(event.name)} and has the type {shown(body.get('type'))}")
        if body.get("sequence_number") != number:
            problems.append(f"event {number} has the sequence_number {shown(body.get('sequence_number'))}")
    types = [body.get("type") for body in bodies]
    if types[:2] != ["response.created", "response.in_progress"]:
        problems.append(f"the stream starts with {types[:2]}")
    if not types or types[-1] not in ("response.completed", "response.incomplete", "response.failed"):
        problems.append(f"the stream ends with {shown(types[-1] if types else None)}, not with the final response")
        return None, problems

    final = bodies[-1]["response"]
    items: dict[int, dict] = {}
    done: dict[int, dict] = {}
    pieces: dict[tuple, str] = {}
    for body in bodies[2:-1]:
        kind, index = body["type"].removeprefix("response."), body.get("output_index")
        if kind == "output_item.added":
            if index != len(items):
                problems.append(f"item {index} starts where item {len(items)} is due")
            items[index] = body["item"]
            continue
        if index not in items or index in done:
            problems.append(f"{kind} is about item {index}, which is not open")
            continue
        if kind == "output_item.done":
            done[index] = body["item"]
            before, after = items[index].get("id"), done[index].get("id")
            if before != after:
                problems.append(f"item {index} changed id from {shown(before)} to {shown(after)}")
            continue
        if body.get("item_id") != items[index]["id"]:
            problems.append(f"{kind} names the item {shown(body.get('item_id'))}, not {shown(items[index]['id'])}")
        what, _, step = kind.rpartition(".")
        place = (index, body.get("content_index"), what)
        if step == "delta":
            pieces[place] = pieces.get(place, "") + body["delta"]
        elif step == "done" and what != "content_part":
            whole = body.get("text", body.get("arguments"))
            if whole != pieces.get(place, ""):
                problems.append(f"the deltas of {what} read {shown(pieces.get(place, ''))}, their end {shown(whole)}")
    if [done.get(index) for index in range(len(items))] != final["output"]:
        problems.append("the items that were streamed are not the final response's output")
    for index, item in done.items():
        for place, text in texts_of(index, item).items():
            streamed = pieces.pop(place, "")
            if streamed != text:
                problems.append(f"the deltas of {place[2]} read {shown(streamed)}, item {index} {shown(text)}")
    for (index, part, what), text in pieces.items():
        if what == "output_text" and text:
            problems.append(f"item {index} has output_text deltas with no matching part at content_index {part}")
    return final, problems


def texts_of(index: int, item) -> dict[tuple, str]:
    """The texts of a finished item that a stream sends in pieces, by the place its deltas name."""
    if not isinstance(item, dict):
        return {}
    if item.get("type") == "function_call":
        return {(index, None, "function_call_arguments"): item.get("arguments")}
    parts = item.get("content") if isinstance(item.get("content"), list) else []
    return {
        (index, number, part.get("type")): part["text"]
        for number, part in enumerate(parts) if isinstance(part, dict) and "text" in part
    }


@check("responses.items")
def responses_items(s: Suite):
    """Input as a list of messages means what the string means, and instructions are a system message."""
    text = s.respond()
    listed = s.respond(input=[{"role": "user", "content": [{"type": "input_text", "text": PLANETS}]}])
    if said(listed) != said(text):
        yield s.promise(f"as a list, the input gets another answer: {shown(said(listed))}")
    guided = s.respond(instructions="Answer in French.")
    chat = s.chat(messages=[{"role": "system", "content": "Answer in French."}, *user(PLANETS)])
    if guided["usage"]["input_tokens"] != chat["usage"]["prompt_tokens"]:
        yield s.promise(
            f"instructions and input are {guided['usage']['input_tokens']} tokens, "
            f"the same conversation as a chat {chat['usage']['prompt_tokens']}"
        )


@check("responses.tools")
def responses_tools(s: Suite):
    """A tool_choice that names a function gets a function_call item for it."""
    ask = {"tools": [{"type": "function", **GET_WEATHER}], "tool_choice": {"type": "function", "name": "get_weather"}}
    response = s.respond(input=WEATHER, **ask)
    yield from response_shape(response, s.room)
    calls = [item for item in response["output"] if item["type"] == "function_call"]
    if not calls:
        yield "no function_call item"
    for call in calls:
        if call["name"] != "get_weather":
            yield f"the call is to {shown(call['name'])}"
        elif s.judge_answers:
            yield from mismatches(json_object(call["arguments"], "the arguments"), {"city": str}, "arguments")


@check("responses.tool_roundtrip", needs_model=True)
def responses_tool_roundtrip(s: Suite):
    """A function_call and its output, sent back, lead to an answer that uses the output."""
    call = {"type": "function_call", "call_id": "a1B2c3D4e", "name": "get_weather", "arguments": '{"city": "Paris"}'}
    result = {"type": "function_call_output", "call_id": "a1B2c3D4e", "output": '{"temperature_celsius": 21}'}
    response = s.respond(input=[*user(WEATHER), call, result], tools=[{"type": "function", **GET_WEATHER}])
    if "21" not in said(response):
        yield f"told that it is 21 degrees, the model says {shown(said(response))}"


@check("responses.previous")
def responses_previous(s: Suite):
    """A previous_response_id the server does not know is refused, never ignored."""
    s.respond(max_output_tokens=16)
    ask = s.response_fields({"previous_response_id": "resp_nobody_has_this"})
    reply = s.client.post(RESPONSES, s.target.body(**ask))
    if reply.status == 404:
        yield from s.refused(reply, 404)
    else:
        yield from s.refused(reply, 400, "unsupported_parameter", "previous_response_id")


@check("responses.format", needs_model=True)
def responses_format(s: Suite):
    """A strict JSON schema in text.format holds."""
    form = {"type": "json_schema", "name": "person", "strict": True, "schema": PERSON}
    response = s.respond(input=ABOUT_ADA, text={"format": form})
    yield from mismatches(json_object(said(response), "the text"), {"name": str, "age": int}, "text")


@check("responses.invalid")
def responses_invalid(s: Suite):
    """A request without input is refused."""
    s.respond(max_output_tokens=16)
    yield from s.rejects(RESPONSES, 400, "invalid_value", "input", max_output_tokens=16)


# Tokenize and detokenize

SAMPLE = "Naïve café: 東京 is 25 °C 🚀\n\tdef f(x):  return x**2  # “quoted”\r\n"


@check("tokenize.text")
def tokenize_text(s: Suite):
    """A text's tokens are counted and listed, and their strings come on request."""
    reply = s.post("/tokenize", prompt=SAMPLE, return_token_strs=True)
    shape = {"count": a_count, "max_model_len": a_count, "tokens": [a_count], "token_strs": [str]}
    yield from mismatches(reply, shape, "reply")
    if not reply["count"] == len(reply["tokens"]) == len(reply["token_strs"]):
        yield f"count {reply['count']}, {len(reply['tokens'])} tokens, {len(reply['token_strs'])} strings"
    if s.post("/tokenize", prompt=SAMPLE).get("token_strs") is not None:
        yield "token_strs came without being asked for"


@check("tokenize.roundtrip")
def tokenize_roundtrip(s: Suite):
    """Detokenizing a text's tokens gives the text back, to the character."""
    tokens = s.post("/tokenize", prompt=SAMPLE, add_special_tokens=False)["tokens"]
    back = s.post("/detokenize", tokens=tokens)
    yield from mismatches(back, {"prompt": str}, "reply")
    if back["prompt"] != SAMPLE:
        yield f"{shown(SAMPLE)} came back as {shown(back['prompt'])}"


@check("tokenize.chat")
def tokenize_chat(s: Suite):
    """A conversation counts as many tokens as its completion's usage says the prompt had."""
    ask = {"messages": [{"role": "system", "content": "Answer in one word."}, *user(PLANETS)], **s.brief}
    count = s.post("/tokenize", **ask)["count"]
    used = s.chat(**ask)["usage"]["prompt_tokens"]
    if count != used:
        yield f"/tokenize counts {count} tokens, the completion's usage {used}"


@check("detokenize.invalid")
def detokenize_invalid(s: Suite):
    """A token id outside the vocabulary is refused."""
    s.post("/detokenize", tokens=[])
    yield from s.rejects("/detokenize", 400, "invalid_value", "tokens", tokens=[2**31 - 1])


# Errors


@check("errors.invalid_json", core=True)
def errors_invalid_json(s: Suite):
    """A body that is not JSON is a 400."""
    yield from s.refused(s.client.post(kit.CHAT, b'{"model": '), 400, "invalid_json")


@check("errors.missing_messages", core=True)
def errors_missing_messages(s: Suite):
    """A chat without messages is a 400 that names them."""
    yield from s.rejects(kit.CHAT, 400, "invalid_value", "messages", max_tokens=1)


@check("errors.empty_messages", core=True)
def errors_empty_messages(s: Suite):
    """An empty conversation is a 400."""
    yield from s.rejects(kit.CHAT, 400, "invalid_value", "messages", messages=[], max_tokens=1)


@check("errors.wrong_type", core=True)
def errors_wrong_type(s: Suite):
    """A parameter of the wrong type is a 400 that names it."""
    yield from s.rejects(kit.CHAT, 400, "invalid_value", "max_tokens", messages=user("Hi"), max_tokens="ten")


@check("errors.out_of_range", core=True)
def errors_out_of_range(s: Suite):
    """A temperature of 9 is a 400 that names it."""
    ask = {"messages": user("Hi"), "max_tokens": 1, "temperature": 9}
    yield from s.rejects(kit.CHAT, 400, "invalid_value", "temperature", **ask)


@check("errors.unknown_model", core=True)
def errors_unknown_model(s: Suite):
    """A chat with a model nobody serves is a 404 that names it."""
    body = {"model": "no-such-model", "messages": user("Hi"), "max_tokens": 1}
    yield from s.refused(s.client.post(kit.CHAT, body), 404, "model_not_found", "model")


@check("errors.unknown_path", core=True)
def errors_unknown_path(s: Suite):
    """A path that does not exist is a 404 with an OpenAI error."""
    yield from s.refused(s.client.post("/v1/no/such/path", {}), 404, "not_found")


@check("errors.method", core=True)
def errors_method(s: Suite):
    """GET where only POST works is a 405 that says so."""
    reply = s.client.get(kit.CHAT)
    yield from s.refused(reply, 405, "method_not_supported")
    if "POST" not in reply.headers.get("allow", ""):
        yield s.promise("no Allow header with POST")


@check("errors.context_length", core=True)
def errors_context_length(s: Suite):
    """A prompt longer than the model's context is a 400 that gives the limit."""
    limit = s.target.max_model_len
    if not limit:
        raise Unjudged("the server does not say how long its context is")
    ask = {"messages": user("hello " * (limit + 64)), "max_tokens": 1}
    reply = s.client.post(kit.CHAT, s.target.body(**ask))
    yield from s.refused(reply, 400, "context_length_exceeded", "messages")
    if str(limit) not in str(reply.error().get("message")):
        yield s.promise(f"the message does not give the limit of {limit}: {shown(reply.error().get('message'))}")


@check("errors.before_stream", core=True)
def errors_before_stream(s: Suite):
    """An invalid request for a stream gets a plain 400, not a stream."""
    ask = {"messages": user("Hi"), "max_tokens": 1, "temperature": 9, "stream": True}
    yield from s.rejects(kit.CHAT, 400, "invalid_value", "temperature", **ask)


@check("errors.key", core=True)
def errors_key(s: Suite):
    """Without the key, or with a wrong one, every endpoint is a 401."""
    if s.client.api_key is None:
        raise NotApplicable("no --api-key given")
    for key in (None, "wrong"):
        stranger = kit.Client(s.client.url, key, s.client.timeout)
        yield from s.refused(stranger.get("/v1/models"), 401, "invalid_api_key")
        body = s.target.body(messages=user("Hi"), max_tokens=1)
        yield from s.refused(stranger.post(kit.CHAT, body), 401, "invalid_api_key")


# --- Running them -------------------------------------------------------------------------------


def run_check(one: Check, suite: Suite) -> dict:
    """Runs a check and says how it ended."""
    problems: list[str] = []
    notes: list[str] = []
    outcome = kit.PASS
    started = time.perf_counter()
    try:
        for found in one.run(suite):
            (notes if isinstance(found, Note) else problems).append(str(found))
    except Unsupported as e:
        outcome = UNSUPPORTED
        (problems if one.core else notes).append(str(e))
    except Unjudged as e:
        outcome = kit.UNJUDGED
        notes.append(str(e))
    except NotApplicable as e:
        outcome = NOT_APPLICABLE
        notes.append(str(e))
    except kit.RunFailed as e:
        problems.append(str(e))
    except MISSHAPEN as e:
        # Often the check has said so already, just before it walked into it.
        problems.append(f"the reply is not shaped as expected ({type(e).__name__}: {e})")
    return {
        "name": one.name,
        "about": one.about,
        "outcome": kit.FAIL if problems else outcome,
        "problems": list(dict.fromkeys(problems)),
        "notes": list(dict.fromkeys(notes)),
        "seconds": time.perf_counter() - started,
    }


def judge(results: list[dict]) -> kit.Gate:
    counts = {outcome: sum(r["outcome"] == outcome for r in results) for outcome in OUTCOMES}
    value = ", ".join(f"{count} {outcome}" for outcome, count in counts.items() if count)
    verdict = kit.PASS
    if counts[kit.FAIL]:
        verdict = kit.FAIL
    elif counts[UNSUPPORTED] or counts[kit.UNJUDGED] or not counts[kit.PASS]:
        verdict = kit.UNJUDGED
    return kit.Gate("parity", "every check that applies passes", value or "no check ran", verdict)


OUTCOMES = (kit.PASS, kit.FAIL, UNSUPPORTED, kit.UNJUDGED, NOT_APPLICABLE)


def render(results: list[dict], left_out: list[str]) -> str:
    rows = []
    for r in results:
        found = [*r["problems"], *(f"note: {note}" for note in r["notes"])]
        rows.append([f"`{r['name']}`", r["outcome"], r["about"], "; ".join(found) or None])
    page = [kit.table(["Check", "Outcome", "What must hold", "What was found"], rows)]
    if left_out:
        page.append(f"Left out by --wire-only, because they judge what the model says: {', '.join(left_out)}.")
    return "\n\n".join(page)


def select(patterns: list[str] | None, wire_only: bool) -> tuple[list[Check], list[str]]:
    """The checks to run, and the names of those that --wire-only leaves out."""
    chosen = [one for one in CHECKS if not patterns or any(fnmatch.fnmatch(one.name, p) for p in patterns)]
    if not chosen:
        raise kit.UsageError(f"no check matches {', '.join(patterns)}; see --list")
    left_out = [one.name for one in chosen if wire_only and one.needs_model]
    return [one for one in chosen if one.name not in left_out], left_out


@kit.cli
def main(argv: list[str] | None = None) -> int:
    p = kit.parser("Conformance to OpenAI's HTTP API, endpoint by endpoint.")
    p.add_argument("--only", type=kit.list_of(str), metavar="PATTERNS", help="checks to run, such as 'chat.*,n.*'")
    p.add_argument("--list", action="store_true", help="print the checks and stop")
    p.add_argument(
        "--wire-only", action="store_true",
        help="do not judge what the model says, for a test model with random weights",
    )
    args = p.parse_args(argv)
    checks, left_out = select(args.only, args.wire_only)
    if args.list:
        kit.say(kit.table(["Check", "What must hold"], [[f"`{one.name}`", one.about] for one in checks]))
        return kit.OK
    report = kit.Report("parity", args)
    target = kit.target_of(args)
    suite = Suite(target, judge_answers=not args.wire_only)
    results = []
    for one in checks:
        result = run_check(one, suite)
        results.append(result)
        found = "".join(f"\n    {line}" for line in [*result["problems"], *result["notes"]])
        kit.log(f"{result['outcome']:>14}  {one.name}{found}")
    gate = judge(results)
    config = {"only": args.only, "wire_only": args.wire_only, "extra_body": args.extra_body}
    report.finish(
        target.describe(), config, {"checks": results, "left_out": left_out}, [gate], render(results, left_out)
    )
    return kit.exit_code([gate], args.gate)


if __name__ == "__main__":
    sys.exit(main())
