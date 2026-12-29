"""`sdk/openapi.json` against the real server: what it says of requests, and what it says of replies.

Nothing of the client is used here. Requests go out by `http.client`, and `schema.Schemas` checks them
and the replies.
"""
import contextlib
import functools
import http.client
import json
import re
import socket
import subprocess
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Set, Tuple
from urllib.parse import urlsplit

from schema import Schemas
from support import DESCRIPTION, Server, built, needs_the_new_server, new_directory, scripted_model, small_model, tiny_fixture, wait_until

DOCUMENT = json.loads(DESCRIPTION.read_text())
SCHEMAS = Schemas(DOCUMENT)
PATHS = DOCUMENT["paths"]
CHAT, COMPLETIONS, RESPONSES = "/v1/chat/completions", "/v1/completions", "/v1/responses"
# Anthropic's, whose errors have a form of their own and no code.
MESSAGES, COUNT = "/v1/messages", "/v1/messages/count_tokens"
MODEL = "nemochonk-nano"
USER = {"role": "user", "content": "x"}


def pointer_to(*names: Any) -> str:
    return "/".join(["#", *(str(name).replace("~", "~0").replace("/", "~1") for name in names)])


def body_of(path: str) -> str:
    """The pointer of the schema for a request."""
    return pointer_to("paths", path, "post", "requestBody", "content", "application/json", "schema")


class Reply(NamedTuple):
    status: int
    headers: Dict[str, str]
    body: bytes

    @property
    def json(self) -> Any:
        return json.loads(self.body)

    @property
    def events(self) -> "List[Tuple[Optional[str], str]]":
        """The server-sent events: the name of each, if it has one, and its data."""
        text = self.body.decode()
        found = []
        for block in text.removesuffix("\n\n").split("\n\n"):
            lines = block.split("\n")
            if lines == [": keep-alive"]:
                continue
            name = lines.pop(0).removeprefix("event: ") if lines[0].startswith("event: ") else None
            if len(lines) != 1 or not lines[0].startswith("data: ") or not text.endswith("\n\n"):
                raise AssertionError(f"this is not a stream of events: {block!r}")
            found.append((name, lines[0].removeprefix("data: ")))
        return found


class Asker:
    """Sends requests to a server and holds the replies against the file.

    `met` gathers what of the file has been seen: see `Schemas.cases`.
    """

    def __init__(self, server: Server, met: Optional[Set[str]] = None) -> None:
        self.server = server
        self.met = set() if met is None else met

    def send(self, method: str, path: str, body: Any = None, key: Optional[str] = None, *, beta: Optional[str] = None, per_turn: bool = False, tool_changes: bool = False) -> Reply:
        """The reply to a request. An `AssertionError` if the file does not describe it."""
        connection = http.client.HTTPConnection(urlsplit(self.server.url).netloc, timeout=60)
        headers = {"Content-Type": "application/json", "Anthropic-Version": "2023-06-01", **({"Authorization": f"Bearer {key}"} if key else {})}
        if per_turn:
            beta = ", ".join(filter(None, (beta, "mid-conversation-output-config-2026-07-01")))
            headers["X-Sparkplug-Turn-Effort"] = "true"
        if beta is not None:
            headers["Anthropic-Beta"] = beta
        if tool_changes:
            headers["X-Sparkplug-Tool-Changes"] = "true"
        data = body if body is None or isinstance(body, bytes) else json.dumps(body).encode()
        try:
            connection.request(method, path, data, headers)
            response = connection.getresponse()
            reply = Reply(response.status, {name.lower(): value for name, value in response.getheaders()}, response.read())
        finally:
            connection.close()
        if errors := self._check(method, path, reply):
            raise AssertionError(f"{method} {path} {data!r}\n{reply.status} {reply.body[:2000]!r}\n" + "\n".join(errors))
        return reply

    def ask(self, path: str, body: Dict[str, Any], status: int = 200) -> Reply:
        """The reply to a request that names the model. If it is an answer, the request has to fit the file too."""
        body = {"model": MODEL, **body}
        reply = self.send("POST", path, body)
        if reply.status != status:
            raise AssertionError(f"{path} {body}: {reply.status} and not {status}: {reply.body!r}")
        if status == 200 and (errors := SCHEMAS.check(body, body_of(path), closed=True).errors):
            raise AssertionError(f"{path} {body} is answered, and by the file: {errors}")
        return reply

    def _check(self, method: str, path: str, reply: Reply) -> List[str]:
        """What is wrong with a reply by the file."""
        described = _reply_to(method, path, reply.status)
        if described is None:
            return [f"the status {reply.status} is not described"]
        errors = []
        response = SCHEMAS.at(described)
        for name, header in response.get("headers", {}).items():
            value = reply.headers.get(name.lower())
            if value is None:
                errors += [f"there is no header {name}"] if header.get("required") else []
            else:
                value = int(value) if header["schema"]["type"] == "integer" and value.isdigit() else value
                errors += SCHEMAS.check(value, f"{described}/headers/{name}/schema").errors
        kind = reply.headers.get("content-type", "").split(";")[0]
        if kind not in response["content"]:
            return [*errors, f"the content type {kind!r} is not described"]
        if method == "HEAD":
            return errors
        content = f"{described}/content/{kind.replace('/', '~1')}"
        if kind == "text/event-stream":
            return errors + self._check_stream(reply, content)
        return errors + self._fits(reply.json if kind == "application/json" else reply.body.decode(), f"{content}/schema")

    def _check_stream(self, reply: Reply, content: str) -> List[str]:
        errors = []
        events = reply.events
        end = SCHEMAS.at(content)["x-sparkplug-stream"]["end"]
        if end is not None and "error" not in events[-1][1][:10]:
            errors += [] if events[-1][1] == end else [f"the stream does not end with {end}"]
            events = events[:-1]
        for at, (name, data) in enumerate(events):
            data = json.loads(data)
            errors += self._fits(data, f"{content}/schema")
            if name != data.get("type"):
                errors.append(f"an event with the name {name} is of the type {data.get('type')}")
            if data.get("sequence_number", at) != at:
                errors.append(f"the event {at} has the number {data['sequence_number']}")
        return errors

    def _fits(self, value: Any, pointer: str) -> List[str]:
        result = SCHEMAS.check(value, pointer, closed=True)
        self.met |= result.met
        return result.errors


def _reply_to(method: str, path: str, status: int) -> Optional[str]:
    """The pointer of what the file says about a reply."""
    template = path if path in PATHS else "/v1/models/{id}" if re.fullmatch("/v1/models/.+", path) else None
    if template is None:
        return "#/components/responses/NotFound" if status == 404 else None
    operations = PATHS[template]
    verb = {"HEAD": "get"}.get(method, method.lower())
    if verb not in operations:
        # That this method is not there is described with the ones that are.
        verb = next(iter(operations))
        if status != 405:
            return None
    responses = operations[verb]["responses"]
    if str(status) not in responses:
        return None
    return responses[str(status)].get("$ref") or pointer_to("paths", template, verb, "responses", status)


# -- Requests -----------------------------------------------------------------------------------------


def fields(pointer: str) -> Dict[str, str]:
    """The members an object can have by a schema, with the pointers of theirs."""
    schema = SCHEMAS.at(pointer)
    if "$ref" in schema:
        return fields(schema["$ref"])
    found = {name: f"{pointer}/properties/{name}" for name in schema.get("properties", {})}
    for i in range(len(schema.get("allOf", []))):
        found.update(fields(f"{pointer}/allOf/{i}"))
    return found


def example(pointer: str) -> Any:
    """The least that fits a schema."""
    schema = SCHEMAS.at(pointer)
    if "$ref" in schema:
        return example(schema["$ref"])
    if "const" in schema or "enum" in schema:
        return schema.get("const", schema.get("enum", [None])[0])
    if "anyOf" in schema or "oneOf" in schema:
        return example(f"{pointer}/{'anyOf' if 'anyOf' in schema else 'oneOf'}/0")
    kind = schema["type"] if isinstance(schema["type"], str) else schema["type"][0]
    if kind == "object":
        return {name: example(f"{pointer}/properties/{name}") for name in schema.get("required", [])}
    if kind == "array":
        return [example(f"{pointer}/items")] * schema.get("minItems", 0)
    return {"string": "x", "boolean": False, "integer": schema.get("minimum", 1), "number": schema.get("minimum", 1), "null": None}[kind]


def variations(pointer: str) -> Iterator[Any]:
    """Values of every type, and those next to each limit of a schema. Some of them fit, and some do not."""
    schema = SCHEMAS.at(pointer)
    if "$ref" in schema:
        yield from variations(schema["$ref"])
        return
    yield from (None, True, False, -1, 0, 1, 1.0, 1.5, "", "x", [], ["x"], [1], {}, {"x": 1})
    yield from schema.get("enum", [])
    for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if keyword in schema:
            step = 1 if "integer" in schema["type"] else 0.001
            yield from (schema[keyword] - step, schema[keyword], schema[keyword] + step)
    if "pattern" in schema:
        yield from ("a" * 64, "a" * 65, "a b", "é", "A-_9")
    if isinstance(schema.get("additionalProperties"), dict):
        yield from ({"1": value} for value in variations(f"{pointer}/additionalProperties"))
        yield from ({"x": 0}, {"-1": 0}, {"": 0})
    if "items" in schema:
        yield from (in_place(schema["items"], value) for value in variations(f"{pointer}/items"))
        least, most = schema.get("minItems", 0), schema.get("maxItems", 2)
        yield from ([example(f"{pointer}/items")] * size for size in {max(least - 1, 0), least, most, most + 1})
    for keyword in ("allOf", "anyOf", "oneOf"):
        for i in range(len(schema.get(keyword, []))):
            yield from variations(f"{pointer}/{keyword}/{i}")
    if "properties" in schema:
        whole = example(pointer)
        yield {**whole, "unknown": 1}
        yield from ({other: value for other, value in whole.items() if other != name} for name in whole)
        for name, member in fields(pointer).items():
            yield from ({**whole, name: value} for value in variations(member))


def ids_of(calls: Any) -> List[str]:
    """The ids of the calls that need a result, each of them once."""
    ids = [call.get("id") for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []
    return list(dict.fromkeys(id for id in ids if isinstance(id, str) and id))


def in_place(items: Dict[str, Any], value: Any) -> List[Any]:
    """A list with an item, and with what has to be around that one for the list to make sense."""
    kind = items.get("$ref", "").removeprefix("#/components/schemas/")
    if kind == "Message" and isinstance(value, dict):
        if value.get("role") == "tool":
            return [USER, {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "x", "arguments": "{}"}}]}, value]
        if value.get("role") == "assistant":
            if value.get("prefix") is True:
                return [USER, value]
            results = [{"role": "tool", "tool_call_id": id, "content": "x"} for id in ids_of(value.get("tool_calls"))]
            return [USER, value, *results, USER]
    if kind == "InputItem" and isinstance(value, dict):
        if value.get("type") == "function_call_output" and value.get("call_id") is None:
            return [USER, value]  # It names its function, and the call is not there.
        if value.get("type") == "function_call_output":
            return [USER, {"type": "function_call", "call_id": "x", "name": "x", "arguments": "{}"}, value]
        if value.get("type") == "function_call":
            return [USER, value, {"type": "function_call_output", "call_id": value.get("call_id"), "output": "x"}, USER]
        return [USER, value, USER]
    if kind == "MessagesMessage" and isinstance(value, dict):
        content = value.get("content")
        if isinstance(content, list) and any(isinstance(block, dict) and block.get("type") == "tool_result" for block in content):
            return [USER, {"role": "assistant", "content": [{"type": "tool_use", "id": "x", "name": "x", "input": {}}]}, value]
        calls = [block for block in content if isinstance(block, dict) and block.get("type") == "tool_use"] if isinstance(content, list) else []
        results = [{"type": "tool_result", "tool_use_id": id, "content": "x"} for id in ids_of(calls)]
        return [USER, value, {"role": "user", "content": results} if results else USER]
    return [value]


def effort_of(body: Dict[str, Any]) -> Any:
    """The reasoning effort that a request asks for."""
    reasoning = body.get("reasoning")
    return reasoning.get("effort") if isinstance(reasoning, dict) else body.get("reasoning_effort")


# The logit of `</s>` is raised above all others, so that an answer ends with its first token.
SHORT = {"temperature": 0, "logit_bias": {"2": 100}}
REQUESTS = {
    CHAT: {"model": MODEL, "messages": [USER], "max_tokens": 1, **SHORT},
    COMPLETIONS: {"model": MODEL, "prompt": "x", "max_tokens": 1, **SHORT},
    RESPONSES: {"model": MODEL, "input": "x", "max_output_tokens": 1, **SHORT},
    MESSAGES: {"model": MODEL, "messages": [USER], "max_tokens": 1, **SHORT},
    COUNT: {"model": MODEL, "messages": [USER]},
    "/tokenize": {"messages": [USER]},
    "/detokenize": {"tokens": [1]},
}
# Fields that need another one.
NEEDS = {
    (CHAT, "top_logprobs"): {"logprobs": True},
    (COMPLETIONS, "max_tokens"): {"echo": True, "logprobs": 1},
    (CHAT, "tool_choice"): {"tools": [{"function": {"name": "x"}}]},
    ("/tokenize", "tool_choice"): {"tools": [{"function": {"name": "x"}}]},
    (RESPONSES, "tool_choice"): {"tools": [{"type": "function", "name": "x"}]},
    (MESSAGES, "tool_choice"): {"tools": [{"name": "x", "input_schema": {}}]},
    (COUNT, "tool_choice"): {"tools": [{"name": "x", "input_schema": {}}]},
    (MESSAGES, "thinking"): {"max_tokens": 2048},
    ("/tokenize", "prompt"): {"messages": None},
    ("/tokenize", "x_prompt_parts"): {"messages": None},
}
# The server takes anything here and does nothing with it; the file says what makes sense.
NOT_LOOKED_AT = {
    CHAT: {"user", "metadata", "store", "chat_template_kwargs"},
    COMPLETIONS: {"user", "metadata", "store"},
    RESPONSES: {"store", "chat_template_kwargs"},
    MESSAGES: set(),
    COUNT: set(),
    "/tokenize": {"chat_template_kwargs"},
    "/detokenize": set(),
}
# The efforts that each model knows, which the description of the field lists.
EFFORTS = {
    model: re.findall(r"`(\w+)`", words)
    for model, words in re.findall(r"([\w-]+) ((?:`\w+`(?:, | and | or )?){4,})", SCHEMAS.at("#/components/schemas/Conversation/properties/reasoning_effort")["description"])
}
ALIASES = SCHEMAS.at("#/components/schemas/Conversation/properties/reasoning_effort").get("x-sparkplug-openai-effort-aliases", {})
# Rules about several fields at once, which the file has in words only: what the server says to who breaks one.
RULES = (
    "Duplicate tool call id",
    "`tool_use` ids must be unique",
    "names the function .* which is not in `tools`",
    "continue_final_message=True requires final message to be an assistant",
    "`thinking.budget_tokens` must be less than `max_tokens`",
    r"what a conversation begins with is the `system` of the request",
    "the schema of `output_config.format` cannot be enforced",
    "at least one tool must have defer_loading=false",
    "tool names must be unique",
    "Tool reference '.*' not found in available tools",
    # The tiny model of the tests has no image encoder, and the file describes pictures for a server that has one.
    "image(_url)? content parts are not served: text only",
    'is of type "(input_)?image": the model is served for text only',
)


class Requests(unittest.TestCase):
    """For every field of every request: what fits the file is accepted, and what does not is refused.

    The values come from the file itself, so a field or a limit that is new in it is tested as well.
    """

    def compare(self, path: str) -> None:
        bodies = {}
        for name, member in fields(body_of(path)).items() if path != "/tokenize" else self.of_tokenize():
            for value in variations(member):
                body = {**REQUESTS[path], **NEEDS.get((path, name), {}), name: value}
                # Exercise a system message's output_config where the server reads it.
                per_turn = tool_changes = False
                if path in (MESSAGES, COUNT) and name == "messages" and isinstance(value, list):
                    for message in value:
                        if not isinstance(message, dict):
                            continue
                        if "output_config" in message:
                            message["content"] = []
                            body["thinking"] = {"type": "adaptive"}
                            per_turn = True
                        content = message.get("content")
                        if not isinstance(content, list):
                            continue
                        for block in content:
                            if not isinstance(block, dict) or block.get("type") not in ("tool_addition", "tool_removal"):
                                continue
                            tool_changes = True
                            target = block.get("tool")
                            # Give a valid removal a matching active declaration and a valid addition a free name.
                            if block["type"] == "tool_removal" and isinstance(target, dict) and isinstance(target.get("name"), str):
                                body["tools"] = [{"name": target["name"], "input_schema": {}}]
                            else:
                                body["tools"] = [{"name": "initial_tool", "input_schema": {}}]
                bodies[json.dumps(body)] = name, body, per_turn, tool_changes
        with Server(tiny_fixture(), "--queue-capacity", "1000") as server, ThreadPoolExecutor(8) as pool:
            it = Asker(server)
            replies = pool.map(lambda entry: it.send("POST", path, entry[1], per_turn=entry[2], tool_changes=entry[3]), bodies.values())
            for (name, body, _, _), reply in zip(bodies.values(), replies):
                wrong = SCHEMAS.check(body, body_of(path)).errors
                if wrong and name in NOT_LOOKED_AT[path] and reply.status == 200:
                    continue
                if not wrong and reply.status == 400 and re.search("|".join(RULES), reply.json["error"]["message"]):
                    continue
                expected = [400] if wrong or effort_of(body) not in (None, *EFFORTS["NemoChonk"]) else [200, 404] if name == "model" else [200]
                with self.subTest(name, value=body[name]):
                    self.assertIn(reply.status, expected, f"by the file: {wrong or 'it fits'}; by the server: {reply.body[:500]!r}")

    @staticmethod
    def of_tokenize() -> "List[Tuple[str, str]]":
        """The fields of each alternative, including the limits on a list of parts."""
        return [entry for kind in SCHEMAS.at("#/components/schemas/TokenizeRequest")["oneOf"] for entry in fields(kind["$ref"]).items()]

    def test_chats(self):
        self.compare(CHAT)

    def test_completions(self):
        self.compare(COMPLETIONS)

    def test_responses(self):
        self.compare(RESPONSES)

    def test_messages(self):
        self.compare(MESSAGES)

    def test_counts_of_messages(self):
        self.compare(COUNT)

    def test_tokenize(self):
        self.compare("/tokenize")

    def test_pi_tool_changes_wrappers(self):
        flag = "#/components/parameters/x-sparkplug-tool-changes"
        for path, methods in PATHS.items():
            refs = {parameter.get("$ref") for parameter in methods.get("post", {}).get("parameters", [])}
            self.assertEqual(flag in refs, path in (MESSAGES, COUNT), path)
        self.assertIs(SCHEMAS.at(flag)["schema"]["default"], False)
        initial = {"name": "read", "input_schema": {}}
        add = {"type": "tool_addition", "tool": {"type": "tool_definition", "definition": {"name": "edit", "input_schema": {}}}}
        remove = {"type": "tool_removal", "tool": {"type": "tool_reference", "name": "read"}}
        for path in (MESSAGES, COUNT):
            for block, field, mixed in ((add, "name", "edit"), (remove, "definition", initial)):
                for value in (None, mixed):
                    tool = {**block["tool"], field: value, "client_note": True}
                    messages = [USER, {"role": "system", "content": [{**block, "tool": tool}]}]
                    body = {**REQUESTS[path], "tools": [initial], "messages": messages}
                    with self.subTest(path=path, field=field, value=value):
                        self.assertEqual(bool(SCHEMAS.check(body, body_of(path)).errors), value is not None)

    def test_opt_in_efforts(self):
        self.assertEqual(ALIASES, {"minimal": "low", "medium": "high", "xhigh": "max"})
        self.assertTrue(set(ALIASES).isdisjoint(EFFORTS["NemoChonk"]))
        with Server(tiny_fixture(), "--openai-effort-aliases") as server:
            it = Asker(server)
            for alias in ALIASES:
                it.ask("/tokenize", {"messages": [USER], "reasoning_effort": alias})
                it.ask(CHAT, {"messages": [USER], "reasoning_effort": alias, "max_tokens": 1})
                it.ask(RESPONSES, {"input": "x", "reasoning": {"effort": alias}, "max_output_tokens": 1})

    def test_detokenize(self):
        self.compare("/detokenize")

    @needs_the_new_server
    def test_what_other_models_know(self):
        """What the file says in words about Muse-Glimmer and Qwen4."""
        self.assertEqual(EFFORTS.keys(), {"NemoChonk", "Qwen4", "Muse-Glimmer"})
        listed = SCHEMAS.at("#/components/schemas/Conversation/properties/reasoning_effort")["enum"]
        self.assertEqual({effort for efforts in EFFORTS.values() for effort in efforts} | ALIASES.keys(), set(listed) - {None})
        tools = [{"type": "function", "function": {"name": name}} for name in ("f", "g")]
        begun = {"role": "assistant", "content": "x"}
        for kind, model, switches in [("muse", "Muse-Glimmer", {"current_date": "2026-12-22"}), ("qwen4-fp8", "Qwen4", {"enable_thinking": False, "preserve_thinking": False})]:
            with self.subTest(model), Server(small_model(kind)) as server:
                it = Asker(server)

                def tokens(status: int = 200, **more: Any) -> Any:
                    reply = it.send("POST", "/tokenize", {"messages": [USER, {**begun, "reasoning": "y"}, USER], **more})
                    self.assertEqual(reply.status, status, f"{more}: {reply.body!r}")
                    return reply.json.get("tokens")

                for effort in set(listed) - {None}:
                    tokens(200 if effort in EFFORTS[model] else 400, reasoning_effort=effort)
                self.assertEqual(tokens(), tokens(reasoning_effort="xhigh" if kind == "muse" else "high"))
                for name, value in switches.items():
                    self.assertNotEqual(tokens(), tokens(chat_template_kwargs={name: value}), name)
                tokens(400, chat_template_kwargs={"other": 1})
                tokens(tools=tools[:1], tool_choice="required")
                tokens(tools=tools, tool_choice="required")
                tokens(400, messages=[USER, begun], continue_final_message=True)
                tokens(400, messages=[USER, {**begun, "prefix": True}])
                # The name of a control token is that token here, and a text to NemoChonk.
                end = "<|eot|>" if kind == "muse" else "<|im_end|>"
                self.assertEqual(len(it.ask("/tokenize", {"prompt": end, "add_special_tokens": False}).json["tokens"]), 1)


# -- Replies ------------------------------------------------------------------------------------------

# Thinks, and asks for the weather; with the result of that, it says how the weather is.
WEATHER = {
    "user": ["[THINK]", "I need", " the weather.", "[/THINK]", "[TOOL_CALLS]", "get_weather", "[ARGS]", '{"city": ', '"Paris"}'],
    "tool": ["It is 18 °C", " and clear", " in Paris."],
}
GET_WEATHER = {"name": "get_weather", "description": "The weather in a city.", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
CALL = {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}
QUESTION = {"messages": [USER], "tools": [{"type": "function", "function": GET_WEATHER}]}
RESULT = {**QUESTION, "messages": [USER, {"role": "assistant", "content": None, "tool_calls": [CALL]}, {"role": "tool", "tool_call_id": "a", "content": "18"}]}
QUESTION_ITEMS = {"input": "x", "tools": [{"type": "function", **GET_WEATHER}]}
RESULT_ITEMS = {**QUESTION_ITEMS, "input": [
    {"type": "message", "role": "user", "content": "x"},
    {"type": "function_call", "call_id": "a", "name": "get_weather", "arguments": '{"city": "Paris"}'},
    {"type": "function_call_output", "call_id": "a", "output": "18"},
]}
ASK_WEATHER = {"name": "get_weather", "description": GET_WEATHER["description"], "input_schema": GET_WEATHER["parameters"]}
QUESTION_BLOCKS = {"messages": [USER], "tools": [ASK_WEATHER], "thinking": {"type": "adaptive"}}
RESULT_BLOCKS = {**QUESTION_BLOCKS, "cache_control": {"type": "ephemeral"}, "messages": [
    USER,
    {"role": "assistant", "content": [{"type": "tool_use", "id": "a", "name": "get_weather", "input": {"city": "Paris"}}]},
    {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "18"}]},
]}
# The same function in a namespace, whose name is a part of what the model calls it.
SPACED = {"user": ["[TOOL_CALLS]", "home__get_weather", "[ARGS]", '{"city": "Paris"}'], "tool": ["It is 18 °C."]}
SPACE = {"type": "namespace", "name": "home", "description": "What the house knows.", "tools": [{"type": "function", **GET_WEATHER}]}
# The letter `a` again and again, until the budget is used up.
LONG = {"temperature": 0, "logit_bias": {"113": 100}}

# What no test can bring about. Each is a pattern for what `Schemas.cases` calls it.
UNSEEN = {
    '= "internal_error"$': "a bug of the server",
    '= "not_ready"$|NotReady/oneOf/0/properties/status = "starting"$': "`sparkplug serve` listens once the model is loaded: until then there is no connection",
    '= "memory_full"$': "the machine would have to be short of memory",
    "NotReady/oneOf/1": "the process ends with the answers to the requests that failed",
    'StreamError/.*= "rate_limit_error"$': "the machine would have to be short of memory once the answer has begun",
    "MessagesPingEvent|MessagesStreamEvent/oneOf/6$": "the first one comes after 15 s without a token",
    "prompt_tokens_details/properties/image_tokens$": "the tiny model of the tests has no image encoder",
    '(StreamError/.*|Response/properties/error/.*)(= "invalid_value"|= "invalid_request_error")$': "the tokenizers of the tests have a token for every byte, so no answer comes to an end too early",
}


def replies_of_the_file() -> Iterator[str]:
    """The pointers of all schemas that are there for the body of a reply."""
    responses = [pointer_to("components", "responses", name) for name in DOCUMENT["components"]["responses"]]
    for path, operations in PATHS.items():
        for verb, operation in operations.items():
            responses += [pointer_to("paths", path, verb, "responses", status) for status in operation["responses"]]
    for response in responses:
        for kind in SCHEMAS.at(response).get("content", {}):
            yield f"{response}/content/{kind.replace('/', '~1')}/schema"


@functools.lru_cache(maxsize=None)
def with_known_answers() -> Path:
    """A copy of the tiny model with the file of its known answers beside it, where the server looks for it."""
    copy = new_directory() / "known.splug"
    copy.write_bytes(tiny_fixture().read_bytes())
    # A file that is there keeps its prompts and gets new answers: one short prompt, and not the six of `serve`.
    counting = {"name": "counting", "text": "1, 2, 3, 4,", "prompt": [1], "tokens": [1]}
    copy.with_suffix(".selfcheck.json").write_text(json.dumps({"sparkplug_self_check": 1, "artifact_uuid": "", "prompts": [counting]}))
    subprocess.run([built()["sparkplug"], "serve", str(copy), "--self-check-record"], capture_output=True, check=True)
    return copy


@contextlib.contextmanager
def final_norm(artifact: Path, change: Callable[[bytes, int], bytes]) -> Iterator[None]:
    """Changes the final norm for as long as this lasts, also under a server that has the file mapped. `change` gets its
    bytes, and how many of them make a number."""
    inspected = subprocess.run([built()["sparkplug"], "convert", "--inspect", str(artifact), "--json"], capture_output=True, check=True)
    norm = next(tensor for tensor in json.loads(inspected.stdout)["tensors"] if tensor["name"] == "final.norm")

    def write(data: bytes) -> None:
        with artifact.open("r+b") as file:
            file.seek(norm["offset"])
            file.write(data)

    with artifact.open("rb") as file:
        file.seek(norm["offset"])
        before = file.read(norm["bytes"])
    write(change(before, norm["bytes"] // norm["shape"][0]))
    try:
        yield
    finally:
        write(before)


def turned(numbers: bytes, width: int) -> bytes:
    """All of them with the other sign: the answers are others then, and nothing looks broken."""
    return bytes(byte ^ 0x80 if i % width == width - 1 else byte for i, byte in enumerate(numbers))


def damaged(artifact: Any) -> Any:
    """A copy of an artifact with numbers in it that are none. The model loads, and every answer fails."""
    copy = new_directory() / "damaged.splug"
    data = bytearray(artifact.read_bytes())
    inspected = subprocess.run([built()["sparkplug"], "convert", "--inspect", str(artifact), "--json"], capture_output=True, check=True)
    offset = next(tensor["offset"] for tensor in json.loads(inspected.stdout)["tensors"] if tensor["name"] == "final.norm")
    data[offset:offset + 4] = b"\xff" * 4
    copy.write_bytes(data)
    return copy


@needs_the_new_server
class Replies(unittest.TestCase):
    """Requests of every kind. Each reply has to be as the file describes it, with nothing in it that the
    file does not have; and all that the file describes has to be seen, but for what `UNSEEN` names."""

    def test_replies(self):
        self.met: Set[str] = set()
        scenarios = [self.answers, self.echoes, self.the_examples_of_the_file, self.tokens_and_models, self.refusals, self.the_key, self.half_a_request, self.a_full_queue_and_the_end, self.a_long_wait, self.no_numbers, self.the_self_check, self.a_wrong_answer]
        for scenario in scenarios:
            with self.subTest(scenario.__name__):
                scenario()
        unseen = SCHEMAS.cases(*replies_of_the_file()) - self.met
        self.assertEqual(sorted(case for case in unseen if not re.search("|".join(UNSEEN), case)), [], "nothing has shown these")
        for pattern, reason in UNSEEN.items():
            self.assertFalse([case for case in self.met if re.search(pattern, case)], f"this was seen after all: {reason}")

    def serve(self, artifact: Any, *flags: str) -> Asker:
        server = Server(artifact, *flags)
        self.addCleanup(server.stop)
        return Asker(server, self.met)

    def both_ways(self, it: Asker, path: str, body: Dict[str, Any]) -> Tuple[Reply, Reply]:
        """Asks for an answer in one piece, and for the same as a stream."""
        streamed = {**body, "stream": True, **({} if path == MESSAGES else {"stream_options": {"include_usage": True}})}
        return it.ask(path, body), it.ask(path, streamed)

    def answers(self) -> None:
        weather = self.serve(scripted_model(**WEATHER), "--reasoning-field", "both", "--profile", "dense")
        likely = {"logprobs": True, "top_logprobs": 1}
        likely_items = {"include": ["message.output_text.logprobs"], "top_logprobs": 1}
        # Cut short in its reasoning, in the arguments of a call and in its text; and whole.
        for body, budgets in [({**QUESTION, **likely}, (2, 8, None)), (RESULT, (2, None))]:
            for budget in budgets:
                self.both_ways(weather, CHAT, {**body, "max_tokens": budget})
        for body, budgets in [(QUESTION_ITEMS, (2, 8, None)), ({**RESULT_ITEMS, **likely_items}, (2, None))]:
            for budget in budgets:
                self.both_ways(weather, RESPONSES, {**body, "max_output_tokens": budget})
        for body, budgets in [(QUESTION_BLOCKS, (2, 8, 64)), (RESULT_BLOCKS, (2, 64))]:
            for budget in budgets:
                self.both_ways(weather, MESSAGES, {**body, "max_tokens": budget})
            weather.ask(COUNT, body)
        for stream in (False, True):
            body = {**QUESTION_BLOCKS, "model": MODEL, "max_tokens": 64, "stream": stream}
            reply = weather.send("POST", MESSAGES, body, beta="thinking-token-count-2026-05-13", per_turn=True)
            usage = (json.loads(reply.events[-2][1]) if stream else reply.json)["usage"]
            self.assertGreater(usage["output_tokens_details"]["thinking_tokens"], 0)
        weather.send("GET", "/v1/models")
        spaced = self.serve(scripted_model(**SPACED))
        for reply in self.both_ways(spaced, RESPONSES, {"input": "x", "tools": [SPACE]}):
            self.assertIn(b'"namespace":"home"', reply.body.replace(b'": ', b'":'))

        tiny = self.serve(tiny_fixture())
        self.both_ways(tiny, CHAT, {"messages": [USER], **LONG, "max_tokens": 3, "n": 2, **likely})
        self.both_ways(tiny, CHAT, {"messages": [USER], **LONG, "stop": "aa"})
        self.both_ways(tiny, MESSAGES, {"messages": [USER], **LONG, "max_tokens": 9, "stop_sequences": ["aa"]})
        self.both_ways(tiny, COMPLETIONS, {"prompt": "x", **LONG, "max_tokens": 3, "logprobs": 2})
        self.both_ways(tiny, COMPLETIONS, {"prompt": ["x", [1, 2]], **SHORT, "n": 2, "echo": True})
        self.both_ways(tiny, COMPLETIONS, {"prompt": "xyz", **LONG, "max_tokens": 0, "echo": True, "logprobs": 1})
        tiny.ask(CHAT, {"messages": [USER], **LONG, "max_tokens": 3, "stream": True})
        # The context is over before the budget.
        self.both_ways(tiny, MESSAGES, {"messages": [{"role": "user", "content": "x" * 4000}], **LONG, "max_tokens": 4096})

    def echoes(self) -> None:
        """A response repeats its request."""
        tiny = self.serve(tiny_fixture())
        tool = {"type": "function", "name": "x"}
        texts = {name: "x" for name in ("instructions", "user", "safety_identifier", "prompt_cache_key")}
        more = {"max_tool_calls": 1, "metadata": {"x": "y"}, "tools": [tool, {"type": "function", **GET_WEATHER, "strict": True}], "parallel_tool_calls": False}
        for body in [
            {**texts, **more, "tool_choice": tool},
            {"tools": [SPACE, {"type": "namespace", "name": "y", "description": None, "tools": more["tools"] + [{**tool, "description": None, "parameters": None, "strict": None}]}]},
            *({"tools": [tool], "tool_choice": choice} for choice in ("auto", "none", "required", "any")),
            *({"reasoning": {"effort": effort}} for effort in ("none", "low", "high", "max")),
            *({"reasoning": {"summary": summary}} for summary in ("auto", "concise", "detailed")),
            *({"text": {"verbosity": verbosity}} for verbosity in ("low", "medium", "high")),
            *({"text": {"format": format}} for format in (
                {"type": "json_object"},
                {"type": "json_schema", "name": "x", "description": "x", "schema": GET_WEATHER["parameters"], "strict": True},
                {"type": "json_schema", "name": "x", "description": None, "schema": {}, "strict": None},
            )),
        ]:
            tiny.ask(RESPONSES, {"input": "x", "max_output_tokens": 1, **SHORT, **body})
        # With the aliases, a Response echoes the effort as the client asked for it, minimal included.
        aliased = self.serve(tiny_fixture(), "--openai-effort-aliases")
        for alias in ALIASES:
            aliased.ask(RESPONSES, {"input": "x", "max_output_tokens": 1, **SHORT, "reasoning": {"effort": alias}})
        for kind, model in [("muse", "Muse-Glimmer"), ("qwen4-fp8", "Qwen4")]:
            other = self.serve(small_model(kind))
            for effort in EFFORTS[model]:
                other.ask(RESPONSES, {"input": "x", "max_output_tokens": 1, "reasoning": {"effort": effort}})

    def the_examples_of_the_file(self) -> None:
        tiny = self.serve(tiny_fixture())
        for path, operations in PATHS.items():
            for operation in operations.values():
                if "requestBody" in operation:
                    example = operation["requestBody"]["content"]["application/json"]["example"]
                    self.assertEqual(SCHEMAS.check(example, body_of(path), closed=True).errors, [])
                    self.assertEqual(tiny.send("POST", path, {**example, **(SHORT if path.startswith("/v1") and path != COUNT else {})}).status, 200)

    def tokens_and_models(self) -> None:
        tiny = self.serve(tiny_fixture(), "--served-model-name", MODEL, "org/tiny", "--profile", "moe")
        tiny.ask("/tokenize", {"prompt": "x"})
        parts = ["x", "", "Hé", "x"]
        batch = tiny.ask("/tokenize", {"x_prompt_parts": parts, "return_token_strs": True}).json
        singles = [tiny.ask("/tokenize", {"prompt": part, "add_special_tokens": False, "return_token_strs": True}).json for part in parts]
        self.assertEqual(batch["x_part_lengths"], [item["count"] for item in singles])
        for key in ("tokens", "token_strs"):
            self.assertEqual(batch[key], [token for item in singles for token in item[key]])
        for extra in ({"prompt": "x"}, {"messages": [USER]}, {"add_special_tokens": True}):
            tiny.ask("/tokenize", {"x_prompt_parts": parts, **extra}, 400)
        tokens = tiny.ask("/tokenize", {**QUESTION, "return_token_strs": True}).json
        self.assertEqual(tiny.ask("/detokenize", {"tokens": tokens["tokens"]}).json["prompt"], "".join(tokens["token_strs"]))
        names = [model["id"] for model in tiny.send("GET", "/v1/models").json["data"]]
        self.assertEqual(names, [MODEL, "org/tiny"])
        for path in [*(f"/v1/models/{name}" for name in names), *(path for path, operations in PATHS.items() if "get" in operations and "{" not in path)]:
            for method in ("GET", "HEAD"):
                self.assertEqual(tiny.send(method, path).status, 200, f"{method} {path}")
        self.assertEqual(tiny.send("GET", "/openapi.json").body, DESCRIPTION.read_bytes())

    def refusals(self) -> None:
        tiny = self.serve(tiny_fixture(), "--max-body-bytes", "20000", "--strict-requests")
        for path, code in [("/", "not_found"), ("/v1/nothing", "not_found"), ("/v1/models/", "not_found"), ("/v1/models/%FF", "not_found"), ("/v1/models/nothing", "model_not_found")]:
            self.assertEqual(tiny.send("GET", path).json["error"]["code"], code, path)
        for status, request in [(400, b"hello\r\n\r\n"), (431, b"GET / HTTP/1.1\r\n" + b"X: x\r\n" * 101 + b"\r\n")]:
            with socket.create_connection(urlsplit(tiny.server.url).netloc.split(":"), 10) as connection:
                connection.sendall(request)
                answer = b"".join(iter(lambda: connection.recv(65536), b""))
            self.assertRegex(answer, rb"(?s)^HTTP/1.1 %d .*\r\nconnection: close\r\n.*\r\n\r\n$" % status)
        for path, operations in PATHS.items():
            path = path.replace("{id}", MODEL)
            for method in {"GET", "POST", "PUT", "DELETE"} - {verb.upper() for verb in operations}:
                reply = tiny.send(method, path)
                self.assertEqual(reply.status, 405, f"{method} {path}")
                self.assertEqual(reply.headers["allow"], "POST" if "post" in operations else "GET,HEAD")
        for path, body in REQUESTS.items():
            for status, code, bad in [
                (400, "invalid_json", b"{"),
                (400, "invalid_value", {**body, "model": 5}),
                (400, "unsupported_parameter", {**body, "unknown": 1}),
                (404, "model_not_found", {**body, "model": "nothing"}),
                (413, "request_too_large", {**body, "user": "x" * 20000}),
            ]:
                reply = tiny.send("POST", path, bad)
                self.assertEqual(reply.status, status, f"{path} {bad!r:.200}")
                if path not in (MESSAGES, COUNT):
                    self.assertEqual(reply.json["error"]["code"], code, f"{path} {bad!r:.200}")
        long = [1] * 4096
        picture = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}
        for path, code, body in [
            (CHAT, "unsupported_content", {"messages": [picture]}),
            (COMPLETIONS, "context_length_exceeded", {"prompt": long}),
        ]:
            self.assertEqual(tiny.ask(path, body, 400).json["error"]["code"], code)

    def the_key(self) -> None:
        guarded = self.serve(with_known_answers(), "--api-key", "secret")
        for path, operations in PATHS.items():
            for verb, operation in operations.items():
                path = path.replace("{id}", MODEL)
                body = REQUESTS.get(path)
                public = operation.get("security") == []
                self.assertEqual(guarded.send(verb.upper(), path, body).status, 200 if public else 401, path)
                self.assertEqual(guarded.send(verb.upper(), path, body, key="wrong").status, 200 if public else 401, path)
                self.assertEqual(guarded.send(verb.upper(), path, body, key="secret").status, 200, path)

    def half_a_request(self) -> None:
        server = self.serve(tiny_fixture(), "--client-timeout", "1")
        for path in REQUESTS:
            with socket.create_connection(urlsplit(server.server.url).netloc.split(":"), 10) as connection:
                connection.sendall(f"POST {path} HTTP/1.1\r\nHost: x\r\nAnthropic-Version: 2023-06-01\r\nContent-Length: 9\r\n\r\n{{".encode())
                response = http.client.HTTPResponse(connection, method="POST")
                response.begin()
                reply = Reply(response.status, {name.lower(): value for name, value in response.getheaders()}, response.read())
            self.assertEqual((reply.status, server._check("POST", path, reply)), (408, []))

    def a_full_queue_and_the_end(self) -> None:
        one = self.serve(tiny_fixture(), "--max-concurrency", "1", "--slots", "1", "--queue-capacity", "1", "--shutdown-grace", "2")
        generating = [path for path in REQUESTS if path.startswith("/v1") and path != COUNT]
        endless = {**LONG, "stream": True}
        with ThreadPoolExecutor(2) as pool:
            running = pool.submit(one.ask, CHAT, {"messages": [USER], **endless})
            wait_until(lambda: one.send("GET", "/healthz").json["active"] == 1)
            waiting = pool.submit(one.ask, RESPONSES, {"input": "x", **endless})
            wait_until(lambda: one.send("GET", "/healthz").json["queue_depth"] == 1)
            for path in generating:
                self.assertEqual(one.ask(path, REQUESTS[path], 429).headers["retry-after"], "1")

            one.server.terminate()
            wait_until(lambda: one.send("GET", "/healthz").status == 503)
            self.assertEqual(one.send("GET", "/healthz").json, {"status": "draining"})
            for path in generating:
                self.assertEqual(one.ask(path, REQUESTS[path], 529 if path == MESSAGES else 503).headers["connection"], "close")
            self.assertEqual(json.loads(running.result().events[-1][1])["error"]["code"], "shutting_down")
            self.assertEqual(waiting.result().events[-1][0], "response.failed")
        self.assertEqual(one.server.wait(), 0)

    def a_long_wait(self) -> None:
        """Whoever waits for a slot for longer than `--queue-timeout`. A stream has begun by then, and says so at its end."""
        one = self.serve(tiny_fixture(), "--max-concurrency", "1", "--slots", "1", "--queue-timeout", "1", "--shutdown-grace", "0")
        generating = [path for path in REQUESTS if path.startswith("/v1") and path != COUNT]
        with ThreadPoolExecutor(1 + 2 * len(generating)) as pool:
            running = pool.submit(one.ask, CHAT, {"messages": [USER], **LONG, "stream": True})
            wait_until(lambda: one.send("GET", "/healthz").json["active"] == 1)
            # All at once: that one takes a second, and the answer they wait for several.
            waiting = [(path, stream, pool.submit(one.ask, path, {**REQUESTS[path], "stream": stream}, 200 if stream else 529 if path == MESSAGES else 503)) for path in generating for stream in (False, True)]
            for path, stream, reply in waiting:
                self.assertEqual(self.code_of(path, stream, reply.result()), "overloaded_error" if path == MESSAGES else "server_error" if path == RESPONSES and stream else "queue_timeout")
            one.server.terminate()
            running.result()
        self.assertEqual(one.server.wait(), 0)

    def code_of(self, path: str, stream: bool, reply: Reply) -> str:
        """The error that a request ended with. In a stream it is the last event, and `/v1/responses` has codes of its own.
        Anthropic's API has none: there it is the type of the error."""
        said = json.loads(reply.events[-1][1]) if stream else reply.json
        return (said["response"]["error"] if path == RESPONSES and stream else said["error"])["type" if path == MESSAGES else "code"]

    def the_self_check(self) -> None:
        self.assertEqual(self.serve(tiny_fixture()).send("POST", "/selfcheck").status, 404)
        artifact = with_known_answers()
        # An answer that ends because its logits are not numbers is as wrong as one with other tokens.
        for change in (turned, lambda norm, _: b"\xff" * len(norm)):
            server = self.serve(artifact)
            self.assertEqual(server.send("POST", "/selfcheck").json["status"], "passed")
            with final_norm(artifact, change):
                self.assertEqual(server.send("POST", "/selfcheck").json["error"]["code"], "self_check_failed")
                self.assertEqual(server.server.wait(), 9)

    def a_wrong_answer(self) -> None:
        """It ends all that is open: the requests of every kind, and a self-check that waits for the one that finds it."""
        artifact = with_known_answers()
        endless = {path: {**body, **LONG, "max_output_tokens" if path == RESPONSES else "max_tokens": 4000} for path, body in REQUESTS.items() if path.startswith("/v1") and path != COUNT}
        ways = [(path, stream) for path in endless for stream in (False, True)]
        full = self.serve(artifact, "--max-concurrency", str(len(ways) + 1), "--slots", str(len(ways) + 1))
        one_more = http.client.HTTPConnection(urlsplit(full.server.url).netloc, timeout=60)
        with ThreadPoolExecutor(len(ways) + 2) as pool, contextlib.closing(one_more):
            one_more.request("POST", CHAT, json.dumps(endless[CHAT]), {"Content-Type": "application/json"})
            running = [pool.submit(full.ask, path, {**endless[path], "stream": stream}, 200 if stream else 500) for path, stream in ways]
            wait_until(lambda: full.send("GET", "/healthz").json["active"] == len(ways) + 1)
            # One of the two waits for a slot, and the other for that one.
            checks = [pool.submit(full.send, "POST", "/selfcheck") for _ in range(2)]
            wait_until(lambda: full.send("GET", "/healthz").json["queue_depth"] == 1)
            with final_norm(artifact, turned):
                one_more.close()
                self.assertEqual(sorted(check.result().json["error"]["code"] for check in checks), ["device_fault", "self_check_failed"])
                for (path, stream), reply in zip(ways, running):
                    self.assertEqual(self.code_of(path, stream, reply.result()), "api_error" if path == MESSAGES else "server_error" if path == RESPONSES and stream else "device_fault")
                self.assertEqual(full.server.wait(), 9)

    def no_numbers(self) -> None:
        """A request whose logits are not numbers ends alone. With the fourth in a row the server ends too."""
        artifact = damaged(tiny_fixture())
        for stream in (False, True):
            broken = self.serve(artifact)
            for path in (CHAT, COMPLETIONS, RESPONSES, CHAT):
                self.assertEqual(broken.send("GET", "/healthz").status, 200)
                reply = broken.ask(path, {**REQUESTS[path], "stream": stream}, 200 if stream else 500)
                self.assertEqual(self.code_of(path, stream, reply), "server_error" if path == RESPONSES and stream else "numeric_fault")
            self.assertEqual(broken.server.wait(), 9)


if __name__ == "__main__":
    unittest.main()
