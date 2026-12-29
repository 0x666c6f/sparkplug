"""Both clients against the real server."""
import asyncio
import gc
import json
import re
import socket
import ssl
import subprocess
import threading
import time
import unittest
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, List, Literal, Set, get_args, get_origin, get_type_hints
from unittest import mock
from urllib.parse import urlsplit

from support import CLIENTS, DESCRIPTION, PYTHON, Server, Stub, call, for_each_client, forward, new_directory, reply, scripted_model, stream, tiny_fixture, wait_until

import sparkplug_client
from schema import Schemas
from sparkplug_client import (
    ApiError,
    AsyncClient,
    AuthenticationError,
    BadRequestError,
    Client,
    ContextLengthError,
    NotFoundError,
    RequestTooLargeError,
    TimedOut,
    ToolCall,
    TransportError,
    UnavailableError,
    UnsupportedError,
    _options,
)
from sparkplug_client._core import Core
from test_openapi import CHAT, COMPLETIONS, RESPONSES, WEATHER, body_of, fields
from test_retries import chunk

SCHEMAS = Schemas(json.loads(DESCRIPTION.read_text()))
# The letter `a`, up to the end of the budget or the context.
LONG = {"temperature": 0, "logit_bias": {113: 100}}


def get_weather(city: str) -> str:
    """The weather in a city."""
    return f"18 °C in {city}"


def without_ids(value: Any) -> Any:
    """A reply without what is different each time: ids and times, and what came from the cache."""
    if isinstance(value, dict):
        changing = {"id", "call_id", "created", "created_at", "completed_at", "cached_tokens"}
        return {name: without_ids(member) for name, member in value.items() if name not in changing}
    return [without_ids(member) for member in value] if isinstance(value, list) else value


class Answers(unittest.TestCase):
    """What the clients ask for and what they make of the answers."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.weather = Server(scripted_model(**WEATHER))
        cls.addClassCleanup(cls.weather.stop)
        cls.tiny = Server(tiny_fixture())
        cls.addClassCleanup(cls.tiny.stop)

    @for_each_client
    def test_a_chat(self, kind):
        client = kind(self.weather.url)
        answer = call(client, "chat", "Weather?", tools=[get_weather])
        self.assertEqual((answer.text, answer.reasoning, answer.finish_reason), ("", "I need the weather.", "tool_calls"))
        self.assertEqual([(c.name, c.arguments, c.kwargs()) for c in answer.tool_calls], [("get_weather", '{"city": "Paris"}', {"city": "Paris"})])
        messages = [{"role": "user", "content": "Weather?"}, answer.message, *answer.run_tools([get_weather])]
        self.assertEqual(messages[2], {"role": "tool", "tool_call_id": answer.tool_calls[0].id, "name": "get_weather", "content": "18 °C in Paris"})
        answer = call(client, "chat", messages, tools=[get_weather])
        self.assertEqual((answer.text, answer.tool_calls, answer.finish_reason), ("It is 18 °C and clear in Paris.", [], "stop"))
        self.assertGreater(answer.usage.cached_tokens, 100, "the conversation until then was in the cache")
        self.assertEqual(answer.usage.total_tokens, answer.usage.prompt_tokens + answer.usage.completion_tokens)

    @for_each_client
    def test_a_response(self, kind):
        client = kind(self.weather.url)
        answer = call(client, "respond", "Weather?", tools=[get_weather], instructions="Be brief.")
        self.assertEqual((answer.text, answer.reasoning, answer.status), ("", "I need the weather.", "completed"))
        items = [{"role": "user", "content": "Weather?"}, *answer.output, *answer.run_tools([get_weather])]
        self.assertEqual(items[-1], {"type": "function_call_output", "call_id": answer.tool_calls[0].id, "output": "18 °C in Paris"})
        answer = call(client, "respond", items, tools=[get_weather], instructions="Be brief.")
        self.assertEqual((answer.text, answer.tool_calls), ("It is 18 °C and clear in Paris.", []))
        self.assertGreater(answer.usage.cached_tokens, 100)

    def test_complete_arguments_can_still_belong_to_an_incomplete_response(self):
        # The last token of WEATHER closes the JSON. One more token would end the turn.
        options = dict(tools=[get_weather], temperature=0, max_output_tokens=len(WEATHER["user"]))
        client = Client(self.weather.url, require_complete_batch=True)
        cut = client.respond("Weather?", **options)
        self.assertEqual((cut.status, cut.tool_calls[0].kwargs()), ("incomplete", {"city": "Paris"}))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            cut.run_tools([get_weather])
        ordinary = Client(self.weather.url).respond("Weather?", **options)
        self.assertEqual(ordinary.run_tools([get_weather])[0]["output"], "18 °C in Paris")

    @for_each_client
    def test_a_stream_adds_up_to_the_whole_answer(self, kind):
        for server, method, prompt, options in [
            (self.weather, "chat", "Weather?", {"tools": [get_weather], "logprobs": True, "top_logprobs": 1}),
            (self.weather, "chat", "Weather?", {"tools": [get_weather], "max_tokens": 8}),
            (self.weather, "respond", "Weather?", {"tools": [get_weather]}),
            (self.weather, "respond", "Weather?", {"tools": [get_weather], "max_output_tokens": 8}),
            (self.tiny, "chat", "Hi", {"max_tokens": 20, "seed": 7}),
            (self.tiny, "chat", "Hi", {"max_tokens": 9, "seed": 7, "n": 3, "logprobs": True}),
            (self.tiny, "complete", "Hi", {"max_tokens": 20, "seed": 7, "logprobs": 2}),
            (self.tiny, "complete", ["Hi", "Ho"], {"seed": 7, "n": 2}),
            (self.tiny, "respond", "Hi", {"max_output_tokens": 20, "seed": 7, "include": ["message.output_text.logprobs"]}),
        ]:
            client = kind(server.url)
            whole = call(client, method, prompt, **options)
            pieces, streamed = call(client, f"{method}_stream", prompt, **options)
            self.assertEqual(without_ids(streamed.raw), without_ids(whole.raw), f"{method} {options}")
            self.assertGreater(len(pieces), 2)
            first = [piece for piece in pieces if getattr(piece, "index", 0) == 0]
            self.assertEqual("".join(piece.text for piece in first), whole.text)
            self.assertEqual("".join(piece.reasoning for piece in first), getattr(whole, "reasoning", ""))

    def test_the_answer_so_far(self):
        with Client(self.tiny.url).chat_stream("Hi", max_tokens=5, **LONG) as answers:
            self.assertIsNone(answers.answer)
            text = ""
            for piece in answers:
                text += piece.text
                self.assertEqual((answers.answer.text, answers.answer.finish_reason), (text, "length" if piece.finish_reason or not piece.raw["choices"] else None))
        self.assertEqual(text, "aaaaa")
        self.assertEqual(answers.answer.usage.completion_tokens, 5)
        self.assertEqual(Client(self.tiny.url).chat_stream("Hi", max_tokens=5, **LONG).read().text, "aaaaa")

    @for_each_client
    def test_the_rest(self, kind):
        client = kind(self.tiny.url)
        tokens = call(client, "tokenize", "Hi there", return_token_strs=True)
        self.assertEqual((tokens.count, tokens.max_model_len), (len(tokens.tokens), 4096))
        self.assertEqual("".join(tokens.token_strs), "<s>Hi there")
        self.assertEqual(call(client, "detokenize", tokens.tokens), "<s>Hi there")
        chat = {"tools": [get_weather], "reasoning_effort": "none"}
        of_chat = call(client, "tokenize", [{"role": "user", "content": "Hi"}], **chat).count
        self.assertEqual(of_chat, call(client, "chat", "Hi", max_tokens=1, **chat).usage.prompt_tokens)
        self.assertEqual([model.id for model in call(client, "models")], ["nemochonk-nano"])
        self.assertEqual(call(client, "model", "nemochonk-nano").max_model_len, 4096)
        self.assertEqual(call(client, "health")["status"], "ready")
        self.assertIn("sparkplug_requests_total", call(client, "metrics"))

    def test_an_async_client_answers_many_at_once(self):
        async def ask() -> Any:
            client = AsyncClient(self.tiny.url)
            return await asyncio.gather(*(client.chat("Hi", max_tokens=n, **LONG) for n in range(1, 9)))

        self.assertEqual([answer.text for answer in asyncio.run(ask())], ["a" * n for n in range(1, 9)])

    def test_what_is_sent_is_as_the_file_describes_it(self):
        def other(name: str, count: int = 1, tags: "List[str]" = ()) -> None:
            """Another tool."""

        flat = {"type": "function", "name": "flat", "parameters": {"type": "object", "properties": {}}}
        nested = {"type": "function", "function": {"name": "nested"}}
        tools = {"tools": [get_weather, other, flat, nested], "tool_choice": other}
        everything = {"temperature": 0, "top_p": 1, "top_k": 1, "min_p": 0, "seed": 1, "stop": ["x"], "ignore_eos": True, "logit_bias": {2: 1}, "presence_penalty": 0,
                      "frequency_penalty": 0, "repetition_penalty": 1, "user": "x", "metadata": {}, "store": False, "x_mtp_k": 0, "x_cache": "bypass",
                      "prompt_cache_key": "x", "prompt_cache_retention": "24h", "x_cache_priority": "high", "x_cache_ttl_s": 60}
        with Stub(forward(self.tiny)) as stub:
            for kind in CLIENTS:
                client = kind(stub.url)
                # An answer that has to be a call ends when it is complete.
                ends = {**everything, "ignore_eos": False}
                call(client, "chat", "Hi", max_tokens=1, prediction="Ho", reasoning_effort="low", n=2, logprobs=True, top_logprobs=1, **tools, **ends)
                call(client, "chat_stream", [{"role": "user", "content": "Hi"}], max_completion_tokens=1, parallel_tool_calls=False, **tools)
                call(client, "complete", [[1, 2], [3]], max_tokens=1, n=1, best_of=1, echo=True, suffix="", add_special_tokens=False, **everything)
                call(client, "complete_stream", "Hi", logprobs=1)
                call(client, "respond", "Hi", max_output_tokens=1, reasoning={"effort": "low"}, text={"verbosity": "low"}, **tools, **ends)
                call(client, "respond_stream", [{"role": "user", "content": "Hi"}], instructions="x", max_output_tokens=1, **tools)
                call(client, "tokenize", "Hi", add_special_tokens=False)
                call(client, "tokenize", [{"role": "user", "content": "Hi"}], **tools)
                call(client, "detokenize", [1])
        posts = [request for request in stub.received if request.body]
        self.assertEqual(len(posts), 18)
        for request in posts:
            self.assertEqual(SCHEMAS.check(request.json, body_of(request.path), closed=request.path != "/tokenize").errors, [], request.json)

    def test_every_field_of_the_file_is_an_option(self):
        own = {"extra"}  # Not a field: it has fields in it.
        made = {"stream", "stream_options"}  # By the method that is called.
        for path, options, argument in [
            (CHAT, _options.ChatOptions, "messages"), (COMPLETIONS, _options.CompletionOptions, "prompt"), (RESPONSES, _options.ResponseOptions, "input"),
        ]:
            self.assertEqual(options.__optional_keys__ - own, fields(body_of(path)).keys() - made - {argument}, path)

    def test_the_options_have_the_values_of_the_file(self):
        """A type checker goes by these: one that is not there cannot be used, and one that is too many is refused by the server."""

        def values(hint: Any) -> "Set[Any]":
            return set(get_args(hint)) if get_origin(hint) is Literal else set().union(*map(values, get_args(hint)))

        def listed(schema: Any) -> "Set[Any]":
            counted = range(schema["minimum"], schema["maximum"] + 1) if "maximum" in schema else ()
            return set(schema.get("enum", counted)).union(*map(listed, schema.get("anyOf", []))) - {None}

        found = set()
        for path, options in [(CHAT, _options.ChatOptions), (COMPLETIONS, _options.CompletionOptions), (RESPONSES, _options.ResponseOptions)]:
            described = fields(body_of(path))
            for name, hint in get_type_hints(options).items():
                if values(hint):
                    self.assertEqual(values(hint), listed(SCHEMAS.at(described[name])), f"{path} {name}")
                    found.add(name)
        self.assertEqual(found, {"tool_choice", "reasoning_effort", "x_cache", "x_cache_priority", "x_mtp_k"})

    @for_each_client
    def test_half_a_character(self, kind):
        """A model can write half of a surrogate pair into the arguments of a call, and what a tool makes of it goes into the next
        request. JSON cannot have it, and the server would refuse the whole conversation from then on."""
        client = kind(self.tiny.url)
        for text, sent in [("a\ud83d", "a\ufffd"), ("\ude00b", "\ufffdb"), ("\ud83d\ude00", "\U0001f600"), ("\ufeff\ud83d\U0001f600", "\ufeff\ufffd\U0001f600")]:
            self.assertEqual(call(client, "tokenize", text), call(client, "tokenize", sent))
            said = ToolCall("a", "f", json.dumps({"x": text})).kwargs()["x"]
            self.assertEqual(call(client, "tokenize", [{"role": "user", "content": said}]), call(client, "tokenize", [{"role": "user", "content": sent}]))

    def test_options_are_checked_by_name(self):
        client = Client(self.tiny.url)
        for method, option, hint in [
            ("chat", "max_token", "did you mean `max_tokens`?"), ("chat", "stream", "`chat_stream` gives the answer as it is written"),
            ("complete", "tools", "`complete` has no option `tools`"), ("respond", "max_tokens", "did you mean `max_output_tokens`?"),
            ("tokenize", "add_special_token", "did you mean `add_special_tokens`?"), ("tokenize", "tools", "give it the messages of the conversation in a list"),
            ("tokenize", "stream", "`tokenize` has no option `stream`"),
        ]:
            with self.assertRaisesRegex(TypeError, re.escape(hint) + "$"):
                getattr(client, method)("Hi", **{option: 1})
        with self.assertRaises(BadRequestError) as caught:
            client.chat("Hi", extra={"temperature": 5})
        self.assertEqual(caught.exception.param, "temperature")


class Errors(unittest.TestCase):
    @for_each_client
    def test_each_error_has_its_type(self, kind):
        picture = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]
        with Server(tiny_fixture()) as server:
            client = kind(server.url)
            for expected, status, code, param, method, args, options in [
                (BadRequestError, 400, "invalid_value", "temperature", "chat", ["Hi"], {"temperature": 5}),
                (UnsupportedError, 400, "unsupported_content", "messages", "chat", [picture], {}),
                (UnsupportedError, 400, "unsupported_parameter", "previous_response_id", "respond", ["Hi"], {"previous_response_id": "x"}),
                (ContextLengthError, 400, "context_length_exceeded", "prompt", "complete", [[1] * 5000], {}),
                (NotFoundError, 404, "model_not_found", "model", "chat", ["Hi"], {"model": "x"}),
                (NotFoundError, 404, "model_not_found", "model", "model", ["a/b c"], {}),
            ]:
                for name in [method] + [f"{method}_stream"] * hasattr(client, f"{method}_stream"):
                    with self.assertRaises(expected) as caught:
                        call(client, name, *args, **options)
                    e = caught.exception
                    self.assertIs(type(e), expected)
                    self.assertEqual((e.status, e.code, e.param, e.type, e.answer), (status, code, param, "invalid_request_error", None))
                    self.assertEqual(str(e), f"{e.message} ({status} {code})")

    @for_each_client
    def test_the_key(self, kind):
        with Server(tiny_fixture(), "--api-key", "s3cret") as server:
            with self.assertRaises(AuthenticationError):
                call(kind(server.url), "models")
            client = kind(server.url, api_key="wr0ng")
            with self.assertRaises(AuthenticationError) as caught:
                call(client, "chat", "Hi")
            self.assertNotIn("wr0ng", repr(caught.exception) + str(caught.exception) + repr(client))
            self.assertEqual(call(kind(server.url, api_key="s3cret"), "chat", "Hi", max_tokens=1).usage.completion_tokens, 1)

    @for_each_client
    def test_a_body_that_is_too_large(self, kind):
        # The server answers after the first bytes and closes, while the client is still sending.
        with Server(tiny_fixture(), "--max-body-bytes", "1024") as server:
            with self.assertRaises(RequestTooLargeError):
                call(kind(server.url), "chat", "x" * 20_000_000)

    @for_each_client
    def test_a_server_that_is_shutting_down(self, kind):
        with Server(tiny_fixture(), "--shutdown-grace", "2") as server:
            running = Client(server.url).chat_stream("Hi", **LONG)
            next(piece for piece in running if piece.text)
            server.terminate()
            wait_until(lambda: Client(server.url).health() == {"status": "draining"})
            with self.assertRaises(UnavailableError):
                call(kind(server.url, retries=0), "chat", "Hi", model="nemochonk-nano")
            with self.assertRaises(UnavailableError) as caught:
                running.read()
            self.assertRegex(caught.exception.answer.text, "^a+$", "what had arrived")
            self.assertEqual(server.wait(), 0)

    @for_each_client
    def test_nobody_there(self, kind):
        with Stub(b"") as stub:
            pass  # Its port is free again.
        with self.assertRaisesRegex(TransportError, "could not connect to 127.0.0.1:"):
            call(kind(stub.url), "health")

    @for_each_client
    def test_a_connection_that_does_not_come_about(self, kind):
        # There is room for one that nobody has accepted yet. The next one gets no answer at all.
        with socket.create_server(("127.0.0.1", 0), backlog=0) as listener, socket.create_connection(listener.getsockname()):
            client = kind(f"http://127.0.0.1:{listener.getsockname()[1]}", connect_timeout=0.2)
            with self.assertRaisesRegex(TimedOut, r"^could not connect to 127\.0\.0\.1:\d+: nothing happened for 0\.2 s$"):
                call(client, "health")

    @for_each_client
    def test_something_else_there(self, kind):
        for answer, message in [
            (b"SSH-2.0-OpenSSH\r\n", "this is not an HTTP server"),
            (reply(200, b"<html>"), "this is not a sparkplug server: it answers b'<html>'"),
            (reply(200, b"{}")[:-1], "in the middle of its answer"),
            (b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", "is not the size of a chunk"),
        ]:
            with Stub(answer) as stub, self.assertRaisesRegex(TransportError, re.escape(message)):
                call(kind(stub.url), "health")
        with Stub(reply(502, b"<h1>Bad\n gateway</h1>")) as stub, self.assertRaisesRegex(ApiError, r"^<h1>Bad gateway</h1> \(502\)$"):
            call(kind(stub.url), "health")

    @for_each_client
    def test_a_server_that_says_nothing(self, kind):
        def silent(connection: Any, received: Any) -> None:
            connection.recv(1)  # Until the client goes.

        def stops(connection: Any, received: Any) -> None:
            connection.sendall(stream({"type": "response.created", "response": {"output": [], "status": "in_progress", "usage": None}}))
            connection.recv(1)

        for answer, method, *arguments in [(silent, "health"), (stops, "respond_stream", "Hi")]:
            with Stub(answer) as stub, self.assertRaisesRegex(TimeoutError, "nothing happened for 0.1 s") as caught:
                call(kind(stub.url, timeout=0.1, model="m"), method, *arguments)
            self.assertIsInstance(caught.exception, TimedOut)

    @for_each_client
    def test_a_server_that_takes_its_time(self, kind):
        """The comments that come until the first token is there are signs of life."""

        def slowly(connection: Any, received: Any) -> None:
            connection.sendall(stream())
            for _ in range(5):
                time.sleep(0.3)
                connection.sendall(b": keep-alive\n\n")
            connection.sendall(stream(chunk("x", "stop"), "[DONE]").partition(b"\r\n\r\n")[2])

        with Stub(slowly) as stub:
            self.assertEqual(call(kind(stub.url, timeout=1, model="m"), "chat_stream", "Hi")[1].text, "x")

    @for_each_client
    def test_https(self, kind):
        directory = new_directory()
        key, certificate = directory / "key.pem", directory / "certificate.pem"
        subprocess.run(["openssl", "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes", "-keyout", key, "-out", certificate,
                        "-days", "2", "-subj", "/CN=localhost", "-addext", "subjectAltName=IP:127.0.0.1"], check=True, capture_output=True)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(certificate, key)
        with Stub(reply(200, {"status": "ready"}), tls=context) as stub:
            trusting = kind(stub.url, ssl_context=ssl.create_default_context(cafile=str(certificate)))
            self.assertEqual(call(trusting, "health"), {"status": "ready"})
            with self.assertRaisesRegex(TransportError, "certificate verify failed"):
                call(kind(stub.url), "health")

    def test_the_address(self):
        with Stub(reply(200, {})) as stub:
            for ending, path in [
                ("", "/healthz"), ("/", "/healthz"), ("/v1", "/healthz"), ("/v1/", "/healthz"), ("/gpu/v1", "/gpu/healthz"), ("//v1", "/healthz"), ("/v1//", "/healthz"),
                ("/a b/v1", "/a%20b/healthz"), ("/a%20b", "/a%20b/healthz"), ("/é/日", "/%C3%A9/%E6%97%A5/healthz"), ("/~me;a=1", "/~me;a=1/healthz"),
            ]:
                Client(stub.url + ending).health()
                self.assertEqual(stub.received[-1].path, path)
        for wrong in ("127.0.0.1:8000", "ftp://x", "http://", "http://x/?a=b", "http://me:pw@x", "http://a..b", f"http://{'a' * 64}.example", "http://x:65536"):
            with self.assertRaises(ValueError):
                Client(wrong)
        with self.assertRaises(ValueError):
            Client(api_key="a\nb")
        with self.assertRaisesRegex(TransportError, "^could not connect to 127.0.0.1:0: "):  # And not to 80.
            Client("http://127.0.0.1:0").health()

    @for_each_client
    def test_a_name_with_letters_of_its_own(self, kind):
        with Stub(reply(200, {})) as stub:
            port = urlsplit(stub.url).port
            found = [(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP, "", ("127.0.0.1", port))]
            for name, sent in [("Bücher.example", "xn--bcher-kva.example"), ("例え.example", "xn--r8jz45g.example"), ("Plain.example", "Plain.example")]:
                with mock.patch.object(socket, "getaddrinfo", return_value=found) as asked:
                    self.assertEqual(call(kind(f"http://{name}:{port}/v1"), "health"), {})
                self.assertEqual(asked.call_args[0][0], sent.lower())
                self.assertIn(f"\r\nHost: {sent}:{port}\r\n", stub.received[-1].head)

    @for_each_client
    def test_times_that_are_none(self, kind):
        """No time at all is a mistake. More than the system can count is no limit, and must not become a few milliseconds."""
        for name in ("timeout", "connect_timeout"):
            for seconds in (0, -1, float("nan")):
                with self.assertRaisesRegex(ValueError, f"^{name} is a number of seconds above 0, or None to wait for ever, not {seconds}$"):
                    kind(**{name: seconds})

        def later(connection: Any, received: Any) -> None:
            time.sleep(0.05)
            connection.sendall(reply(200, {}))

        with Stub(later) as stub:
            for seconds in (None, float("inf"), 1e12, (2**32 + 4) / 1000):
                self.assertEqual(call(kind(stub.url, timeout=seconds, connect_timeout=seconds), "health"), {})

    @for_each_client
    def test_a_newer_server(self, kind):
        """What it says that this client does not know is no error, and is there in `raw`."""
        details = {"prompt_tokens_details": {"cached_tokens": 0, "new": 0}, "completion_tokens_details": {"reasoning_tokens": 0}}
        usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2, **details, "new": 0}
        choice = {"index": 0, "message": {"role": "assistant", "content": "x", "new": 0}, "logprobs": None, "finish_reason": "new", "new": 0}
        whole = {"choices": [choice], "usage": usage, "new": 0}
        response = {"output": [{"type": "new"}, {"type": "message", "content": [{"type": "output_text", "text": "x"}]}], "status": "completed", "usage": None, "new": 0}
        for body, method, *arguments in [
            (whole, "chat", "Hi"), (response, "respond", "Hi"), ({"count": 1, "tokens": [1], "token_strs": None, "max_model_len": 8, "new": 0}, "tokenize", "Hi"),
            ({"data": [{"id": "m", "max_model_len": 8, "new": 0}], "new": 0}, "models"),
        ]:
            with Stub(reply(200, body)) as stub:
                answer = call(kind(stub.url, model="m"), method, *arguments)
            if hasattr(answer, "raw"):
                self.assertEqual((answer.text, answer.raw["new"]), ("x", 0))
        events = [{"type": "response.new", "new": 0}, {"type": "response.completed", "response": response}]
        for method, answers in [("chat_stream", [{**chunk("x", "new"), "new": 0}, "[DONE]"]), ("respond_stream", events)]:
            with Stub(stream(*answers)) as stub:
                self.assertEqual(call(kind(stub.url, model="m"), method, "Hi")[1].text, "x")

    def test_a_model_without_a_name(self):
        """An environment variable that is empty, say. It is as if there were none."""
        with Stub(reply(200, {"data": [{"id": "found", "max_model_len": 1}]}), reply(200, {"choices": [{"text": "x"}]})) as stub:
            Client(stub.url, model="").complete("Hi")
        self.assertEqual(stub.received[-1].json["model"], "found")

    def test_the_model_goes_when_it_has_just_been_found(self):
        """Another thread has been told at this very moment that there is no such model. This one asks with the name that it has got."""

        class Forgetful(Core):
            _found_model = property(lambda self: None, lambda self, name: None)

        with Stub(reply(200, {"data": [{"id": "found", "max_model_len": 1}]}), reply(200, {"choices": [{"text": "x"}]})) as stub:
            client = Client(stub.url)
            client._core.__class__ = Forgetful
            client.complete("Hi")
        self.assertEqual(stub.received[-1].json["model"], "found")

    def test_the_model_is_looked_up_again_when_it_has_gone(self):
        def models(name: str) -> bytes:
            return reply(200, {"object": "list", "data": [{"id": name, "max_model_len": 1}]})

        gone = reply(404, {"error": {"message": "No.", "type": "x", "code": "model_not_found", "param": "model"}})
        whole = reply(200, {"choices": [{"index": 0, "text": "x", "logprobs": None, "finish_reason": "stop"}]})
        with Stub(models("old"), gone, models("new"), whole) as stub:
            client = Client(stub.url)
            with self.assertRaises(NotFoundError):
                client.complete("Hi")
            self.assertEqual(client.complete("Hi").text, "x")
            self.assertEqual([r.json["model"] for r in stub.received if r.body], ["old", "new"])


class Reading(unittest.TestCase):
    def test_a_slow_reader_holds_the_server_back(self):
        count = 10_000

        def flood(connection: Any, received: Any) -> None:
            connection.sendall(stream(chunk("")))
            for n in range(count):
                connection.sendall(b"data: %s\n\n" % json.dumps(chunk(f"{n} " + "x" * 2000)).encode())
            connection.sendall(b"data: %s\n\ndata: [DONE]\n\n" % json.dumps(chunk("", "stop")).encode())

        async def read(client: AsyncClient) -> List[int]:
            pieces = client.chat_stream("Hi")
            await pieces.__anext__()
            await asyncio.sleep(0.2)
            self.assertLess(len(pieces._reply._connection._received), 1_000_000, "of 20 MB")
            return [int(piece.text.split()[0]) async for piece in pieces if piece.text]

        with Stub(flood) as stub:
            self.assertEqual(asyncio.run(read(AsyncClient(stub.url, model="m", timeout=10))), list(range(count)))

    def test_only_one_task_reads_a_stream(self):
        """The second one gets an error, and the first one its answer."""

        async def read_twice(client: AsyncClient, begun: bool) -> Any:
            pieces = client.chat_stream("Hi")
            if begun:
                await pieces.__anext__()
            return await asyncio.gather(pieces.read(), pieces.read(), return_exceptions=True)

        def slowly(connection: Any, received: Any) -> None:
            connection.sendall(stream(chunk("Hel")))
            time.sleep(0.1)
            connection.sendall(stream(chunk("lo", "stop"), "[DONE]").partition(b"\r\n\r\n")[2])

        for begun in (True, False):
            with Stub(slowly) as stub:
                first, second = asyncio.run(asyncio.wait_for(read_twice(AsyncClient(stub.url, model="m"), begun), 10))
            self.assertEqual((first.text, len(stub.received)), ("Hello", 1))
            self.assertEqual(repr(second), "RuntimeError('another task waits for the next piece of this stream')")

    def test_only_one_thread_reads_a_stream(self):
        """At a time, that is: one may go on where another has stopped."""
        go_on = threading.Event()

        def in_two_parts(connection: Any, received: Any) -> None:
            connection.sendall(stream(chunk("Hel")))
            go_on.wait(10)
            connection.sendall(stream(chunk("lo", "stop"), "[DONE]").partition(b"\r\n\r\n")[2])

        with Stub(in_two_parts) as stub, ThreadPoolExecutor(1) as other:
            pieces = Client(stub.url, model="m").chat_stream("Hi")
            self.assertEqual(next(pieces).text, "Hel")
            reading = other.submit(pieces.read)
            wait_until(pieces._waiting.locked)
            with self.assertRaisesRegex(RuntimeError, "^another thread waits for the next piece of this stream$"):
                next(pieces)
            go_on.set()
            self.assertEqual(reading.result(10).text, "Hello")
            self.assertEqual(list(pieces), [])


class Leaving(unittest.TestCase):
    """Closing a stream cancels the request. The server has one slot here, so whoever comes next can only
    be answered when it is free."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.server = Server(tiny_fixture(), "--max-concurrency", "1", "--slots", "1", "--queue-capacity", "1")
        cls.addClassCleanup(cls.server.stop)
        cls.client = Client(cls.server.url, model="nemochonk-nano")

    def setUp(self) -> None:
        self.begin()

    def begin(self) -> None:
        """Waits until the server has nothing to do, and notes how many requests it has cancelled so far."""
        wait_until(lambda: self.client.health()["active"] == 0)
        self.cancelled = self.count("cancelled")

    def count(self, outcome: str) -> int:
        return int(re.search(rf'^sparkplug_requests_total{{outcome="{outcome}"}} (\d+)$', self.client.metrics(), re.MULTILINE)[1])

    def assert_the_slot_is_free(self) -> None:
        """The server has cancelled the one request, and answers the next. The answer that was left would have
        gone on for a minute, and would then count as completed."""
        wait_until(lambda: self.client.health()["active"] == 0 and self.count("cancelled") == self.cancelled + 1)
        self.assertEqual(self.client.chat("Hi", max_tokens=2, **LONG).text, "aa")

    def endless(self) -> Any:
        """A stream of which some has arrived."""
        stream = self.client.chat_stream("Hi", **LONG)
        self.addCleanup(stream.close)  # If a test fails, the next one gets the slot all the same.
        next(piece for piece in stream if piece.text)  # The first piece has none: it says whose text it is.
        self.assertEqual(self.client.health()["active"], 1)
        return stream

    def test_close(self):
        stream = self.endless()
        stream.close()
        self.assert_the_slot_is_free()
        self.assertEqual(list(stream), [])
        self.assertRegex(stream.answer.text, "^a+$")
        stream.close()

    def test_the_end_of_a_with_statement(self):
        with self.endless() as stream:
            next(stream)
        self.assert_the_slot_is_free()

    def test_leaving_a_loop(self):
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            for piece in self.client.chat_stream("Hi", **LONG):
                break
            gc.collect()  # CPython does it without this.
        self.assertEqual(warned, [], "the stream has closed the connection itself")
        self.assert_the_slot_is_free()

    def test_another_thread_closes_it(self):
        stream, got = self.endless(), []
        reader = threading.Thread(target=lambda: got.extend(stream))
        reader.start()
        wait_until(lambda: len(got) > 3)
        stream.close()
        reader.join(5)
        self.assertFalse(reader.is_alive())
        self.assert_the_slot_is_free()

    def test_an_exception_in_the_loop(self):
        with self.assertRaises(ZeroDivisionError):
            with self.endless() as stream:
                for _ in stream:
                    1 / 0
        self.assert_the_slot_is_free()

    def test_the_other_endpoints(self):
        for method, options in [("complete_stream", {"max_tokens": 4000}), ("respond_stream", {})]:
            with self.subTest(method):
                self.begin()
                stream = getattr(self.client, method)("Hi", **options, **LONG)
                self.addCleanup(stream.close)
                next(piece for piece in stream if piece.text)
                stream.close()
                self.assert_the_slot_is_free()

    def test_asyncio(self):
        client = AsyncClient(self.server.url, model="nemochonk-nano")

        # These return the stream they have closed: the end of the last reference to it would close it as well.
        async def close() -> Any:
            stream = client.chat_stream("Hi", **LONG)
            async for _ in stream:
                stream.close()
            return stream

        async def leave_a_with_statement() -> Any:
            async with client.chat_stream("Hi", **LONG) as stream:
                async for _ in stream:
                    break
            return stream

        async def leave_a_loop() -> None:
            async for _ in client.chat_stream("Hi", **LONG):
                break
            gc.collect()
            # The event loop goes on, and knows the connection as long as nobody closes it.
            for _ in range(1000):
                if (await client.health())["active"] == 0:
                    return
                await asyncio.sleep(0.005)
            self.fail("the server is still at it")

        async def close_it_in_another_task() -> Any:
            stream = client.chat_stream("Hi", **LONG)
            reading = asyncio.create_task(stream.read())
            while not (stream.answer and stream.answer.text):
                await asyncio.sleep(0.005)
            stream.close()
            self.assertRegex((await reading).text, "^a+$")
            return stream

        async def cancel_the_task_that_reads() -> None:
            started = asyncio.Event()

            async def read() -> None:
                async for _ in client.chat_stream("Hi", **LONG):
                    started.set()

            task = asyncio.create_task(read())
            await started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        async def cancel_one_that_waits_for_a_whole_answer() -> None:
            task = asyncio.create_task(client.chat("Hi", **LONG))
            while (await client.health())["active"] == 0:
                await asyncio.sleep(0.005)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        async def run_out_of_time() -> None:
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(client.chat("Hi", **LONG), 0.3)

        for leave in (
            close, leave_a_with_statement, leave_a_loop, close_it_in_another_task, cancel_the_task_that_reads,
            cancel_one_that_waits_for_a_whole_answer, run_out_of_time,
        ):
            with self.subTest(leave.__name__):
                self.begin()
                stream = asyncio.run(asyncio.wait_for(leave(), 10))
                self.assert_the_slot_is_free()
                del stream

    def test_a_task_can_be_cancelled_at_any_moment(self):
        """After each turn of the event loop: before there is a connection, just when it is there, and later."""
        client = AsyncClient(self.server.url, model="nemochonk-nano")

        async def cancel_after(turns: int) -> None:
            task = asyncio.create_task(client.chat("Hi", **LONG))
            for _ in range(turns):
                await asyncio.sleep(0)
            task.cancel()
            await asyncio.wait([task], timeout=5)
            self.assertTrue(task.cancelled(), f"after {turns} turns")

        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            for turns in range(40):
                asyncio.run(cancel_after(turns))
                wait_until(lambda: self.client.health()["active"] == 0)
            gc.collect()
        self.assertEqual(warned, [], "no connection is left open")
        self.assertEqual(self.client.chat("Hi", max_tokens=2, **LONG).text, "aa")

    def test_a_stream_that_was_never_begun_asks_for_nothing(self):
        stream = AsyncClient(self.server.url).chat_stream("Hi")
        stream.close()

        async def read() -> Any:
            return [piece async for piece in stream]

        self.assertEqual(asyncio.run(read()), [])
        self.assertEqual(self.count("cancelled"), self.cancelled)

    def test_a_stream_that_is_closed_before_it_connects_asks_for_nothing(self):
        async def read() -> Any:
            stream = AsyncClient(self.server.url, model="nemochonk-nano").chat_stream("Hi", **LONG)
            reading = asyncio.create_task(stream.read())
            await asyncio.sleep(0)  # The task has begun it now.
            stream.close()
            return await reading

        self.assertIsNone(asyncio.run(asyncio.wait_for(read(), 10)))
        self.assertEqual(self.client.chat("Hi", max_tokens=2, **LONG).text, "aa")  # Its turn would come after the other.
        self.assertEqual(self.count("cancelled"), self.cancelled)

    def test_a_full_server_is_not_asked_again_for_a_stream_that_is_closed(self):
        """Whoever reads it waits neither for the end of the pause nor for a place on the server."""
        running, waiting = self.endless(), self.client.chat_stream("Hi", **LONG)
        self.addCleanup(waiting.close)
        wait_until(lambda: self.client.health()["queue_depth"] == 1)
        rejected = self.count("rejected")

        async def close_it_when_the_server_has_said_no() -> Any:
            stream = AsyncClient(self.server.url, model="nemochonk-nano").chat_stream("Hi", **LONG)
            reading = asyncio.create_task(stream.read())
            while self.count("rejected") == rejected:
                await asyncio.sleep(0.005)
            stream.close()
            return await reading

        self.assertIsNone(asyncio.run(asyncio.wait_for(close_it_when_the_server_has_said_no(), 10)))
        self.assertEqual((self.client.health()["queue_depth"], self.count("rejected")), (1, rejected + 1))
        waiting.close()
        running.close()
        wait_until(lambda: self.count("cancelled") == self.cancelled + 2)


class ThePackage(unittest.TestCase):
    def test_the_version_is_the_same_everywhere(self):
        project = (PYTHON / "pyproject.toml").read_text()
        self.assertEqual(re.search(r'^version = "(.*)"$', project, re.MULTILINE)[1], sparkplug_client.__version__)
        self.assertEqual(json.loads(DESCRIPTION.read_text())["info"]["version"], sparkplug_client.__version__)

    def test_it_needs_nothing_but_the_standard_library(self):
        import ast
        import sys

        allowed = set(sys.stdlib_module_names) | {"sparkplug_client"}
        for file in [*Path(sparkplug_client.__file__).parent.glob("*.py"), *(PYTHON / "examples").glob("*.py")]:
            tree = ast.parse(file.read_text())
            guarded = {
                id(node)
                for branch in ast.walk(tree)
                if isinstance(branch, ast.If) and isinstance(branch.test, ast.Name) and branch.test.id == "TYPE_CHECKING"
                for statement in branch.body
                for node in ast.walk(statement)
            }
            for node in ast.walk(tree):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and not node.level else []
                for name in names:
                    self.assertTrue(name.split(".")[0] in allowed or id(node) in guarded, f"{file.name} imports {name}")


if __name__ == "__main__":
    unittest.main()
