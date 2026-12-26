"""Answers and errors in which something is missing, or is not what it should be.

sparkplug says all that `sdk/openapi.json` has. What stands between it and a client may leave something out, has errors
of its own, or is another server altogether. What is left out is empty, what cannot be read is a `TransportError`, and
nothing at all is an exception of Python: a program could not tell that from a mistake of its own.
"""
import copy
import json
import random
import unittest
from typing import Any, Iterator, List
from unittest import mock

from support import Stub, call, for_each_client, reply, stream  # First: it says where the client is.

from sparkplug_client import (
    MISTRAL,
    ApiError,
    BadRequestError,
    ChatAnswer,
    Completion,
    ContextLengthError,
    QueueFullError,
    Response,
    ServerError,
    SparkplugError,
    TransportError,
    UnavailableError,
    UnsupportedError,
    Usage,
    _answers,
)
from sparkplug_client._answers import ChatReader, CompletionReader, ResponseReader
from sparkplug_client._core import understood
from sparkplug_client._errors import error_of_event, error_of_reply
from test_retries import CHUNK, MODEL, USAGE, WHOLE, chunk

NO_SPARKPLUG = "^this is not a sparkplug server: it answers "


def delta(index: int = 0, finish_reason: Any = None, **said: Any) -> Any:
    """An event of a streamed chat that says anything."""
    return {**CHUNK, "choices": [{"index": index, "delta": said, "finish_reason": finish_reason}]}


def piece(text: str, logprobs: Any = None, finish_reason: Any = None) -> Any:
    """An event of a streamed completion."""
    return {**CHUNK, "object": "text_completion", "choices": [{"index": 0, "text": text, "logprobs": logprobs, "finish_reason": finish_reason}]}


def tool_call(index: int, arguments: Any, name: str = "") -> Any:
    """The beginning of a call, or more of one."""
    begun = {"id": f"id{index}", "type": "function"} if name else {}
    return {"index": index, **begun, "function": {**({"name": name} if name else {}), "arguments": arguments}}


def response(status: str, *output: Any, **more: Any) -> Any:
    return {"id": "resp_1", "object": "response", "status": status, "output": list(output), "usage": None, "error": None, **more}


TEXT = {"type": "output_text", "text": "", "annotations": [], "logprobs": []}
# A response until its text begins, and then until a function is called.
BEGUN = [
    {"type": "response.created", "response": response("in_progress")},
    {"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "role": "assistant", "content": []}},
    {"type": "response.content_part.added", "output_index": 0, "content_index": 0, "part": TEXT},
]
CALLING = [
    {"type": "response.output_item.done", "output_index": 0, "item": {"type": "message", "role": "assistant", "content": [{**TEXT, "text": "Hello"}]}},
    {"type": "response.output_item.added", "output_index": 1, "item": {"type": "function_call", "call_id": "a", "name": "f", "arguments": ""}},
    {"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "{}"},
]
COMPLETED = {"type": "response.completed", "response": response("completed", {"type": "message", "content": [{**TEXT, "text": "Hello"}]})}


def more(text: str, *logprobs: Any) -> Any:
    return {"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": text, "logprobs": list(logprobs)}


class Whole(unittest.TestCase):
    def test_what_is_left_out_of_a_chat(self):
        begun = {"id": "a", "type": "function", "function": {"name": "f"}}
        for message, expected in [
            ({}, ("", "", [])),
            ({"content": None, "reasoning": None, "tool_calls": None}, ("", "", [])),
            ({"content": "x", "reasoning": None, "reasoning_content": "y", "tool_calls": []}, ("x", "y", [])),
            ({"tool_calls": [begun, {**begun, "function": {"name": "g", "arguments": None}}]}, ("", "", [("f", ""), ("g", "")])),
        ]:
            for rest in ({}, {"finish_reason": None, "logprobs": None}):
                answer = ChatAnswer.of({"choices": [{"message": message, **rest}]})
                self.assertEqual((answer.text, answer.reasoning, [(call.name, call.arguments) for call in answer.tool_calls]), expected)
                self.assertEqual((answer.finish_reason, answer.logprobs, answer.usage), (None, None, None))

    def test_what_is_left_out_of_the_others(self):
        answer = Completion.of({"choices": [{"text": "x"}]})
        self.assertEqual((answer.text, answer.finish_reason, answer.logprobs, answer.usage), ("x", None, None, None))
        # OpenAI shows no reasoning, or only a summary of it, and says no in a part of its own.
        items = [{"type": "reasoning", "summary": []}, {"type": "message", "content": [{"type": "refusal", "refusal": "No."}, {**TEXT, "text": "x"}]},
                 {"type": "message"}, {"type": "function_call", "call_id": "a", "name": "f", "arguments": None}]
        answer = Response.of({"status": "completed", "output": items})
        self.assertEqual((answer.text, answer.reasoning, answer.tool_calls[0].arguments, answer.usage, answer.output), ("x", "", "", None, items))

    def test_a_server_that_does_not_count_everything(self):
        for read, written in (("prompt_tokens", "completion_tokens"), ("input_tokens", "output_tokens")):
            counts = {read: 1, written: 2, "total_tokens": 3}
            for details in ({}, {f"{read}_details": None, f"{written}_details": None}, {f"{read}_details": {}, f"{written}_details": {"reasoning_tokens": None}}):
                self.assertEqual(Usage.of({**counts, **details}), Usage(1, 0, 2, 0, 3))
        self.assertIsNone(Usage.of({}))

    @for_each_client
    def test_what_is_no_answer(self, kind):
        odd = [b"{}", b"null", b"[]", b"5", b'"x"', b"", b"<html>", b"\xff", b"[" * 100_000, b'{"choices": [], "data": 5, "output": null}',
               b'{"choices": [{"message": {"content": 5}, "text": 5}], "data": [{"id": "m"}], "output": [{}], "count": 1, "tokens": null, "max_model_len": 1}']
        for body in odd:
            with Stub(reply(200, body)) as stub:
                client = kind(stub.url, model=MODEL)
                for method, *arguments in [("chat", "Hi"), ("complete", "Hi"), ("respond", "Hi"), ("tokenize", "Hi"), ("detokenize", [1]), ("models",), ("model", MODEL)]:
                    with self.subTest(method, body=body[:80]), self.assertRaisesRegex(TransportError, NO_SPARKPLUG) as caught:
                        call(client, method, *arguments)
                    self.assertIsInstance(caught.exception.__cause__, Exception, "what is wrong with it can be found out")
        for method, body in [("health", b"[]"), ("health", b"null"), ("metrics", b"\xff")]:
            with Stub(reply(200, body)) as stub, self.assertRaisesRegex(TransportError, NO_SPARKPLUG):
                call(kind(stub.url), method)

    @for_each_client
    def test_what_is_asked_for_on_the_way_to_one(self, kind):
        """The name of the model, and the tokens of a prompt that is laid out."""
        for body in ({"data": []}, {"data": [{}]}, {"models": []}):
            for method in ("chat", "chat_stream"):
                with Stub(reply(200, body)) as stub, self.assertRaisesRegex(TransportError, NO_SPARKPLUG):
                    call(kind(stub.url), method, "Hi")
        prompt = MISTRAL.render("Hi")
        names = reply(200, {"prompt": "".join(dict.fromkeys(piece for piece in prompt.pieces if piece in MISTRAL.control_tokens))})
        for wrong in ([reply(200, {})], [names, reply(200, {"count": 1, "tokens": None, "max_model_len": 8})]):
            with Stub(*wrong) as stub, self.assertRaisesRegex(TransportError, NO_SPARKPLUG):
                call(kind(stub.url, model=MODEL), "complete", prompt)


class Streams(unittest.TestCase):
    def read(self, kind: Any, method: str, *events: Any) -> Any:
        """The texts of the pieces, and the whole answer."""
        with Stub(stream(*events)) as stub:
            pieces, answer = call(kind(stub.url, model=MODEL), method, "Hi")
        self.assertEqual([piece.raw for piece in pieces], [event for event in events if event != "[DONE]"], "each stays as it came")
        return [piece.text for piece in pieces], answer

    def broken(self, kind: Any, method: str, *events: Any) -> SparkplugError:
        """The error that a stream ends with."""
        with Stub(stream(*events)) as stub, self.assertRaises(SparkplugError) as caught:
            call(kind(stub.url, model=MODEL), method, "Hi")
        return caught.exception

    @for_each_client
    def test_what_is_left_out_of_a_chat(self, kind):
        nothing = [{**CHUNK, "choices": [{"index": 0}]}, {**CHUNK, "choices": [{"index": 0, "delta": None}]}, delta(content=None, reasoning=None, tool_calls=None)]
        texts, answer = self.read(kind, "chat_stream", chunk("Hel"), *nothing, {**chunk("lo"), "error": None}, delta(finish_reason="stop"), "[DONE]")
        self.assertEqual((texts, answer.text, answer.finish_reason, answer.tool_calls), (["Hel", "", "", "", "lo", ""], "Hello", "stop", []))

    @for_each_client
    def test_what_has_been_said_is_not_taken_back(self, kind):
        """Some servers send another chunk after the one that says why the answer ends."""
        for method, *chunks in [("chat_stream", chunk("Hello", "length"), chunk("")), ("complete_stream", piece("Hello", finish_reason="length"), piece(""))]:
            _, answer = self.read(kind, method, *chunks, {**CHUNK, "choices": [], "usage": USAGE}, "[DONE]")
            self.assertEqual((answer.text, answer.finish_reason, answer.usage), ("Hello", "length", Usage.of(USAGE)))

    @for_each_client
    def test_calls_in_pieces(self, kind):
        calls = [[tool_call(0, None, "f")], [tool_call(0, '{"a"')], [{"index": 0}], [tool_call(0, ": 1}")], [tool_call(1, "", "g"), tool_call(2, "{}", "h")], [tool_call(1, "[]")]]
        del calls[-2][0]["type"]
        _, answer = self.read(kind, "chat_stream", *(delta(tool_calls=some) for some in calls), delta(finish_reason="tool_calls"), "[DONE]")
        self.assertEqual([(call.id, call.name, call.arguments) for call in answer.tool_calls], [("id0", "f", '{"a": 1}'), ("id1", "g", "[]"), ("id2", "h", "{}")])
        self.assertEqual((answer.message["content"], {call["type"] for call in answer.message["tool_calls"]}), (None, {"function"}))
        # More of a call that has not begun belongs to none. The last one is not to get it.
        for wrong in (tool_call(1, "x"), tool_call(3, "x", "g"), tool_call(-1, "x"), {**tool_call(0, "x"), "index": "0"}, {**tool_call(1, "x"), "id": "b"}):
            error = self.broken(kind, "chat_stream", delta(tool_calls=[tool_call(0, "{}", "f")]), delta(tool_calls=[wrong]))
            self.assertRegex(str(error), NO_SPARKPLUG)
            self.assertEqual([(call.name, call.arguments) for call in error.answer.tool_calls], [("f", "{}")])

    @for_each_client
    def test_logprobs(self, kind):
        """A list of nothing is one all the same, null is none, and a column that is null stays so."""
        entry = {"token": "x", "logprob": -1.0, "bytes": [120], "top_logprobs": []}
        for some, whole in [([{"content": []}, {"content": [entry]}, {"content": None}, None], {"content": [entry]}), ([{"content": []}, None], {"content": []}), ([None], None)]:
            chunks = [{**CHUNK, "choices": [{"index": 0, "delta": {"content": "x"}, "logprobs": logprobs}]} for logprobs in some]
            self.assertEqual(self.read(kind, "chat_stream", *chunks, "[DONE]")[1].logprobs, whole)
        for some, whole in [
            ([{"tokens": ["a"], "top_logprobs": None}, None, {"tokens": ["b"], "top_logprobs": None}], {"tokens": ["a", "b"], "top_logprobs": None}),
            ([{"tokens": [], "top_logprobs": None}, {"tokens": ["b"], "top_logprobs": [{"b": -1.0}]}, {"tokens": ["c"]}], {"tokens": ["b", "c"], "top_logprobs": [{"b": -1.0}]}),
            ([None], None),
        ]:
            self.assertEqual(self.read(kind, "complete_stream", *(piece("x", logprobs) for logprobs in some), "[DONE]")[1].logprobs, whole)
        chunk_without = {**CHUNK, "choices": [{"index": 0, "text": "x"}]}
        self.assertEqual(self.read(kind, "complete_stream", chunk_without, "[DONE]")[1].text, "x")

    @for_each_client
    def test_an_event_that_nobody_can_read(self, kind):
        """The error has what came before it, as any other error of a stream."""
        bad_item, bad_call = {**CALLING[0], "item": None}, {**CALLING[1], "item": {"type": "function_call", "arguments": ""}}
        for method, before, after, wrong in [
            ("chat_stream", [chunk("Hel")], chunk("lo", "stop"), [
                "null", "5", "[]", '"x"', "{}", "{", "[" * 100_000, delta(content=5), delta(index="0", content="x"), delta(index=None), {**chunk("x"), "usage": {"new": 1}},
            ]),
            ("complete_stream", [piece("Hel")], piece("lo", finish_reason="stop"), ["{}", piece(5), {**CHUNK, "choices": [{"text": "x"}]}, {**piece("x"), "usage": 5}]),
            ("respond_stream", [*BEGUN, more("Hel")], COMPLETED, [
                {"x": 1}, {**COMPLETED, "response": None}, {**COMPLETED, "response": response("completed", {})}, {**more("x"), "output_index": 7}, {**more("x"), "delta": 5}, bad_item, bad_call,
            ]),
        ]:
            for event in wrong:
                error = self.broken(kind, method, *before, event, after, "[DONE]")
                self.assertEqual((type(error), error.answer.text), (TransportError, "Hel"), event)
                self.assertRegex(str(error), NO_SPARKPLUG)

    @for_each_client
    def test_a_response_until_then(self, kind):
        """What a stream has said when it ends too early, with the log-probabilities."""
        events = [*BEGUN, more("Hel", 1, 2), more("lo", 3)]
        for ending, arguments in [([], []), (CALLING, ["{}"])]:
            error = self.broken(kind, "respond_stream", *events, *ending)
            self.assertEqual((error.answer.text, [call.arguments for call in error.answer.tool_calls]), ("Hello", arguments))
            if not ending:
                self.assertEqual(error.answer.output[0]["content"], [{**TEXT, "text": "Hello", "logprobs": [1, 2, 3]}])
        for output in ([], [{}]):
            failure = {"type": "response.failed", "response": response("failed", *output)}
            error = self.broken(kind, "respond_stream", *events, failure)
            self.assertIsInstance(error, ServerError)
            self.assertEqual((error.answer.status, error.answer.text), ("failed", "Hello"))
            self.assertEqual(error.answer.output[0]["content"], [{**TEXT, "text": "Hello", "logprobs": [1, 2, 3]}])
        # Other servers end these streams as those of a chat.
        texts, answer = self.read(kind, "respond_stream", *events, "[DONE]")
        self.assertEqual((texts, answer.text), (["", "", "", "Hel", "lo"], "Hello"))

    @for_each_client
    def test_a_failed_response_keeps_the_final_status_of_its_tool_calls(self, kind):
        def item(index, status, arguments):
            return {"id": f"fc_{index}", "type": "function_call", "status": status,
                    "call_id": f"call_{index}", "name": "write_file", "arguments": arguments}

        first = item(0, "completed", '{"path":"one"}')
        last = item(1, "incomplete", '{"path":"tw')
        failure = {"type": "response.failed", "response": {**response("failed", first, last),
                   "error": {"code": "server_error", "message": "generation stopped"}}}
        events = [{"type": "response.created", "response": response("in_progress")}]
        for index, tool in enumerate((first, last)):
            events += [{"type": "response.output_item.added", "output_index": index,
                        "item": {**tool, "status": "in_progress", "arguments": ""}},
                       {"type": "response.function_call_arguments.delta", "output_index": index, "delta": tool["arguments"]}]
            if index == 0:
                events.append({"type": "response.output_item.done", "output_index": index, "item": tool})

        with Stub(stream(*events, failure)) as stub, self.assertRaises(ServerError) as caught:
            call(kind(stub.url, model=MODEL), "respond_stream", "Hi")
        self.assertEqual(len(stub.received), 1)
        error = caught.exception
        self.assertEqual((error.status, error.code, error.message), (500, "server_error", "generation stopped"))
        self.assertEqual((error.answer.status, error.answer.output), ("failed", [first, last]))
        self.assertEqual([(call.id, call.arguments) for call in error.answer.tool_calls],
                         [(tool["call_id"], tool["arguments"]) for tool in (first, last)])

    @for_each_client
    def test_errors(self, kind):
        """sparkplug has them under `error`; an event of `/v1/responses` may be one itself."""
        said = {"message": "No.", "type": "server_error", "param": None}
        for error, expected, status, code in [
            ({**said, "code": "internal_error"}, ServerError, 500, "internal_error"),
            ({**said, "code": "numeric_fault"}, ServerError, 500, "numeric_fault"),
            ({**said, "code": "queue_timeout"}, UnavailableError, 503, "queue_timeout"),
            ({**said, "code": "invalid_value"}, BadRequestError, 400, "invalid_value"),
            ({**said, "code": "context_length_exceeded"}, ContextLengthError, 400, "context_length_exceeded"),
            ({**said, "code": "unsupported_parameter"}, UnsupportedError, 400, "unsupported_parameter"),
            ({**said, "code": 503}, UnavailableError, 503, "503"),
            ({**said, "code": None}, ServerError, 500, ""),
            ({"message": "No."}, ServerError, 500, ""),
            ("No.", ServerError, 500, ""),
        ]:
            for method, *before in [("chat_stream", chunk("Hel")), ("complete_stream", piece("Hel")), ("respond_stream", *BEGUN, more("Hel"))]:
                caught = self.broken(kind, method, *before, {"error": error})
                self.assertEqual((type(caught), caught.status, caught.code, caught.message, caught.answer.text), (expected, status, code, "No.", "Hel"))
        for ending, message in [({"type": "error", "code": "x", "message": "Slow down.", "param": None}, "Slow down. (500 x)"), ({"type": "error"}, "the answer failed (500)"),
                                ({"type": "response.failed", "response": response("failed")}, "the answer failed (500)"),
                                ({"type": "response.failed", "response": {"status": "failed"}}, "the answer failed (500)"),
                                ({"type": "response.failed", "response": response("failed", error={"code": "server_error", "message": "No."})}, "No. (500 server_error)")]:
            caught = self.broken(kind, "respond_stream", *BEGUN, more("Hel"), ending)
            self.assertEqual((type(caught), str(caught), caught.answer.text), (ServerError, message, "Hel"))


class Readers(unittest.TestCase):
    """What the streams are read with, without a server."""

    STREAMS = [
        (ChatReader, [delta(role="assistant", content=""), delta(reasoning="Well"), {**delta(content="Hel"), "usage": None}, delta(1, content="x"),
                      {**CHUNK, "choices": [{"index": 0, "delta": {"content": "lo"}, "logprobs": {"content": [{"token": "lo"}]}, "finish_reason": None}]},
                      delta(tool_calls=[tool_call(0, "", "f")]), delta(tool_calls=[tool_call(0, "{}")]), delta(tool_calls=[tool_call(1, "", "g")]),
                      delta(finish_reason="tool_calls"), {**CHUNK, "choices": [], "usage": USAGE}]),
        (CompletionReader, [piece("Hel", {"tokens": ["Hel"], "top_logprobs": [None]}), piece("lo", {"tokens": ["lo"], "top_logprobs": [{"lo": -1.0}]}, "stop"),
                            {**CHUNK, "choices": [], "usage": USAGE}]),
        (ResponseReader, [*BEGUN, more("Hel", {"token": "Hel"}), more("lo"), *CALLING, COMPLETED]),
    ]
    ODD = [None, True, 0, 1, -1, 7, 0.5, 1e999, "", "x", "error", [], [None], [[]], ["x"], {}, {"x": None}, {"type": "error"}, {"index": 0}]

    def places_in(self, value: Any) -> "Iterator[Any]":
        """Every object and list in a value, with every place in it."""
        for place in value if isinstance(value, dict) else range(len(value)) if isinstance(value, list) else ():
            yield value, place
            yield from self.places_in(value[place])

    def test_nothing_else_comes_out_of_them(self):
        """Something in a stream is left out, changed or moved. Then it can be read or there is an error, and each time there
        is an answer to look at."""
        chance, ends = random.Random(213), {True: 0, False: 0}
        for _ in range(4000):
            kind, events = copy.deepcopy(chance.choice(self.STREAMS))
            for _ in range(chance.randint(1, 3)):
                container, place = chance.choice(list(self.places_in(events)))
                if chance.random() < 0.3:
                    del container[place]
                elif chance.random() < 0.2 and isinstance(container, list):
                    container.insert(chance.randrange(len(container)), container[place])
                else:
                    container[place] = copy.deepcopy(chance.choice(self.ODD))
                if not events:
                    break
            reader, readable = kind(), True
            for event in events:
                try:
                    understood(json.dumps(event), lambda text: reader.take(json.loads(text)))
                except SparkplugError as e:
                    self.assertTrue(str(e).strip())
                    readable = False
                reader.answer
                if not readable:
                    break
            ends[readable] += 1
        self.assertGreater(min(ends.values()), 1000, "it comes to both")

    def test_another_thread_asks_for_the_answer(self):
        """While that is put together the stream goes on: here in the middle of a message, which gets another field."""
        reader, settled, coming = ChatReader(), _answers._settled, [delta(reasoning="Well"), delta(1, content="x")]
        reader.take(chunk("Hel"))

        def slowly(value: Any) -> Any:
            if value == "assistant" and coming:
                reader.take(coming.pop())
                reader.take(coming.pop())
            return settled(value)

        with mock.patch.object(_answers, "_settled", slowly):
            self.assertEqual(reader.answer.text, "Hel")
        self.assertEqual((reader.answer.reasoning, len(reader.answer.choices)), ("Well", 2))


class Errors(unittest.TestCase):
    def test_a_reply_says_what_it_can(self):
        """One field that is missing does not take the others with it."""
        whole = {"message": "No.", "type": "invalid_request_error", "param": "n", "code": "invalid_value"}
        for status, error, expected, message, type_, code, param in [
            (400, whole, BadRequestError, "No.", "invalid_request_error", "invalid_value", "n"),
            (400, {name: whole[name] for name in ("message", "type", "code")}, BadRequestError, "No.", "invalid_request_error", "invalid_value", None),
            (400, {**whole, "param": None, "code": 400}, BadRequestError, "No.", "invalid_request_error", "400", None),
            (400, {**whole, "type": None, "code": "unsupported_content"}, UnsupportedError, "No.", "", "unsupported_content", "n"),
            (400, {**whole, "code": ["x"]}, BadRequestError, "No.", "invalid_request_error", "['x']", "n"),
            (429, {"message": "Slow down."}, QueueFullError, "Slow down.", "", "", None),
            (503, "Not now.", UnavailableError, "Not now.", "", "", None),
            (500, {"code": "x"}, ServerError, '{"error": {"code": "x"}}', "", "x", None),
            (500, None, ServerError, '{"error": null}', "", "", None),
            (418, [], ApiError, '{"error": []}', "", "", None),
        ]:
            e = error_of_reply(status, json.dumps({"error": error}).encode(), 2.0)
            self.assertEqual((type(e), e.status, e.message, e.type, e.code, e.param, e.retry_after), (expected, status, message, type_, code, param, 2.0))
            self.assertEqual(str(e), f"{message} ({status}{' ' * bool(code)}{code})")

    def test_a_reply_that_is_none_of_ours(self):
        for body, message in [
            (b"", "an error without an explanation"), (b" \n", "an error without an explanation"), (b"<h1>Bad\n gateway</h1>", "<h1>Bad gateway</h1>"), (b"\xff", "\ufffd"),
            (b"null", "null"), (b'{"detail": "No."}', '{"detail": "No."}'), (b"[" * 100_000, "[" * 200),
        ]:
            self.assertEqual(str(error_of_reply(502, body, None)), f"{message} (502)")

    def test_whatever_it_is(self):
        odd: List[Any] = [None, True, 0, 503, 1e999, "", "x", "queue_full", [], [[]], {}, {"x": None}]
        for value in odd:
            for error in [value, *({name: value} for name in ("message", "type", "code", "param"))]:
                for e in (error_of_event(error), error_of_reply(500, json.dumps({"error": error}).encode(), None)):
                    self.assertTrue(e.message and str(e))
                    self.assertEqual({type(e.message), type(e.type), type(e.code), type(e.status)}, {str, int})
                    self.assertIsInstance(e.param, (str, type(None)))

    @for_each_client
    def test_a_server_that_has_moved(self, kind):
        """The client does not go there, since it would take the key and the conversation along."""
        there = "https://example.com/v1/chat/completions"
        with Stub(reply(308, b"<html>", Location=there), reply(200, WHOLE)) as stub:
            with self.assertRaisesRegex(ApiError, rf"^this has moved to {there}, and base_url has to say so \(308\)$") as caught:
                call(kind(stub.url, model=MODEL), "chat", "Hi")
            self.assertEqual((type(caught.exception), caught.exception.status, len(stub.received)), (ApiError, 308, 1))


if __name__ == "__main__":
    unittest.main()
