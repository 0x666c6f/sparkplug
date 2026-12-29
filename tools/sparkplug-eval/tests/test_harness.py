"""Tests of the kit that the tools share, and of the conformance suite, the needle suite and the probe: parsing and
arithmetic by example, and every tool end to end against the mock server in ``mock_openai.py``.

    python3 -m unittest discover -s tools/sparkplug-eval/tests -v
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import functools
import http.client
import inspect
import io
import itertools
import json
import math
import os
import socket
import sys
import threading
import time
import unittest
from unittest import mock

from support import HarnessTest, target_of  # noqa: I001 - it makes the tools importable, so it comes first

import concurrency_probe as probe
import evalkit as kit
import needle_suite as needle
import openai_parity as parity
from mock_openai import FAULTS, MAIN_LACKS, MockServer, pieces


def chunk(delta: dict, finish: str | None = None, index: int = 0, **more) -> dict:
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    return {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [choice], **more}


# --- The shared parts ---------------------------------------------------------------------------


class SseParserTest(unittest.TestCase):
    STREAM = (
        ": a comment\n\n"
        "data: {\"text\": \"é 東京 🚀\"}\n\n"
        "event: named\r\ndata: one\r\ndata: two\r\n\r\n"
        "data:no space\rid: 7\rretry: 10\r\r"
        "data:   indented \n\n"
        "event: without data\n\n"
        "data\n\n"
        "data: [DONE]\n\n"
        "data: cut off"
    ).encode()
    EVENTS = [
        ("message", '{"text": "é 東京 🚀"}'),
        ("named", "one\ntwo"),
        ("message", "no space"),
        ("message", "  indented "),
        ("message", ""),
        ("message", "[DONE]"),
    ]

    def test_events_are_the_same_however_the_bytes_are_split(self):
        for size in range(1, len(self.STREAM) + 1):
            parser = kit.SseParser()
            cuts = (self.STREAM[at:at + size] for at in range(0, len(self.STREAM), size))
            events = [event for cut in cuts for event in parser.feed(cut)]
            self.assertEqual(events, self.EVENTS, f"{size} bytes at a time")

    def test_an_event_is_out_as_soon_as_its_last_byte_is_in(self):
        parser = kit.SseParser()
        self.assertEqual(parser.feed(b"data: x\r\n\r"), [("message", "x")], "no waiting for the line feed")
        self.assertEqual(parser.feed(b""), [])
        self.assertEqual(parser.feed(b"\ndata: y\n\n"), [("message", "y")], "the late line feed is no empty line")

    def test_bytes_that_are_not_utf8_are_an_error(self):
        with self.assertRaises(UnicodeDecodeError):
            kit.SseParser().feed(b"data: \xff\n\n")

    def test_a_byte_order_mark_may_come_first(self):
        stream = "\ufeffdata: one\n\n\ufeffdata: two\n\ndata: \ufeffthree\n\n".encode()
        for size in (1, 2, 3, 4, len(stream)):
            parser = kit.SseParser()
            cuts = (stream[at:at + size] for at in range(0, len(stream), size))
            events = [event.data for cut in cuts for event in parser.feed(cut)]
            self.assertEqual(events, ["one", "\ufeffthree"], "anywhere else it is a character like any other")


class JsonTest(unittest.TestCase):
    def test_what_json_does_not_have_is_an_error(self):
        self.assertEqual(kit.read_json(b'{"a": [1e3, "\\u00e9", null]}'), {"a": [1000.0, "é", None]})
        for text in ("NaN", "[Infinity]", '{"logprob": -Infinity}', "", "{", b"\xff", "9" * 5000 + "}"):
            with self.assertRaises(ValueError, msg=text[:20]):
                kit.read_json(text)

    def test_a_model_that_repeats_a_bracket_is_an_error_and_not_the_end_of_the_run(self):
        for opened, closed in (("[", "]"), ('{"a":', "}")):
            kit.read_json(opened * 256 + "0" + closed * 256)
            for levels in (257, 1500, 200_000):
                for text in (opened * levels + "0" + closed * levels, opened * levels):
                    with self.assertRaises(ValueError):
                        kit.read_json(text)
        deep = b'{"error": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"
        self.assertRegex(kit.Reply(500, {}, deep, 0.0).describe(), r'^HTTP 500 \{"error": \[\[\[')
        with self.assertRaisesRegex(kit.RunFailed, "is not JSON"):
            kit.Reply(200, {}, deep, 0.0).json()

    def test_counts_are_whole_numbers_from_zero_up(self):
        usage = {"a": 3, "zero": 0, "less": -1, "half": 1.5, "text": "3", "true": True, "none": None, "in": {"b": 4}}
        self.assertEqual([kit.count_of(usage, *path) for path in (("a",), ("zero",), ("in", "b"))], [3, 0, 4])
        for path in (("less",), ("half",), ("text",), ("true",), ("none",), ("in",), ("b",), ("a", "b"), ("text", "b")):
            self.assertIsNone(kit.count_of(usage, *path), path)
        self.assertIsNone(kit.count_of([usage], "a"))

    def test_what_a_server_gave_up_did_not_succeed(self):
        def ends(*reasons) -> dict:
            return {"choices": [{"finish_reason": reason} for reason in reasons]}

        for answer, expected in (
            ({"error": {"message": "lost"}, **ends("stop")}, 'the reply carried an error: {"message": "lost"}'),
            ({"error": {}}, "the reply carried an error: {}"),
            ({"error": False}, "the reply carried an error: false"),
            (ends("abort"), "the server gave the request up (finish_reason `abort`)"),
            (ends("stop", "error"), "the server gave the request up (finish_reason `error`)"),
            ({"error": None, **ends("stop", "length", "tool_calls", "content_filter", None, ["abort"])}, None),
            ({"choices": "abort"}, None), ({"choices": ["abort"]}, None), ({}, None), (["error"], None), (None, None),
        ):
            self.assertEqual(kit.failure(answer), expected)


class ChunkAssemblerTest(unittest.TestCase):
    def assemble(self, *chunks: dict) -> kit.ChunkAssembler:
        assembler = kit.ChunkAssembler()
        for one in chunks:
            assembler.add(one)
        return assembler

    @staticmethod
    def call(index: int | None, arguments="", **head) -> dict:
        function = {"arguments": arguments}
        if "name" in head:
            function["name"] = head.pop("name")
        delta = {**head, "function": function}
        if index is not None:
            delta["index"] = index
        return {"tool_calls": [delta]}

    def test_tool_calls_are_put_together_from_their_deltas(self):
        assembler = self.assemble(
            chunk({"role": "assistant", "content": ""}),
            chunk(self.call(0, id="a", type="function", name="get_weather")),
            chunk(self.call(0, '{"ci')),
            chunk(self.call(0, 'ty": "Par')),
            # Two calls can also come in one delta.
            chunk({"tool_calls": [
                {"index": 0, "function": {"arguments": 'is"}'}},
                {"index": 1, "id": "b", "type": "function", "function": {"name": "get_time", "arguments": ""}},
            ]}),
            chunk(self.call(1, "{}")),
            chunk({}, "tool_calls"),
        )
        self.assertEqual(assembler.problems, [])
        choice = assembler.completion()["choices"][0]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertIsNone(choice["message"]["content"])
        self.assertEqual(choice["message"]["tool_calls"], [
            {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
            {"id": "b", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
        ])

    def test_interleaved_choices_stay_apart(self):
        role = {"role": "assistant"}
        assembler = self.assemble(
            chunk(role, index=1), chunk(role), chunk({"content": "B"}, index=1), chunk({"content": "a"}),
            chunk({"content": "b"}, index=1), chunk({}, "stop", index=1), chunk({"content": "c"}), chunk({}, "length"),
        )
        self.assertEqual(assembler.problems, [])
        choices = assembler.completion()["choices"]
        self.assertEqual([(c["index"], c["message"]["content"], c["finish_reason"]) for c in choices],
                         [(0, "ac", "length"), (1, "Bb", "stop")])

    def test_reasoning_and_logprobs_are_collected(self):
        start = chunk({"role": "assistant", "content": ""})
        logged = chunk({"content": "x"})
        logged["choices"][0]["logprobs"] = {"content": [{"token": "x"}]}
        both = chunk({"reasoning": "hm", "reasoning_content": "hm"})
        choice = self.assemble(start, both, logged).completion()["choices"][0]
        self.assertEqual(choice["message"], {"role": "assistant", "content": "x", "reasoning": "hm"}, "not \"hmhm\"")
        self.assertEqual(choice["logprobs"], {"content": [{"token": "x"}]})

    def test_what_breaks_the_protocol_is_said(self):
        start = chunk({"role": "assistant", "content": ""})
        first, no_index, below_zero, no_number = (
            chunk(self.call(index, id="a", type="function", name="f")) for index in (0, None, -1, False)
        )
        usage = {**chunk({}), "choices": [], "usage": {"total_tokens": 1}}
        for expected, chunks in (
            ("does not start with the role", [chunk({"content": "x"})]),
            ("goes on after its finish_reason", [start, chunk({}, "stop"), chunk({"content": "x"})]),
            ("goes on after its finish_reason", [start, chunk({}, "stop"), chunk({}, "stop")]),
            ("`id` changes", [start, {**chunk({"content": "x"}), "id": "d"}]),
            ("`model` changes", [start, {**chunk({"content": "x"}), "model": "n"}]),
            ("`object` is 'chat.completion'", [{**start, "object": "chat.completion"}]),
            ("a chunk without `choices`", [{"id": "c"}]),
            ("no integer `index` or no `delta`", [{**start, "choices": [{"index": 0}]}]),
            ("no integer `index` or no `delta`", [chunk({"role": "assistant", "content": ""}, index=True)]),
            ("no integer `index` or no `delta`", [chunk({"role": "assistant", "content": ""}, index=-1)]),
            ("after the usage chunk", [start, usage, chunk({}, "stop")]),
            ("has no `index`, which clients merge by", [start, no_index]),
            ("has no `index`, which clients merge by", [start, below_zero]),
            ("has no `index`, which clients merge by", [start, no_number]),
            ("the first delta of tool call 0 has no `id`", [start, chunk(self.call(0, type="function", name="f"))]),
            ("the first delta of tool call 0 has no `name`", [start, chunk(self.call(0, id="a", type="function"))]),
            ("repeats its id or name", [start, first, chunk(self.call(0, "{}", id="a"))]),
            ("something else than text", [start, first, chunk(self.call(0, {"city": "Paris"}))]),
            ("tool call 1 starts before tool call 0", [start, chunk(self.call(1, id="a", type="function", name="f"))]),
        ):
            with self.subTest(expected):
                problems = self.assemble(*chunks).problems
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(expected, problems[0])

    def test_the_role_chunk_carries_no_text(self):
        for text, delta in (
            (False, {}), (False, None), (False, {"role": "assistant", "content": ""}), (True, {"content": "The"}),
            (True, {"reasoning": "Let me"}), (True, {"reasoning_content": "Let me"}), (True, self.call(0, "{")),
        ):
            self.assertIs(kit.carries_text(delta), text, delta)


class RawServer:
    """Answers one connection with fixed bytes, then hangs up unless told to ``hold`` the line."""

    def __init__(self, *replies: bytes, hold: bool = False):
        self.replies = replies
        self.hold = hold
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        self.over = threading.Event()
        self.thread = threading.Thread(target=self.serve)

    def __enter__(self) -> "RawServer":
        self.thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.over.set()
        self.thread.join()
        self.listener.close()

    def serve(self) -> None:
        conn, _ = self.listener.accept()
        with conn, conn.makefile("rb") as request:
            # All of the request is read, because a socket that is closed with bytes unread resets the connection.
            length = 0
            for line in iter(request.readline, b"\r\n"):
                name, _, value = line.partition(b":")
                if name.lower() == b"content-length":
                    length = int(value)
            request.read(length)
            for reply in self.replies:
                conn.sendall(reply)
            if self.hold:
                self.over.wait(10)


def sse(*events: str, end: bytes = b"") -> bytes:
    head = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
    return head + "".join(f"data: {event}\n\n" for event in events).encode() + end


class ClientTest(unittest.TestCase):
    def test_addresses(self):
        for given, url, host, port in (
            ("http://127.0.0.1:8000", "http://127.0.0.1:8000", "127.0.0.1", 8000),
            ("http://host:8000/v1/", "http://host:8000", "host", 8000),
            ("host:81", "http://host:81", "host", 81),
            ("https://host/proxy/v1", "https://host:443/proxy", "host", 443),
            ("http://[::1]:8000", "http://[::1]:8000", "::1", 8000),
        ):
            client = kit.Client(given)
            self.assertEqual((client.url, client.host, client.port), (url, host, port))
        for bad in ("ftp://host", "http://", "http://host:port"):
            with self.assertRaises(kit.UsageError, msg=bad):
                kit.Client(bad)
        with self.assertRaises(kit.UsageError) as refused:
            kit.Client("http://me:hunter2@host")
        self.assertNotIn("hunter2", str(refused.exception))

    def test_an_address_that_nothing_can_be_sent_to_is_a_usage_error(self):
        for bad, why in (
            ("http://[::1", "not a valid address"), ("http://me:hunter2@[::1", "not a valid address"),
            ("http://host:0", "port 0"), ("http://host:65536", "not a number up to 65535"),
            ("http://a..b", "host name"), ("http://" + "a" * 64, "host name"), ("http://\ud800", "host name"),
            ("http://a b", "host name"), ("http://a\x01b", "host name"),
            ("http://host/é", "percent-encoded"), ("http://host/a b", "percent-encoded"),
        ):
            with self.subTest(ascii(bad)), self.assertRaisesRegex(kit.UsageError, why) as refused:
                kit.Client(bad)
            self.assertNotIn("hunter2", str(refused.exception))
        for good in ("http://my_host", "http://bücher.example", "http://example.com.", "http://" + "a" * 63):
            self.assertEqual(kit.Client(good).url, f"{good}:80")

    def test_a_key_that_no_header_can_carry_is_refused_and_not_shown(self):
        for bad in ("hunter2\r", "hunter2\n", "hunter\n2", "hunter2\x00", "hunter2ж"):
            with self.subTest(ascii(bad)), self.assertRaisesRegex(kit.UsageError, "the API key has") as refused:
                kit.Client("http://host", bad)
            self.assertNotIn("hunter", str(refused.exception))
        with MockServer(api_key="hunter2") as server:
            self.assertEqual(kit.Client(server.url, "hunter2").get("/v1/models").status, 200)
        self.assertEqual(kit.Client("http://host", "clé").headers()["Authorization"], "Bearer clé", "Latin-1 can")

    def test_a_timeout_may_be_longer_than_a_socket_can_wait(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            for timeout in (1e300, 2**32 / 1000 + 0.05):  # The second is 50 ms to a socket.
                conn = kit.Client(f"http://127.0.0.1:{server.getsockname()[1]}", timeout=timeout).connect()
                peer, _ = server.accept()
                with self.subTest(timeout), peer:
                    self.assertEqual(conn.sock.gettimeout(), kit.LONGEST_WAIT)
                    late = threading.Timer(0.2, peer.sendall, (b"x",))
                    late.start()
                    self.assertEqual(conn.sock.recv(1), b"x")
                    late.join()
                conn.close()

    def test_a_connection_that_http_client_refuses_is_an_error_of_the_stream(self):
        called = []
        with mock.patch.object(kit.Client, "connect", side_effect=http.client.InvalidURL("no such place")):
            stream = kit.stream_chat(kit.Client("http://host"), {}, ready=lambda: called.append(True))
        self.assertIn("no such place", stream.error)
        self.assertEqual(called, [True])

    def test_what_goes_wrong_on_the_wire_is_told_apart(self):
        head = b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\n"
        for expected, replies in (
            ("Remote end closed connection without response", [b""]),
            ("the connection closed before the reply ended", [head, b"{}"]),
            ("no answer within the timeout", []),
        ):
            with self.subTest(expected), RawServer(*replies, hold=not replies) as server:
                with self.assertRaisesRegex(kit.RunFailed, f"GET {server.url}/x: {expected}"):
                    kit.Client(server.url, timeout=0.3).get("/x", timeout=0.3)
        with socket.create_server(("127.0.0.1", 0)) as unused:
            port = unused.getsockname()[1]
        with self.assertRaisesRegex(kit.RunFailed, "Connection refused"):
            kit.Client(f"http://127.0.0.1:{port}").get("/x")

    def test_connecting_may_not_take_as_long_as_an_answer(self):
        with socket.create_server(("127.0.0.1", 0)) as server:
            for timeout, to_connect in ((900, 30), (5, 5)):
                conn = kit.Client(f"http://127.0.0.1:{server.getsockname()[1]}", timeout=timeout).connect()
                self.assertEqual((conn.timeout, conn.sock.gettimeout()), (to_connect, timeout))
                conn.close()

    def test_replies_describe_themselves(self):
        error = {"message": "`n` is wrong", "type": "invalid_request_error", "param": "n", "code": "invalid_value"}
        for body, described in (
            (json.dumps({"error": error}).encode(), "HTTP 400 invalid_value: `n` is wrong"),
            (b"upstream\n  is down", "HTTP 400 upstream is down"),
            (b'{"error": {"message": "wrong"}}', "HTTP 400 wrong"),
            (b'{"error": {"type": "bad_request"}}', "HTTP 400 bad_request"),
            (b'{"error": {"code": 400, "message": null}}', "HTTP 400 400"),
            (b'{"error": {"param": "n"}}', 'HTTP 400 {"error": {"param": "n"}}'),
            (b"[1]", "HTTP 400 [1]"),
            (b"", "HTTP 400"),
        ):
            self.assertEqual(kit.Reply(400, {}, body, 0.0).describe(), described)
        with self.assertRaisesRegex(kit.RunFailed, "not JSON: an empty body"):
            kit.Reply(405, {}, b"", 0.0).json()

    def test_streams_that_go_wrong_say_how(self):
        text = json.dumps(chunk({"role": "assistant", "content": "x"}))
        error = json.dumps({"error": {"message": "device lost", "code": "device_fault"}})
        refused = b"HTTP/1.1 503 Busy\r\nContent-Length: 4\r\nConnection: close\r\n\r\nbusy"
        for expected, reply, chunks in (
            ("the stream ended without [DONE]", sse(text), 1),
            ("the stream ended without [DONE]", sse(text, end=b"data: [DONE]\n"), 1),
            ("the stream carried an error: {\"message\": \"device lost\"", sse(text, error, text), 1),
            ("the stream carried an error: {}", sse(text, '{"error": {}}', "[DONE]"), 1),
            ("an event is not JSON: {\"id", sse(text, "{\"id"), 1),
            ("an event is not JSON: {\"a\": NaN}", sse(text, '{"a": NaN}'), 1),
            ("an event is not JSON: [[[[", sse(text, "[" * 100_000 + "]" * 100_000), 1),
            ("a chunk is not shaped as one", sse(json.dumps({**chunk({}), "choices": [7]})), 0),
            ("an event is not UTF-8", sse(end=b"data: \xff\n\n"), 0),
            ("HTTP 503 busy", refused, 0),
            ("Remote end closed connection", b"", 0),
        ):
            with self.subTest(expected), RawServer(reply) as server:
                stream = kit.stream_chat(kit.Client(server.url, timeout=5), {})
                self.assertIn(expected, stream.error)
                self.assertEqual(len(stream.text_at), chunks)

    def test_a_stream_that_the_server_gave_up_is_not_finished(self):
        text = json.dumps(chunk({"role": "assistant", "content": "x"}))
        for reason in ("abort", "error"):
            last = json.dumps(chunk({"content": "y"}, reason))
            with self.subTest(reason), RawServer(sse(text, last, "[DONE]")) as server:
                stream = kit.stream_chat(kit.Client(server.url, timeout=5), {}, leave_after=2)
                self.assertEqual(stream.error, f"the server gave the request up (finish_reason `{reason}`)")
                self.assertEqual((stream.message["content"], stream.finish_reason), ("xy", reason), "as far as it got")
                self.assertFalse(stream.left, "the server hung up first")

    def test_media_types_have_no_case(self):
        text = json.dumps(chunk({"role": "assistant", "content": "x"}))
        reply = sse(text, "[DONE]").replace(b"text/event-stream", b"Text/Event-Stream; charset=UTF-8")
        with RawServer(reply) as server:
            stream = kit.stream_chat(kit.Client(server.url, timeout=5), {})
        self.assertEqual((stream.error, stream.reply, stream.message["content"]), (None, None, "x"))

    def test_a_usage_that_is_not_one_counts_nothing(self):
        stream = kit.ChatStream(sent=0.0, text_at=[1.0, 2.0])
        for usage in (
            {"prompt_tokens": "9", "completion_tokens": -9, "prompt_tokens_details": [{"cached_tokens": 5}]},
            {"prompt_tokens": True, "completion_tokens": 1.5, "prompt_tokens_details": {"cached_tokens": "5"}},
            {"prompt_tokens_details": "none"},
        ):
            stream.chunks.usage = usage
            self.assertEqual((stream.usage("prompt_tokens"), stream.cached_tokens, stream.tokens), (None, None, 2))

    def test_a_stream_is_timed_from_the_request_to_each_chunk_of_text(self):
        start, text = chunk({"role": "assistant", "content": ""}), chunk({"content": "x"})
        usage = {**chunk({}), "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8}}
        events = [json.dumps(one) for one in (start, text, text, text, chunk({}, "length"), usage)]
        marks = [time.perf_counter()]
        with RawServer(sse(*events, "[DONE]")) as server:
            stream = kit.stream_chat(kit.Client(server.url), {}, ready=lambda: marks.append(time.perf_counter()))
        marks += [stream.sent, *stream.text_at, stream.end, time.perf_counter()]
        self.assertEqual(marks, sorted(marks), "connected, all are ready, sent, the text, the end")
        self.assertIsNone(stream.error)
        self.assertEqual((stream.message["content"], stream.finish_reason, stream.tokens), ("xxx", "length", 5))
        self.assertEqual(len(stream.text_at), 3, "neither the role chunk nor the last two carry text")

    def test_a_server_that_does_not_hang_up_after_the_end_is_not_waited_for(self):
        text = json.dumps(chunk({"role": "assistant", "content": "x"}))
        with mock.patch.object(kit, "END_TIMEOUT", 0.1), RawServer(sse(text, "[DONE]"), hold=True) as server:
            # Longer than the server holds the line, so a client that waited for its whole timeout would see no problem.
            stream = kit.stream_chat(kit.Client(server.url, timeout=60), {})
        self.assertEqual((stream.error, stream.message["content"]), (None, "x"))
        self.assertRegex(stream.chunks.problems[0], "did not end properly after .DONE.: .*no answer within the timeout")

    def test_a_stream_of_known_length_ends_with_its_last_byte(self):
        text = json.dumps(chunk({"role": "assistant", "content": "x"}))
        head, blank, events = sse(text, "[DONE]").partition(b"\r\n\r\n")
        with RawServer(head + b"\r\nContent-Length: %d" % len(events) + blank + events) as server:
            stream = kit.stream_chat(kit.Client(server.url, timeout=5), {})
        self.assertEqual((stream.error, stream.chunks.problems, stream.message["content"]), (None, [], "x"))

    def test_leaving_on_purpose(self):
        with MockServer(step_s=0.001) as server:
            body = {"model": "mock", "stream": True, "messages": [{"role": "user", "content": "Hi"}]}
            for chunks in (3, 0):
                stream = kit.stream_chat(kit.Client(server.url), body, leave_after=chunks)
                self.assertEqual((stream.left, stream.error, len(stream.text_at)), (True, None, chunks))
            self.assertGreaterEqual(stream.end - stream.sent, kit.EARLY_LEAVE, "or the server may never read it")

    def test_rates_of_a_stream(self):
        stream = kit.ChatStream(sent=10.0, text_at=[10.5, 10.6, 10.9])
        self.assertAlmostEqual(stream.ttft_ms, 500)
        self.assertAlmostEqual(stream.tpot_ms, 200, msg="without usage every chunk counts as one token")
        stream.chunks.usage = {"completion_tokens": 9}
        self.assertAlmostEqual(stream.tpot_ms, 50, msg="eight tokens after the first, in 400 ms")
        self.assertAlmostEqual(stream.decode_tok_s, 20)
        silent = kit.ChatStream(sent=1.0)
        self.assertEqual((silent.ttft_ms, silent.tpot_ms, silent.decode_tok_s), (None, None, None))

    def test_a_full_queue_is_waited_for(self):
        body = {"model": "mock", "messages": [{"role": "user", "content": "Hi"}]}
        with MockServer(refuse=5) as server, mock.patch.object(time, "sleep", wraps=time.sleep) as sleep:
            client = kit.Client(server.url)
            with mock.patch.object(kit, "MAX_REFUSALS", 2):
                reply, refusals = client.post_patiently(kit.CHAT, body)
            self.assertEqual((reply.status, refusals), (429, 2), "not for ever")
            reply, refusals = client.post_patiently(kit.CHAT, body)
            self.assertEqual((reply.status, refusals), (200, 2))
        self.assertEqual(sleep.call_args_list.count(mock.call(0.01)), 4, "as long as Retry-After says")
        for headers, seconds in (({}, 1), ({"retry-after": "3"}, 3), ({"retry-after": "3600"}, 30),
                                 ({"retry-after": "-1"}, 0), ({"retry-after": "Tue, 22 Dec 2026 07:28:00 GMT"}, 1),
                                 ({"retry-after": "nan"}, 1), ({"retry-after": "inf"}, 30)):
            self.assertEqual(kit.retry_after(kit.Reply(429, headers, b"", 0.0)), seconds)

    def test_ready_is_called_even_if_the_connection_fails(self):
        with socket.create_server(("127.0.0.1", 0)) as unused:
            port = unused.getsockname()[1]
        called = []
        stream = kit.stream_chat(kit.Client(f"http://127.0.0.1:{port}"), {}, ready=lambda: called.append(True))
        self.assertIn("Connection refused", stream.error)
        self.assertEqual(called, [True], "or a barrier would wait for this stream for ever")


class PacedReply:
    """An event stream on a clock of its own, and its connection and socket too. Each piece takes so many seconds to
    come, or the timeout is over first."""

    status = 200

    def __init__(self, timeout: float, pieces, head: float = 0.0):
        self.sock = self
        self.timeout = timeout
        self.pieces = iter(pieces)
        self.now = 0.0
        self.head = head

    def getresponse(self) -> "PacedReply":
        self.now += self.head  # the status line and the headers take so long to come
        return self

    def getheaders(self) -> list[tuple[str, str]]:
        return [("Content-Type", "text/event-stream")]

    def settimeout(self, timeout: float) -> None:
        self.timeout = timeout

    def read1(self, _size: int) -> bytes:
        seconds, data = next(self.pieces, (0, b""))
        self.now += min(seconds, self.timeout)
        if seconds >= self.timeout:
            raise TimeoutError
        return data

    def isclosed(self) -> bool:
        return False

    def request(self, *_args, **_kwargs) -> None:
        pass

    shutdown = close = request


class SilenceTest(unittest.TestCase):
    TEXT = b"data: " + json.dumps(chunk({"role": "assistant", "content": "x"})).encode() + b"\n\n"
    DONE = b"data: [DONE]\n\n"
    KEEP_ALIVE = b": keep-alive\n\n"

    def watch(self, *pieces: tuple[float, bytes], head: float = 0.0) -> tuple[kit.ChatStream, float]:
        """A stream as a client saw it that allows 900 s of silence, and when it had seen enough."""
        client = kit.Client("http://server", timeout=900)
        reply = PacedReply(client.timeout, pieces, head)
        with (mock.patch.object(client, "connect", return_value=reply),
              mock.patch.object(time, "perf_counter", lambda: reply.now)):
            return kit.stream_chat(client, {}), reply.now

    def test_only_an_event_breaks_it(self):
        waiting = [(15, self.KEEP_ALIVE)] * 1000
        silence = "no answer within the timeout: no event for 900 s, keep-alive comments aside"
        for what, pieces, seconds in (
            ("a request that is never started", [(10, self.KEEP_ALIVE), *waiting], 900),
            ("a stream that gets stuck", [(10, self.TEXT), *waiting], 910),
            ("fields that make no event", [(15, b"event: ping\nid: 7\nretry: 10\n\n")] * 1000, 900),
            ("a line that never ends", [(15, b"data: ")] * 1000, 900),
            ("not a byte", [(10**6, b"")], 900),
        ):
            with self.subTest(what):
                stream, now = self.watch(*pieces)
                self.assertEqual((stream.error, now), (f"POST http://server:80{kit.CHAT}: {silence}", seconds))

    def test_the_headers_of_a_reply_are_no_event(self):
        """The silence was counted from the headers on: a request whose headers came after 600 s could stay without an
        event for 1,500 s, where 900 are allowed."""
        silence = "no answer within the timeout: no event for 900 s, keep-alive comments aside"
        stream, now = self.watch(*[(15, self.KEEP_ALIVE)] * 1000, head=600)
        self.assertEqual((stream.error, now), (f"POST http://server:80{kit.CHAT}: {silence}", 900))
        stream, now = self.watch((299, self.TEXT), (899, self.DONE), head=600)
        self.assertEqual((stream.error, stream.ttft_ms, now), (None, 899_000, 1798), "an event in time, and the next one")

    def test_it_can_be_over_before_the_client_asks_for_more(self):
        with RawServer(sse("x"), hold=True) as server, kit.Client(server.url, timeout=0.2).stream("/x", {}) as stream:
            events = iter(stream)
            self.assertEqual(next(events)[0].data, "x")
            time.sleep(0.3)  # Less than nothing is left then, and a socket refuses that as a timeout.
            with self.assertRaisesRegex(kit.RunFailed, "no event for 0.2 s"):
                next(events)

    def test_a_stream_with_an_event_in_time_may_go_on_for_longer(self):
        slow = [*[(15, self.KEEP_ALIVE)] * 59, (14, self.TEXT)]
        stream, now = self.watch(*(slow * 3), (899, self.DONE))
        self.assertEqual((stream.error, stream.chunks.problems), (None, []))
        self.assertEqual((stream.text_at, stream.end, now), ([899, 1798, 2697], 3596, 3596))

    def test_after_the_end_it_may_not_last(self):
        stream, now = self.watch((10, self.TEXT), (1, self.DONE), *[(3, self.KEEP_ALIVE)] * 1000)
        self.assertEqual((stream.error, stream.end, now), (None, 11, 11 + kit.END_TIMEOUT))
        self.assertRegex(stream.chunks.problems[0], "did not end properly after .DONE.: .* no event for 10 s")


class StatisticsTest(unittest.TestCase):
    def test_mcnemar_values(self):
        for b, c, p in (
            (0, 0, 1.0), (4, 4, 1.0), (3, 4, 1.0), (5, 3, 0.7265625), (9, 3, 0.14599609375), (10, 0, 2 / 1024),
        ):
            self.assertAlmostEqual(kit.mcnemar_exact(b, c), p, places=12)
            self.assertEqual(kit.mcnemar_exact(c, b), kit.mcnemar_exact(b, c))
        self.assertAlmostEqual(kit.mcnemar_exact(600, 650), 0.1657, places=4, msg="2^1250 is more than a float holds")

    def test_mcnemar_is_the_share_of_coin_tosses_at_least_as_uneven(self):
        for n in range(1, 11):
            heads = [sum(tosses) for tosses in itertools.product((0, 1), repeat=n)]
            for b in range(n + 1):
                uneven = sum(abs(2 * h - n) >= abs(2 * b - n) for h in heads)
                self.assertAlmostEqual(kit.mcnemar_exact(b, n - b), uneven / 2**n, places=12)

    def test_mcnemar_does_not_take_minutes_over_thousands_of_pairs(self):
        started = time.process_time()
        p = kit.mcnemar_exact(20_000, 19_000)
        self.assertLess(time.process_time() - started, 10)
        # The normal approximation, with half a pair of correction, is this close with so many.
        self.assertAlmostEqual(p / math.erfc((1000 - 1) / math.sqrt(2 * 39_000)), 1, places=2)
        self.assertEqual(kit.mcnemar_exact(10**5, 0), 0.0, "less than a float holds")

    def test_how_many_lost_items_are_more_than_chance(self):
        self.assertEqual(kit.fewest_lost(0, 0.05), 6, "2 / 2^6 is below 0.05, and 2 / 2^5 is not")
        for alpha in (0.05, 0.05 / 3):
            for gained in range(0, 60, 7):
                expected = next(b for b in itertools.count(gained) if kit.mcnemar_exact(b, gained) < alpha)
                self.assertEqual(kit.fewest_lost(gained, alpha), expected)

    def test_binomial_tails_are_the_sums_they_stand_for(self):
        for n, p in ((1, 0.5), (12, 0.03), (40, 0.5), (240, 0.0327), (240, 0.97)):
            exact = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]
            for k in range(n + 1):
                self.assertAlmostEqual(kit.chance_of(k, n, p), exact[k], places=11)
                self.assertAlmostEqual(kit.chance_of_at_least(k, n, p), sum(exact[k:]), places=11)
        self.assertEqual([kit.chance_of_at_least(k, 5, 0.0) for k in (0, 1)], [1.0, 0.0])
        self.assertEqual([kit.chance_of_at_least(k, 5, 1.0) for k in (5, 6)], [1.0, 0.0])

    def test_the_chance_to_see_a_loss_counts_every_outcome_that_would_show_it(self):
        for n, churn, loss in ((9, 0.0, 0.6), (14, 0.05, 0.4), (25, 0.1, 0.25)):
            expected = sum(
                math.comb(n, lost) * math.comb(n - lost, gained)
                * (churn + loss) ** lost * churn**gained * (1 - 2 * churn - loss) ** (n - lost - gained)
                for lost in range(n + 1) for gained in range(min(lost, n - lost + 1))
                if kit.mcnemar_exact(lost, gained) < 0.05
            )
            self.assertAlmostEqual(kit.chance_to_see(loss, n, churn, 0.05), expected, places=11)

    def test_the_detectable_loss_shows_in_80_percent_of_runs(self):
        for items, churn, alpha, points in (
            # docs/EVAL_HARNESS.md quotes these.
            (240, 0, 0.05, 3.27), (240, 0, 0.05 / 3, 3.76), (720, 0, 0.05, 1.10), (720, 0.01, 0.05, 2.20),
            (300, 0.0117, 0.05, 4.24), (24, 0, 0.05, 30.9),
        ):
            with self.subTest(items=items, churn=churn, alpha=alpha):
                loss = kit.detectable_loss(items, churn, alpha)
                self.assertAlmostEqual(100 * loss, points, delta=0.05)
                self.assertAlmostEqual(kit.chance_to_see(loss, items, churn, alpha), 0.8, places=3)
                self.assertLess(kit.chance_to_see(loss - 0.001, items, churn, alpha), 0.8)
        self.assertIsNone(kit.detectable_loss(5, 0, 0.05), "five lost of five are p = 0.0625")
        self.assertAlmostEqual(kit.detectable_loss(6, 0, 0.05), 0.8 ** (1 / 6), places=4, msg="all six have to go")
        self.assertIsNone(kit.detectable_loss(240, 0.5, 0.05), "if all changes sides anyway, nothing shows")


class MetricsTest(unittest.TestCase):
    TEXT = "\n".join([
        "# HELP sparkplug_batch_size Lanes per step.", "# TYPE sparkplug_batch_size histogram",
        'sparkplug_batch_size_bucket{le="+Inf"} 4', "sparkplug_batch_size_sum 20", "sparkplug_batch_size_count 4",
        'sparkplug_mtp_drafted_total{position="1"} 6', 'sparkplug_mtp_drafted_total{position="2"} 4',
        'sparkplug_mtp_accepted_total{position="1"} 5', 'sparkplug_mtp_accepted_total{position="2"} 2',
        'sparkplug_requests_total{outcome="cancelled"} 3', 'sparkplug_requests_total{outcome="stop"} 9',
        'sparkplug_requests_by_mode_total{mode="speculative"} 9', 'sparkplug_requests_by_mode_total{mode="lossy"} 0',
        'odd{a="}\\"{",b="x"} +Inf 1700000000000', "broken line here", "",
    ])

    def test_samples(self):
        m = kit.Metrics(self.TEXT)
        self.assertEqual(m.total("sparkplug_mtp_drafted_total"), 10)
        self.assertEqual(m.total("sparkplug_mtp_drafted_total", position="2"), 4)
        self.assertEqual(m.total("odd", b="x"), float("inf"), "a brace and a quote inside a label")
        self.assertIsNone(m.total("sparkplug_batch_size"), "names are matched whole")
        self.assertIsNone(m.total("odd", b="y"))
        self.assertEqual(kit.Metrics('a{name="x"} 1\na{name="y"} 2').total("a", name="y"), 2, "any label at all")

    def test_what_happened_between_two_scrapes(self):
        before = kit.Metrics(
            "sparkplug_batch_size_sum 5\nsparkplug_batch_size_count 1\n"
            'sparkplug_requests_total{outcome="cancelled"} 1\n'
        )
        self.assertEqual(kit.counted(before, kit.Metrics(self.TEXT)), {
            "mean_batch": 5.0, "drafted": 10, "acceptance": 0.7, "cancelled": 2, "modes": ["speculative"],
        })
        vllm = kit.Metrics(
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 465\n'
            'vllm:spec_decode_num_accepted_tokens_total_created{engine="0"} 1.7e9\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="0"} 1000\n'
        )
        self.assertEqual(kit.counted(kit.Metrics(""), vllm), {"drafted": 1000, "acceptance": 0.465})
        self.assertEqual(kit.counted(vllm, vllm), {"drafted": 0}, "a server that could draft and did not")
        any_source = kit.Metrics(
            'sparkplug_mtp_drafted_total{position="0"} 6\nsparkplug_mtp_accepted_total{position="0"} 3\n'
            'sparkplug_draft_tokens_total{streams="1",k="2",source="mtp",position="0"} 6\n'
            'sparkplug_draft_tokens_total{streams="1",k="2",source="lookup",position="0"} 4\n'
            'sparkplug_draft_tokens_accepted_total{streams="1",k="2",source="lookup",position="0"} 4\n'
        )
        self.assertEqual(kit.counted(kit.Metrics(""), any_source), {"drafted": 10, "acceptance": 0.4})
        self.assertEqual(kit.counted(None, vllm), {}, "a server without /metrics")

    def test_counters_that_say_nothing_are_left_out(self):
        full = kit.Metrics(self.TEXT)
        self.assertEqual(kit.counted(full, kit.Metrics(
            "sparkplug_batch_size_sum 2\nsparkplug_batch_size_count 1\n"
            "sparkplug_mtp_drafted_total 3\nsparkplug_mtp_accepted_total 2\n"
            'sparkplug_requests_total{outcome="cancelled"} 1\nsparkplug_requests_by_mode_total{mode="speculative"} 2\n'
        )), {}, "the server was started anew in between")
        for value in ("NaN", "+Inf", "-Inf"):
            odd = kit.Metrics(
                f"sparkplug_batch_size_sum {value}\nsparkplug_batch_size_count 4\n"
                f"sparkplug_mtp_drafted_total {value}\nsparkplug_mtp_accepted_total 2\n"
                f'sparkplug_requests_total{{outcome="cancelled"}} {value}\n'
                f'sparkplug_requests_by_mode_total{{mode="lossy"}} {value}\n'
            )
            self.assertEqual(kit.counted(kit.Metrics(""), odd), {}, value)
        half = kit.Metrics(
            "sparkplug_batch_size_count 4\nsparkplug_mtp_drafted_total 9\nsparkplug_mtp_accepted_total NaN\n"
        )
        self.assertEqual(kit.counted(kit.Metrics(""), half), {"drafted": 9}, "and no share accepted, which is not 0")

    def test_the_counters_of_a_server_that_ran_all_the_while(self):
        whole = kit.Metrics(self.TEXT)
        for before, after in ((whole, whole), (kit.Metrics(""), whole), (None, whole), (whole, None), (None, None)):
            self.assertTrue(kit.credible(before, after))
        for was, now, one_server in (
            ("size_count 4", "size_count 3", False), ("size_count 4", "size_count NaN", False),
            ('mode="speculative"} 9', 'mode="speculative"} 8', False), ('mode="lossy"} 0', 'mode="lossy"} 7', True),
            ('sparkplug_mtp_accepted_total{position="2"} 2', "", False), ("+Inf 17", "5 17", True),
        ):
            with self.subTest(was, now=now):
                self.assertIn(was, self.TEXT)
                later = kit.Metrics(self.TEXT.replace("size_sum 20", "size_sum 90").replace(was, now))
                self.assertEqual(kit.credible(whole, later), one_server)

    def test_a_label_may_hold_what_other_texts_end_a_line_with(self):
        m = kit.Metrics('a{b="one\x0ctwo\u2028three"} 5\r\nc 7\r\n')
        self.assertEqual((m.total("a", b="one\x0ctwo\u2028three"), m.total("c")), (5, 7))


class TargetTest(unittest.TestCase):
    def test_the_model_under_test(self):
        with MockServer(model="one", max_concurrency=3) as server:
            client = kit.Client(server.url)
            target = kit.connect(client, extra={"x_mtp_k": 0})
            self.assertEqual((target.model, target.server, target.max_concurrency), ("one", "sparkplug", 3))
            self.assertEqual(target.body(n=1), {"model": "one", "n": 1, "x_mtp_k": 0})
            self.assertEqual(kit.connect(client, "one").model, "one")
            with self.assertRaisesRegex(kit.UsageError, "--model two: the server serves one"):
                kit.connect(client, "two")
        with MockServer(owner="vllm") as server:
            target = kit.connect(kit.Client(server.url))
            self.assertEqual((target.server, target.is_sparkplug, target.max_concurrency), ("vllm", False, None))

    def test_a_server_that_cannot_be_tested(self):
        for body, status, expected in (
            (b'{"data": []}', 200, "lists no model"), (b"[]", 200, "lists no model"), (b"<html>", 200, "is not JSON"),
            (b'{"data": 5}', 200, "lists no model"), (b'{"data": {"id": "m"}}', 200, "lists no model"),
            (b'{"data": [7, {"id": 7}]}', 200, "lists no model"), (b"[" * 100_000, 200, "is not JSON"),
            (b"no", 401, "HTTP 401 no"),
        ):
            with mock.patch.object(kit.Client, "get", return_value=kit.Reply(status, {}, body, 0.0)):
                with self.assertRaisesRegex(kit.RunFailed, expected):
                    kit.connect(kit.Client("http://127.0.0.1:9"))

    def test_what_a_server_says_of_itself_may_be_odd(self):
        entry = {"id": "m", "owned_by": 7, "max_model_len": "32768", "x_sparkplug": {"max_concurrency": -1}}
        target = kit.Target(kit.Client("http://127.0.0.1:9"), entry)
        self.assertEqual((target.max_model_len, target.max_concurrency, target.server), (None, None, "sparkplug"))
        self.assertEqual(kit.Target(target.client, {**entry, "x_sparkplug": [1]}).server, "7")

    def test_the_key_can_come_from_the_environment(self):
        args = kit.parser("").parse_args(["--url", "http://127.0.0.1:9"])
        with mock.patch.dict(os.environ, SPARKPLUG_API_KEY="from-the-environment"):
            with mock.patch.object(kit, "connect") as connect, mock.patch.object(kit, "log"):
                kit.target_of(args)
        self.assertEqual(connect.call_args.args[0].api_key, "from-the-environment")


class ReportTest(HarnessTest):
    def test_the_envelope_is_prod_benchs_and_holds_no_key(self):
        with MockServer(api_key="sekrit") as server:
            args = ("--url", server.url, "--api-key", "sekrit", "--out-dir", self.scratch / "out", "--label", "mine")
            self.assertEqual(self.run_tool(needle, *args, "--contexts", "1k", "--depths", "50"), kit.OK)
            again = self.run_tool(needle, *args, "--contexts", "1k", "--depths", "50")
            self.assertEqual((again, "already holds needle.json, needle.md" in self.err), (kit.USAGE, True))
            self.assertEqual(self.run_tool(needle, *args, "--contexts", "1k", "--depths", "0", "--overwrite"), kit.OK)
        report = self.report("needle")
        self.assertEqual(list(report), [
            "tool", "version", "git_sha", "kind", "label", "started_unix", "elapsed_s", "host", "target", "config",
            "results", "gates",
        ])
        self.assertEqual((report["tool"], report["kind"], report["label"]), ("sparkplug-eval", "needle", "mine"))
        self.assertEqual(report["target"]["build_info"]["git_sha"], "mock")
        self.assertEqual(set(report["gates"][0]), {"id", "criterion", "value", "verdict", "reason"})
        self.assertEqual((self.scratch / "out/needle.md").read_text(encoding="utf-8"), self.out)
        for path in (self.scratch / "out").iterdir():
            self.assertNotIn("sekrit", path.read_text(encoding="utf-8"))

    def finish(self, results: dict, page: str = "Fine.", **given) -> str:
        """Writes a report of these results. Returns what is printed."""
        given = {"label": "x", "out_dir": self.scratch / "out", "overwrite": False, **given}
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            kit.Report("test", argparse.Namespace(**given)).finish({}, {}, results, [], page)
        return out.getvalue()

    def test_what_a_file_cannot_hold_does_not_cost_the_report(self):
        half = "half a pair: \ud83d"
        page = self.finish({"rate": math.nan, "rates": (1.5, math.inf), "deep": {"x": [-math.inf]}, "text": half}, half)
        text = (self.scratch / "out/test.json").read_text(encoding="utf-8")
        self.assertEqual(kit.read_json(text)["results"], {
            "rate": None, "rates": [1.5, None], "deep": {"x": [None]}, "text": half,
        })
        self.assertIn(half, page)
        self.assertIn("half a pair: \\ud83d\n", (self.scratch / "out/test.md").read_text(encoding="utf-8"))

    def test_a_full_disk_costs_neither_the_page_nor_the_report_before(self):
        def full(path, mode="r", **more):
            file = open(path, mode, **more)
            file.write("{")
            file.write = mock.Mock(side_effect=OSError(errno.ENOSPC, "No space left on device"))
            return file

        args = ("--contexts", "1k", "--depths", "50", "--out-dir", self.scratch / "out", "--overwrite")
        with MockServer() as server:
            self.assertEqual(self.run_tool(needle, "--url", server.url, *args), kit.OK)
            before = {path.name: path.read_bytes() for path in (self.scratch / "out").iterdir()}
            for what, broken in (
                ("while a file is written", mock.patch.object(kit, "open", full, create=True)),
                ("at the very end", mock.patch.object(os, "replace", side_effect=OSError(errno.EIO, "I/O error"))),
            ):
                with self.subTest(what), broken:
                    self.assertEqual(self.run_tool(needle, "--url", server.url, *args), kit.RUN_FAILED)
                    self.assertIn("error: the results could not be written: ", self.err)
                    self.assertIn("**needle-1k: pass**", self.out, "the questions were asked all the same")
                after = {path.name: path.read_bytes() for path in (self.scratch / "out").iterdir()}
                self.assertEqual(after, before, "neither changed, nor with a file beside them")

    def test_files_that_are_replaced_stay_where_they_are_and_whose_they_are(self):
        self.finish({"run": 1})
        kept, link = self.scratch / "kept.json", self.scratch / "out/test.json"
        link.rename(kept)
        kept.chmod(0o640)
        link.symlink_to(kept)
        self.finish({"run": 2}, overwrite=True)
        self.assertTrue(link.is_symlink())
        self.assertEqual((json.loads(kept.read_text())["results"], kept.stat().st_mode & 0o777), ({"run": 2}, 0o640))

    @unittest.skipIf(os.geteuid() == 0, "root may write anywhere")
    def test_a_folder_that_takes_no_files_is_found_before_anything_is_asked(self):
        (self.scratch / "out").mkdir()
        self.addCleanup((self.scratch / "out").chmod, 0o700)
        with MockServer() as server:
            for mode in (0o500, 0o000):
                (self.scratch / "out").chmod(mode)
                code = self.run_tool(needle, "--url", server.url, "--out-dir", self.scratch / "out")
                self.assertEqual((code, self.out), (kit.USAGE, ""))
                self.assertRegex(self.err, "error: --out-dir .*/out: Permission denied")
            self.assertEqual(server.seen, [])

    def test_a_page_is_printed_whatever_the_encoding(self):
        latin = io.TextIOWrapper(io.BytesIO(), encoding="latin-1")
        with mock.patch.object(sys, "stdout", latin), contextlib.redirect_stderr(io.StringIO()):
            report = kit.Report("test", argparse.Namespace(label="x", out_dir=None, overwrite=False))
            kit.cli(lambda _argv: report.finish({}, {}, {}, [], "é → \ud83d"))([])
        self.assertTrue(latin.buffer.getvalue().endswith(b"\n\xe9 \\u2192 \\ud83d\n"))

    def test_a_result_that_cannot_be_printed_is_an_error_with_a_reason(self):
        full = mock.Mock(write=mock.Mock(side_effect=OSError(errno.ENOSPC, "No space left on device")))
        full.fileno.side_effect = io.UnsupportedOperation  # so that the real one stays as it is
        with mock.patch.object(sys, "stdout", full), contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(kit.cli(lambda _argv: kit.say("x"))([]), kit.RUN_FAILED)
        self.assertEqual(err.getvalue(), "error: the result could not be printed: [Errno 28] No space left on device\n")

    def test_the_commit_is_found_whatever_the_files_beside_it_are_called(self):
        (self.scratch / "git").write_text(f"#!{sys.executable}\nimport sys\nsys.stdout.buffer.write(b'caf\\xe9')\n")
        (self.scratch / "git").chmod(0o700)
        with mock.patch.dict(os.environ, PATH=str(self.scratch)):
            self.assertEqual(kit.git_revision(), "caf\ufffd-dirty")

    def test_progress_never_ends_up_in_the_report(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, mock.patch.object(sys, "stderr", None):
            kit.log("started")  # as with 2>&-
        self.assertEqual(out.getvalue(), "")

    def test_exit_codes(self):
        passed, failed, unjudged = (kit.Gate("g", "", "", verdict) for verdict in (kit.PASS, kit.FAIL, kit.UNJUDGED))
        for gates, strict, code in (
            ([passed], True, 0), ([passed, unjudged], False, 0), ([passed, unjudged], True, 4), ([], False, 0),
            ([], True, 4), ([passed, unjudged, failed], False, 8), ([failed], True, 8),
        ):
            self.assertEqual(kit.exit_code(gates, strict), code)

    def test_tables(self):
        shown = kit.table(["a", "b"], [["x|y", None], ["1\n2", 0]])
        self.assertEqual(shown, "| a | b |\n|---|---|\n| x\\|y | – |\n| 1 2 | 0 |")
        self.assertEqual((kit.number(1234.56), kit.number(None)), ("1,234.6", None))


class CommandLineTest(HarnessTest):
    def test_what_every_tool_refuses(self):
        for option, *values in (
            ("--request-timeout", "0", "-1", "nan", "inf", "1e999", "1000001", "4294967.35", "soon", ""),
            ("--extra-body", "[1]", "{", '{"a": NaN}', '{"a": -Infinity}', '{"a": 1e999}', '{"a": "\\ud800"}',
             '{"a": ' + "[" * 100_000),
        ):
            for value in values:
                with self.subTest(option, value=value[:20]):
                    self.assertEqual(self.run_tool(needle, option, value), kit.USAGE)
                    self.assertIn(f"error: argument {option}: ", self.err)
        args = kit.parser("").parse_args(["--request-timeout", "0.25", "--extra-body", '{"a": "\\ud83d\\ude80"}'])
        self.assertEqual((args.request_timeout, args.extra_body), (0.25, {"a": "🚀"}))

    def test_no_extra_field_may_change_what_a_tool_asks(self):
        # Nothing listens there, so a tool that connects first says something else.
        for tool in (needle, probe, parity):
            for name, value in (("model", "other"), ("messages", []), ("stream", False)):
                code = self.run_tool(tool, "--url", "http://127.0.0.1:9", "--extra-body", json.dumps({name: value}))
                self.assertEqual((code, self.out), (kit.USAGE, ""))
                self.assertIn(f"error: --extra-body: {name} is set by the tool itself", self.err)


# --- Needle -------------------------------------------------------------------------------------


def fnv1a64(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value = (value ^ byte) * 0x100000001B3 % 2**64
    return value


class NeedleCaseTest(unittest.TestCase):
    def test_the_rows_are_the_studys(self):
        # Two of the prompts prod-bench pins by the study's own generator, rebuilt from the rows here.
        rows = kit.delivery_rows(888)
        first = (
            "Write Python asyncio code to retry transient failures with jitter and an overall deadline. Include tests."
        )
        third = (
            "Rédige en français une synthèse pour la direction sur les retards et leurs conséquences financières. "
            "Cite des dossiers précis."
        )
        for task, block, size, pin in (
            (first, rows[:90], 12478, 0x0F716B95CEBAF7F2),
            (third, rows[186:288], 14133, 0x2523519457AD4706),
        ):
            header = "Delivery service export, chronological order, SLA 2000 ms. One row per shipment."
            text = "\n".join([task, header, *block, task]).encode()
            self.assertEqual((len(text), fnv1a64(text)), (size, pin))

    def test_no_row_repeats_at_any_length(self):
        rows = kit.delivery_rows(5000)
        self.assertEqual((len(rows), len(set(rows))), (5000, 5000))

    def test_the_needle_is_where_the_depth_says(self):
        for context, depth, position in (
            (32000, 0, 0), (32000, 10, 58), (32000, 25, 146), (32000, 50, 291), (32000, 75, 436), (32000, 90, 524),
            (32000, 100, 582), (64000, 50, 582), (128000, 100, 2327),
        ):
            with self.subTest(context=context, depth=depth):
                case = needle.build(context, depth, 42, 55)
                lines = case.prompt.split("\n")
                sentence = f"The archival identifier for project Willow is {case.code}."
                self.assertEqual((case.position, lines.count(sentence)), (position, 1))
                self.assertEqual(lines.index(sentence), 1 + position)
                self.assertEqual(lines[-1], "Return only the archival identifier for project Willow.")
                self.assertEqual(len(lines), case.rows + 3)
                self.assertRegex(case.code, "^[0-9a-f]{12}$")

    def test_cases_are_fixed_and_share_no_beginning(self):
        ask = [(context, depth) for context in (32000, 64000, 128000) for depth in (0, 25, 50, 75, 100)]
        cases = [needle.build(*one, 42, 55) for one in ask]
        self.assertEqual(cases, [needle.build(*one, 42, 55) for one in ask])
        self.assertEqual(len({case.code for case in cases}), 15)
        self.assertEqual(len({case.prompt[:16] for case in cases}), 15, "or one would find another in the prefix cache")
        self.assertNotEqual(needle.build(32000, 0, 43, 55).code, cases[0].code)

    def test_lengths_and_depths_as_typed(self):
        self.assertEqual([needle.size(text) for text in ("32k", "128K", "32768")], [32000, 128000, 32768])
        self.assertEqual([needle.size_name(size) for size in (32000, 32768)], ["32k", "32768"])
        self.assertEqual([needle.percent(text) for text in ("0", "12.5", "100%")], [0, 12.5, 100])
        for bad in ("", "k", "0", "-1", "1.5k", "32m"):
            self.assertRaises(needle.argparse.ArgumentTypeError, needle.size, bad)
        for bad in ("", "-1", "101", "half", "nan"):
            self.assertRaises(needle.argparse.ArgumentTypeError, needle.percent, bad)
        self.assertEqual(f"{needle.percent('-0'):g}", "0", "or the case at the start would have another code")


class NeedleRunTest(HarnessTest):
    def run_needle(self, server: MockServer, *args) -> int:
        code = self.run_tool(needle, "--url", server.url, "--out-dir", self.scratch / "out", "--overwrite", *args)
        self.results = self.report("needle")["results"]
        return code

    def test_every_depth_of_64k(self):
        with MockServer(max_model_len=200_000) as server:  # the mock's words make more tokens than the real ones
            self.assertEqual(self.run_needle(server, "--gate"), kit.OK, self.err)
            body = server.seen[0]
        self.assertEqual({key: body[key] for key in body if key != "messages"}, {
            "model": "mock", "temperature": 0.0, "seed": 42, "max_tokens": 1024, "stream": True,
            "stream_options": {"include_usage": True},
        })
        cases = self.results["cases"]
        self.assertEqual([(c["context"], c["depth"]) for c in cases], [(64_000, d) for d in (0, 25, 50, 75, 100)])
        found = {(c["outcome"], c["contained"], c["finish_reason"], c["error"]) for c in cases}
        self.assertEqual(found, {(kit.PASS, True, "stop", None)})
        for case in cases:
            self.assertGreater(case["ttft_ms"], 0)
            self.assertAlmostEqual(case["prefill_tok_s"], case["prompt_tokens"] * 1000 / case["ttft_ms"])
            self.assertGreater(case["decode_tok_s"], 0)
        self.assertEqual([(s["exact"], s["cases"]) for s in self.results["summary"]], [(5, 5)])
        self.assertEqual([gate["id"] for gate in self.report("needle")["gates"]], ["needle-64k"])

    def test_the_code_with_words_around_it_is_a_miss(self):
        with MockServer(faults=["needle_missed"]) as server:
            self.assertEqual(self.run_needle(server, "--contexts", "2k", "--depths", "0,50%"), kit.GATE_FAILED)
        self.assertEqual([(c["outcome"], c["contained"]) for c in self.results["cases"]], [("miss", True)] * 2)
        self.assertIn("depth 0 %: miss; depth 50 %: miss", self.out)

    def test_a_budget_too_small_for_the_answer_is_said(self):
        with MockServer() as server:
            code = self.run_needle(server, "--contexts", "2k", "--depths", "50", "--max-tokens", 5)
            self.assertEqual(code, kit.GATE_FAILED)
        self.assertIn("nothing (cut off by max_tokens)", self.out)

    def test_a_code_that_a_cut_follows_is_no_exact_answer(self):
        """The boundary of a context, with a prompt of about 16K. Each limit leaves the answer another room."""
        case = needle.build(16_000, 50, 42, 55)
        asked = ("--contexts", "16k", "--depths", "50", "--gate")
        for said in (case.code, f"{case.code} is what I found first, but Willow has another."):
            with MockServer(max_model_len=200_000, answers={"project Willow": said}) as server:
                self.run_needle(server, *asked)
                usage = self.results["cases"][0]
                prompt, spent = usage["prompt_tokens"], usage["completion_tokens"]
                code_at = len(pieces("Let me think about that. ")) + 1
                exact = said == case.code
                self.assertEqual(usage["outcome"], kit.PASS if exact else "miss")
                fit, budget, context = (kit.OK, kit.PASS), (kit.GATE_FAILED, "miss"), (kit.NOT_JUDGED, kit.UNJUDGED)
                ends = [
                    # room, max_tokens, what becomes of it
                    (1024, 1024, fit if exact else budget),      # the answer has all it was promised
                    (1023, 1024, fit if exact else budget),      # it has not, and ends by itself: nothing is missing
                    (spent + 1, 1024, fit if exact else budget),
                    (code_at, 1024, context),                    # the context ends it, right after the code
                    (code_at, code_at, budget),                  # so does max_tokens, which had room
                    (1, 1024, context),
                    (0, 1024, context),                          # the server refuses the prompt
                ]
                for room, max_tokens, (code, outcome) in ends:
                    server.max_model_len = prompt + room
                    with self.subTest(said, room=room, max_tokens=max_tokens):
                        self.assertEqual(self.run_needle(server, *asked, "--max-tokens", max_tokens), code, self.out)
                        found = self.results["cases"][0]
                        self.assertEqual(found["outcome"], outcome)
                        if (room, max_tokens) == (code_at, 1024):
                            self.assertEqual((found["answer"], found["finish_reason"]), (case.code, "length"))
                            self.assertIn(f"the server ended the reply after {code_at} of 1,024 tokens", self.out)

    def test_what_does_not_fit_is_not_judged_and_never_shortened(self):
        with MockServer(max_model_len=40000) as server:
            fits = ("--contexts", "2k,64k", "--depths", "50")
            self.assertEqual(self.run_needle(server, *fits), kit.OK)
            self.assertEqual(len(server.seen), 1, "the long one is not sent")
            self.assertEqual([gate["id"] for gate in self.report("needle")["gates"]], ["needle-2k", "needle-64k"])
            self.assertEqual(self.run_needle(server, *fits, "--gate"), kit.NOT_JUDGED)
            self.assertIn("| 64k | – | – |", self.out, "no recall, which is not a recall of zero")
            self.assertIn("**needle-64k: not judged**: nothing asked", self.out)
            self.assertIn("the server's context is 40,000 tokens", self.out)
            # Here the harness thinks that it fits, and the server's own count says no.
            self.assertEqual(self.run_needle(server, "--contexts", "36k", "--depths", "50", "--gate"), kit.NOT_JUDGED)
        self.assertRegex(self.results["cases"][0]["error"], r"HTTP 400 context_length_exceeded: prompt is \d+ tokens")

    def test_a_failed_request_is_a_failure(self):
        with MockServer(faults=["cut_streams"]) as server:
            self.assertEqual(self.run_needle(server, "--contexts", "2k", "--depths", "50"), kit.GATE_FAILED)
        self.assertEqual(self.results["cases"][0]["outcome"], "failed")
        self.assertIn("the connection closed before the reply ended", self.out)

    def test_a_request_that_is_never_started_is_a_failure(self):
        with MockServer(max_concurrency=0) as server:
            code = self.run_needle(server, "--contexts", "2k", "--depths", "50", "--request-timeout", 0.5)
        self.assertEqual((code, self.results["cases"][0]["outcome"]), (kit.GATE_FAILED, "failed"))
        self.assertIn("no event for 0.5 s, keep-alive comments aside", self.out)

    def test_a_cached_prompt_is_not_passed_off_as_a_cold_one(self):
        stream = kit.ChatStream(sent=0.0, end=3.0, text_at=[2.0, 3.0])
        stream.chunks.usage = {
            "prompt_tokens": 1000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 600},
        }
        case = needle.build(1000, 50, 42, 55)
        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m"})
        with mock.patch.object(kit, "stream_chat", return_value=stream):
            result = needle.ask(target, case, 16)
        self.assertEqual((result["cached_tokens"], result["prefill_tok_s"]), (600, 200), "400 tokens in 2 s")
        page = needle.render(needle.summarize([result]), [result])
        self.assertIn("1 of 1 prompts were partly in the prefix cache", page)
        stream.chunks.usage["prompt_tokens_details"] = {"cached_tokens": 1200}
        with mock.patch.object(kit, "stream_chat", return_value=stream):
            self.assertIsNone(needle.ask(target, case, 16)["prefill_tok_s"], "no server reads less than nothing")

    def test_a_row_has_a_length(self):
        for length in ("0", "-55", "nan", "inf"):
            code = self.run_tool(needle, "--url", "http://127.0.0.1:9", "--tokens-per-row", length)
            self.assertEqual(code, kit.USAGE)
            self.assertIn("error: argument --tokens-per-row: ", self.err)


# --- The probe ----------------------------------------------------------------------------------


def finished() -> kit.ChatStream:
    stream = kit.ChatStream(sent=0.0, text_at=[1.0, 2.0], end=2.0, status=200)
    stream.chunks.add(chunk({"role": "assistant", "content": "x"}))
    stream.chunks.add(chunk({}, "length"))
    return stream


class ProbeVerdictTest(unittest.TestCase):
    def test_the_verdict_on_a_pass_in_peace(self):
        refused, broken = kit.ChatStream(status=429, error="HTTP 429"), kit.ChatStream(status=200, error="cut")
        odd = finished()
        odd.chunks.problem("two roles")
        unexplained = kit.ChatStream(status=200)
        unexplained.chunks.add(chunk({"role": "assistant", "content": "x"}))
        for streams, expected, reason in (
            ([finished(), finished()], kit.PASS, ""),
            ([finished(), unexplained], kit.FAIL, "stream 1: the stream ended without a finish_reason"),
            ([finished(), refused], kit.UNJUDGED, "for 2 at once, start sparkplug with --queue-capacity 2"),
            ([finished(), broken], kit.FAIL, "stream 1: cut"),
            ([refused, broken], kit.FAIL, "stream 1: cut"),
            ([finished(), odd], kit.FAIL, "two roles"),
        ):
            gate = probe.judge_streams(2, probe.summarize(streams))
            self.assertEqual(gate.verdict, expected, gate)
            self.assertIn(reason, gate.reason or "")

    def test_the_verdict_on_hanging_up(self):
        fine = {
            "left_mid_stream": 1, "left_before_first_token": 1, "stayed": 2, "stayed_finished": 2, "refused": 0,
            "failed": [], "text_changed": [], "has_health": True, "drained_s": 0.1, "after_refused": 0,
            "after_failed": [],
        }
        for expected, reason, changed in (
            (kit.PASS, None, {}),
            (kit.PASS, None, {"has_health": False, "drained_s": None}),
            (kit.FAIL, "slots still taken", {"drained_s": None}),
            (kit.FAIL, "stream 0: cut", {"stayed_finished": 1, "failed": ["stream 0: cut"]}),
            (kit.FAIL, "the text of streams [2] changed", {"text_changed": [2]}),
            (kit.FAIL, "next round, stream 1: cut", {"after_failed": ["stream 1: cut"]}),
            (kit.UNJUDGED, "429", {"after_refused": 1}),
            (kit.UNJUDGED, "no client got to hang up", {"left_mid_stream": 0, "left_before_first_token": 0}),
            (kit.UNJUDGED, "no client got to hang up mid-stream", {"left_mid_stream": 0}),
        ):
            gate = probe.judge_aborts(4, {**fine, **changed}, same_text_promised=True)
            self.assertEqual(gate.verdict, expected, gate)
            self.assertIn(reason or "", gate.reason or "")
        others = probe.judge_aborts(4, {**fine, "text_changed": [2]}, same_text_promised=False)
        self.assertEqual(others.verdict, kit.PASS, "only sparkplug promises that a stream's text is its own")

    def test_an_error_before_a_client_could_hang_up_counts_too(self):
        fine, left = finished(), kit.ChatStream(status=200, left=True)
        target = kit.Target(kit.Client("http://127.0.0.1:9", timeout=5), {"id": "m"})
        for status, expected, reason in ((500, kit.FAIL, "stream 1: HTTP 500"), (429, kit.UNJUDGED, "429")):
            unlucky = kit.ChatStream(status=status, error=f"HTTP {status}")
            with mock.patch.object(probe, "run_pass", side_effect=[[fine, unlucky, fine, left], [fine] * 4]):
                aborts = probe.disturb(target, [fine] * 4, ["a"] * 4, ["b"] * 4, {})
            gate = probe.judge_aborts(4, aborts, same_text_promised=True)
            self.assertEqual((gate.verdict, gate.value), (expected, "1 left, 2 of 2 others finished"))
            self.assertIn(reason, gate.reason)

    def test_a_stream_that_ends_without_a_reason_is_not_finished(self):
        fine, left, unexplained = finished(), kit.ChatStream(status=200, left=True), kit.ChatStream(status=200)
        target = kit.Target(kit.Client("http://127.0.0.1:9", timeout=5), {"id": "m"})
        with mock.patch.object(probe, "run_pass", side_effect=[[fine, left, unexplained, left], [fine] * 4]):
            aborts = probe.disturb(target, [fine] * 4, ["a"] * 4, ["b"] * 4, {})
        self.assertEqual((aborts["stayed_finished"], aborts["text_changed"]), (1, []))
        self.assertEqual(aborts["failed"], ["stream 2: the stream ended without a finish_reason"], "who left may do so")
        self.assertEqual(probe.of_stream(0, unexplained)["error"], "the stream ended without a finish_reason")

    def test_a_server_at_rest(self):
        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m"})
        for replies, idle in (
            ([{"active": 0, "queue_depth": 0}], True), ([{"active": 0}], True),
            ([{"active": 0, "queue_depth": 1}], False), ([{"active": 1}], False), ([None], False),
            ([None, {"active": 2}, {"active": 0}], True),
        ):
            health = itertools.chain(replies, itertools.repeat(replies[-1]))
            with (mock.patch.object(probe, "DRAIN_TIMEOUT", 5 if idle else 0.1),
                  mock.patch.object(kit.Target, "health", lambda _self: next(health))):
                self.assertEqual(probe.wait_idle(target) is not None, idle, replies)

    def test_rest_that_is_heard_of_too_late_is_not_rest_in_time(self):
        """The time was looked at before /healthz was asked, not after: an answer that took longer than all the time
        there is counted as rest, and `aborts` passed with "slots still taken 15 s later" untold."""
        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m"})

        def late(_self):
            time.sleep(0.4)
            return {"active": 0, "queue_depth": 0}

        with mock.patch.object(probe, "DRAIN_TIMEOUT", 0.2), mock.patch.object(kit.Target, "health", late):
            self.assertIsNone(probe.wait_idle(target))
        with mock.patch.object(probe, "DRAIN_TIMEOUT", 5), mock.patch.object(kit.Target, "health", late):
            self.assertAlmostEqual(probe.wait_idle(target), 0.4, delta=0.3)

    def test_a_server_that_goes_silent_when_clients_hang_up_has_not_come_to_rest(self):
        fine, left, hung_up = finished(), kit.ChatStream(status=200, left=True), []

        def run_pass(_target, _prompts, _config, leavers=()) -> list[kit.ChatStream]:
            hung_up.extend(leavers)
            return [fine, left if leavers else fine]

        target = kit.Target(kit.Client("http://127.0.0.1:9", timeout=5), {"id": "m"})
        for silent, expected in ((False, (kit.PASS, None)), (True, (kit.FAIL, "slots still taken 0.1 s later"))):
            hung_up.clear()
            at_rest = {"active": 0, "queue_depth": 0}
            with (mock.patch.object(probe, "run_pass", run_pass),
                  mock.patch.object(probe, "DRAIN_TIMEOUT", 0.1 if silent else 5),
                  mock.patch.object(kit.Target, "health", lambda _self: None if silent and hung_up else at_rest)):
                aborts = probe.disturb(target, [fine] * 2, ["a"] * 2, ["b"] * 2, {})
                gate = probe.judge_aborts(2, aborts, same_text_promised=True)
            self.assertEqual((gate.verdict, gate.reason), expected)

    def test_a_thread_that_cannot_be_started_does_not_leave_the_others_waiting(self):
        start, started = threading.Thread.start, []

        def limited(thread: threading.Thread) -> None:
            if len(started) == 2:
                raise RuntimeError("can't start new thread")
            started.append(thread)
            start(thread)

        def stream_chat(_client, _body, ready, _leave_after) -> kit.ChatStream:
            ready()
            return kit.ChatStream()

        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m"})
        # With a barrier that waits for ever, as the probe's does, a mistake here would never end.
        barrier = functools.partial(threading.Barrier, timeout=5)
        with (mock.patch.object(kit, "stream_chat", stream_chat), mock.patch.object(threading.Thread, "start", limited),
              mock.patch.object(threading, "Barrier", barrier)):
            with self.assertRaisesRegex(kit.UsageError, "3 streams at once are too many for this host: can't start"):
                probe.run_pass(target, ["a", "b", "c"], {"max_tokens": 1, "ignore_eos": True})

    def test_no_two_streams_of_a_run_send_the_same_beginning(self):
        prompts = [
            probe.prompt(123, level, number, stream, 512)
            for level in (1, 4, 8, 16) for number in range(5) for stream in range(level)
        ]
        self.assertEqual(len({text[:24] for text in prompts}), len(prompts))
        rows = [set(probe.prompt(123, 8, 1, stream, 512).split("\n")[1:-1]) for stream in range(8)]
        self.assertTrue(all(rows[i] - rows[j] for i in range(8) for j in range(8) if i != j), "nor the same rows")

    def test_a_pass_starts_all_its_streams_together(self):
        arrived = []

        def stream_chat(_client, _body, ready, _leave_after) -> kit.ChatStream:
            arrived.append(ready())
            return kit.ChatStream()

        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m"})
        with mock.patch.object(kit, "stream_chat", stream_chat):
            probe.run_pass(target, ["a", "b", "c"], {"max_tokens": 1, "ignore_eos": True})
        self.assertEqual(sorted(arrived), [0, 1, 2], "each waits at one barrier for the last")


class ProbeRunTest(HarnessTest):
    def run_probe(self, server: MockServer, *args) -> int:
        code = self.run_tool(probe, "--url", server.url, "--out-dir", self.scratch / "out", "--overwrite", *args)
        self.levels = {level["concurrency"]: level for level in self.report("probe")["results"]["levels"]}
        self.verdicts = {gate["id"]: gate["verdict"] for gate in self.report("probe")["gates"]}
        return code

    def test_sixteen_at_once(self):
        with MockServer(step_s=0.001, max_concurrency=16, gather=16) as server:
            code = self.run_probe(server, "--levels", 16, "--max-tokens", 200, "--gate")
            self.assertEqual((code, server.peak), (kit.OK, 16), self.err)
            body = server.seen[0]
        self.assertEqual({key: body[key] for key in body if key != "messages"}, {
            "model": "mock", "temperature": 0.0, "max_tokens": 200, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True},
        })
        level = self.levels[16]
        self.assertEqual((level["summary"]["finished"], level["aborts"]["stayed_finished"]), (16, 8))
        self.assertEqual({stream["completion_tokens"] for stream in level["streams"]}, {200})
        self.assertEqual(self.verdicts, {"streams@c16": kit.PASS, "aborts@c16": kit.PASS})
        self.assertIn("| 16 | 16 | 4 | 4 | 8 | 0 | 0 |", self.out)

    def test_all_levels_with_clients_that_hang_up(self):
        with MockServer(step_s=0.001) as server:
            code = self.run_probe(server, "--max-tokens", 200, "--gate")
            cancelled = server.counters["cancelled"]
        self.assertEqual(code, kit.OK, self.err)
        self.assertEqual(list(self.levels), [1, 4, 8, 16])
        aborts = [level["aborts"] for level in self.levels.values()]
        left = [(a["left_mid_stream"], a["left_before_first_token"], a["stayed"]) for a in aborts]
        self.assertEqual(left, [(1, 0, 0), (1, 1, 2), (2, 2, 4), (4, 4, 8)])
        self.assertEqual(cancelled, 15, "the server noticed every one of them")
        self.assertIn("The server runs 8 streams at once. At c16 the others wait in its queue.", self.out)

    def test_a_server_that_does_not_get_over_it(self):
        for fault, reason in (
            ("leaks_slots", "slots still taken"),
            ("abort_breaks_others", "the connection closed before the reply ended"),
            ("abort_breaks_later", "next round, stream 0: "),
            ("abort_changes_text", "the text of streams [0, 2] changed"),
        ):
            with (self.subTest(fault), mock.patch.object(probe, "DRAIN_TIMEOUT", 0.3),
                  MockServer(step_s=0.001, max_concurrency=16, faults=[fault]) as server):
                code = self.run_probe(server, "--levels", 4, "--max-tokens", 200)
                self.assertEqual(code, kit.GATE_FAILED)
                self.assertEqual(self.verdicts, {"streams@c4": kit.PASS, "aborts@c4": kit.FAIL})
                self.assertIn(reason, self.out)

    def test_a_slot_that_is_never_freed_does_not_hang_the_probe(self):
        with (mock.patch.object(probe, "DRAIN_TIMEOUT", 0.3),
              MockServer(step_s=0.001, max_concurrency=1, faults=["leaks_slots"]) as server):
            code = self.run_probe(server, "--levels", 1, "--max-tokens", 200, "--request-timeout", 1)
        self.assertEqual((code, self.verdicts), (kit.GATE_FAILED, {"streams@c1": kit.PASS, "aborts@c1": kit.FAIL}))
        self.assertIn("slots still taken 0.3 s later; next round, stream 0: ", self.out)
        self.assertIn("no event for 1 s, keep-alive comments aside", self.out)

    def test_answers_too_short_to_hang_up_on(self):
        with MockServer(step_s=0.001) as server:
            self.assertEqual(self.run_probe(server, "--levels", 4, "--max-tokens", 2, "--gate"), kit.NOT_JUDGED)
        self.assertEqual(self.verdicts, {"streams@c4": kit.PASS, "aborts@c4": kit.UNJUDGED})
        self.assertIn("aborts@c4: not judged**: 1 left, 2 of 2 others finished", self.out)
        self.assertIn("no client got to hang up mid-stream", self.out)

    def test_streams_that_break_and_requests_that_are_refused(self):
        with MockServer(faults=["cut_streams"]) as server:
            self.assertEqual(self.run_probe(server, "--levels", 2), kit.GATE_FAILED)
            self.assertEqual(self.verdicts["streams@c2"], kit.FAIL)
            self.assertIn("0 of 2 finished", self.out)
        with MockServer(refuse=5) as server:
            self.assertEqual(self.run_probe(server, "--levels", 4, "--gate"), kit.NOT_JUDGED)
            self.assertEqual(self.verdicts["streams@c4"], kit.UNJUDGED)
            self.assertIn("for 4 at once, start sparkplug with --queue-capacity 4", self.out)


# --- Conformance --------------------------------------------------------------------------------

# What each fault must be caught by, at least. Every check is here, so every check is known to be able to fail.
CAUGHT = {
    "content_type": "models.list chat.sync completions.sync responses.sync tokenize.text",
    "model_listed_twice": "models.list",
    "model_page_differs": "models.retrieve",
    "model_unchecked": "models.unknown errors.unknown_model",
    "null_finish": "chat.sync",
    "usage_sum": "chat.sync chat.stream_usage completions.sync responses.sync",
    "ignores_budget": "chat.budget responses.incomplete",
    "budget_says_stop": "chat.budget",
    "ignores_max_completion_tokens": "chat.budget",
    "parts_differ": "chat.parts",
    "developer_dropped": "chat.roles",
    "conversation_forgotten": "chat.roles",
    "stop_included": "chat.stop",
    "stop_streamed": "chat.stop",
    "seed_ignored": "chat.sampling n.sampled",
    "temperature_ignored": "chat.sampling n.sampled",
    "logprobs_short": "chat.logprobs",
    "logprobs_unsorted": "chat.logprobs",
    "no_done": "chat.stream completions.stream",
    "event_after_done": "chat.stream",
    "chunk_ids": "chat.stream",
    "stream_head": "chat.stream",
    "no_role": "chat.stream",
    "finish_twice": "chat.stream",
    "no_finish": "chat.stream",
    "cut_streams": "chat.stream",
    "usage_unasked": "chat.stream",
    "usage_missing": "chat.stream_usage",
    "usage_with_choices": "chat.stream_usage",
    "stream_differs": "chat.stream_equals_sync tools.stream n.stream",
    "tool_name_wrong": "tools.named tools.stream tools.required tools.auto responses.tools",
    "tool_index_missing": "tools.stream",
    "tool_id_repeated": "tools.stream",
    "arguments_object": "tools.named tools.stream",
    "arguments_broken": "tools.named tools.stream tools.required tools.auto responses.tools",
    "tools_despite_none": "tools.none",
    "call_not_made": "tools.named tools.stream tools.required responses.tools",
    "two_calls": "tools.parallel",
    "tool_finish_stop": "tools.named tools.auto",
    "tool_result_ignored": "tools.roundtrip responses.tool_roundtrip",
    "choice_unchecked": "tools.unknown_choice",
    "format_ignored": "format.json_object format.json_schema responses.format",
    "format_extra_key": "format.json_schema",
    "format_unchecked": "format.invalid",
    "format_text_differs": "format.text",
    "n_ignored": "n.sync n.sampled n.stream",
    "n_index_zero": "n.sync",
    "n_prompt_counted_each": "n.sync",
    "n_same": "n.sampled",
    "n_unchecked": "n.invalid",
    "prediction_echoed": "prediction.same_answer",
    "prediction_param": "prediction.invalid",
    "completion_default_long": "completions.default_budget",
    "completion_order": "completions.list",
    "echo_ignored": "completions.echo",
    "tokens_miscounted": "completions.tokens",
    "columns_uneven": "completions.logprobs",
    "response_sequence": "responses.stream",
    "response_event_name": "responses.stream",
    "response_done_marker": "responses.stream",
    "response_text_differs": "responses.stream",
    "response_pieces_differ": "responses.stream",
    "response_says_completed": "responses.incomplete",
    "response_no_text": "responses.sync",
    "silent": "chat.stream responses.sync",
    "previous_ignored": "responses.previous",
    "instructions_dropped": "responses.items",
    "input_unchecked": "responses.invalid",
    "response_call_missing": "responses.tools",
    "response_format_ignored": "responses.format",
    "tokenize_count": "tokenize.text",
    "detokenize_lossy": "tokenize.roundtrip",
    "detokenize_unchecked": "detokenize.invalid",
    "chat_count": "tokenize.chat",
    "error_plain": "errors.wrong_type errors.key models.unknown",
    "error_200": "errors.wrong_type errors.key models.unknown prediction.invalid",
    "error_param": "errors.wrong_type errors.out_of_range tools.unknown_choice",
    "error_stream_200": "errors.before_stream",
    "key_unchecked": "errors.key",
    "no_allow": "errors.method",
    "context_unchecked": "errors.context_length",
    "json_unchecked": "errors.invalid_json",
    "messages_unchecked": "errors.missing_messages errors.empty_messages",
    "path_unchecked": "errors.unknown_path",
}
# Faults the conformance suite does not look for: the probe and the needle suite do, and the paired runs of
# test_paired.py.
ELSEWHERE = {
    "leaks_slots", "abort_breaks_others", "abort_breaks_later", "abort_changes_text", "needle_missed",
    "drafts_hurt", "batch_hurts", "cache_hurts", "constraint_hurts", "drafts_reword", "batch_rewords", "cache_rewords",
    "k_ignored", "bypass_ignored", "strict_ignored",
}


class ParityTest(HarnessTest):
    def outcomes(self, names=None, **server) -> dict[str, dict]:
        """What the checks say of a mock server set up like this."""
        with MockServer(max_model_len=2000, **server) as running:
            suite = parity.Suite(target_of(running))
            checks = [one for one in parity.CHECKS if names is None or one.name in names]
            return {one.name: parity.run_check(one, suite) for one in checks}

    def test_a_server_that_keeps_every_promise_passes_every_check(self):
        for name, result in self.outcomes(api_key="k").items():
            self.assertEqual((result["outcome"], result["problems"]), (kit.PASS, []), name)

    def test_every_fault_is_caught(self):
        self.assertEqual(CAUGHT.keys() | ELSEWHERE, FAULTS)
        for fault, names in CAUGHT.items():
            with self.subTest(fault):
                results = self.outcomes(names.split(), api_key="k", faults=[fault])
                outcomes = {name: result["outcome"] for name, result in results.items()}
                self.assertEqual(outcomes, dict.fromkeys(names.split(), kit.FAIL))
                self.assertTrue(all(result["problems"] for result in results.values()))

    def test_every_check_can_fail(self):
        caught = {name for names in CAUGHT.values() for name in names.split()}
        self.assertEqual(caught, {one.name for one in parity.CHECKS})
        self.assertTrue(all(inspect.isgeneratorfunction(one.run) for one in parity.CHECKS))

    def test_a_server_without_a_feature_says_so_and_does_not_fail(self):
        results = self.outcomes(without=MAIN_LACKS - {"error_bodies"})
        unsupported = {name for name, r in results.items() if r["outcome"] == parity.UNSUPPORTED}
        self.assertEqual({name.split(".")[0] for name in unsupported},
                         {"models", "n", "format", "prediction", "completions", "responses", "tokenize", "detokenize"})
        others = {r["outcome"] for name, r in results.items() if name not in unsupported}
        self.assertEqual(others, {kit.PASS, parity.NOT_APPLICABLE})
        self.assertTrue(all(r["notes"] for name, r in results.items() if name in unsupported))
        gate = parity.judge(list(results.values()))
        self.assertEqual(gate.verdict, kit.UNJUDGED)
        self.assertEqual(kit.exit_code([gate], strict=False), kit.OK)

    def test_the_core_may_not_be_unsupported(self):
        def refused(_suite):
            """Never works."""
            raise parity.Unsupported("no such path")
            yield

        for core, outcome in ((True, kit.FAIL), (False, parity.UNSUPPORTED)):
            result = parity.run_check(parity.Check("x", "", refused, core, False), None)
            self.assertEqual(result["outcome"], outcome)
        core = {one.name for one in parity.CHECKS if one.core}
        self.assertGreaterEqual(core, {"models.list", "chat.sync", "chat.stream"})

    def test_sparkplugs_own_promises_are_notes_on_another_server(self):
        for fault, name in (("error_param", "errors.wrong_type"), ("stream_differs", "chat.stream_equals_sync")):
            result = self.outcomes([name], owner="vllm", faults=[fault])[name]
            self.assertEqual((result["outcome"], len(result["notes"])), (kit.PASS, 1), result)

    def test_a_reasoning_model_gets_room_to_answer(self):
        with MockServer(answers={"Say hello": ""}) as server:
            suite = parity.Suite(target_of(server))
            self.assertEqual((suite.room, suite.call_room), (1024, 1024))
        with MockServer() as server:
            suite = parity.Suite(target_of(server))
            self.assertEqual((suite.room, suite.call_room, suite.brief), (64, 256, {"reasoning_effort": "none"}))

    def test_calls_the_model_writes_by_itself_get_more_room(self):
        with MockServer() as server:
            suite = parity.Suite(target_of(server))
            for one in parity.CHECKS:
                if one.name in ("tools.required", "tools.auto", "tools.parallel"):
                    self.assertEqual(parity.run_check(one, suite)["outcome"], kit.PASS)
            self.assertEqual([body["max_tokens"] for body in server.seen if body.get("tools")], [256] * 5)

    def test_shapes(self):
        for spec, value, expected in (
            ({"a": int, "b?": str}, {"a": 1, "c": 2}, []),
            ({"a": int, "b?": str}, {"b": 2}, ["x.a is missing", "x.b is 2, not str"]),
            ({"a": int}, [], ["x is [], not an object"]),
            ([{"a": 1}], [{"a": 1}, {"a": 2}], ["x[1].a is 2, not 1"]),
            ([int], {}, ["x is {}, not an array"]),
            ({"stop", "length"}, "stop", []),
            ({"stop", "length"}, None, ["x is null, not one of length, stop"]),
            ((str, None), None, []),
            ((str, None), 3, ["x is 3"]),
            (int, True, ["x is true, not int"]),
            (None, 0, ["x is 0, not null"]),
            (1, True, ["x is true, not 1"]),
            (parity.a_count, -1, ["x is -1, not a count"]),
            (parity.a_log_probability, -9999.0, []),
            (parity.a_log_probability, 0.5, ["x is 0.5, not a log probability"]),
            (parity.a_log_probability, -math.inf, ["x is -Infinity, not a log probability"]),
            (parity.a_log_probability, math.nan, ["x is NaN, not a log probability"]),
        ):
            self.assertEqual(list(parity.mismatches(value, spec, "x")), expected)

    def test_a_reply_that_cannot_be_read_fails_its_check_and_not_the_run(self):
        deep = "[" * 100_000 + "]" * 100_000
        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m"})
        with mock.patch.object(parity.Suite, "_find_short_answers"):
            suite = parity.Suite(target)
        checks = {one.name: one for one in parity.CHECKS}
        choice = {"index": 0, "text": "x", "logprobs": None, "finish_reason": "stop"}
        whole = {"id": "a", "object": "text_completion", "model": "m", "choices": [choice],
                 "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}

        def ended(name: str, body: str, *events: str) -> dict:
            """How a check ends if every reply is this body, and every stream has these events."""
            reply = kit.Reply(200, {"content-type": "application/json"}, body.encode(), 0.0)
            events = [kit.SseEvent("message", event) for event in events]
            with (mock.patch.object(kit.Client, "request", return_value=reply),
                  mock.patch.object(parity.Suite, "events", return_value=events)):
                return parity.run_check(checks[name], suite)

        for name, body, *events in (
            ("models.list", deep), ("chat.sync", deep),
            ("completions.sync", json.dumps({**whole, "created": 10**400})),
            ("completions.stream", json.dumps(whole), deep, "[DONE]"),
            ("completions.stream", json.dumps(whole), "NaN", "[DONE]"),
            ("responses.stream", json.dumps({"output": [], "status": "completed"}), deep),
        ):
            with self.subTest(name, body=body[:20]):
                result = ended(name, body, *events)
                self.assertEqual(result["outcome"], kit.FAIL)
                self.assertTrue(result["problems"])
        with self.assertRaisesRegex(kit.RunFailed, "the content is not JSON"):
            parity.json_object(deep, "the content")

    def test_a_model_with_random_weights_may_say_nothing(self):
        with MockServer(faults=["silent"]) as server:
            args = ("--url", server.url, "--only", "chat.stream,responses.sync", "--gate")
            self.assertEqual(self.run_tool(parity, *args), kit.GATE_FAILED)
            self.assertEqual(self.run_tool(parity, *args, "--wire-only"), kit.NOT_JUDGED)
        self.assertIn("parity: not judged**: 2 not judged", self.out)

    def test_a_stream_that_is_never_started_fails_its_check(self):
        silence = "no event for 0.5 s, keep-alive comments aside"
        with MockServer(max_concurrency=0) as server:
            suite = parity.Suite(kit.connect(kit.Client(server.url, timeout=0.5)))
            (check,) = (one for one in parity.CHECKS if one.name == "chat.stream")
            result = parity.run_check(check, suite)
            with self.assertRaisesRegex(kit.RunFailed, silence):
                suite.events(parity.RESPONSES, {"input": "Hi"})
        self.assertEqual(result["outcome"], kit.FAIL)
        self.assertIn(silence, result["problems"][0])

    def test_the_command_line(self):
        with MockServer(api_key="k", max_model_len=2000, without=["format"]) as server:
            args = ("--url", server.url + "/v1", "--api-key", "k", "--out-dir", self.scratch / "out", "--overwrite")
            self.assertEqual(self.run_tool(parity, *args), kit.OK, self.err)
            self.assertIn(f"parity: not judged**: {len(parity.CHECKS) - 3} pass, 3 unsupported", self.out)
            self.assertEqual(self.run_tool(parity, *args, "--gate"), kit.NOT_JUDGED)
            self.assertEqual(self.run_tool(parity, *args, "--gate", "--only", "chat.*,errors.key"), kit.OK)
            self.assertEqual(self.run_tool(parity, *args, "--gate", "--wire-only"), kit.OK)
        report = self.report("parity")
        self.assertIn("tools.auto", report["results"]["left_out"])
        self.assertNotIn("tools.auto", [one["name"] for one in report["results"]["checks"]])
        self.assertEqual(self.run_tool(parity, "--only", "nothing.*"), kit.USAGE)
        self.assertEqual(self.run_tool(parity, "--list"), kit.OK)
        self.assertEqual(self.out.count("\n"), 2 + len(parity.CHECKS))


# --- As processes -------------------------------------------------------------------------------


class ProcessTest(HarnessTest):
    SCRIPTS = ("openai_parity.py", "paired_eval.py", "needle_suite.py", "concurrency_probe.py")

    def test_help_and_usage_errors(self):
        for process in [self.start(script, "--help") for script in self.SCRIPTS]:
            out, err = process.communicate(timeout=60)
            self.assertEqual((process.returncode, err), (kit.OK, ""))
            self.assertIn("--out-dir", out)
        for process in (
            self.start("paired_eval.py", "--suites", "essays"), self.start("needle_suite.py", "--depths", "120"),
            self.start("concurrency_probe.py", "--levels", "0"), self.start("openai_parity.py", "--extra-body", "[1]"),
        ):
            _, err = process.communicate(timeout=60)
            self.assertEqual(process.returncode, kit.USAGE)
            self.assertIn("error:", err)

    def test_a_server_that_is_not_there(self):
        with socket.create_server(("127.0.0.1", 0)) as unused:
            url = f"http://127.0.0.1:{unused.getsockname()[1]}"
        for process in [self.start(script, "--url", url) for script in self.SCRIPTS]:
            out, err = process.communicate(timeout=60)
            self.assertEqual((process.returncode, out), (kit.RUN_FAILED, ""))
            self.assertIn("Connection refused", err)
            self.assertNotIn("Traceback", err)

    def test_a_reader_who_has_seen_enough_does_not_change_the_verdict(self):
        with MockServer(faults=["needle_missed"]) as server:
            needles = ("needle_suite.py", "--url", server.url, "--contexts", "1k", "--depths", "50")
            for code, command in ((kit.OK, ("openai_parity.py", "--list")), (kit.GATE_FAILED, needles)):
                process = self.start(*command)
                process.stdout.close()  # long before it has something to say
                err = process.stderr.read()
                process.stderr.close()
                self.assertEqual((process.wait(60), "Error" in err), (code, False), err)

    def test_a_run_goes_on_when_nobody_reads_how_it_goes(self):
        with MockServer() as server:
            process = self.start("needle_suite.py", "--url", server.url, "--contexts", "1k", "--depths", "50")
            process.stderr.close()
            page = process.stdout.read()
            process.stdout.close()
            self.assertEqual(process.wait(60), kit.OK)
        self.assertIn("**needle-1k: pass**", page)

    def test_a_dry_run_against_the_mock_as_a_process(self):
        server = self.start("tests/mock_openai.py", "--port", 0, "--step-ms", 0.1)
        url = server.stdout.readline().strip()
        runs = (
            ("openai_parity.py", "--only", "chat.*"), ("needle_suite.py", "--contexts", "4k"),
            ("concurrency_probe.py", "--levels", "1,2"),
        )
        for process in [self.start(script, "--url", url, "--gate", *args) for script, *args in runs]:
            out, err = process.communicate(timeout=60)
            self.assertEqual(process.returncode, kit.OK, err)
            self.assertTrue(out.startswith("# sparkplug-mock: "))
        server.kill()
        server.communicate(timeout=60)


if __name__ == "__main__":
    unittest.main()
