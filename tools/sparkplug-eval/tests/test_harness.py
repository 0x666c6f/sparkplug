"""Tests of the harness, on the CPU alone: its parsing and arithmetic by example, and every tool end to end
against the mock server in ``mock_openai.py``.

    python3 -m unittest discover -s tools/sparkplug-eval/tests -v
"""

from __future__ import annotations

import contextlib
import inspect
import io
import itertools
import json
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
sys.path[:0] = [str(TOOLS), str(HERE)]

import evalkit as kit  # noqa: E402
import openai_parity as parity  # noqa: E402
from mock_openai import FAULTS, MAIN_LACKS, MockServer  # noqa: E402


class HarnessTest(unittest.TestCase):
    """A scratch directory, and a way to run a tool as its command line does."""

    def setUp(self):
        scratch = tempfile.TemporaryDirectory(prefix="sparkplug-eval-test-")
        self.addCleanup(scratch.cleanup)
        self.scratch = Path(scratch.name)

    def run_tool(self, tool, *args) -> int:
        """The exit code. What the tool printed is in ``self.out`` and ``self.err``."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = tool.main([str(arg) for arg in args])
            except SystemExit as e:
                code = e.code
        self.out, self.err = out.getvalue(), err.getvalue()
        return code

    def write(self, name: str, *rows) -> Path:
        """A JSON-lines file of ``rows``."""
        path = self.scratch / name
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def report(self, name: str) -> dict:
        return json.loads((self.scratch / "out" / f"{name}.json").read_text(encoding="utf-8"))


def target_of(server: MockServer, **extra) -> kit.Target:
    return kit.connect(kit.Client(server.url, server.api_key, timeout=30), extra=extra)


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
        first = chunk(self.call(0, id="a", type="function", name="f"))
        no_index = chunk(self.call(None, id="a", type="function", name="f"))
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
            ("after the usage chunk", [start, usage, chunk({}, "stop")]),
            ("has no `index`, which clients merge by", [start, no_index]),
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
            ("an event is not JSON: {\"id", sse(text, "{\"id"), 1),
            ("a chunk is not shaped as one", sse(json.dumps({**chunk({}), "choices": [7]})), 0),
            ("an event is not UTF-8", sse(end=b"data: \xff\n\n"), 0),
            ("HTTP 503 busy", refused, 0),
            ("Remote end closed connection", b"", 0),
        ):
            with self.subTest(expected), RawServer(reply) as server:
                stream = kit.stream_chat(kit.Client(server.url, timeout=5), {})
                self.assertIn(expected, stream.error)
                self.assertEqual(len(stream.text_at), chunks)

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
        self.assertEqual([round(gap, 6) for gap in stream.gaps_ms], [100, 300])
        self.assertAlmostEqual(stream.tpot_ms, 200, msg="without usage every chunk counts as one token")
        stream.chunks.usage = {"completion_tokens": 9}
        self.assertAlmostEqual(stream.tpot_ms, 50, msg="eight tokens after the first, in 400 ms")
        self.assertAlmostEqual(stream.decode_tok_s, 20)
        silent = kit.ChatStream(sent=1.0)
        self.assertEqual((silent.ttft_ms, silent.gaps_ms, silent.tpot_ms, silent.decode_tok_s), (None, [], None, None))

    def test_ready_is_called_even_if_the_connection_fails(self):
        with socket.create_server(("127.0.0.1", 0)) as unused:
            port = unused.getsockname()[1]
        called = []
        stream = kit.stream_chat(kit.Client(f"http://127.0.0.1:{port}"), {}, ready=lambda: called.append(True))
        self.assertIn("Connection refused", stream.error)
        self.assertEqual(called, [True], "or a barrier would wait for this stream for ever")


class StatisticsTest(unittest.TestCase):
    def test_percentiles_are_numpys(self):
        ten = [3, 1, 2, 10, 9, 8, 7, 4, 5, 6]
        for p, expected in ((0, 1), (50, 5.5), (95, 9.55), (99, 9.91), (100, 10)):
            self.assertAlmostEqual(kit.percentile(ten, p), expected)
        self.assertEqual(kit.percentile([7], 95), 7)

    def test_a_distribution(self):
        d = kit.dist([174.20, None, 177.20, 177.68, 173.70, 178.44])
        self.assertEqual((d["n"], d["min"], d["max"], d["p50"]), (5, 173.70, 178.44, 177.20))
        self.assertAlmostEqual(d["sd"], 2.1476, places=4, msg="the sample's, with n - 1")
        self.assertIsNone(kit.dist([2.0])["sd"])
        self.assertIsNone(kit.dist([None]))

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

    def test_what_happened_between_two_scrapes(self):
        before = kit.Metrics(
            "sparkplug_batch_size_sum 5\nsparkplug_batch_size_count 1\n"
            'sparkplug_requests_total{outcome="cancelled"} 1\n'
        )
        self.assertEqual(kit.counted(before, kit.Metrics(self.TEXT)), {
            "mean_batch": 5.0, "acceptance": 0.7, "cancelled": 2, "modes": ["speculative"],
        })
        vllm = kit.Metrics(
            'vllm:spec_decode_num_accepted_tokens_total{engine="0"} 465\n'
            'vllm:spec_decode_num_accepted_tokens_total_created{engine="0"} 1.7e9\n'
            'vllm:spec_decode_num_draft_tokens_total{engine="0"} 1000\n'
        )
        self.assertEqual(kit.counted(kit.Metrics(""), vllm), {"acceptance": 0.465})
        self.assertEqual(kit.counted(None, vllm), {}, "a server without /metrics")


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
            (b"no", 401, "HTTP 401 no"),
        ):
            with mock.patch.object(kit.Client, "get", return_value=kit.Reply(status, {}, body, 0.0)):
                with self.assertRaisesRegex(kit.RunFailed, expected):
                    kit.connect(kit.Client("http://127.0.0.1:9"))

    def test_the_key_can_come_from_the_environment(self):
        args = kit.parser("").parse_args(["--url", "http://127.0.0.1:9"])
        with mock.patch.dict(os.environ, SPARKPLUG_API_KEY="from-the-environment"):
            with mock.patch.object(kit, "connect") as connect, mock.patch.object(kit, "log"):
                kit.target_of(args)
        self.assertEqual(connect.call_args.args[0].api_key, "from-the-environment")


class ReportTest(HarnessTest):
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
    "response_says_completed": "responses.incomplete",
    "response_no_text": "responses.sync",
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
# Faults the conformance suite does not look for: the probe and the needle suite do.
ELSEWHERE = {"leaks_slots", "abort_breaks_others", "abort_breaks_later", "abort_changes_text", "needle_missed"}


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
        ):
            self.assertEqual(list(parity.mismatches(value, spec, "x")), expected)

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


if __name__ == "__main__":
    unittest.main()
