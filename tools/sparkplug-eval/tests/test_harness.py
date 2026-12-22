"""Tests of the harness, on the CPU alone: its parsing and arithmetic by example, and every tool end to end
against the mock server in ``mock_openai.py``.

    python3 -m unittest discover -s tools/sparkplug-eval/tests -v
"""

from __future__ import annotations

import contextlib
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
from mock_openai import MockServer  # noqa: E402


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


if __name__ == "__main__":
    unittest.main()
