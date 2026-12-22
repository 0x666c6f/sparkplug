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
import subprocess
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

import batched_gsm8k as gsm8k  # noqa: E402
import concurrency_probe as probe  # noqa: E402
import evalkit as kit  # noqa: E402
import needle_suite as needle  # noqa: E402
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


# --- GSM8K --------------------------------------------------------------------------------------


class Gsm8kScoringTest(unittest.TestCase):
    def test_numbers(self):
        for text, expected in (
            ("18", "18"), ("1,000", "1000"), ("$1,234.50", "1234.5"), ("0.000", "0"), ("+5", "5"), (".5", "0.5"),
            ("007", "7"), ("5.", "5"), (" 42 ", "42"), ("1000000", "1000000"), ("-7", "-7"), (12, "12"),
            ("", None), (".", None), ("abc", None), ("1.2.3", None), ("NaN", None), ("Infinity", None), (None, None),
        ):
            self.assertEqual(gsm8k.normalize(text), expected, repr(text))

    def test_answers(self):
        for content, expected in (
            ("Total: 2 + 1 = 3 bolts\n\n#### 3", ("3", "hash")),
            ("#### 5\nthen later #### $1,200.00", ("1200", "hash")),
            ("####   -7", ("-7", "hash")),
            ("#####9", ("9", "hash")),
            ("So the answer is \\boxed{ 42 }.", ("42", "boxed")),
            ("\\boxed{41} #### 42", ("42", "hash")),
            ("\\boxed{x} but 12 and then 13.", ("13", "last_number")),
            ("1,2345", ("5", "last_number")),
            ("costs .75 each", ("0.75", "last_number")),
            ("#### none, so 8", ("8", "last_number")),
            ("no digits at all", (None, None)),
            ("", (None, None)),
        ):
            self.assertEqual(gsm8k.extract(content), expected, repr(content))

    def test_correct_is_equal_as_a_number(self):
        self.assertTrue(gsm8k.is_correct("1000", "1,000.00"))
        self.assertTrue(gsm8k.is_correct("-0", "0"))
        self.assertFalse(gsm8k.is_correct("10", "100"))
        self.assertFalse(gsm8k.is_correct(None, "3"))

    def test_the_prompt_is_the_baseline_harnesss(self):
        self.assertEqual(
            gsm8k.prompt("How many?"),
            "Solve the math problem concisely step-by-step. End with a final line of the form #### <number> with no "
            "units or commas in the number.\n\nHow many?",
        )


def rows_of(*correct: bool | None, first: int = 0, gold: str = "1") -> list[dict]:
    """Result rows; ``None`` stands for a request that failed."""
    return [
        {"idx": first + i, "gold": gold, "pred": gold if ok else "0", "correct": bool(ok), "content": f"#### {ok}",
         "finish_reason": "error" if ok is None else "stop", "completion_tokens": 10}
        for i, ok in enumerate(correct)
    ]


class Gsm8kPairingTest(HarnessTest):
    def test_discordant_items_are_counted_both_ways(self):
        paired = gsm8k.pair(rows_of(True, True, False, False, True), rows_of(True, False, True, False, True))
        self.assertEqual((paired["lost"], paired["gained"]), ([1], [2]))
        self.assertEqual((paired["both_correct"], paired["both_wrong"]), (2, 1))
        self.assertEqual((paired["control_correct"], paired["candidate_correct"], paired["items"]), (3, 3, 5))
        self.assertEqual((paired["exact_two_sided_p"], paired["same_content"]), (1.0, 3))

    def test_a_failed_request_is_no_wrong_answer_on_the_baseline(self):
        paired = gsm8k.pair(rows_of(None, True, True), rows_of(True, None, True))
        self.assertEqual((paired["control_failed"], paired["items"]), ([0], 2))
        self.assertEqual((paired["lost"], paired["gained"]), ([1], []), "but it is one on the candidate")

    def test_other_questions(self):
        paired = gsm8k.pair(rows_of(True, True), rows_of(True, True, first=1))
        self.assertEqual((paired["only_control"], paired["only_candidate"], paired["items"]), ([0], [2], 1))
        with self.assertRaisesRegex(kit.UsageError, "two test sets"):
            gsm8k.pair(rows_of(True), rows_of(True, gold="2"))
        with self.assertRaisesRegex(kit.UsageError, "no question in common"):
            gsm8k.pair(rows_of(True), rows_of(True, first=9))

    def test_p_is_that_of_the_discordant_pairs(self):
        base = rows_of(*[True] * 289, *[False] * 11)
        # The run of docs/M2_NOTES.md §10: 3 lost, 4 gained, 290 correct.
        run = rows_of(*[False] * 3, *[True] * 286, *[True] * 4, *[False] * 7)
        paired = gsm8k.pair(base, run)
        self.assertEqual((paired["candidate_correct"], len(paired["lost"]), len(paired["gained"])), (290, 3, 4))
        self.assertEqual(paired["exact_two_sided_p"], 1.0)

    def test_saved_results_are_read_in_every_form(self):
        rows = rows_of(True, False)
        envelope = {"label": "w25", "results": {"rows": rows}, "config": {}, "target": {"server": "vllm"}}
        for name, text in (
            ("lines.jsonl", "\n".join(map(json.dumps, rows)) + "\n\n"),
            ("report.json", json.dumps(envelope, indent=1)),
            ("list.json", json.dumps(rows)),
            ("object.json", json.dumps({"rows": rows})),
        ):
            path = self.scratch / name
            path.write_text(text, encoding="utf-8")
            loaded = gsm8k.load_rows(str(path))
            self.assertEqual(loaded.rows, rows, name)
            self.assertEqual(loaded.label, "w25" if name == "report.json" else name)
        self.assertEqual(gsm8k.load_rows(str(self.write("one.jsonl", rows[0]))).rows, rows[:1])

    def test_only_a_line_feed_ends_a_row(self):
        # JSON lets these stand inside a string, and prod-bench and this tool write them as they are.
        rows = [{**row, "content": "a\u2028b\u2029c\u0085d"} for row in rows_of(True, False)]
        path = self.scratch / "rows.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\r\n" for row in rows), encoding="utf-8")
        self.assertEqual(gsm8k.load_rows(str(path)).rows, rows)

    def test_files_that_are_no_results_are_refused(self):
        for expected, rows in (
            ("no per-item GSM8K results", []),
            ("no per-item GSM8K results", [{"results": {"cases": []}}]),
            ("without an integer `idx`", [{"idx": True, "correct": True}, {"idx": 1, "correct": True}]),
            ("a true or false `correct`", [{"idx": 0}, {"idx": 1}]),
            ("occurs twice", rows_of(True) * 2),
        ):
            with self.subTest(expected), self.assertRaisesRegex(kit.UsageError, expected):
                gsm8k.load_rows(str(self.write("rows.jsonl", *rows)))
        with self.assertRaisesRegex(kit.UsageError, "No such file"):
            gsm8k.load_rows(str(self.scratch / "missing"))

    def test_the_verdict_is_g_q1s_and_nothing_passes_off_its_protocol(self):
        config = {"concurrency": 8, "max_tokens": 1024, "extra_body": {}}
        base = rows_of(*[True] * 289, *[False] * 11)

        def verdict(run: list[dict], baseline: list[dict] | None = base, server: str = "vllm", **changed):
            paired = None if baseline is None else {**gsm8k.pair(baseline, run), "control_server": server}
            return gsm8k.judge(gsm8k.summarize(run, 1.0), {**config, **changed}, paired)

        good = rows_of(*[True] * 285, *[False] * 15)
        self.assertEqual((verdict(good).id, verdict(good).verdict), ("G-Q1@c8", kit.PASS))
        self.assertEqual(verdict(good, concurrency=1).id, "G-Q1")
        self.assertEqual(verdict(good, extra_body={"x_mtp_k": 2}).verdict, kit.PASS)
        for expected, reason, gate in (
            (kit.FAIL, "284 is below 285", verdict(rows_of(*[True] * 284, *[False] * 16))),
            (kit.FAIL, "284 is below 285", verdict(rows_of(*[True] * 284, *[False] * 16), None)),
            (kit.FAIL, "p is below 0.05: the baseline is better", verdict(good, rows_of(*[True] * 300))),
            (kit.FAIL, "p is below 0.05: this run is better", verdict(rows_of(*[True] * 300))),
            (kit.FAIL, "1 requests failed", verdict(rows_of(*[True] * 299, None))),
            (kit.FAIL, "2 requests failed", verdict(rows_of(True, None, None), None)),
            (kit.UNJUDGED, "no --baseline", verdict(good, None)),
            (kit.UNJUDGED, "299 questions, not 300", verdict(good[:299], base[:299])),
            (kit.UNJUDGED, "max_tokens 512", verdict(good, max_tokens=512)),
            (kit.UNJUDGED, "--extra-body set top_p", verdict(good, extra_body={"top_p": 0.9, "x_mtp_k": 2})),
            (kit.UNJUDGED, "do not say how they were measured", verdict(good, concurrency=None)),
            (kit.UNJUDGED, "other questions", verdict(good, [*base, *rows_of(True, first=300)])),
            (kit.UNJUDGED, "measure it again", verdict(good, rows_of(None, *[True] * 299))),
            (kit.UNJUDGED, "is a sparkplug run", verdict(good, server="sparkplug")),
        ):
            with self.subTest(reason):
                self.assertEqual(gate.verdict, expected, gate)
                self.assertIn(reason, gate.reason)


class Gsm8kRunTest(HarnessTest):
    def questions(self, count: int) -> list[dict]:
        return [
            {"idx": i, "question": f"Ada has {i} and {2 * i} more. How many?", "gold": str(3 * i)} for i in range(count)
        ]

    def run_gsm8k(self, server: MockServer, items: list[dict], *args) -> int:
        return self.run_tool(
            gsm8k, "--url", server.url, "--dataset", self.write("test.jsonl", *items), "--limit", len(items),
            "--out-dir", self.scratch / "out", *args,
        )

    def test_eight_at_a_time_and_paired_with_the_baseline(self):
        items = self.questions(300)
        base = [{**row, "gold": item["gold"]} for item, row in zip(items, rows_of(*[True] * 295, *[False] * 5))]
        with MockServer(gather=8) as server:
            baseline = self.write("base.jsonl", *base)
            code = self.run_gsm8k(server, items, "--baseline", baseline, "--extra-body", '{"x_mtp_k": 2}', "--gate")
            self.assertEqual(server.peak, 8, "eight at once, and never more")
            sent = {body["messages"][0]["content"]: body for body in server.seen}
        self.assertEqual(code, kit.OK, self.err)
        self.assertEqual(len(sent), 300)
        text = gsm8k.prompt(items[7]["question"])
        self.assertEqual(sent[text], {
            "model": "mock", "messages": [{"role": "user", "content": text}], "temperature": 0.0, "max_tokens": 1024,
            "x_mtp_k": 2,
        })
        report = self.report("gsm8k")
        self.assertEqual((report["gates"][0]["id"], report["gates"][0]["verdict"]), ("G-Q1@c8", kit.PASS))
        self.assertEqual(report["results"]["summary"]["correct"], 300)
        self.assertEqual(report["results"]["paired"]["gained"], list(range(295, 300)))
        self.assertEqual([row["idx"] for row in report["results"]["rows"]], list(range(300)))
        self.assertGreater(report["results"]["run"]["mean_batch"], 1)
        self.assertIn("exact McNemar p = 0.0625", self.out)
        with (self.scratch / "out/gsm8k.jsonl").open(encoding="utf-8") as file:
            lines = [json.loads(line) for line in file]
        self.assertEqual({tuple(line) for line in lines}, {gsm8k.ROW_KEYS}, "the baseline harness's keys, in its order")
        row = next(line for line in lines if line["idx"] == 7)
        read = (row["pred"], row["correct"], row["method"], row["finish_reason"])
        self.assertEqual(read, ("21", True, "hash", "stop"))
        self.assertGreater(row["reasoning_len"], 0)
        # The rows alone pair again without a server, but do not say how they were measured.
        saved, base_file = self.scratch / "out/gsm8k.jsonl", self.scratch / "base.jsonl"
        self.assertEqual(self.run_tool(gsm8k, "--candidate", saved, "--baseline", base_file, "--gate"), kit.NOT_JUDGED)
        report_file = self.scratch / "out/gsm8k.json"
        self.assertEqual(self.run_tool(gsm8k, "--candidate", report_file, "--baseline", base_file, "--gate"), kit.OK)
        self.assertIn("exact McNemar p = 0.0625", self.out)

    def test_a_wrong_answer_and_a_missing_one(self):
        with MockServer(answers={"Ada has 2 and": "I cannot say.", "Ada has 3 and": "#### 8"}) as server:
            code = self.run_gsm8k(server, self.questions(4))
        self.assertEqual(code, kit.OK, "four questions are not the gate's 300, so nothing failed")
        summary = self.report("gsm8k")["results"]["summary"]
        self.assertEqual((summary["correct"], summary["no_extract_count"], summary["errors"]), (2, 1, 0))
        self.assertIn("4 questions, not 300", self.out)

    def test_a_full_queue_is_waited_for(self):
        with MockServer(refuse=5) as server, mock.patch.object(time, "sleep", wraps=time.sleep) as sleep:
            code = self.run_gsm8k(server, self.questions(6))
        self.assertEqual(sleep.call_args_list.count(mock.call(0.01)), 5, "as long as Retry-After says")
        results = self.report("gsm8k")["results"]
        self.assertEqual((code, results["run"]["refusals_429"]), (kit.OK, 5))
        self.assertEqual((results["summary"]["correct"], results["summary"]["errors"]), (6, 0))
        for headers, seconds in (({}, 1), ({"retry-after": "3"}, 3), ({"retry-after": "3600"}, 30),
                                 ({"retry-after": "-1"}, 0), ({"retry-after": "Tue, 22 Dec 2026 07:28:00 GMT"}, 1)):
            self.assertEqual(gsm8k.retry_after(kit.Reply(429, headers, b"", 0.0)), seconds)

    def test_failed_requests_are_rows_too(self):
        items = [gsm8k.Item(i, "Ada has 1 and 2 more.", "3") for i in range(2)]
        target = kit.Target(kit.Client("http://127.0.0.1:9", timeout=5), {"id": "m"})
        with mock.patch.object(kit, "log"):
            rows, _ = gsm8k.run(target, items, 2, 16)
        self.assertEqual([(row["idx"], row["correct"], row["finish_reason"]) for row in rows],
                         [(0, False, "error"), (1, False, "error")])
        self.assertIn("127.0.0.1:9", rows[0]["error"])
        self.assertEqual(gsm8k.summarize(rows, 1.0)["errors"], 2)
        for body in (b"[]", b'{"choices": []}', b'{"choices": [{"message": null}]}',
                     b'{"choices": [{"message": {"content": ["3"]}}]}'):
            reply = kit.Reply(200, {}, body, 0.1)
            with mock.patch.object(kit.Client, "post", return_value=reply):
                self.assertIn("not a chat completion", gsm8k.ask(target, items[0], 16)[0]["error"], body)

    def test_datasets(self):
        upstream = {"question": "b?", "answer": "x <<1+1=2>>\n#### 1,002"}
        path = self.write("test.jsonl", {"idx": 4, "question": "a?", "gold": 3}, upstream)
        self.assertEqual(gsm8k.load_dataset(str(path), 2), [gsm8k.Item(4, "a?", "3"), gsm8k.Item(1, "b?", "1002")])
        self.assertEqual(len(gsm8k.load_dataset(str(path), 1)), 1)
        for expected, rows in (
            ("has 1 questions, not the 2 asked for", [upstream]),
            (":1: no `question`", [{"gold": "1"}]),
            ("'many' is not a number", [{"question": "c?", "gold": "many"}]),
            ("occurs twice", [{**upstream, "idx": 1}] * 2),
        ):
            with self.subTest(expected), self.assertRaisesRegex(kit.UsageError, expected):
                gsm8k.load_dataset(str(self.write("bad.jsonl", *rows)), 2)

    def test_another_test_set_is_refused_before_the_first_request(self):
        base = self.write("base.jsonl", *rows_of(True, True, True, gold="77"))
        with MockServer() as server:
            code = self.run_gsm8k(server, self.questions(3), "--baseline", base)
            self.assertEqual((code, server.seen), (kit.USAGE, []))
        self.assertIn("two test sets", self.err)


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


class NeedleRunTest(HarnessTest):
    def run_needle(self, server: MockServer, *args) -> int:
        code = self.run_tool(needle, "--url", server.url, "--out-dir", self.scratch / "out", "--overwrite", *args)
        self.results = self.report("needle")["results"]
        return code

    def test_every_length_and_depth(self):
        with MockServer(max_model_len=200_000) as server:  # the mock's words make more tokens than the real ones
            self.assertEqual(self.run_needle(server, "--gate"), kit.OK, self.err)
            body = server.seen[0]
        self.assertEqual({key: body[key] for key in body if key != "messages"}, {
            "model": "mock", "temperature": 0.0, "seed": 42, "max_tokens": 1024, "stream": True,
            "stream_options": {"include_usage": True},
        })
        cases = self.results["cases"]
        self.assertEqual([(c["context"], c["depth"]) for c in cases],
                         [(k * 1000, d) for k in (32, 64, 128) for d in (0, 25, 50, 75, 100)])
        found = {(c["outcome"], c["contained"], c["finish_reason"], c["error"]) for c in cases}
        self.assertEqual(found, {(kit.PASS, True, "stop", None)})
        for case in cases:
            self.assertGreater(case["ttft_ms"], 0)
            self.assertAlmostEqual(case["prefill_tok_s"], case["prompt_tokens"] * 1000 / case["ttft_ms"])
            self.assertGreater(case["decode_tok_s"], 0)
        self.assertEqual([(s["exact"], s["cases"]) for s in self.results["summary"]], [(5, 5)] * 3)
        gates = [gate["id"] for gate in self.report("needle")["gates"]]
        self.assertEqual(gates, ["needle-32k", "needle-64k", "needle-128k"])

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

    def test_what_does_not_fit_is_not_judged_and_never_shortened(self):
        with MockServer(max_model_len=40000) as server:
            fits = ("--contexts", "2k,64k", "--depths", "50")
            self.assertEqual(self.run_needle(server, *fits), kit.OK)
            self.assertEqual(len(server.seen), 1, "the long one is not sent")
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


# --- The probe ----------------------------------------------------------------------------------


def stream_at(sent: float, text_at: list[float], tokens: int, text: str = "x", **more) -> kit.ChatStream:
    """A finished stream with these times."""
    stream = kit.ChatStream(sent=sent, text_at=text_at, end=text_at[-1], status=200, **more)
    stream.chunks.add(chunk({"role": "assistant", "content": text}))
    stream.chunks.add(chunk({}, "length"))
    stream.chunks.add({**chunk({}), "choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": tokens}})
    return stream


class ProbeAggregationTest(unittest.TestCase):
    def test_the_rates_of_a_pass(self):
        # Two streams of 5 and 9 tokens: 12 after the first ones, between 1.0 and 3.0 s; 14 in the 3 s from 0.0 on.
        rates = probe.rates([stream_at(0.0, [1.0, 2.0], 5), stream_at(0.5, [1.5, 2.0, 3.0], 9)])
        self.assertEqual((rates["decode_tok_s"], rates["completion_tokens"], rates["wall_s"]), (6.0, 14, 3.0))
        self.assertAlmostEqual(rates["tok_s_incl_ttft"], 14 / 3)
        self.assertIsNone(probe.rates([kit.ChatStream(error="refused")])["decode_tok_s"])
        self.assertIsNone(probe.rates([stream_at(0.0, [1.0], 1)])["decode_tok_s"], "one chunk spans no time")

    def test_sixteen_streams_are_pooled(self):
        # Stream i starts to speak after (i + 1) · 10 ms, then a chunk of two tokens every 20 ms, the last after 40 ms.
        def one_pass(start: float) -> list[kit.ChatStream]:
            firsts = [start + (i + 1) / 100 for i in range(16)]
            return [stream_at(start, [t, t + 0.02, t + 0.04, t + 0.08], 8) for t in firsts]

        s = probe.summarize([one_pass(0.0), one_pass(100.0)], 8)
        self.assertEqual((s["streams"], s["finished"], s["comparable"], s["notes"]), (32, 32, True, []))
        self.assertEqual(s["ttft_ms"]["n"], 32)
        self.assertAlmostEqual(s["ttft_ms"]["p50"], 85)
        self.assertAlmostEqual(s["ttft_ms"]["p95"], 154.5)
        self.assertEqual(s["itl_ms"]["n"], 96)
        self.assertAlmostEqual(s["itl_ms"]["p50"], 20)
        self.assertAlmostEqual(s["itl_ms"]["p95"], 40)
        self.assertAlmostEqual(s["itl_ms"]["p99"], 40)
        self.assertAlmostEqual(s["tpot_ms"]["p50"], 80 / 7)
        self.assertAlmostEqual(s["stream_tok_s"]["p50"], 87.5)
        self.assertEqual(s["tokens_per_chunk"], 2)
        # 16 · 7 tokens between the first chunk at 10 ms and the last at 240 ms.
        for mean, expected in ((s["decode_tok_s"], 112 / 0.23), (s["tok_s_incl_ttft"], 128 / 0.24)):
            self.assertAlmostEqual(mean["mean"], expected, places=3)
            self.assertAlmostEqual(mean["sd"], 0, places=3)

    def test_streams_that_did_other_work_are_not_compared(self):
        full, short = stream_at(0.0, [1.0, 2.0], 8), stream_at(0.0, [1.0, 2.0], 3)
        refused, broken = kit.ChatStream(status=429, error="HTTP 429"), kit.ChatStream(status=200, error="cut")
        for streams, note in (
            ([full, short], "1 of 2 streams ended before 8 tokens"),
            ([full, refused], "1 of 2 streams were refused with 429"),
            ([full, broken], "1 of 2 streams failed: cut"),
        ):
            s = probe.summarize([streams], 8)
            self.assertEqual((s["comparable"], s["notes"]), (False, [note]))
        self.assertEqual(probe.judge_streams(2, probe.summarize([[full, broken]], 8)).verdict, kit.FAIL)
        self.assertEqual(probe.judge_streams(2, probe.summarize([[full, refused]], 8)).verdict, kit.UNJUDGED)
        self.assertEqual(probe.judge_streams(2, probe.summarize([[full, short]], 8)).verdict, kit.PASS)
        full.chunks.problem("odd")
        self.assertEqual(probe.judge_streams(1, probe.summarize([[full]], 8)).verdict, kit.FAIL)

    def test_a_failure_in_the_warm_up_is_not_discarded(self):
        full, broken = stream_at(0.0, [1.0, 2.0], 8), kit.ChatStream(status=500, error="HTTP 500")
        target = kit.Target(kit.Client("http://127.0.0.1:9", timeout=5), {"id": "m"})
        config = {"nonce": 1, "prompt_tokens": 100, "max_tokens": 8, "passes": 1, "aborts": False}
        passes = [[full, broken], [full, full]]
        with mock.patch.object(probe, "run_pass", side_effect=passes), mock.patch.object(kit, "log"):
            summary = probe.probe(target, 2, config)["summary"]
        self.assertEqual((summary["finished"], summary["comparable"], summary["ttft_ms"]["n"]), (2, True, 2))
        gate = probe.judge_streams(2, summary)
        self.assertEqual((gate.verdict, gate.reason), (kit.FAIL, "warm-up, stream 1: HTTP 500"))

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
        ):
            gate = probe.judge_aborts(4, {**fine, **changed}, same_text_promised=True)
            self.assertEqual(gate.verdict, expected, gate)
            self.assertIn(reason or "", gate.reason or "")
        others = probe.judge_aborts(4, {**fine, "text_changed": [2]}, same_text_promised=False)
        self.assertEqual(others.verdict, kit.PASS, "only sparkplug promises that a stream's text is its own")

    def test_an_error_before_a_client_could_hang_up_counts_too(self):
        fine, left = stream_at(0.0, [1.0, 2.0], 8), kit.ChatStream(status=200, left=True)
        target = kit.Target(kit.Client("http://127.0.0.1:9", timeout=5), {"id": "m"})
        for status, expected, reason in ((500, kit.FAIL, "stream 1: HTTP 500"), (429, kit.UNJUDGED, "429")):
            unlucky = kit.ChatStream(status=status, error=f"HTTP {status}")
            with mock.patch.object(probe, "run_pass", side_effect=[[fine, unlucky, fine, left], [fine] * 4]):
                aborts = probe.disturb(target, [fine] * 4, ["a"] * 4, ["b"] * 4, {})
            gate = probe.judge_aborts(4, aborts, same_text_promised=True)
            self.assertEqual((gate.verdict, gate.value), (expected, "1 left, 2 of 2 others finished"))
            self.assertIn(reason, gate.reason)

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
        with MockServer(max_concurrency=16, gather=16) as server:
            code = self.run_probe(server, "--levels", 16, "--passes", 2, "--max-tokens", 32, "--no-aborts", "--gate")
            self.assertEqual((code, server.peak), (kit.OK, 16), self.err)
            body = server.seen[0]
        self.assertEqual({key: body[key] for key in body if key != "messages"}, {
            "model": "mock", "temperature": 0.0, "max_tokens": 32, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True},
        })
        summary, passes = self.levels[16]["summary"], self.levels[16]["passes"]
        self.assertEqual((summary["finished"], summary["comparable"]), (32, True))
        self.assertEqual((len(passes), [len(one["streams"]) for one in passes]), (2, [16, 16]))
        chunks = [len(stream["chunk_offsets_ms"]) for one in passes for stream in one["streams"]]
        self.assertEqual((summary["ttft_ms"]["n"], summary["itl_ms"]["n"]), (32, sum(chunks) - 32))
        self.assertAlmostEqual(summary["tokens_per_chunk"], 32 * 32 / sum(chunks))
        self.assertGreater(summary["mean_batch"], 1)
        self.assertEqual(self.verdicts, {"streams@c16": kit.PASS})
        self.assertRegex(self.out, r"\| 16 \| [\d,.]+ ± [\d.]+ \|")

    def test_all_levels_with_clients_that_hang_up(self):
        with MockServer(step_s=0.001) as server:
            code = self.run_probe(server, "--passes", 1, "--max-tokens", 200, "--gate")
            cancelled = server.counters["cancelled"]
        self.assertEqual(code, kit.OK, self.err)
        self.assertEqual(list(self.levels), [1, 4, 8, 16])
        aborts = [level["aborts"] for level in self.levels.values()]
        left = [(a["left_mid_stream"], a["left_before_first_token"], a["stayed"]) for a in aborts]
        self.assertEqual(left, [(1, 0, 0), (1, 1, 2), (2, 2, 4), (4, 4, 8)])
        self.assertEqual(cancelled, 15, "the server noticed every one of them")
        self.assertIn("c16: the server runs 8 streams at once", self.out)

    def test_a_server_that_does_not_get_over_it(self):
        for fault, reason in (
            ("leaks_slots", "slots still taken"),
            ("abort_breaks_others", "the connection closed before the reply ended"),
            ("abort_breaks_later", "next round, stream 0: "),
            ("abort_changes_text", "the text of streams [0, 2] changed"),
        ):
            with (self.subTest(fault), mock.patch.object(probe, "DRAIN_TIMEOUT", 0.3),
                  MockServer(step_s=0.001, max_concurrency=16, faults=[fault]) as server):
                code = self.run_probe(server, "--levels", 4, "--passes", 1, "--max-tokens", 200)
                self.assertEqual(code, kit.GATE_FAILED)
                self.assertEqual(self.verdicts, {"streams@c4": kit.PASS, "aborts@c4": kit.FAIL})
                self.assertIn(reason, self.out)

    def test_streams_that_break_and_requests_that_are_refused(self):
        with MockServer(faults=["cut_streams"]) as server:
            self.assertEqual(self.run_probe(server, "--levels", 2, "--passes", 1, "--no-aborts"), kit.GATE_FAILED)
            self.assertIn("2 of 2 streams failed", self.out)
        with MockServer(refuse=5) as server:
            args = ("--levels", 4, "--passes", 1, "--max-tokens", 16, "--no-aborts", "--gate")
            self.assertEqual(self.run_probe(server, *args), kit.NOT_JUDGED)
            self.assertIn("1 of 4 streams were refused with 429", self.out)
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


# --- As processes -------------------------------------------------------------------------------


class ProcessTest(HarnessTest):
    """The tools as a user starts them: isolated from the environment, and with warnings as errors."""

    SCRIPTS = ("openai_parity.py", "batched_gsm8k.py", "needle_suite.py", "concurrency_probe.py")

    def start(self, script: str, *args) -> subprocess.Popen:
        command = [sys.executable, "-I", "-W", "error", str(TOOLS / script), *map(str, args)]
        env = {k: v for k, v in os.environ.items() if k != "SPARKPLUG_API_KEY"}
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=self.scratch,
        )
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def test_help_and_usage_errors(self):
        for process in [self.start(script, "--help") for script in self.SCRIPTS]:
            out, err = process.communicate(timeout=60)
            self.assertEqual((process.returncode, err), (kit.OK, ""))
            self.assertIn("--out-dir", out)
        for process in (
            self.start("batched_gsm8k.py"), self.start("needle_suite.py", "--depths", "120"),
            self.start("concurrency_probe.py", "--levels", "0"), self.start("openai_parity.py", "--extra-body", "[1]"),
        ):
            _, err = process.communicate(timeout=60)
            self.assertEqual(process.returncode, kit.USAGE)
            self.assertIn("error:", err)

    def test_a_server_that_is_not_there(self):
        with socket.create_server(("127.0.0.1", 0)) as unused:
            url = f"http://127.0.0.1:{unused.getsockname()[1]}"
        dataset = self.write("test.jsonl", {"question": "?", "gold": "1"})
        extra = {"batched_gsm8k.py": ("--dataset", dataset, "--limit", 1)}
        for process in [self.start(script, "--url", url, *extra.get(script, ())) for script in self.SCRIPTS]:
            out, err = process.communicate(timeout=60)
            self.assertEqual((process.returncode, out), (kit.RUN_FAILED, ""))
            self.assertIn("Connection refused", err)
            self.assertNotIn("Traceback", err)

    def test_a_dry_run_against_the_mock_as_a_process(self):
        server = self.start("tests/mock_openai.py", "--port", 0, "--step-ms", 0.1)
        url = server.stdout.readline().strip()
        runs = (
            ("openai_parity.py", "--only", "chat.*"), ("needle_suite.py", "--contexts", "4k"),
            ("concurrency_probe.py", "--levels", "1,2", "--passes", "1", "--max-tokens", "64", "--no-aborts"),
        )
        for process in [self.start(script, "--url", url, "--gate", *args) for script, *args in runs]:
            out, err = process.communicate(timeout=60)
            self.assertEqual(process.returncode, kit.OK, err)
            self.assertTrue(out.startswith("# sparkplug-mock: "))
        server.kill()
        server.communicate(timeout=60)


if __name__ == "__main__":
    unittest.main()
