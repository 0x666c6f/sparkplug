"""generate_onpolicy.py against a local server that answers what each test wants (stdlib only, no other network)."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import http.server
import io
import json
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Callable, Dict, List, NamedTuple, Optional
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import generate_onpolicy as gen  # noqa: E402


class Reply(NamedTuple):
    body: Any = None  # bytes as they are, anything else as JSON
    status: int = 200
    headers: Dict[str, str] = {}
    lost: int = 0  # bytes that the header announces and that never come


def said(content: Optional[str], finish_reason: str = "stop", **message: Any) -> Dict[str, Any]:
    return {
        "model": "trunk",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content, **message}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 7},
    }


def echo(text: str, asked: int) -> Reply:
    return Reply(said(f"echo:{text}"))


class _WithServer(unittest.TestCase):
    """self.answer(prompt, how often it was asked before) is the server. self.asked has the prompts in order."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.prompts, self.output = Path(tmp.name) / "prompts.jsonl", Path(tmp.name) / "out.jsonl"
        self.answer: Callable[[str, int], Reply] = echo
        self.asked: List[str] = []
        self.requests: List[Dict[str, Any]] = []
        self.waits: List[float] = []
        self.stderr = ""
        test, lock = self, threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                text = request["messages"][-1]["content"]
                with lock:
                    before = test.asked.count(text)
                    test.asked.append(text)
                    test.requests.append(request)
                reply = test.answer(text, before)
                self.close_connection = True
                if reply.status == 0:
                    return
                body = reply.body if isinstance(reply.body, bytes) else json.dumps(reply.body).encode()
                self.send_response(reply.status)
                for name, value in {"Content-Length": str(len(body) + reply.lost), **reply.headers}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args: object) -> None:
                pass

        class Server(http.server.ThreadingHTTPServer):
            request_queue_size = 128

        server = Server(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)

    def collect(self, *prompts: Any, **settings: Any) -> Dict[str, Any]:
        """Runs the collector on prompts {"id": p, "prompt": p}, or on the lines as they are. No wait takes any time."""
        lines = [p if isinstance(p, (bytes, dict)) else {"id": p, "prompt": p} for p in prompts]
        if lines:
            self.prompts.write_bytes(b"".join((p if isinstance(p, bytes) else json.dumps(p).encode()) + b"\n" for p in lines))
        sleep = asyncio.sleep

        async def at_once(seconds: float) -> None:
            self.waits.append(seconds)
            await sleep(0)

        with mock.patch("asyncio.sleep", at_once), contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                return asyncio.run(gen.collect_trajectories(self.prompts, self.output, **{"base_url": self.url, **settings}))
            finally:
                self.stderr = err.getvalue()

    def records(self) -> Dict[str, Dict[str, Any]]:
        records = [json.loads(line) for line in self.output.read_bytes().splitlines()]
        self.assertEqual(len({r["id"] for r in records}), len(records))
        return {r["id"]: r for r in records}


class TestTrajectory(_WithServer):
    def test_it_has_all_that_the_trunk_said(self) -> None:
        """Reasoning comes in a field of its own, and by default there is some before each answer."""
        call = {"id": "a1B2c3D4e", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        replies = {
            "thinks": said("4", reasoning="2 and 2 are 4"),
            "is cut off as it thinks": said("", "length", reasoning="2 and"),
            "thinks in the other field": said(None, "length", reasoning_content="2 and"),
            "calls a tool": said(None, "tool_calls", tool_calls=[call]),
            "says nothing": said(""),
        }
        self.answer = lambda text, asked: Reply(replies[text])
        self.assertEqual(self.collect(*replies)["completed"], 5)
        records = self.records()
        for text, reply in replies.items():
            with self.subTest(text):
                message = {k: v for k, v in reply["choices"][0]["message"].items() if v is not None}
                self.assertEqual(records[text]["messages"], [{"role": "user", "content": text}, message])
                self.assertEqual(records[text]["completion"], message.get("content", ""))
                self.assertEqual(records[text]["finish_reason"], reply["choices"][0]["finish_reason"])
                self.assertEqual((records[text]["prompt_tokens"], records[text]["completion_tokens"]), (5, 7))

    def test_an_answer_without_text_is_none(self) -> None:
        self.answer = lambda text, asked: Reply(said(None, "content_filter") if text == "b" else said("yes"))
        self.assertEqual(self.collect("a", "b")["failed"], 1)
        self.assertEqual((sorted(self.records()), sorted(self.asked)), (["a"], ["a", "b"]))
        self.assertIn("content_filter", self.stderr)

    def test_half_a_surrogate_pair_is_written_as_json_has_it(self) -> None:
        self.answer = lambda text, asked: Reply(said("\ud83d é"))
        self.collect("a", "b")
        self.assertEqual(self.records()["b"]["completion"], "\ud83d é")
        self.assertIn("\\ud83d é", self.output.read_text(encoding="utf-8"))
        self.assertEqual(self.collect()["skipped"], 2)

    def test_the_system_prompt_goes_before_a_conversation_without_one(self) -> None:
        own = [{"role": "system", "content": "own"}, {"role": "user", "content": "b"}]
        self.collect("a", {"id": "b", "messages": own}, system_prompt="common", model="m", max_tokens=9, temperature=0.5)
        sent = {r["messages"][-1]["content"]: r for r in self.requests}
        self.assertEqual(sent["a"]["messages"], [{"role": "system", "content": "common"}, {"role": "user", "content": "a"}])
        self.assertEqual(sent["b"]["messages"], own)
        self.assertEqual((sent["a"]["model"], sent["a"]["max_tokens"], sent["a"]["temperature"]), ("m", 9, 0.5))


class TestServerTrouble(_WithServer):
    def test_no_answer_ends_the_run(self) -> None:
        no_usage = {**said("fine"), "usage": None}
        odd_usage = {**said("fine"), "usage": {"prompt_tokens": None, "completion_tokens": "7"}}
        for what, reply, works in (
            ("no usage", Reply(no_usage), True),
            ("usage that is no number", Reply(odd_usage), True),
            ("no choices", Reply({**said(""), "choices": []}), False),
            ("no message", Reply({"choices": [{}]}), False),
            ("another object", Reply({"status": "ok"}), False),
            ("no object", Reply([]), False),
            ("no JSON", Reply(b"<html>"), False),
            ("no UTF-8", Reply(b'{"choices": "\xff"}'), False),
            ("half of an answer", Reply(b'{"choices"', lost=50), False),
            ("no answer", Reply(status=0), False),
        ):
            with self.subTest(what):
                self.output.unlink(missing_ok=True)
                self.asked.clear()
                self.answer = lambda text, asked: reply if text == "b" else echo(text, asked)
                stats = self.collect("a", "b", "c", max_retries=1)
                self.assertEqual((stats["completed"], stats["failed"]), (3, 0) if works else (2, 1))
                self.assertEqual(sorted(self.records()), ["a", "b", "c"] if works else ["a", "c"])
                self.assertEqual(self.asked.count("b"), 1 if works else 2)
                self.assertEqual("b: " in self.stderr, not works)

    def test_what_the_server_refuses_for_good_is_not_asked_again(self) -> None:
        for status in (307, 400, 401, 404, 405, 413, 422):
            with self.subTest(status):
                self.asked.clear()
                error = {"error": {"message": "prompt is 140213 tokens", "type": "invalid_request_error"}}
                self.answer = lambda text, asked: Reply(error, status)
                self.assertEqual(self.collect("a")["failed"], 1)
                self.assertEqual(self.asked, ["a"])
                self.assertIn(f"a: HTTP {status}: prompt is 140213 tokens", self.stderr)

    def test_a_server_that_is_busy_is_asked_again_when_it_wants_to_be(self) -> None:
        for status, retry_after, waits in (
            (429, "5", [5.0, 5.0]),
            (429, "0", [0.5, 1.0]),
            (503, None, [0.5, 1.0]),
            (500, "Wed, 21 Oct 2026 07:28:00 GMT", [0.5, 1.0]),
            (408, "86400", [gen.MAX_RETRY_AFTER_S] * 2),
        ):
            with self.subTest(status=status, retry_after=retry_after):
                self.output.unlink(missing_ok=True)
                self.waits.clear()
                headers = {"Retry-After": retry_after} if retry_after else {}
                self.answer = lambda text, asked: Reply(b"busy", status, headers) if asked % 3 < 2 else echo(text, asked)
                self.assertEqual(self.collect("a", max_retries=2)["completed"], 1)
                self.assertEqual(self.waits, waits)
        self.answer = lambda text, asked: Reply(b"busy", 503)
        self.assertEqual(self.collect("z", max_retries=2)["failed"], 1)
        self.assertIn("z: HTTP 503: busy", self.stderr)

    def test_a_server_that_is_not_there_fails_each_prompt(self) -> None:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]  # which nobody listens to
        stats = self.collect("a", "b", base_url=f"http://127.0.0.1:{port}/v1/chat/completions", max_retries=2)
        self.assertEqual((stats["failed"], len(self.waits)), (2, 4))
        self.assertIn("refused", self.stderr)

    def test_as_many_requests_are_in_flight_as_wanted(self) -> None:
        together = threading.Barrier(40, timeout=20)  # more than asyncio's own threads on most machines

        def answer(text: str, asked: int) -> Reply:
            together.wait()
            return echo(text, asked)

        self.answer = answer
        self.assertEqual(self.collect(*(f"p{i}" for i in range(40)), concurrency=40, max_retries=0)["completed"], 40)


class TestResume(_WithServer):
    A = b'{"id": "a", "completion": "echo:a"}\n'

    def test_a_record_that_was_cut_off_is_collected_again(self) -> None:
        for tail in (b"{", b'{"id": "b", "completion": "ec', '{"id": "b", "completion": "é'.encode()[:-1], b"\0" * 9, b'{"id": "b"\0\0'):
            with self.subTest(tail):
                self.output.write_bytes(self.A + tail)
                stats = self.collect("a", "b")
                self.assertEqual((stats["skipped"], stats["completed"]), (1, 1))
                self.assertTrue(self.output.read_bytes().startswith(self.A))
                self.assertEqual(sorted(self.records()), ["a", "b"])
                self.assertIn(":2: removed the start of a record", self.stderr)

    def test_a_record_that_lacks_only_its_newline_is_kept(self) -> None:
        self.output.write_bytes(self.A[:-1])
        self.assertEqual(self.collect("a", "b")["skipped"], 1)
        self.assertTrue(self.output.read_bytes().startswith(self.A + b'{"id": "b"'))

    def test_an_answer_that_was_recorded_without_text_is_asked_again(self) -> None:
        self.output.write_bytes(self.A + b'{"id": "b", "completion": null}\n')
        self.collect("a", "b")
        self.assertEqual(self.asked, ["b"])

    def test_lines_that_are_no_trajectories_stay_and_are_reported(self) -> None:
        self.output.write_bytes(b"17\n" + self.A + b"{broken}\n\n")
        self.assertEqual(self.collect("a", "b")["skipped"], 1)
        self.assertTrue(self.output.read_bytes().startswith(b"17\n" + self.A + b"{broken}\n\n" + b'{"id": "b"'))
        self.assertIn("2 lines are no trajectories, the first of them line 1", self.stderr)

    def test_a_file_that_is_not_a_collectors_is_left_alone(self) -> None:
        for content in (b"some notes", self.A + b"[1, 2"):
            self.output.write_bytes(content)
            with self.subTest(content), self.assertRaisesRegex(ValueError, "right file"):
                self.collect("a", "b")
            self.assertEqual((self.output.read_bytes(), self.asked), (content, []))
        self.output = self.prompts
        with self.assertRaisesRegex(ValueError, "is the file with the prompts"):
            self.collect("a", "b")

    def test_a_lock_failure_leaves_the_partial_record_intact(self) -> None:
        partial = gen.RECORD_START
        self.output.write_bytes(partial)
        with mock.patch.object(gen, "fcntl") as locks:
            locks.flock.side_effect = OSError(errno.ENOLCK, "no locks available")
            with self.assertRaises(OSError) as error, gen._open_output(self.output):
                pass
        self.assertEqual(error.exception.errno, errno.ENOLCK)
        self.assertEqual(self.output.read_bytes(), partial)

    def test_two_collectors_do_not_share_an_output(self) -> None:
        if gen.fcntl is None:
            self.skipTest("this system has no flock")
        with gen._open_output(self.output), self.assertRaisesRegex(ValueError, "another collector"):
            self.collect("a")
        self.assertEqual(self.collect("a")["completed"], 1)

    def test_a_limit_counts_what_is_new(self) -> None:
        texts = [f"p{i}" for i in range(5)]
        self.assertEqual([self.collect(*texts, limit=n)["completed"] for n in (0, 2, 2, None)], [0, 2, 2, 1])
        self.assertEqual(sorted(self.asked), texts)


class TestInput(_WithServer):
    def test_a_prompt_that_is_none_is_named_before_anything_is_asked(self) -> None:
        for what, line in {
            "no JSON": b"{broken",
            "no UTF-8": b'{"prompt": "\xff"}',
            "no object": b'"text"',
            "neither prompt nor messages": {"id": "x", "text": "hi"},
            "a null prompt": {"prompt": None},
            "a blank prompt": {"prompt": "  "},
            "a text for messages": {"messages": "hi"},
            "no messages": {"messages": []},
            "a message that is a text": {"messages": ["hi"]},
            "a message without a role": {"messages": [{"content": "hi"}]},
            "the id of another": {"id": "a", "prompt": "other"},
        }.items():
            with self.subTest(what), self.assertRaisesRegex(ValueError, r"prompts.jsonl:3: "):
                self.collect("a", b"", line, "c")
        self.assertEqual((self.asked, self.output.exists()), ([], False))

    def test_a_prompt_without_an_id_goes_by_its_line(self) -> None:
        self.collect({"prompt": "x"}, {"id": None, "prompt": "y"}, {"id": 7, "prompt": "z"}, {"id": 0, "prompt": "0"})
        self.assertEqual(sorted(self.records()), ["0", "7", "line-1", "line-2"])
        self.assertEqual(self.collect()["skipped"], 4)

    def test_settings_that_cannot_work_are_refused(self) -> None:
        nan = float("nan")
        for name, values in {
            "base_url": ("127.0.0.1:8000", "ftp://host/", "http:///v1", "http://host:0/v1", "http://host:65536/v1", "http://host:x/v1"),
            "concurrency": (0, -1),
            "max_tokens": (0,),
            "temperature": (-0.1, nan),
            "top_p": (0.0, 1.1, nan),
            "timeout_s": (0.0, nan),
            "max_retries": (-1,),
            "limit": (-1,),
        }.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    self.collect("a", **{name: value})
        self.assertEqual((self.asked, self.output.exists()), ([], False))


class TestCommandLine(_WithServer):
    def _main(self, *args: str) -> int:
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = gen.main(["--prompts", str(self.prompts), "--output", str(self.output), "--url", self.url, *args])
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def test_the_exit_code_says_whether_all_is_collected(self) -> None:
        self.prompts.write_text('{"id": "a", "prompt": "a"}\n{"id": "b", "prompt": "b"}\n')
        self.answer = lambda text, asked: Reply(b"", 400) if text == "b" else echo(text, asked)
        self.assertEqual(self._main("--max-retries", "0"), 1)
        self.assertEqual(json.loads(self.stdout)["completed"], 1)
        self.answer = echo
        self.assertEqual(self._main(), 0)
        for args in (["--concurrency", "0"], ["--prompts", str(self.prompts) + ".gone"]):
            with self.subTest(args):
                self.assertEqual(self._main(*args), 2)
                self.assertTrue(self.stderr.startswith("error: "))


if __name__ == "__main__":
    unittest.main()
