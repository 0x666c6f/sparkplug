"""taps_input.py against a local server that lays conversations out by the rules of the engine's chat template (stdlib
only, no other network).

The server here is a stand-in: it has the rules that this converter depends on as crates/sparkplug-server has them
(template/mod.rs, template/request.rs, schema.rs), over a toy vocabulary. No test here asks a real server.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.server
import io
import json
import struct
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import taps_input as ti  # noqa: E402

BOS, EOS, INST, END_INST, SYSTEM, END_SYSTEM, THINK, END_THINK = 1, 2, 3, 4, 17, 18, 34, 35
CONTEXT = 4096


def text(s: str) -> List[int]:
    return [1000 + b for b in s.encode()]


class Refused(Exception):
    pass


def layout(request: Dict[str, Any]) -> List[int]:
    """The prompt of a chat request, as template/mod.rs lays it out: what the trunk reads before it answers."""
    messages, go_on = request["messages"], request.get("continue_final_message") is True
    if go_on and messages[-1]["role"] != "assistant":
        raise Refused("continue_final_message=True requires final message to be an assistant.")
    out = [BOS]
    for at, m in enumerate(messages):
        last = at + 1 == len(messages)
        if m["role"] == "system":
            out += [SYSTEM] + text(m["content"]) + [END_SYSTEM]
        elif m["role"] == "user":
            out += [INST] + text(m["content"]) + [END_INST]
        else:
            prefix = last and (go_on or m.get("prefix") is True)
            if prefix and m.get("tool_calls"):
                raise Refused("a prefix message cannot have `tool_calls`")
            if last and not prefix:
                raise Refused("Expected last role User or Tool (or Assistant with prefix) for serving but got assistant")
            reasoning, content = m.get("reasoning") or m.get("reasoning_content"), m.get("content")
            if reasoning:
                out += [THINK] + text(reasoning) + [END_THINK]
            if isinstance(content, str):  # only the string of a prefix loses the spaces at its end
                out += text(content.rstrip(" ") if prefix else content)
            for part in content if isinstance(content, list) else []:
                if part["type"] == "thinking":
                    out += [THINK] + text(part["thinking"]) + ([END_THINK] if part.get("closed", True) else [])
                else:
                    out += text(part["text"])
            if not prefix:
                out.append(EOS)
    return out


def written(reasoning: Optional[str], content: Optional[str], finish: str, open_reasoning: bool = False) -> List[int]:
    """What the trunk wrote for an answer, token by token, as the server counts it."""
    out = [THINK] + text(reasoning) + ([] if open_reasoning else [END_THINK]) if reasoning else []
    return out + text(content or "") + ([EOS] if finish == "stop" else [])


def trajectory(prompt: List[Dict[str, Any]], content: Optional[str], reasoning: Optional[str] = None, finish: str = "stop", **over: Any) -> Dict[str, Any]:
    """A record as generate_onpolicy.py writes it, with the counts of a server that wrote the answer itself."""
    message = {"role": "assistant", **({"content": content} if content is not None else {}), **({"reasoning": reasoning} if reasoning else {})}
    open_reasoning = finish == "length" and not content
    record = {
        "id": f"p{len(prompt)}-{content}",
        "model": "trunk",
        "messages": prompt + [message],
        "completion": content or "",
        "prompt_tokens": len(layout({"messages": prompt})),
        "completion_tokens": len(written(reasoning, content, finish, open_reasoning)),
        "finish_reason": finish,
    }
    return {**record, **over}


def user(content: str) -> Dict[str, Any]:
    return {"role": "user", "content": content}


class _WithServer(unittest.TestCase):
    """A server whose /tokenize is `layout`. self.requests has what it was asked, and self.fail_with what it says instead."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.trajectories, self.output, self.manifest = self.dir / "trajectories.jsonl", self.dir / "in.jsonl", self.dir / "in.manifest.jsonl"
        self.requests: List[Dict[str, Any]] = []
        self.headers: List[Dict[str, str]] = []
        self.paths: List[str] = []
        self.fail_with: List[Any] = []  # (status, body) for the next requests, one each
        self.context: Optional[int] = CONTEXT
        self.log: List[str] = []
        test, lock = self, threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    test.requests.append(request)
                    test.headers.append(dict(self.headers))
                    test.paths.append(self.path)
                    failure = test.fail_with.pop(0) if test.fail_with else None
                if failure is not None:
                    status, body = failure
                else:
                    try:
                        if "\x00slow" in json.dumps(request):
                            time.sleep(0.05)
                        tokens = layout(request)
                        status, body = 200, {"count": len(tokens), "max_model_len": test.context, "tokens": tokens, "token_strs": None}
                    except Refused as exc:
                        status, body = 400, {"error": {"message": str(exc), "type": "invalid_request_error"}}
                raw = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.close_connection = True
                self.send_response(status)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args: object) -> None:
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        thread = threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.waits: List[float] = []
        self.tokenize = ti.Tokenizer(self.url, retries=2, sleep=self.waits.append)

    def write(self, *records: Any) -> None:
        lines = [r if isinstance(r, bytes) else json.dumps(r).encode() for r in records]
        self.trajectories.write_bytes(b"\n".join(lines) + b"\n")

    def convert(self, **kw: Any) -> Dict[str, int]:
        kw.setdefault("tokenize", self.tokenize)
        return ti.convert(self.trajectories, self.output, self.manifest, log=self.log.append, **kw)

    def lines(self) -> List[Dict[str, Any]]:
        return [json.loads(line) for line in self.output.read_text().splitlines()]

    def ids(self) -> List[List[int]]:
        return [line["token_ids"] for line in self.lines()]

    def refused(self, *records: Any, **kw: Any) -> str:
        """The error of a conversion that writes nothing."""
        self.write(*records)
        with self.assertRaises(ValueError) as caught:
            self.convert(**kw)
        self.assertFalse(self.output.exists() or self.manifest.exists(), "a refused conversion leaves no file")
        self.assertEqual([p.name for p in self.dir.iterdir()], [self.trajectories.name], "nor a part of one")
        return str(caught.exception)


class TestSequences(_WithServer):
    def test_a_trajectory_is_its_prompt_and_then_what_the_trunk_wrote(self) -> None:
        prompt = [{"role": "system", "content": "be brief"}, user("hi")]
        self.write(trajectory(prompt, "hello"), trajectory([user("2+2?")], "4", finish="length"))
        counts = self.convert()

        first = [BOS, SYSTEM] + text("be brief") + [END_SYSTEM, INST] + text("hi") + [END_INST]
        second = [BOS, INST] + text("2+2?") + [END_INST]
        self.assertEqual(self.ids(), [first + text("hello"), second + text("4")])
        self.assertEqual(counts, {"trajectories": 2, "written": 2, "bad": 0, "cut": 0, "tokens": len(first) + 5 + len(second) + 1, "prompt_tokens": len(first) + len(second), "tokens_cut": 0})
        # The token after the last one is the trunk's to say: no end-of-sequence token is written for a finished answer.
        self.assertNotIn(EOS, self.ids()[0])
        self.assertEqual(self.log, [])

    def test_a_line_is_what_export_taps_reads_and_nothing_else(self) -> None:
        self.write(trajectory([user("hi")], "hello"), trajectory([user("a")], "b"))
        self.convert()
        raw = self.output.read_bytes()
        self.assertTrue(raw.endswith(b"\n") and b"\n\n" not in raw)
        for line in raw.splitlines():
            obj = json.loads(line)
            # Teacher::parse of crates/sparkplug-cli/src/export_taps.rs: exactly one of the four keys, and ids that are u32
            self.assertEqual(list(obj), ["token_ids"])
            self.assertTrue(obj["token_ids"] and all(type(v) is int and 0 <= v < 2**32 for v in obj["token_ids"]))
            self.assertEqual(line, json.dumps(obj, separators=(",", ":")).encode())

    def test_the_manifest_says_where_each_prompt_ends_and_what_the_ids_are(self) -> None:
        self.write(trajectory([user("hi")], "hello", id="first"), b"", b"   ", trajectory([user("a")], "b", id="second"))
        self.convert()
        entries = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        ids = self.ids()
        self.assertEqual([e["id"] for e in entries], ["first", "second"])
        self.assertEqual([e["line"] for e in entries], [1, 4])  # where they are in the file, whose blank lines count
        for entry, seq in zip(entries, ids):
            self.assertEqual(entry["tokens"], len(seq))
            self.assertEqual(seq[entry["prompt_tokens"] - 1], END_INST)
            self.assertEqual(entry["sha256"], hashlib.sha256(struct.pack(f"<{len(seq)}I", *seq)).hexdigest())
            self.assertEqual(entry["sha256"], ti.token_digest(seq))
        self.assertEqual(ti.read_manifest(self.manifest), [ti.ManifestEntry(e["tokens"], e["prompt_tokens"], e["sha256"], e["id"], e["line"]) for e in entries])

    def test_the_server_is_asked_for_the_prompt_and_for_the_answer_to_go_on_with(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        self.convert()
        self.assertEqual(self.paths, ["/tokenize", "/tokenize"])
        self.assertEqual(self.requests[0], {"model": "trunk", "messages": [user("hi")]})
        answer = {"role": "assistant", "content": [{"type": "text", "text": "hello"}]}
        self.assertEqual(self.requests[1], {"model": "trunk", "messages": [user("hi"), answer], "continue_final_message": True})

    def test_the_spaces_at_the_end_of_an_answer_are_tokens_that_the_trunk_wrote(self) -> None:
        self.write(trajectory([user("hi")], "hello  ", finish="length"))
        self.convert()
        self.assertEqual(self.ids()[0][-7:], text("hello  "))
        # The stand-in cuts them from a string as the server does, so a converter that sent one would lose them here
        self.assertEqual(layout({"messages": [user("hi"), {"role": "assistant", "content": "hello  "}], "continue_final_message": True})[-5:], text("hello"))

    def test_reasoning_is_what_the_trunk_wrote_too(self) -> None:
        prompt = [user("why?")]
        head = layout({"messages": prompt})
        for name, record, tail in (
            ("closed before the content", trajectory(prompt, "so", "hm"), [THINK] + text("hm") + [END_THINK] + text("so")),
            ("cut off in the content", trajectory(prompt, "so", "hm", "length"), [THINK] + text("hm") + [END_THINK] + text("so")),
            ("cut off while it reasoned", trajectory(prompt, None, "hm", "length"), [THINK] + text("hm")),
            ("cut off while it reasoned, with an empty content", trajectory(prompt, "", "hm", "length"), [THINK] + text("hm")),
            ("finished without content", trajectory(prompt, None, "hm"), [THINK] + text("hm") + [END_THINK]),
        ):
            with self.subTest(name):
                self.write(record)
                self.convert()
                self.assertEqual(self.ids(), [head + tail])
        other = trajectory(prompt, "so", "hm")
        other["messages"][-1]["reasoning_content"] = other["messages"][-1].pop("reasoning")
        self.write(other)
        self.convert()
        self.assertEqual(self.ids(), [head + [THINK] + text("hm") + [END_THINK] + text("so")])

    def test_an_answer_in_parts_is_laid_out_as_it_is(self) -> None:
        record = trajectory([user("hi")], "x", finish="length", completion_tokens=0)
        record["messages"][-1]["content"] = [{"type": "thinking", "thinking": "t", "closed": False}]
        self.write(record)
        self.convert()
        self.assertEqual(self.ids()[0][-2:], [THINK] + text("t"))

    def test_a_prompt_of_several_turns_keeps_the_answers_before_the_last(self) -> None:
        prompt = [user("a"), {"role": "assistant", "content": "b"}, user("c")]
        self.write(trajectory(prompt, "d"))
        self.convert()
        self.assertEqual(self.ids(), [[BOS, INST] + text("a") + [END_INST] + text("b") + [EOS, INST] + text("c") + [END_INST] + text("d")])

    def test_the_sequences_are_in_the_order_of_the_trajectories_whoever_answers_first(self) -> None:
        records = [trajectory([user(f"q{i}" + ("\x00slow" if i % 7 == 0 else ""))], f"a{i}", id=f"p{i}") for i in range(60)]
        self.write(*records)
        self.convert(workers=8)
        self.assertEqual([bytes(v - 1000 for v in seq[-len(f"a{i}") :]).decode() for i, seq in enumerate(self.ids())], [f"a{i}" for i in range(60)])
        self.assertEqual([e.id for e in ti.read_manifest(self.manifest)], [f"p{i}" for i in range(60)])

    def test_a_record_with_its_ids_is_taken_at_its_word_and_asks_no_server(self) -> None:
        self.write({"id": "own", "token_ids": [1, 5, 6, 7], "prompt_tokens": 2}, {"token_ids": [2**32 - 1], "prompt_tokens": 0})
        counts = self.convert(tokenize=None)
        self.assertEqual(self.ids(), [[1, 5, 6, 7], [2**32 - 1]])
        self.assertEqual([(e.id, e.tokens, e.prompt_tokens) for e in ti.read_manifest(self.manifest)], [("own", 4, 2), ("line-2", 1, 0)])
        self.assertEqual((counts["written"], self.requests), (2, []))


class TestRefusals(_WithServer):
    def test_an_answer_that_is_not_the_tokens_the_trunk_wrote_is_refused(self) -> None:
        good = trajectory([user("hi")], "hello")
        for name, record, want in (
            ("more tokens written", trajectory([user("hi")], "hello", completion_tokens=9), "its answer is 5 tokens here, and the trunk wrote 9"),
            ("fewer tokens written", trajectory([user("hi")], "hello", completion_tokens=4), "its answer is 5 tokens here, and the trunk wrote 4"),
            ("one more, of an answer that was cut off", trajectory([user("hi")], "hello", finish="length", completion_tokens=6), "its answer is 5 tokens here, and the trunk wrote 6"),
            ("another prompt", trajectory([user("hi")], "hello", prompt_tokens=9), "its prompt is 5 tokens here, and was 9 when it was answered"),
        ):
            with self.subTest(name):
                message = self.refused(good, record)
                self.assertIn("1 of 2 trajectories", message)
                self.assertIn(f"line 2: {want}", message)
                self.assertIn("nothing was written", message)
                # Left out when the run is told so, and said
                self.log.clear()
                counts = self.convert(bad="skip")
                self.assertEqual((counts["written"], counts["bad"], len(self.ids())), (1, 1, 1))
                self.assertEqual(len(self.log), 1)
                self.assertIn(f"line 2: {want}", self.log[0])
                self.output.unlink(), self.manifest.unlink()
                # Or taken on trust
                self.assertEqual(self.convert(check_counts=False)["written"], 2)
                self.output.unlink(), self.manifest.unlink()

    def test_the_end_of_sequence_token_of_a_finished_answer_may_be_counted_or_not(self) -> None:
        for counted in (5, 6):
            self.write(trajectory([user("hi")], "hello", completion_tokens=counted))
            self.assertEqual(self.convert()["written"], 1)

    def test_a_record_without_counts_is_not_held_against_them(self) -> None:
        self.write(trajectory([user("hi")], "hello", prompt_tokens=0, completion_tokens=0))  # what the collector writes for none
        self.assertEqual(self.convert()["written"], 1)

    def test_a_line_that_is_no_trajectory_is_refused_by_its_number(self) -> None:
        good = trajectory([user("hi")], "hello")
        for record, want in (
            (b"{not json", "line 2: not JSON"),
            (b"[1, 2]", "line 2: not a JSON object"),
            ({"id": "x"}, "it needs `messages`"),
            ({"messages": [user("hi")]}, "it needs `messages`"),
            ({"messages": [user("hi"), user("again")]}, "the last message is not the trunk's answer"),
            ({"messages": [user("hi"), {"role": "assistant"}]}, "the answer has nothing that the trunk wrote"),
            ({"messages": [user("hi"), {"role": "assistant", "content": ""}]}, "the answer has nothing that the trunk wrote"),
            ({"messages": [user("hi"), {"role": "assistant", "content": 5}]}, "must be text"),
            ({"messages": [user("hi"), {"role": "assistant", "content": "a", "reasoning": "x", "reasoning_content": "y"}]}, "are two texts"),
            (
                {"messages": [user("hi"), {"role": "assistant", "content": "a", "tool_calls": [{"id": "abc123xyz", "function": {"name": "f", "arguments": "{}"}}]}]},
                "the answer ends in tool calls",
            ),
            ({"token_ids": [], "prompt_tokens": 0}, "`token_ids` must be a list of token ids that is not empty"),
            ({"token_ids": [1, -1], "prompt_tokens": 0}, "and -1 is none"),
            ({"token_ids": [1, 2**32], "prompt_tokens": 0}, f"and {2**32} is none"),
            ({"token_ids": [1, True], "prompt_tokens": 0}, "and True is none"),
            ({"token_ids": [1, 2.0], "prompt_tokens": 0}, "and 2.0 is none"),
            ({"token_ids": [1, 2]}, "`prompt_tokens` from 0 to 2, not None"),
            ({"token_ids": [1, 2], "prompt_tokens": 3}, "`prompt_tokens` from 0 to 2, not 3"),
        ):
            with self.subTest(want):
                self.assertIn(want, self.refused(good, record))

    def test_what_the_server_refuses_is_said_with_its_words(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        self.fail_with = [(400, {"error": {"message": "`messages` must not be empty"}})]
        with self.assertRaisesRegex(ValueError, "line 1: the server refuses it: HTTP 400: `messages` must not be empty"):
            self.convert()

    def test_no_server_for_a_record_that_needs_one(self) -> None:
        self.assertIn("it has no `token_ids`, and there is no --server", self.refused(trajectory([user("hi")], "hello"), tokenize=None))

    def test_an_answer_that_does_not_go_on_from_its_prompt_is_refused(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        self.fail_with = [(200, {"tokens": [9, 9, 9, 9], "max_model_len": 64})]
        with self.assertRaisesRegex(ValueError, "does not begin with the 4 tokens of its prompt"):
            self.convert()

    def test_nothing_to_write_is_an_error(self) -> None:
        self.trajectories.write_bytes(b"\n\n")
        with self.assertRaisesRegex(ValueError, "no trajectory to write, of 0"):
            self.convert()
        self.assertIn("no trajectory to write, of 1", self.refused(b"[]", bad="skip"))

    def test_a_refusal_leaves_the_files_of_a_run_before_as_they_were(self) -> None:
        self.output.write_text("old\n")
        self.manifest.write_text("old manifest\n")
        self.write(trajectory([user("hi")], "hello", completion_tokens=99))
        with self.assertRaises(ValueError):
            self.convert()
        self.assertEqual((self.output.read_text(), self.manifest.read_text()), ("old\n", "old manifest\n"))

    def test_many_refusals_are_counted_and_the_first_are_shown(self) -> None:
        message = self.refused(*[b"[]"] * 30)
        self.assertIn("30 of 30 trajectories", message)
        self.assertIn("line 20: not a JSON object", message)
        self.assertNotIn("line 21:", message)
        self.assertIn("and 10 more", message)

    def test_settings_that_are_none_are_refused(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        for kw, want in (({"bad": "keep"}, "bad must be error or skip"), ({"max_tokens": 1}, "--max-tokens must be 2 or more")):
            with self.assertRaisesRegex(ValueError, want):
                self.convert(**kw)
        with self.assertRaisesRegex(ValueError, "are three files"):
            ti.convert(self.trajectories, self.output, self.output, self.tokenize)
        with self.assertRaisesRegex(ValueError, "are three files"):
            ti.convert(self.trajectories, self.trajectories, self.manifest, self.tokenize)
        self.assertTrue(self.trajectories.read_bytes())


class TestLength(_WithServer):
    def test_a_sequence_is_cut_only_when_the_run_says_so_and_then_it_is_said(self) -> None:
        self.write(trajectory([user("hi")], "hello"), trajectory([user("a")], "b"))  # 10 and 5 tokens
        counts = self.convert(max_tokens=6)
        self.assertEqual([len(seq) for seq in self.ids()], [6, 5])
        self.assertEqual(self.ids()[0], [BOS, INST] + text("hi") + [END_INST] + text("h"))
        self.assertEqual((counts["cut"], counts["tokens_cut"], counts["tokens"]), (1, 4, 11))
        first, second = [json.loads(line) for line in self.manifest.read_text().splitlines()]
        self.assertEqual((first["tokens"], first["cut_from"], first["prompt_tokens"]), (6, 10, 5))
        self.assertNotIn("cut_from", second)

    def test_a_cut_that_leaves_nothing_of_the_answer_is_refused(self) -> None:
        message = self.refused(trajectory([user("hi")], "hello"), max_tokens=5)
        self.assertIn("its prompt alone is 5 tokens, and --max-tokens 5 leaves nothing of the answer", message)

    def test_a_sequence_beyond_the_context_of_the_model_is_refused(self) -> None:
        self.context = 9
        message = self.refused(trajectory([user("hi")], "hello"))
        self.assertIn("line 1: 10 tokens, and the context of the model is 9: export-taps would refuse the file for it", message)
        self.assertIn("the context of the model is 9", self.refused(trajectory([user("hi")], "hello"), max_tokens=100))
        self.write(trajectory([user("hi")], "hello"))
        self.assertEqual(self.convert(max_tokens=7)["cut"], 1)
        self.context = None  # a server that does not say
        self.output.unlink()
        self.assertEqual(self.convert()["cut"], 0)


class TestServer(_WithServer):
    def test_a_server_that_fails_for_a_moment_is_asked_again(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        self.fail_with = [(503, b"busy"), (429, {"error": {"message": "slow down"}}), None, (500, b"oops")]
        self.assertEqual(self.convert()["written"], 1)
        self.assertEqual(len(self.requests), 5)
        self.assertEqual(self.waits, [0.5, 1.0, 0.5])

    def test_a_server_that_keeps_failing_ends_the_run(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        for failure, want in (
            ((500, b"oops"), "HTTP 500: oops"),
            ((200, b"<html>"), "JSONDecodeError"),
            ((200, {"count": 3}), "no answer of a tokeniser: the server's `tokens` must be a list"),
            ((200, {"tokens": [1, "a"]}), "no answer of a tokeniser"),
        ):
            with self.subTest(want):
                self.requests.clear()
                self.fail_with = [failure] * 3
                with self.assertRaisesRegex(OSError, want):
                    self.convert()
                self.assertEqual(len(self.requests), 3)  # the first try and --retries 2
                self.assertFalse(self.output.exists() or self.manifest.exists())

    def test_a_refusal_of_the_key_or_the_address_ends_the_run_at_once(self) -> None:
        self.write(trajectory([user("hi")], "hello"), trajectory([user("a")], "b"))
        for status in (401, 403, 404):
            self.requests.clear()
            self.fail_with = [(status, {"error": {"message": "no"}})]
            with self.assertRaisesRegex(OSError, f"/tokenize: HTTP {status}: no"):
                self.convert(bad="skip")  # which is for trajectories, and not for this
            self.assertEqual(len(self.requests), 1)

    def test_a_server_that_is_not_there(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        self.server.shutdown()
        self.server.server_close()
        with self.assertRaisesRegex(OSError, "/tokenize: "):
            self.convert()
        self.assertEqual(len(self.waits), 2)

    def test_the_address_of_the_server(self) -> None:
        for url in (self.url, self.url + "/", self.url + "/tokenize"):
            self.assertEqual(ti.Tokenizer(url).url, self.url + "/tokenize")
        for url in ("127.0.0.1:8000", "ftp://host", "http://"):
            with self.assertRaisesRegex(ValueError, "the server must be http://HOST"):
                ti.Tokenizer(url)


class TestManifest(unittest.TestCase):
    def test_a_line_that_is_none_is_refused_by_its_number(self) -> None:
        good = {"line": 1, "id": "a", "tokens": 3, "prompt_tokens": 1, "sha256": "0" * 64}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.jsonl"
            path.write_text(json.dumps(good) + "\n\n" + json.dumps({k: good[k] for k in ("tokens", "prompt_tokens", "sha256")}) + "\n")
            self.assertEqual(ti.read_manifest(path), [ti.ManifestEntry(3, 1, "0" * 64, "a", 1), ti.ManifestEntry(3, 1, "0" * 64, "", 0)])
            for over, want in (
                ({"tokens": 0}, "it needs `tokens` of 1 or more"),
                ({"tokens": "3"}, "it needs `tokens` of 1 or more"),
                ({"prompt_tokens": 4}, "`prompt_tokens` from 0 to that, not 3 and 4"),
                ({"prompt_tokens": -1}, "`prompt_tokens` from 0 to that"),
                ({"prompt_tokens": None}, "`prompt_tokens` from 0 to that"),
                ({"prompt_tokens": True}, "`prompt_tokens` from 0 to that"),
                ({"sha256": "0" * 63}, "it needs the `sha256`"),
                ({"sha256": "G" * 64}, "it needs the `sha256`"),
                ({"sha256": None}, "it needs the `sha256`"),
            ):
                path.write_text(json.dumps(good) + "\n" + json.dumps({**good, **over}) + "\n")
                with self.assertRaisesRegex(ValueError, f"m.jsonl: line 2 is no line of a manifest: .*{want}"):
                    ti.read_manifest(path)
            for raw, want in (("{", "not JSON"), ("[]", "not a JSON object")):
                path.write_text(raw + "\n")
                with self.assertRaisesRegex(ValueError, f"line 1 is no line of a manifest: {want}"):
                    ti.read_manifest(path)

    def test_the_digest_is_of_the_ids_as_u32(self) -> None:
        self.assertEqual(ti.token_digest([]), hashlib.sha256(b"").hexdigest())
        self.assertEqual(ti.token_digest([1, 2**32 - 1]), hashlib.sha256(b"\x01\x00\x00\x00\xff\xff\xff\xff").hexdigest())
        self.assertNotEqual(ti.token_digest([1, 2]), ti.token_digest([2, 1]))


class TestMain(_WithServer):
    def run_main(self, *args: str) -> int:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = ti.main(["--trajectories", str(self.trajectories), "--output", str(self.output), *args])
        self.stdout, self.stderr = out.getvalue(), err.getvalue()
        return code

    def test_a_run_from_the_command_line(self) -> None:
        self.write(trajectory([user("hi")], "hello"), trajectory([user("a")], "b"))
        self.assertEqual(self.run_main("--server", self.url, "--model", "served"), 0)
        self.assertEqual(len(self.ids()), 2)
        self.assertTrue(all(r["model"] == "served" for r in self.requests))
        self.assertTrue((self.dir / "in.jsonl.manifest.jsonl").exists())  # beside the output, by its name
        self.assertIn("2 of 2 trajectories, 15 tokens, 9 of them of prompts", self.stdout)
        self.assertNotIn("Authorization", self.headers[0])
        self.assertEqual(self.stderr, "")

    def test_the_key_of_the_server_comes_from_the_environment(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        with unittest.mock.patch.dict("os.environ", {"MY_KEY": "s3cret"}):
            self.assertEqual(self.run_main("--server", self.url, "--api-key-env", "MY_KEY", "--manifest", str(self.manifest)), 0)
        self.assertTrue(all(h["Authorization"] == "Bearer s3cret" for h in self.headers))
        self.assertTrue(self.manifest.exists())

    def test_a_refusal_is_exit_code_1_and_says_why(self) -> None:
        self.write(trajectory([user("hi")], "hello", completion_tokens=50), trajectory([user("a")], "b"))
        self.assertEqual(self.run_main("--server", self.url), 1)
        self.assertIn("taps_input: ", self.stderr)
        self.assertIn("line 1: its answer is 5 tokens here, and the trunk wrote 50", self.stderr)
        self.assertFalse(self.output.exists())

        self.assertEqual(self.run_main("--server", self.url, "--bad", "skip"), 0)
        self.assertIn("[skip]", self.stderr)
        self.assertIn("1 of 2 trajectories", self.stdout)
        self.assertIn("1 left out", self.stdout)
        self.output.unlink()
        self.assertEqual(self.run_main("--server", self.url, "--counts", "ignore"), 0)
        self.assertIn("2 of 2 trajectories", self.stdout)

    def test_a_cut_is_said_on_the_command_line(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        self.assertEqual(self.run_main("--server", self.url, "--max-tokens", "6"), 0)
        self.assertIn("[cut] 1 sequences of more than --max-tokens 6 are cut to their first tokens. That takes 4 tokens", self.stderr)

    def test_an_output_that_names_no_file_is_refused_in_a_line(self) -> None:
        """An empty shell variable for --output is such a one. The name of the manifest is made of the output's."""
        self.write(trajectory([user("hi")], "hello"))
        for output in ("", ".", "/"):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = ti.main(["--trajectories", str(self.trajectories), "--output", output, "--server", self.url])
            # As a path the first is "." too.
            self.assertEqual((code, out.getvalue(), err.getvalue()), (1, "", f"taps_input: --output {str(Path(output))!r} names no file\n"))
        self.assertEqual(self.requests, [])

    def test_settings_and_servers_that_are_none(self) -> None:
        self.write(trajectory([user("hi")], "hello"))
        for args, want in (
            (("--server", "nowhere"), "the server must be http://HOST"),
            (("--server", self.url, "--workers", "0"), "--workers must be 1 or more"),
            (("--server", self.url, "--retries", "-1"), "--workers must be 1 or more"),
            (("--server", self.url, "--timeout-s", "0"), "--workers must be 1 or more"),
            ((), "there is no --server"),
        ):
            self.assertEqual(self.run_main(*args), 1)
            self.assertIn(want, self.stderr)
        self.trajectories.unlink()
        self.assertEqual(self.run_main("--server", self.url), 1)
        self.assertIn("taps_input: ", self.stderr)


if __name__ == "__main__":
    unittest.main()
