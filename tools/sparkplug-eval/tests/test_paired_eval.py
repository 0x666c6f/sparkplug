"""Tests of what a paired run withstands: replies that are no chat completions, an end that comes too soon, and numbers
that are none."""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import itertools
import json
import math
import os
import random
import sys
import time
import threading
import unittest
from unittest import mock

from support import HarnessTest  # noqa: I001 - it makes the tools importable, so it comes first

import evalkit as kit
import mock_openai
import model_settings
import paired_eval as paired
import suites
from mock_openai import ApiError, MockServer
from test_paired import PROD_BENCH, QUESTIONS, TOKENS, nemo

EACH = 4
"""How many questions of a suite a short run asks. They are the first ones of ``QUESTIONS``."""
IDS = [f"{suite}-{index:03}" for suite in suites.SUITES for index in range(EACH)]
ITEMS = {item.id: item for item in QUESTIONS}
NAMES = {json.dumps(item.messages): item.id for item in QUESTIONS}
TARGET = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m", "owned_by": "sparkplug"})
NAN, INF = math.nan, math.inf


def read(text: str | bytes):
    """Reads JSON as other programs do, to whom NaN is an error."""

    def refuse(name: str):
        raise AssertionError(f"{name} is no JSON")

    return json.loads(text, parse_constant=refuse)


def asked(*args) -> paired.Questions:
    """What a short run asks."""
    given = ("--items", EACH, "--document-tokens", TOKENS, *args)
    return paired.Questions(paired.arguments([*map(str, given)]), model_settings.named("nemochonk-nano"))


# --- Replies ------------------------------------------------------------------------------------


def saying(**message) -> dict:
    """A completion whose message has these fields."""
    return {
        "id": "c", "object": "chat.completion", "model": "m", "usage": {"prompt_tokens": 9, "completion_tokens": 3},
        "choices": [{
            "index": 0, "message": {"role": "assistant", "content": "x", **message}, "finish_reason": "stop",
        }],
    }


def calling(*calls) -> dict:
    return saying(content=None, tool_calls=[*calls])


def call(**function) -> dict:
    return {"id": "c1", "type": "function", "function": function}


def using(**usage) -> dict:
    return {**saying(), "usage": usage}


def nested(levels: int) -> list:
    out: list = []
    for _ in range(levels):
        out = [out]
    return out


CALL = call(name="f", arguments="{}")
FIRST, FUNCTION = "`message.tool_calls[0]`", "`message.tool_calls[0].function"
NOT_COMPLETIONS = [
    # Tool calls that are none.
    (calling(None), f"{FIRST} is null, not an object"),
    (calling(7), f"{FIRST} is 7, not an object"),
    (calling("f"), f'{FIRST} is "f", not an object'),
    (calling([CALL]), f"{FIRST} is [{{"),
    (calling(True), f"{FIRST} is true, not an object"),
    (calling(CALL, None), "`message.tool_calls[1]` is null, not an object"),
    (calling(CALL, CALL, "f"), '`message.tool_calls[2]` is "f", not an object'),
    # No list of them.
    (saying(tool_calls=5), "`message.tool_calls` is 5, not a list"),
    (saying(tool_calls=0), "`message.tool_calls` is 0, not a list"),
    (saying(tool_calls=False), "`message.tool_calls` is false, not a list"),
    (saying(tool_calls="f()"), '`message.tool_calls` is "f()", not a list'),
    (saying(tool_calls=""), '`message.tool_calls` is "", not a list'),
    (saying(tool_calls=CALL), '`message.tool_calls` is {"id"'),
    (saying(tool_calls={}), "`message.tool_calls` is {}, not a list"),
    # Calls of nothing.
    (calling({}), f"{FUNCTION}` is missing"),
    (calling({"function": None}), f"{FUNCTION}` is null, not an object"),
    (calling({"function": "f"}), f'{FUNCTION}` is "f", not an object'),
    (calling({"function": ["f", "{}"]}), f"{FUNCTION}` is ["),
    (calling(call(arguments="{}")), f"{FUNCTION}.name` is missing"),
    (calling(call(name=None, arguments="{}")), f"{FUNCTION}.name` is null, not a text"),
    (calling(call(name=5, arguments="{}")), f"{FUNCTION}.name` is 5, not a text"),
    (calling(call(name=["f"], arguments="{}")), f'{FUNCTION}.name` is ["f"], not a text'),
    (calling(call(name="f")), f"{FUNCTION}.arguments` is missing"),
    (calling(call(name="f", arguments=None)), f"{FUNCTION}.arguments` is null, not a text"),
    (calling(call(name="f", arguments={"a": 1})), f'{FUNCTION}.arguments` is {{"a": 1}}, not a text'),
    (calling(call(name="f", arguments=[])), f"{FUNCTION}.arguments` is [], not a text"),
    (calling(call(name="f", arguments=1.5)), f"{FUNCTION}.arguments` is 1.5, not a text"),
    # Words that are none.
    (saying(content=5), "`message.content` is 5, not a text"),
    (saying(content=False), "`message.content` is false, not a text"),
    (saying(content={"text": "x"}), '`message.content` is {"text": "x"}, not a text'),
    (saying(content=[{"type": "text", "text": "x"}]), "`message.content` is [{"),
    (saying(reasoning_content=5), "`message.reasoning_content` is 5, not a text"),
    (saying(reasoning_content=["x"]), '`message.reasoning_content` is ["x"], not a text'),
    (saying(reasoning={}), "`message.reasoning` is {}, not a text"),
    # No message.
    ({"choices": [{}]}, "`choices[0].message` is missing"),
    ({"choices": [{"message": None}]}, "`choices[0].message` is null, not an object"),
    ({"choices": [{"message": "x"}]}, '`choices[0].message` is "x", not an object'),
    ({"choices": [{"message": [{"content": "x"}]}]}, "`choices[0].message` is [{"),
    ({"choices": [{"message": {"content": "x"}, "finish_reason": 5}]}, "`choices[0].finish_reason` is 5, not a text"),
    # No choice.
    ({}, "`choices` is missing"),
    ({"error": {"message": "the engine is gone"}}, "`choices` is missing"),
    ({"choices": None}, "`choices` is null, not a list"),
    ({"choices": {"message": {"content": "x"}}}, "`choices` is {"),
    ({"choices": "ab"}, '`choices` is "ab", not a list'),
    ({"choices": 5}, "`choices` is 5, not a list"),
    ({"choices": []}, "`choices` is empty"),
    ({"choices": [None]}, "`choices[0]` is null, not an object"),
    ({"choices": ["x"]}, '`choices[0]` is "x", not an object'),
    ({"choices": [[]]}, "`choices[0]` is [], not an object"),
    # Counts that count nothing.
    ({**saying(), "usage": "9"}, '`usage` is "9", not an object'),
    ({**saying(), "usage": [9, 3]}, "`usage` is [9, 3], not an object"),
    ({**saying(), "usage": 12}, "`usage` is 12, not an object"),
    ({**saying(), "usage": False}, "`usage` is false, not an object"),
    (using(prompt_tokens="9"), '`usage.prompt_tokens` is "9", not a count'),
    (using(prompt_tokens=True), "`usage.prompt_tokens` is true, not a count"),
    (using(prompt_tokens=NAN), "`usage.prompt_tokens` is NaN, not a count"),
    (using(prompt_tokens=[9]), "`usage.prompt_tokens` is [9], not a count"),
    (using(completion_tokens=False), "`usage.completion_tokens` is false, not a count"),
    (using(completion_tokens=INF), "`usage.completion_tokens` is Infinity, not a count"),
    (using(completion_tokens=-INF), "`usage.completion_tokens` is -Infinity, not a count"),
    (using(completion_tokens=-1), "`usage.completion_tokens` is -1, not a count"),
    (using(completion_tokens=1.5), "`usage.completion_tokens` is 1.5, not a count"),
    (using(completion_tokens=1e300), "`usage.completion_tokens` is 1e+300, not a count"),
    (using(prompt_tokens_details=[4]), "`usage.prompt_tokens_details` is [4], not an object"),
    (using(prompt_tokens_details={"cached_tokens": "4"}), '`usage.prompt_tokens_details.cached_tokens` is "4"'),
    (using(prompt_tokens_details={"cached_tokens": NAN}), "`usage.prompt_tokens_details.cached_tokens` is NaN"),
    # Nothing of the kind.
    (None, "it is null, not an object"),
    ([], "it is [], not an object"),
    ([saying()], "it is [{"),
    ("x", 'it is "x", not an object'),
    (5, "it is 5, not an object"),
    (NAN, "it is NaN, not an object"),
    (True, "it is true, not an object"),
    (nested(300), "it is [[["),
    (saying(extra=nested(300)), paired.TOO_DEEP),
    (saying(tool_calls=[nested(300)]), "`message.tool_calls[0]` is [[["),
]
"""Replies with HTTP 200, and what is said of each."""
NOT_JSON = [
    (b"", "is not JSON: an empty body"), (b"Bad Gateway", "is not JSON: Bad Gateway"),
    (b"<html>\n<h1>502</h1>", "is not JSON: <html> <h1>502</h1>"), (b"\xff\xfe\x00", "is not JSON: "),
    (json.dumps(saying()).encode()[:-9], 'is not JSON: {"id": "c"'), (b'{"choices": [}', "is not JSON: "),
    (b"[" * 200_000, paired.TOO_DEEP),
]


def places(value) -> list[tuple]:
    """Every container of a value, with every key it has."""
    if not isinstance(value, (dict, list)):
        return []
    inner = [*(value.items() if isinstance(value, dict) else enumerate(value))]
    return [(value, key) for key, _ in inner] + [place for _, one in inner for place in places(one)]


def damaged(whole: dict):
    """Damages a value in each of its places, one at a time and in several ways. Says what it did, and undoes it."""
    for holder, key in places(whole):
        was = holder[key]
        for junk in (None, True, -1, 1.5, NAN, 10**400, "", "x", [], [None], {}, {"a": []}):
            holder[key] = junk
            yield f"{key}: {str(junk)[:9]}"
        del holder[key]
        yield f"{key} is gone"
        if isinstance(holder, list):
            holder.insert(key, was)
        else:
            holder[key] = was


def right(item: suites.Item) -> dict:
    """A completion with the right answer."""
    solution = item.solution()
    calls = [call(name=one["name"], arguments=one["arguments"]) for one in solution["calls"]]
    return saying(content=solution["content"], **({"tool_calls": calls} if calls else {}))


def pool_page(pages: int | None, ended: float | None, requests: int = 5) -> kit.Metrics:
    """What ``/metrics`` says of a KV pool. ``None`` is not said."""
    said = {"sparkplug_kv_pool_pages": pages, "sparkplug_kv_pool_ended_total": ended,
            'sparkplug_requests_total{outcome="stop"}': requests}
    return kit.Metrics("\n".join(f"{name} {value}" for name, value in said.items() if value is not None))


POOL_OF_NONE = pool_page(0, 0)


def scraped(*pages: kit.Metrics | None):
    """What the server's counters say, one scrape after another."""
    return mock.patch.object(kit.Target, "metrics", side_effect=[*pages])


class ReplyTest(unittest.TestCase):
    """``ask`` alone, with a server that has one reply to everything."""

    def setUp(self):
        self.questions = asked()
        self.ways = [(paired.ARMS[arm], next(item for item in self.questions.items if item.suite == suite))
                     for arm in ("cold", "served", "held") for suite in suites.SUITES
                     if arm != "held" or suite in suites.CONSTRAINED]

    def ask(self, raw: bytes, arm: paired.Arm, item: suites.Item, status: int = 200, **headers) -> tuple[dict, dict]:
        with mock.patch.object(kit.Client, "post", return_value=kit.Reply(status, headers, raw, 0.1)):
            return paired.ask(TARGET, self.questions, arm, item)

    def test_a_reply_that_is_no_completion_is_a_failed_request_that_says_why(self):
        replies = [(json.dumps(body).encode(), said) for body, said in NOT_COMPLETIONS]
        for raw, said in (*replies, *NOT_JSON):
            for arm, item in self.ways:
                with self.subTest(raw[:80], arm=arm.name, item=item.id):
                    row, message = self.ask(raw, arm, item)
                    self.assertIn(said, row["error"])
                    self.assertRegex(row["error"], "^the reply .*(is not a chat completion|is not JSON)")
                    self.assertLess(len(row["error"]), 500, "a whole reply is no message")
                    self.assertEqual({**row, "error": ""}, {
                        "id": item.id, "kind": item.kind, "digest": item.digest, "right": False, "refusals": 0,
                        "error": "", "malformed": True,
                    })
                    self.assertEqual(message, {})
                    self.assertEqual(read(paired.Journal.line(arm, row, message)),
                                     {"arm": arm.name, **row, "message": {}})

    def test_what_a_server_may_leave_out(self):
        for name, change in (
            ("no usage", {"usage": None}), ("no counts", {"usage": {"prompt_tokens": None}}),
            ("no details", {"usage": {"prompt_tokens": 9, "prompt_tokens_details": None}}),
            ("a whole number with a point", {"usage": {"prompt_tokens": 9.0}}),
            ("more than is known", {"system_fingerprint": NAN, "choices_seen": [None]}),
        ):
            for arm, item in self.ways:
                with self.subTest(name, item=item.id):
                    row, _ = self.ask(json.dumps({**right(item), **change}).encode(), arm, item)
                    self.assertNotIn("error", row)
                    self.assertTrue(row["right"], row)
                    self.assertIn(row["prompt_tokens"], (None, 9))
        for arm, item in self.ways:
            for gone in ({"tool_calls": None}, {"tool_calls": []}, {"reasoning_content": None, "reasoning": "Hm."},
                         {"refusal": None}):
                body = right(item)
                message = body["choices"][0]["message"]
                body["choices"][0].update(finish_reason=None, message={**gone, **message})
                with self.subTest(gone, item=item.id):
                    self.assertTrue(self.ask(json.dumps(body).encode(), arm, item)[0]["right"])

    def test_nonsense_that_the_model_wrote_is_a_wrong_answer_and_no_failed_request(self):
        held = paired.ARMS["held"]
        deep = "[" * 100_000
        tool, form = (next(item for item in self.questions.items if item.suite == one) for one in ("tools", "json"))
        for item, body, reason in (
            (tool, calling(call(name="f", arguments=deep)), "arguments are not JSON"),
            (tool, calling(call(name="f", arguments="")), "arguments are not JSON"),
            (form, saying(content=deep), "not JSON"), (form, saying(content="\ud800"), "not JSON"),
        ):
            row, message = self.ask(json.dumps(body).encode(), held, item)
            with self.subTest(reason):
                self.assertNotIn("error", row)
                self.assertEqual((row["right"], row["reason"]), (False, reason))
                self.assertTrue(row["broken"])
                self.assertTrue(message)
            body["choices"][0]["finish_reason"] = "length"
            row, _ = self.ask(json.dumps(body).encode(), held, item)
            with self.subTest(reason, finish="length"):
                self.assertEqual(row["reason"], "cut off")
                self.assertNotIn("broken", row, "a reply that was cut off broke nothing")

    def test_a_call_that_may_have_been_cut_off_is_neither_right_nor_lost(self):
        """sparkplug says ``tool_calls`` as soon as there is a call, also where the budget or the context ended the
        reply. Its tokens have the end token among them, so a whole reply can be as long as one that was cut off."""
        item = next(item for item in self.questions.items if item.suite == "tools" and item.expected)
        self.questions.meet(kit.Target(TARGET.client, {**TARGET.entry, "max_model_len": 2000, "x_sparkplug": {"k": 1}}))
        served, held = paired.ARMS["served"], paired.ARMS["held"]
        spent, full = "it has all 1,024 tokens of max_tokens", "tokens and its {} fill the context of 2,000"
        silent = "the reply does not say how many tokens"
        for arm, finish, prompt, tokens, why in (
            (served, "tool_calls", 900, 40, None), (served, "tool_calls", 900, 1023, None),
            (served, "tool_calls", 900, 1024, spent), (served, "tool_calls", 1900, 99, None),
            (served, "tool_calls", 1900, 100, full.format(100)), (served, "tool_calls", 1900, 101, full.format(101)),
            (served, "tool_calls", None, 40, silent), (served, "tool_calls", 900, None, silent),
            # That the model ended these is what `stop` says, and `tool_calls` where the reply is held to its tools.
            (served, "stop", 1900, 100, None), (served, "stop", None, None, None),
            (held, "tool_calls", 1900, 100, None), (held, "tool_calls", None, None, None),
        ):
            body = right(item)
            body["choices"][0]["finish_reason"] = finish
            body["usage"] = {"prompt_tokens": prompt, "completion_tokens": tokens}
            with self.subTest(arm.name, finish=finish, prompt=prompt, tokens=tokens), scraped(*[POOL_OF_NONE] * 2):
                row, message = self.ask(json.dumps(body).encode(), arm, item)
                self.assertEqual((row["right"], row.get("undecided", False)), (why is None, why is not None), row)
                self.assertEqual(row["reason"], why and "not judged")
                self.assertIn(why or "", row["detail"] or "")
                line = read(paired.Journal.line(arm, row, message).decode())
                self.assertEqual(paired.reread(self.questions, arm, item, line)[0], row)
        wrong = right(item)
        wrong["choices"][0].update(finish_reason="tool_calls")
        wrong["choices"][0]["message"]["tool_calls"] *= 2
        wrong["usage"] = {"prompt_tokens": 1900, "completion_tokens": 100}
        row, _ = self.ask(json.dumps(wrong).encode(), served, item)
        self.assertEqual((row["reason"], "undecided" in row), ("a call too many", False), "more would not mend it")

    def test_a_call_that_a_full_pool_may_have_ended_is_not_judged(self):
        """With tokens to spare. The server's counter tells of a reply only that none was ended while it was made."""
        items = {suite: next(item for item in self.questions.items if item.suite == suite and item.expected)
                 for suite in ("tools", "json")}
        self.questions.meet(kit.Target(TARGET.client, {**TARGET.entry, "x_sparkplug": {"k": 1}}))
        served, held = paired.ARMS["served"], paired.ARMS["held"]
        silent, page = "do not show that no full KV pool ended it", pool_page
        for name, before, after, ended, why in (
            ("no pool", page(0, 0), page(0, 0), 0, None),
            ("no pool, and no counter of it", page(0, None), page(0, None), 0, None),
            ("no pool, and another counter that went down", page(0, 0, 9), page(0, 0, 1), 0, None),
            ("no word of the pool but its counter", page(None, 3), page(None, 3), None, silent),
            ("none ended meanwhile", page(4, 3), page(4, 3), 0, None),
            ("one ended", page(4, 3), page(4, 4), 1, "a full KV pool ended 1 of"),
            ("more ended", page(4, 3), page(4, 9), 6, "a full KV pool ended 6 of"),
            ("the counter went down", page(4, 3), page(4, 0), None, silent),
            ("another one went down", page(4, 3, 9), page(4, 3, 1), None, silent),
            ("no counter", page(4, None), page(4, None), None, silent),
            ("a counter that is gone", page(0, 0), page(0, None), None, silent),
            ("a counter that is new", page(4, None), page(4, 1), None, silent),
            ("a pool that is new", page(0, None), page(4, None), None, silent),
            ("no number", page(4, 3), page(4, NAN), None, silent),
            ("nothing about a pool", page(None, None), page(None, None), None, silent),
            ("no page before", None, page(4, 3), None, silent), ("no page after", page(4, 3), None, None, silent),
            ("no pages", None, None, None, silent),
        ):
            body = right(items["tools"])
            body["choices"][0]["finish_reason"] = "tool_calls"
            with self.subTest(name):
                with scraped(before, after):
                    row, message = self.ask(json.dumps(body).encode(), served, items["tools"])
                self.assertEqual((row["right"], row.get("undecided", False)), (why is None, why is not None), row)
                self.assertEqual(row.get("pool_ended"), ended)
                self.assertIn(why or "", row["detail"] or "")
                line = read(paired.Journal.line(served, row, message).decode())
                self.assertEqual(paired.reread(self.questions, served, items["tools"], line)[0], row)
                body["choices"][0]["finish_reason"] = "stop"
                with scraped(before, after):
                    self.assertTrue(self.ask(json.dumps(body).encode(), served, items["tools"])[0]["right"])
        for arm, suite, finish in ((held, "tools", "tool_calls"), (served, "json", "stop")):
            body = right(items[suite])
            body["choices"][0]["finish_reason"] = finish
            with self.subTest(arm.name, suite=suite), scraped() as pages:
                self.assertTrue(self.ask(json.dumps(body).encode(), arm, items[suite])[0]["right"])
                pages.assert_not_called()

    def test_a_server_without_such_a_pool_is_not_asked_about_it(self):
        item = next(item for item in self.questions.items if item.suite == "tools" and item.expected)
        self.questions.meet(kit.Target(TARGET.client, {"id": "m", "owned_by": "vllm"}))
        body = right(item)
        body["choices"][0]["finish_reason"] = "tool_calls"
        with scraped() as pages:
            self.assertTrue(self.ask(json.dumps(body).encode(), paired.ARMS["served"], item)[0]["right"])
            pages.assert_not_called()

    def test_what_json_and_utf_8_do_not_have_is_written_down_all_the_same(self):
        for arm, item in self.ways:
            body = right(item)
            more = {"score": NAN, "best": [-INF, 0.5], "note": "half a pair: \ud83d", "\ud83d": 1}
            body["choices"][0]["message"].update(more)
            row, message = self.ask(json.dumps(body).encode(), arm, item)
            self.assertTrue(row["right"])
            line = read(paired.Journal.line(arm, row, message).decode())
            self.assertEqual({name: line["message"][name] for name in ("score", "best", "note", "\\ud83d")},
                             {"score": None, "best": [None, 0.5], "note": "half a pair: \\ud83d", "\\ud83d": 1})

    def test_whatever_else_goes_wrong_with_a_reply_costs_one_question_too(self):
        arm, item = self.ways[0]
        with mock.patch.object(suites, "judge", side_effect=ZeroDivisionError("division by zero")):
            row, message = self.ask(json.dumps(right(item)).encode(), arm, item)
        self.assertEqual((row["right"], message), (False, {}))
        self.assertEqual(row["error"], "nothing could be made of the reply: ZeroDivisionError: division by zero")
        # A client that waits as long as this server says never comes back. It waits for a second each time.
        with mock.patch.object(kit.time, "sleep") as slept:
            row, _ = self.ask(b"", arm, item, 429, **{"retry-after": "nan"})
        self.assertEqual((row["error"], row["refusals"]), ("HTTP 429", kit.MAX_REFUSALS))
        self.assertEqual(slept.call_args_list, [mock.call(1.0)] * kit.MAX_REFUSALS)
        for raw, said in ((b"[" * 200_000, "HTTP 500 [[[["), (b'{"error": "\\ud800"}', "HTTP 500 "),
                          (b'{"error": {"code": 5, "message": "\\ud800"}}', "HTTP 500 5: \\ud800"), (b"", "HTTP 500")):
            row, _ = self.ask(raw, arm, item, 500)
            self.assertIn(said, row["error"])
            self.assertNotIn("malformed", row, "that is for replies with HTTP 200")
            read(paired.Journal.line(arm, row, {}))

    def test_what_was_read_can_be_written_down_and_read_again_however_deep_it_is(self):
        arm, item = self.ways[0]
        seen = []
        for levels in range(paired.DEEPEST - 10, paired.DEEPEST + 3):
            body = right(item)
            body["choices"][0]["message"]["extra"] = nested(levels)
            row, message = self.ask(json.dumps(body).encode(), arm, item)
            line = read(paired.Journal.line(arm, row, message))
            self.assertEqual(paired.reread(self.questions, arm, item, line), (row, message))
            seen.append("malformed" in row)
        self.assertEqual((seen, {*seen}), (sorted(seen), {False, True}), "from some depth on it is no reply")

    def test_a_reply_that_the_server_gave_up_is_no_answer_and_not_malformed(self):
        for arm, item in self.ways:
            for change, said in (
                ({"finish_reason": "abort"}, "the server gave the request up (finish_reason `abort`)"),
                ({"finish_reason": "error"}, "the server gave the request up (finish_reason `error`)"),
            ):
                body = right(item)
                body["choices"][0].update(change)
                with self.subTest(change, item=item.id):
                    row, message = self.ask(json.dumps(body).encode(), arm, item)
                    self.assertEqual((row, message), ({**paired.blank(item), "refusals": 0, "error": said}, {}))
            body = {**right(item), "error": {"message": "half a pair: \ud800"}}
            row, _ = self.ask(json.dumps(body).encode(), arm, item)
            self.assertEqual(row["error"], 'the reply carried an error: {"message": "half a pair: \\ud800"}')
            self.assertNotIn("malformed", row)
            read(paired.Journal.line(arm, row, {}))

    def test_no_reply_gets_past_this_whatever_it_has_where(self):
        """Right answers with a few places changed for something else, or cut short. All of it follows from one seed."""
        dice, seen = random.Random(1), {"right": 0, "wrong": 0, "malformed": 0}
        junk = [None, True, False, 0, -1, 9, 1.5, NAN, INF, 10**400, "", "x", "{}", "[", "\ud800", [], [None], {},
                {"a": []}, nested(20), nested(300), CALL, [CALL]]
        for turn in range(3000):
            arm, item = dice.choice(self.ways)
            body = copy.deepcopy(right(item))
            for _ in range(dice.randrange(3)):
                holder, key = dice.choice(places(body))
                if isinstance(holder, dict) and dice.random() < 0.3:
                    del holder[key]
                else:
                    holder[key] = copy.deepcopy(dice.choice(junk))
            raw = json.dumps(body).encode()
            raw = raw[:dice.randrange(len(raw))] if dice.random() < 0.1 else raw
            with self.subTest(turn, raw=raw[:300]):
                row, message = self.ask(raw, arm, item)
                line = read(paired.Journal.line(arm, row, message))
                self.assertGreaterEqual(sum(row.get(name) or 0 for name in ("prompt_tokens", "completion_tokens")), 0)
                self.assertEqual("error" in row, "malformed" in row, "nothing is left to the net")
                self.assertEqual(paired.reread(self.questions, arm, item, line), (row, message), "--resume reads it so")
                seen["malformed" if "malformed" in row else "right" if row["right"] else "wrong"] += 1
        self.assertTrue(all(count > 30 for count in seen.values()), seen)


# --- Whole runs ---------------------------------------------------------------------------------


class Twisted(mock_openai.Handler):
    """Sends what ``server.twist`` makes of a request and its completion. Bytes are sent as they are."""

    def chat(self, body: dict) -> None:
        self.asked = body
        super().chat(body)

    def send_json(self, body, status: int = 200, headers: dict | None = None) -> None:
        if status == 200 and body.get("object") == "chat.completion" and self.asked["max_tokens"] > 1:
            body = self.server.twist(self.asked, body)
        if isinstance(body, bytes):
            return self.send_body(status, body, "application/json", headers)
        super().send_json(body, status, headers)


def twisted(twist, **more) -> MockServer:
    server = nemo(step_s=0, **more)
    server.RequestHandlerClass, server.twist = Twisted, twist
    return server


def name_of(body: dict) -> str | None:
    """Which question a request asks; ``None`` for a probe."""
    return NAMES.get(json.dumps(body["messages"]))


def arm_of(body: dict) -> str:
    """The arm that a request is from. ``alone`` cannot be told from ``served``."""
    held = "response_format" in body or any(tool["function"].get("strict") for tool in body.get("tools", []))
    return "k0" if body.get("x_mtp_k") == 0 else "cold" if body.get("x_cache") else "held" if held else "served"


class ShortRunTest(HarnessTest):
    """Runs of a few questions, as a user starts them: without ``--overwrite``."""

    def setUp(self):
        super().setUp()
        # Nobody pulls the plug here, and a disk takes longer to say that it has a file than a mock to answer.
        unhurried = mock.patch.object(paired.os, "fsync")
        unhurried.start()
        self.addCleanup(unhurried.stop)

    def go(self, server: MockServer | str, *args, folder: str = "out") -> int:
        """Runs the tool. Its report, if there is one, is in ``self.whole``, and in parts in the others."""
        url = server if isinstance(server, str) else server.url
        code = self.run_tool(
            paired, "--url", url, "--out-dir", self.scratch / folder, "--items", EACH, "--document-tokens", TOKENS,
            "--must-see", 100, *args,
        )
        path = self.scratch / folder / "paired.json"
        if path.exists():
            self.whole = read(path.read_text(encoding="utf-8"))
            self.results = self.whole["results"]
            self.gates = {gate["id"]: gate for gate in self.whole["gates"]}
            self.verdicts = {name: gate["verdict"] for name, gate in self.gates.items()}
        return code

    def lines(self, folder: str = "out") -> list[dict]:
        data = (self.scratch / folder / "paired.jsonl").read_bytes()
        self.assertEqual(data[-1:], b"\n" if data else b"")
        return [read(line) for line in data.split(b"\n")[:-1]]

    def rows(self, arm: str = "served") -> dict[str, dict]:
        return {row["id"]: row for row in self.results["arms"][arm]["rows"]}


class CutRunTest(ShortRunTest):
    def test_an_answer_that_a_cut_follows_is_not_right_though_it_would_be_so_far(self):
        """A report of about 16K tokens on the smallest context that is taken for it, and a model that rambles. Where
        its budget ends right after the right answer, nobody knows how that would have gone on."""
        item = suites.build("quote", count=1, document_tokens=16_000)[0]
        answer, question = item.solution()["content"], item.messages[0]["content"]
        tokens = len(mock_openai.pieces("Let me think about that. \n" + answer))
        asked = ("--suites", "quote", "--items", 1, "--document-tokens", 16_000, "--compare", "none")
        room = 16_000 + 1024 + 500
        for name, before, after, finish, reason in (
            ("whole", 0, "", "stop", None),
            ("nearly-cut", 1023 - tokens, "", "stop", None),
            ("wrong", 0, " or perhaps not", "stop", "wrong answer"),
            ("cut", 1024 - tokens, " or perhaps not", "length", "cut off"),
        ):
            said = " ".join(["so"] * before) + "\n" + answer + after
            with self.subTest(name), twisted(
                lambda _, body: body, items=[], answers={question: said}, max_model_len=room,
            ) as server:
                self.assertIn(self.go(server, *asked, folder=name), (kit.OK, kit.NOT_JUDGED), self.err)
                row, seen = self.rows()[item.id], len(server.seen)
                self.assertEqual((row["finish_reason"], row["right"], row["reason"]), (finish, reason is None, reason))
                if name == "cut":
                    self.assertEqual(row["completion_tokens"], 1024)
                    self.assertEqual(row["detail"], "max_tokens ended the reply; what there is of it would be right")
                self.go(server, *asked, "--resume", folder=name)
                self.assertEqual((self.rows()[item.id], len(server.seen)), (row, seen), "its line says the same")
        with nemo(step_s=0, max_model_len=room - 1) as server:
            self.assertEqual(self.go(server, *asked, folder="no-room"), kit.USAGE)
            self.assertFalse(server.seen, "a report that may not fit is not asked about")


class ContextRunTest(ShortRunTest):
    """Tools alone, which no server is too small for beforehand."""

    ASKED = ("--suites", "tools", "--items", 1, "--compare", "none", "--gate")

    def setUp(self):
        super().setUp()
        self.item = suites.build("tools", count=1)[0]
        with twisted(self.counted) as server:
            self.assertEqual(self.go(server, *self.ASKED, folder="first"), kit.OK, self.err)
        self.prompt, self.tokens = (self.row()[name] for name in ("prompt_tokens", "completion_tokens"))

    @staticmethod
    def counted(_, body: dict) -> dict:
        return body

    def row(self) -> dict:
        return self.rows()[self.item.id]

    def test_a_call_at_the_end_of_the_context_is_not_judged_whether_it_was_cut_off_or_not(self):
        calls = [(call["name"], call["arguments"]) for call in self.item.solution()["calls"]]
        self.assertEqual(len(calls), 1)
        for made, room, code, reason in (
            (1, 1, kit.OK, None),                           # One token of the context is left: the model ended this.
            (1, 0, kit.NOT_JUDGED, "not judged"),
            (2, 500, kit.OK, "a call too many"),            # What the model says if it can.
            (2, 0, kit.NOT_JUDGED, "not judged"),           # The same reply as the second one, and wrong but for a cut.
        ):
            name = f"{made}-{room}"
            with self.subTest(name), twisted(self.counted) as server:
                server.max_model_len = self.prompt + self.tokens + room
                with mock.patch.object(server, "recall", return_value=("", calls * made)):
                    self.assertEqual(self.go(server, *self.ASKED, folder=name), code, self.err)
                row = self.row()
                self.assertEqual((row["finish_reason"], row["right"], row["reason"]),
                                 ("tool_calls", reason is None, reason))
                self.assertLess(row["completion_tokens"], 1024, "it was not max_tokens")
                if code == kit.NOT_JUDGED:
                    self.assertEqual((row["prompt_tokens"], row["completion_tokens"]), (self.prompt, self.tokens))
                    self.assertIn(f"fill the context of {server.max_model_len:,}", self.gates["whole-replies"]["reason"])
                    self.assertIn("| not judged | 1 |", self.out)
                else:
                    self.assertNotIn("whole-replies", self.gates)

    def test_a_resumed_run_does_not_make_it_right(self):
        with twisted(self.counted) as server:
            server.max_model_len = self.prompt + self.tokens
            self.assertEqual(self.go(server, *self.ASKED), kit.NOT_JUDGED, self.err)
            row, seen = self.row(), len(server.seen)
            path = self.scratch / "out" / "paired.jsonl"
            line = {**self.lines()[0], "right": True, "reason": None, "detail": None}
            del line["undecided"]  # So an earlier version wrote it.
            path.write_text(json.dumps(line) + "\n", encoding="utf-8")
            self.assertEqual(self.go(server, *self.ASKED, "--resume"), kit.NOT_JUDGED, self.err)
            self.assertEqual((self.row(), len(server.seen)), (row, seen))

    def test_without_its_usage_a_call_is_not_judged_and_text_is(self):
        def silent(_, body: dict) -> dict:
            return {name: value for name, value in body.items() if name != "usage"}

        with twisted(silent) as server:
            self.assertEqual(self.go(server, *self.ASKED, folder="tools"), kit.NOT_JUDGED, self.err)
            self.assertIn("does not say how many tokens", self.gates["whole-replies"]["reason"])
            json_too = ("--suites", "json", *self.ASKED[2:])
            self.assertEqual(self.go(server, *json_too, folder="json"), kit.OK, self.err)

    def test_no_comparison_passes_on_replies_that_may_have_been_cut_off(self):
        with twisted(self.counted) as server:
            server.max_model_len = self.prompt + self.tokens
            asked = (*self.ASKED[:4], "--compare", "k,constraint")
            self.go(server, *asked, folder="now")
            for axis in ("k", "constraint"):
                found = self.results["compared"][axis]["all"]
                self.assertEqual((found["items"], found["lost"], found["undecided"]), (0, [], [self.item.id]))
                self.assertEqual(self.verdicts[f"answers@{axis}"], kit.UNJUDGED)
                self.assertIn(f"that to {self.item.id}", self.gates[f"answers@{axis}"]["reason"])
            # A report from before this was looked at has it as right. It is not lost now.
            path = self.scratch / "now" / "paired.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            old = report["results"]["arms"]["served"]["rows"][0]
            old.update(right=True, reason=None, detail=None)
            del old["undecided"]
            path.write_text(json.dumps(report), encoding="utf-8")
            self.go(server, *asked[:-2], "--compare", "none", "--before", path, folder="later")
            found = self.results["compared"]["before"]["all"]
            self.assertEqual((found["lost"], found["undecided"]), ([], [self.item.id]))


class PoolRunTest(ShortRunTest):
    """Tools on a server whose requests share a KV pool, with room in the context and in the budget."""

    ASKED = ("--suites", "tools", "--items", 3, "--streams", 2, "--compare", "none", "--gate")

    def setUp(self):
        super().setUp()
        self.items = [item for item in suites.build("tools") if len(item.expected) == 1][:3]
        self.ids = [item.id for item in self.items]
        chosen = mock.patch.object(suites, "build", return_value=self.items)
        chosen.start()
        self.addCleanup(chosen.stop)

    def crowded(self) -> MockServer:
        """The pool is full while the first two questions are answered. It ends the reply to the first, whose second call
        is then missing. The third is asked when that is over."""
        server = nemo(step_s=0, items=self.items)
        server.kv_pool_pages = 4
        both, over, real = threading.Barrier(2, timeout=20), threading.Event(), server.choose

        def choose(request, index):
            made = real(request, index)
            name = next(item.id for item in self.items if item.messages[-1]["content"] == request.question[0])
            if request.budget == 1 or name == self.ids[2] and over.wait(20):
                return made
            both.wait()
            if name == self.ids[0]:
                with server.lock:
                    server.counters["pool_ended"] += 1
                over.set()
            else:
                self.assertTrue(over.wait(20))
            return made

        server.choose = choose
        return server

    def reasons(self) -> list[str | None]:
        rows = self.rows()
        return [rows[name]["reason"] for name in self.ids]

    def test_nobody_says_which_of_two_replies_the_pool_ended(self):
        with self.crowded() as server:
            self.assertEqual(self.go(server, *self.ASKED), kit.NOT_JUDGED, self.err)
            self.assertEqual(self.reasons(), ["not judged", "not judged", None], "the peer was whole, and may not be")
            for row in self.rows().values():
                self.assertEqual(row["finish_reason"], "tool_calls")
                self.assertLess(row["completion_tokens"], 1024)
                self.assertLess(row["prompt_tokens"] + row["completion_tokens"], server.max_model_len)
            self.assertEqual([self.rows()[name]["pool_ended"] for name in self.ids], [1, 1, 0])
            self.assertIn("a full KV pool ended 1 of", self.gates["whole-replies"]["reason"])
            # A later session does not know more, whatever the counter says by then.
            server.counters["pool_ended"], rows, seen = 0, self.rows(), len(server.seen)
            self.assertEqual(self.go(server, *self.ASKED, "--resume"), kit.NOT_JUDGED, self.err)
            self.assertEqual((self.rows(), len(server.seen)), (rows, seen))

    def test_a_pool_that_ends_nothing_and_none_at_all_leave_the_verdicts(self):
        for pages in (4, 0):
            with self.subTest(pages=pages), nemo(step_s=0, items=self.items) as server:
                server.kv_pool_pages, server.counters["pool_ended"] = pages, 7 if pages else 0
                self.assertEqual(self.go(server, *self.ASKED, folder=f"{pages}"), kit.OK, self.err)
                self.assertEqual(self.reasons(), [None] * 3)
                self.assertNotIn("whole-replies", self.gates)

    def test_lines_and_reports_from_before_say_nothing_of_a_pool(self):
        with nemo(step_s=0, items=self.items) as server:
            self.assertEqual(self.go(server, *self.ASKED, folder="new"), kit.OK, self.err)
            self.assertEqual(self.go(server, *self.ASKED, "--resume", folder="new"), kit.OK, self.err)
            compared = (*self.ASKED[:-3], "--must-see", 100, "--compare", "none", "--gate", "--before")
            self.go(server, *compared, self.scratch / "new", folder="known")
            self.assertEqual(self.results["compared"]["before"]["all"]["undecided"], [])
            path = self.scratch / "new" / "paired.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            for row in report["results"]["arms"]["served"]["rows"]:
                del row["pool_ended"]
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(self.go(server, *compared, self.scratch / "new", folder="old"), kit.NOT_JUDGED, self.err)
            whole = self.results["compared"]["before"]["all"]
            self.assertEqual((whole["items"], whole["lost"], sorted(whole["undecided"])), (0, [], sorted(self.ids)))
            self.assertEqual(self.reasons(), [None] * 3, "what is asked now is known")
            lines = [{name: value for name, value in line.items() if name != "pool_ended"} for line in self.lines("new")]
            (self.scratch / "new" / "paired.jsonl").write_text(
                "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
            seen = len(server.seen)
            self.assertEqual(self.go(server, *self.ASKED, "--resume", folder="new"), kit.NOT_JUDGED, self.err)
            self.assertEqual((self.reasons(), len(server.seen)), (["not judged"] * 3, seen))

    def test_without_the_counters_calls_are_not_judged(self):
        with nemo(step_s=0, items=self.items) as server:
            server.kv_pool_pages, page = 4, server.metrics
            server.metrics = lambda: "\n".join(line for line in page().split("\n") if "kv_pool" not in line)
            self.assertEqual(self.go(server, *self.ASKED), kit.NOT_JUDGED, self.err)
            self.assertEqual(self.reasons(), ["not judged"] * 3)


class PoolCutTest(ShortRunTest):
    def test_only_the_call_that_the_pool_cut_loses_its_verdict(self):
        """As on a server with four pages, where such a reply has 51 of its 67 tokens. All suites, some answers wrong."""
        item = next(ITEMS[name] for name in IDS if ITEMS[name].suite == "tools" and len(ITEMS[name].expected) == 1)
        cut, runs = item.id, {}

        def twist(asked: dict, whole: dict) -> dict:
            if name_of(asked) != cut or arm_of(asked) != "served":
                return whole
            calls = right(item)["choices"][0]["message"]["tool_calls"]
            if server.kv_pool_pages:
                with server.lock:
                    server.counters["pool_ended"] += 1
            else:
                calls *= 2  # What it goes on to say if it can, and is wrong for.
            whole["choices"][0] = {"index": 0, "message": {"role": "assistant", "content": None, "tool_calls": calls},
                                   "finish_reason": "tool_calls"}
            whole["usage"].update(prompt_tokens=462, completion_tokens=51 if server.kv_pool_pages else 67)
            return whole

        for pages in (0, 4):
            server = twisted(twist, wrong=30)
            server.kv_pool_pages = pages
            with server:
                self.go(server, "--compare", "constraint", "--streams", 1, folder=f"{pages}")
                self.assertEqual("whole-replies" in self.gates, pages > 0, self.err)
            runs[pages] = {(arm, name): (row["right"], row["reason"], row["detail"], row["text"])
                           for arm in ("served", "held") for name, row in self.rows(arm).items()}
        known, crowded = runs[0], runs[4]
        self.assertEqual((known["served", cut][1], crowded["served", cut][:2]), ("a call too many", (False, "not judged")))
        self.assertEqual([key for key in known if known[key] != crowded[key]], [("served", cut)])
        self.assertEqual({right for right, *_ in known.values()}, {True, False}, "there is something of either kind")


class MalformedRunTest(ShortRunTest):
    def test_every_malformed_reply_costs_its_own_question_and_the_run_goes_on(self):
        bodies = [(body, said) for body, said in NOT_COMPLETIONS] + NOT_JSON
        most = len(IDS) - 2
        for start in range(0, len(bodies), most):
            given = dict(zip(IDS, bodies[start:start + most]))
            with self.subTest(start), twisted(lambda asked, whole: given.get(name_of(asked), [whole])[0]) as server:
                self.assertEqual(self.go(server, "--compare", "none", folder=f"{start}"), kit.GATE_FAILED, self.err)
                self.assertEqual(len(server.seen), 2 * len(IDS), "every question was asked")
            rows, facts = self.rows(), self.results["arms"]["served"]["facts"]
            for name in IDS:
                if name in given:
                    self.assertIn(given[name][1], rows[name]["error"])
                    self.assertIn(f"served {name} failed: the reply ", self.err)
                self.assertEqual((rows[name]["right"], "malformed" in rows[name]), (name not in given, name in given))
            self.assertEqual({one["id"]: {**one, "arm": None, "message": None} for one in self.lines(f"{start}")},
                             {name: {**row, "arm": None, "message": None} for name, row in rows.items()})
            self.assertEqual((facts["failed"], facts["malformed"]), (len(given), len(given)))
            self.assertEqual(self.gates["requests"]["value"], f"{len(given)} of {2 * len(IDS)} failed, {len(given)} "
                                                              "of them with a reply that is no chat completion")
            self.assertIn(f"in served; the first was {IDS[0]}: the reply ", self.gates["requests"]["reason"])
            self.assertIn(f"| a malformed reply | {len(given)} |", self.out)
            self.assertIn("**Something else failed**: requests.", self.out)

    def test_a_malformed_reply_is_wrong_where_it_is_tried_and_no_evidence_where_it_is_compared_with(self):
        struck = {"tools-001", "json-002", "quote-003"}

        def twist(arm):
            return lambda body, whole: calling(None) if arm_of(body) == arm and name_of(body) in struck else whole

        with twisted(twist("served")) as server:
            self.assertEqual(self.go(server, "--compare", "k"), kit.GATE_FAILED, self.err)
        whole = self.results["compared"]["k"]["all"]
        self.assertEqual((set(whole["lost"]), whole["items"], whole["texts"]), (struck, 12, 9))
        self.assertEqual(whole["changed_text"], [], "a text that never came has not changed")
        self.assertEqual(self.gates["same-text@k"]["value"], "9 of 9 texts are the same")
        self.assertIn("| with drafts | json-002 | the reply is not a chat completion: `message.tool_calls[0]` is null",
                      self.out)
        with twisted(twist("k0")) as server:
            self.assertEqual(self.go(server, "--compare", "k", folder="other"), kit.GATE_FAILED, self.err)
        whole = self.results["compared"]["k"]["all"]
        self.assertEqual((whole["lost"], whole["gained"], whole["items"]), ([], [], 9))

    def test_a_server_that_sends_nothing_but_nonsense_is_asked_to_the_end(self):
        with twisted(lambda *_: b"Bad Gateway") as server:
            code = self.go(server, "--compare", "k,cache", "--items", 12)
            self.assertEqual(code, kit.GATE_FAILED, self.err)
            self.assertEqual(len(server.seen), 2 * 72, "more than the 16 after which a dead server is given up on")
        self.assertIsNone(self.results["stopped"])
        self.assertEqual(self.verdicts, {
            "answers@k": kit.UNJUDGED, "same-text@k": kit.UNJUDGED, "answers@cache": kit.UNJUDGED, "requests": kit.FAIL,
        })
        self.assertIn("none was answered both ways", self.gates["answers@k"]["reason"])
        self.assertEqual(self.gates["same-text@k"]["reason"], "no question was answered both ways")
        self.assertEqual(self.gates["answers@cache"]["reason"], "no successful suite replies with which to judge cache usage")
        self.assertEqual(self.gates["requests"]["value"],
                         "72 of 144 failed, 72 of them with a reply that is no chat completion")
        self.assertEqual(len(self.lines()), 72)

    def test_a_held_reply_that_is_malformed_has_kept_no_schema(self):
        def twist(body, whole):
            return calling(None) if arm_of(body) == "held" and name_of(body) else whole

        with twisted(twist) as server:
            self.assertEqual(self.go(server, "--compare", "constraint"), kit.GATE_FAILED, self.err)
        self.assertEqual((self.gates["conforms@constraint"]["value"], self.verdicts["conforms@constraint"]),
                         ("0 of 0 do", kit.UNJUDGED), "nothing was looked at")
        self.assertEqual(self.verdicts["answers@constraint"], kit.FAIL)

    def test_a_probe_that_gets_nonsense_leaves_its_axis_open_and_nothing_else(self):
        for nonsense, said in ((calling(None), "is null, not an object"), (b"Bad Gateway", "is not JSON: Bad Gateway"),
                               (saying(content="\ud800 {"), "does not hold json to a schema")):
            with self.subTest(said):
                raw = nonsense if isinstance(nonsense, bytes) else json.dumps(nonsense).encode()
                with twisted(lambda body, whole: whole if name_of(body) else raw) as server:
                    args = ("--compare", "k,constraint", "--overwrite")
                    self.assertEqual(self.go(server, *args, "--gate"), kit.NOT_JUDGED, self.err)
                    self.assertEqual(self.go(server, *args), kit.OK, self.err)
                self.assertIn(said, self.gates["answers@constraint"]["reason"])
                self.assertEqual({**self.verdicts, "answers@constraint": None}, {
                    "answers@k": kit.PASS, "same-text@k": kit.PASS, "answers@constraint": None, "requests": kit.PASS,
                })

    def test_a_length_that_no_client_can_read(self):
        class Endless(mock_openai.Handler):
            def send_body(self, status, body, kind, headers=None):
                strange = b"chat.completion" in body and b"I do not know" in body
                super().send_body(status, body, kind, {"Content-Length": "9" * 30} if strange else headers)

        with nemo(step_s=0, items=[item for item in QUESTIONS if item.id != "quote-001"],
                  answers={ITEMS["quote-001"].messages[-1]["content"]: "I do not know."}) as server:
            server.RequestHandlerClass = Endless
            self.assertEqual(self.go(server, "--compare", "none"), kit.GATE_FAILED, self.err)
        self.assertEqual([name for name, row in self.rows().items() if "error" in row], ["quote-001"])


class Boasting(mock_openai.Handler):
    """Says of its model what ``server.boast`` makes of the usual entry. Bytes are sent as they are."""

    def models(self) -> None:
        told = self.server.boast(self.entry())
        raw = told if isinstance(told, bytes) else json.dumps({"object": "list", "data": [told]}).encode()
        self.send_body(200, raw, "application/json")


def boasting(boast, **more) -> MockServer:
    server = nemo(step_s=0, **more)
    server.RequestHandlerClass, server.boast = Boasting, boast
    return server


class StrangeServerTest(ShortRunTest):
    """What a server says of itself, on ``/v1/models`` and ``/metrics``."""

    def test_counters_that_are_no_numbers_are_as_good_as_none(self):
        for value in ("NaN", "+Inf", "-Inf"):
            with self.subTest(value), nemo(step_s=0) as server:
                page = server.metrics
                server.metrics = lambda: "\n".join(
                    line.rpartition(" ")[0] + f" {value}" if "batch_size" in line or "drafted" in line else line
                    for line in page().splitlines()
                )
                self.assertEqual(self.go(server, "--compare", "k,streams", "--overwrite"), kit.OK, self.err)
                self.assertEqual({name: gate["reason"] for name, gate in self.gates.items()}, {
                    "answers@k": "the server does not say how many tokens it drafts",
                    "answers@streams": "the server does not say how many requests it runs at once", "requests": None,
                })
                self.assertNotIn("nan", self.out.lower())

    def test_a_server_that_was_started_anew_in_the_middle_of_an_arm(self):
        """It may be another one by then, and its counters say nothing about what the one before did."""

        def anew(arm: str, after: int) -> MockServer:
            answered = itertools.count(1)

            def twist(body, whole):
                if arm_of(body) == arm and next(answered) == after:
                    with server.lock:
                        server.counters.clear()
                return whole

            server = twisted(twist)
            return server

        never = "the server did not say afterwards how many tokens it had drafted: was it started anew?"
        for arm, every, said in (
            ("k0", 5.0, never), ("k0", 0.0, never),
            # A server that had counted nothing before the arm: only a look in between tells.
            ("served", 0.0, "the server does not say how many tokens it drafts"),
        ):
            often = mock.patch.object(paired, "COUNT_EVERY", every)
            with self.subTest(arm, every=every), anew(arm, 8) as server, often:
                code = self.go(server, "--compare", "k", "--streams", 1, "--overwrite", "--gate")
                self.assertEqual((code, self.gates["answers@k"]["reason"]), (kit.NOT_JUDGED, said), self.err)
                self.assertEqual(self.verdicts["requests"], kit.PASS)
                facts = self.results["arms"][arm]["facts"]
                self.assertTrue(facts["uncounted"] and not facts.keys() & {"drafted", "steps", "mean_batch"}, facts)
        # A later session has a server that counts, and knows no more about the first part of the arm.
        with anew("k0", 3) as server, cut_off("k0", 6):
            self.assertEqual(self.go(server, "--compare", "k", "--streams", 1, "--overwrite"), 130, self.err)
        with nemo(step_s=0) as server:
            code = self.go(server, "--compare", "k", "--streams", 1, "--resume", "--gate")
        self.assertEqual((code, self.gates["answers@k"]["reason"]), (kit.NOT_JUDGED, never), self.err)
        self.assertEqual(self.results["resumed"]["kept"], 12 + 6)

    def test_a_server_that_stops_counting(self):
        def silent(after: int) -> MockServer:
            """Its ``/metrics`` is gone once it has answered so many requests without drafts."""
            server, answered = twisted(lambda _, whole: whole), itertools.count(1)
            page = server.metrics

            def twist(body, whole):
                if arm_of(body) == "k0" and next(answered) == after:
                    server.metrics = gone
                return whole

            def gone() -> str:
                raise ApiError(503, "gone", "the counters are gone")

            server.metrics, server.twist = page, twist
            return server

        with mock.patch.object(paired, "COUNT_EVERY", 0.0):
            with silent(6) as server:
                code = self.go(server, "--compare", "k", "--streams", 1, "--gate")
            self.assertEqual(code, kit.NOT_JUDGED, "what it said halfway is not what it did")
            self.assertIn("the server did not say afterwards", self.gates["answers@k"]["reason"])
            # A server that is gone when the run is cut off is what --resume is for.
            with silent(6) as server, cut_off("k0", 7):
                self.assertEqual(self.go(server, "--compare", "k", "--streams", 1, "--overwrite"), 130, self.err)
            counts = read((self.scratch / "out" / "paired.run.json").read_bytes())["counted"]["k0"]
            self.assertEqual((counts["drafted"], counts["steps"] > 0), (0, True), "what it said last holds")
            with nemo(step_s=0) as server:
                code = self.go(server, "--compare", "k", "--streams", 1, "--resume", "--gate")
            self.assertEqual((code, self.verdicts["answers@k"]), (kit.OK, kit.PASS), self.err)

    def test_what_is_as_deep_as_it_may_be_goes_from_report_to_report(self):
        most = paired.DEEPEST - paired.DOWN

        def boast(usual: dict, levels: int = most - 2) -> dict:
            return {**usual, "x_sparkplug": {**usual["x_sparkplug"], "deep": nested(levels)}}

        args = ("--compare", "none", "--extra-body", json.dumps({"x_deep": nested(most - 1)}))
        with boasting(boast) as server:
            self.assertEqual(self.go(server, *args, folder="0"), kit.OK, self.err)
            for turn in range(1, 4):
                before = self.scratch / f"{turn - 1}"
                self.assertEqual(self.go(server, *args, "--before", before, folder=f"{turn}"), kit.OK, self.err)
            self.assertEqual(self.go(server, *args, "--before", before, "--resume", folder="3"), kit.OK, self.err)
            args = ("--compare", "none", "--extra-body", json.dumps({"x_deep": nested(most)}))
            self.assertEqual(self.go(server, *args, folder="4"), kit.USAGE)
        with boasting(lambda usual: boast(usual, most - 1)) as server:
            self.assertEqual(self.go(server, "--compare", "none", folder="4"), kit.RUN_FAILED)
            self.assertIn("/v1/models: the reply is no list of models", self.err)

    def test_nonsense_about_the_model(self):
        for strange in ({"max_model_len": "131072"}, {"max_model_len": NAN}, {"max_model_len": [1]},
                        {"own": {"max_concurrency": "8"}}, {"own": {"max_concurrency": NAN}},
                        {"own": {"note": "\ud800", "deep": nested(20)}}, {"owned_by": 5}):
            own = strange.pop("own", {})

            def boast(usual: dict) -> dict:
                return {**usual, "x_sparkplug": {**usual["x_sparkplug"], **own}, **strange}

            with self.subTest(strange, own=own), boasting(boast) as server:
                self.assertEqual(self.go(server, "--compare", "none", "--overwrite"), kit.OK, self.err)
                self.assertIn("The server: build `mock`, recipe `w25-int4-mxfp8`, K `auto`.", self.out)
        with boasting(lambda usual: {"id": usual["id"], "owned_by": 5}, model="nemochonk") as server:
            self.assertEqual(self.go(server, "--compare", "none", "--overwrite"), kit.OK, self.err)
            self.assertEqual((self.whole["target"]["server"], self.whole["label"]), ("5", "5-nemochonk"))
        for told, code, said in (
            ({"arch": "nemochonk_nano", "recipe": ["w25"]}, kit.USAGE, "`['w25']` is not a judged recipe"),
            (json.dumps({"data": [{"id": "m", "deep": nested(150)}]}).encode(), kit.RUN_FAILED,
             "/v1/models: the reply is no list of models"),
            (b'{"data": 5}', kit.RUN_FAILED, "/v1/models lists no model"),
            (b"5", kit.RUN_FAILED, "/v1/models lists no model"), (b"Bad Gateway", kit.RUN_FAILED, "is not JSON"),
            (b"[" * 200_000, kit.RUN_FAILED, "is not JSON: [[[["),
        ):
            with self.subTest(said), boasting(
                lambda usual, told=told: told if isinstance(told, bytes) else {**usual, "x_sparkplug": told}
            ) as server:
                self.assertEqual(self.go(server, "--compare", "none", "--overwrite"), code)
                self.assertIn(said, self.err)

    def test_the_server_is_described_even_if_it_is_gone_at_the_end(self):
        with twisted(lambda _, whole: whole, git_sha="b1") as server:
            real, gone = server.metrics, []

            def metrics() -> str:
                if gone:
                    raise ApiError(503, "gone", "the server is shutting down")
                return real()

            def twist(body, whole):
                if arm_of(body) == "k0":
                    gone.append(True)
                    raise ApiError(500, "gone", "the engine has failed")
                return whole

            server.metrics, server.twist = metrics, twist
            self.assertEqual(self.go(server, "--compare", "k", "--items", 12), kit.RUN_FAILED)
        self.assertIn("**The run stopped before its end**: 16 requests failed in a row", self.out)
        self.assertIn("The same command with `--resume` goes on with it.", self.out)
        self.assertIn("The server: build `b1`", self.out)


# --- Going on with a run ------------------------------------------------------------------------


def cut_off(arm: str, after: int):
    """Somebody presses Ctrl-C as soon as so many answers of an arm are written down."""
    add, count = paired.Journal.add, itertools.count(1)

    def one(journal, way, row, message):
        add(journal, way, row, message)
        if way.name == arm and next(count) == after:
            raise KeyboardInterrupt

    return mock.patch.object(paired.Journal, "add", one)


def without_time(results: dict) -> dict:
    """What a run found, without what depends on when and in how many parts it ran."""
    kept = {name: results[name] for name in ("compared", "skipped", "unasked", "stopped")}
    row = ("id", "kind", "digest", "right", "reason", "detail", "finish_reason", "prompt_tokens", "completion_tokens",
           "text", "error", "malformed")
    facts = ("streams", "requests", "failed", "malformed", "prompt_tokens", "completion_tokens", "refusals")
    return {**kept, "arms": {
        name: {"rows": [{key: one.get(key) for key in row} for one in arm["rows"]],
               "facts": {key: arm["facts"][key] for key in facts}}
        for name, arm in results["arms"].items()
    }}


class ResumeTest(ShortRunTest):
    def files(self, folder: str = "out") -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in sorted((self.scratch / folder).iterdir())}

    def sent(self, server: MockServer) -> list[tuple[str, str]]:
        """The questions that were asked, each with its arm, without the requests that only fill the cache."""
        return sorted((arm_of(body), name_of(body)) for body in server.seen if body["max_tokens"] > 1 and name_of(body))

    def left(self, *arms: str) -> list[tuple[str, str]]:
        """The questions of some arms that have no answer in the file."""
        there = {(line["arm"], line["id"]) for line in self.lines()}
        return sorted((arm, name) for arm in arms for name in IDS if (arm, name) not in there)

    def cut(self, arm: str = "served", after: int = 5, *args) -> bytes:
        """A run that is cut off. Returns the lines it left."""
        with nemo(step_s=0) as server, cut_off(arm, after):
            self.assertEqual(self.go(server, "--compare", "k", *args), 130, self.err)
        self.assertIn("the same command with --resume goes on from there", self.err)
        return (self.scratch / "out" / "paired.jsonl").read_bytes()

    def edit(self, change) -> None:
        """Changes the list of the lines, each without its line feed."""
        path = self.scratch / "out" / "paired.jsonl"
        path.write_bytes(b"\n".join(change(path.read_bytes().split(b"\n")[:-1])) + b"\n")

    # What is asked, and what comes out.

    def test_a_run_that_was_cut_off_goes_on_where_it_stopped(self):
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--gate", folder="whole"), kit.OK, self.err)
        self.assertIsNone(self.results["resumed"])
        self.assertNotIn("sessions", self.out)
        whole = without_time(self.results)
        for arm, after in (("served", 1), ("served", 5), ("served", 12), ("k0", 1), ("k0", 11), ("k0", 12)):
            with self.subTest(arm, after=after):
                before = self.cut(arm, after, "--overwrite")
                self.assertEqual(before.count(b"\n"), after + (12 if arm == "k0" else 0))
                self.assertEqual("goes on with it" in self.out, arm == "k0", "without a whole arm there is no report")
                left = self.left("served", "k0")
                with nemo(step_s=0) as server:  # It is at another address.
                    self.assertEqual(self.go(server, "--compare", "k", "--gate", "--resume"), kit.OK, self.err)
                    self.assertEqual(self.sent(server), left, "each question that was left, and once")
                self.assertTrue(self.files()["paired.jsonl"].startswith(before), "only added to")
                self.assertEqual(len(self.lines()), 24)
                self.assertEqual(self.left("served", "k0"), [])
                self.assertEqual(without_time(self.results), whole, "as if nothing had been")
                self.assertEqual(set(self.verdicts.values()), {kit.PASS})
                resumed = self.results["resumed"]
                self.assertEqual((len(resumed["sessions"]), resumed["kept"], resumed["sent_again"]),
                                 (2, 24 - len(left), 0))
                self.assertIn("This run took 2 sessions (`--resume`)", self.out)
                self.assertIn(f"and {24 - len(left)} answers are from before the last one.", self.out)

    def test_a_run_that_is_cut_off_again_and_again(self):
        self.cut("served", 3)
        for arm, after in (("served", 4), ("served", 5), ("k0", 6)):
            with nemo(step_s=0) as server, cut_off(arm, after):
                self.assertEqual(self.go(server, "--compare", "k", "--resume"), 130, self.err)
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.OK, self.err)
            self.assertEqual(len(self.sent(server)), 6)
        self.assertEqual(len(self.results["resumed"]["sessions"]), 5)
        self.assertEqual((len(self.lines()), self.left("served", "k0")), (24, []))

    def test_what_the_server_counted_is_not_forgotten(self):
        # The served arm is whole. If its drafts were gone with the first session, nothing could be said about them.
        self.cut("k0", 2)
        first = read(self.files()["paired.run.json"])["counted"]["served"]
        self.assertGreater(first["drafted"], 0)
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.OK, self.err)
        facts = self.results["arms"]["served"]["facts"]
        self.assertEqual({name: facts[name] for name in ("drafted", "steps")},
                         {name: first[name] for name in ("drafted", "steps")})
        self.assertAlmostEqual(facts["mean_batch"], first["mean_batch"])
        self.assertGreaterEqual(facts["wall_s"], first["wall_s"])
        # An arm in two parts has the counts of both.
        self.cut("served", 11, "--overwrite")
        first = read(self.files()["paired.run.json"])["counted"]["served"]
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "none", "--overwrite", folder="last"), kit.OK, self.err)
            whole = self.results["arms"]["served"]["facts"]
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.OK, self.err)
        facts = self.results["arms"]["served"]["facts"]
        self.assertGreater(facts["steps"], first["steps"])
        self.assertGreaterEqual(facts["steps"], whole["steps"], "requests in flight are asked again")

    def test_the_counters_are_saved_now_and_then(self):
        add, saved = paired.Journal.add, []

        def one(journal, *answer):
            saved.append(read(journal.file.read_bytes())["counted"].get("served", {}).get("steps"))
            add(journal, *answer)

        with nemo(step_s=0) as server, mock.patch.object(paired.Journal, "add", one):
            self.assertEqual(self.go(server, "--compare", "none"), kit.OK, self.err)
            self.assertEqual([steps is None for steps in saved], [True] * 11 + [False], "in time for the last answer")
            saved.clear()
            with mock.patch.object(paired, "COUNT_EVERY", 0.0):
                self.assertEqual(self.go(server, "--compare", "none", "--overwrite"), kit.OK, self.err)
        self.assertTrue(all(saved) and saved == sorted(saved) and saved[0] < saved[-1], saved)

    def test_a_process_that_is_killed(self):
        folder = self.scratch / "out"
        with nemo(step_s=0.002) as server:
            args = ("--url", server.url, "--out-dir", folder, "--items", EACH, "--document-tokens", TOKENS,
                    "--must-see", 100, "--compare", "k", "--streams", 2)
            process = self.start("paired_eval.py", *args)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and process.poll() is None:
                if (folder / "paired.jsonl").exists() and (folder / "paired.jsonl").read_bytes().count(b"\n") >= 4:
                    break
                time.sleep(0.002)
            process.kill()
            out, err = process.communicate(timeout=60)
            self.assertEqual((out, process.returncode < 0 or os.name == "nt"), ("", True), err)
            left = self.left("served", "k0")
            self.assertTrue(0 < len(left) <= 20, "it was killed before its end")
        with nemo(step_s=0) as server:
            args = ("--url", server.url, *args[2:])
            out, err = self.start("paired_eval.py", *args).communicate(timeout=60)
            self.assertIn("already holds paired.jsonl: choose another or pass --overwrite, or go on with that run by "
                          "--resume", err)
            process = self.start("paired_eval.py", *args, "--resume")
            out, err = process.communicate(timeout=60)
            self.assertEqual(process.returncode, kit.OK, err)
            self.assertEqual(self.sent(server), left)
        self.assertIn("This run took 2 sessions", out)
        self.assertEqual((len(self.lines()), self.left("served", "k0")), (24, []))

    def test_a_run_that_was_through_is_asked_nothing(self):
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k,constraint"), kit.OK, self.err)
            whole, files = without_time(self.results), self.files()
        with nemo(step_s=0) as server:
            code = self.go(server, "--compare", "k,constraint", "--resume", "--gate", "--label", "again")
            self.assertEqual(code, kit.OK, self.err)
            self.assertEqual(self.sent(server), [])
            self.assertEqual(len(server.seen), 2, "only whether it holds replies to a schema is tried again")
        self.assertEqual((without_time(self.results), self.whole["label"]), (whole, "again"))
        self.assertEqual(self.files()["paired.jsonl"], files["paired.jsonl"])
        self.assertIn(f"{12 + 12 + 8} answers are from before the last one", self.out)
        # What is only applied at the end may be another.
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "constraint,k", "--resume", "--must-see", 5, "--gate"),
                             kit.NOT_JUDGED, self.err)
            self.assertEqual(self.sent(server), [])
        self.assertIn("too few questions to see a loss of 5 points", self.gates["answers@k"]["reason"])

    # Requests that failed.

    def test_a_server_that_died_and_came_back(self):
        answered = itertools.count()

        def dying(_, whole):
            if next(answered) >= 20:
                raise ApiError(500, "engine_failed", "the engine has failed")
            return whole

        with twisted(dying) as server:
            code = self.go(server, "--compare", "k", "--items", 12, "--streams", 1)
            self.assertEqual((code, self.out), (kit.RUN_FAILED, ""), self.err)
        self.assertEqual(["error" in line for line in self.lines()], [False] * 20 + [True] * 16)
        with nemo(step_s=0) as server:
            code = self.go(server, "--compare", "k", "--items", 12, "--streams", 1, "--resume")
            self.assertEqual(code, kit.OK, self.err)
            self.assertEqual(len(self.sent(server)), 16 + 36)
        self.assertIn("20 answers are there; 16 requests that failed are sent again", self.err)
        self.assertEqual(self.verdicts["requests"], kit.PASS)
        self.assertEqual((self.results["resumed"]["kept"], self.results["resumed"]["sent_again"]), (20, 16))
        self.assertIn("16 requests that had failed in an earlier one were sent again", self.out, "it is not kept quiet")
        self.assertEqual((len(self.lines()), any("error" in line for line in self.lines())), (72, False))

    def test_what_the_server_gave_up_is_sent_again(self):
        """A server that shuts down ends what it has like anything else: HTTP 200, the text so far, and ``abort``."""
        answered = itertools.count()

        def leaving(_, whole):
            if next(answered) >= 20:
                whole["choices"][0]["finish_reason"] = "abort"
            return whole

        args = ("--compare", "k", "--items", 12, "--streams", 1)
        with twisted(leaving) as server:
            self.assertEqual((self.go(server, *args), self.out), (kit.RUN_FAILED, ""), self.err)
        self.assertIn("16 requests failed in a row, the last with the server gave the request up", self.err)
        self.assertEqual(["error" in line for line in self.lines()], [False] * 20 + [True] * 16)
        self.assertFalse(any("malformed" in line for line in self.lines()), "it may be answered the next time")

        def taken_for_answers(lines: list[bytes]) -> list[bytes]:
            """Two of them as they were written down once: with a verdict, and without an error."""
            given_up = [json.dumps({**read(line), "finish_reason": "abort"}).encode() for line in lines[:2]]
            return [*given_up, *lines[2:]]

        self.edit(taken_for_answers)
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, *args, "--resume"), kit.OK, self.err)
            self.assertEqual(len(self.sent(server)), 18 + 36)
        self.assertIn("18 answers are there; 18 requests that failed are sent again", self.err)
        self.assertEqual((self.verdicts["requests"], self.results["resumed"]["sent_again"]), (kit.PASS, 18))
        self.assertEqual({line["finish_reason"] for line in self.lines()}, {"stop", "tool_calls"})

    def test_a_malformed_reply_stays_what_it_was(self):
        with twisted(lambda body, whole: calling(None) if name_of(body) == "json-001" else whole) as server:
            with cut_off("k0", 1):
                self.assertEqual(self.go(server, "--compare", "k"), 130)
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.GATE_FAILED, self.err)
            self.assertNotIn(("served", "json-001"), self.sent(server))
        self.assertIn("`message.tool_calls[0]` is null", self.rows()["json-001"]["error"])
        self.assertEqual(self.results["arms"]["served"]["facts"]["malformed"], 1)
        self.assertEqual((self.verdicts["requests"], self.results["resumed"]["sent_again"]), (kit.FAIL, 0))

    # Lines that cannot be read.

    def test_a_last_line_that_was_cut_off_is_asked_again(self):
        whole = self.cut("k0", 7)
        last = whole.split(b"\n")[-2]
        head = whole[:-len(last) - 1]
        for name, tail in (("half a line", last[:200]), ("a brace", b"{"), ("nothing but noughts", b"\0" * 99),
                           ("half a letter", last[:-3] + "é".encode()[:1])):
            (self.scratch / "out" / "paired.jsonl").write_bytes(head + tail)
            with self.subTest(name), nemo(step_s=0) as server, cut_off("k0", 3):
                self.assertEqual(self.go(server, "--compare", "k", "--resume"), 130, self.err)
                self.assertIn("going on with", self.err)
                self.assertIn("18 answers are there; line 19, the last, was cut off", self.err)
                self.assertTrue(self.files()["paired.jsonl"].startswith(head), "no line that was whole is lost")
                self.assertEqual(len(self.lines()), 21, "and what comes next has a line of its own")
        (self.scratch / "out" / "paired.jsonl").write_bytes(head + tail)
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.OK, self.err)
            self.assertEqual(len(self.sent(server)), 6)
            self.assertIn(("k0", read(last)["id"]), self.sent(server))
        self.assertEqual((len(self.lines()), self.left("served", "k0")), (24, []))

    def test_lines_that_say_nothing_are_asked_again_wherever_they_are(self):
        self.cut("k0", 12)
        struck: list[str] = []

        def spoil(lines: list[bytes]) -> list[bytes]:
            found = [read(line) for line in lines]
            changed = [
                {**found[6], "id": "tools-999"}, {**found[7], "arm": "fast"}, {**found[8], "digest": "0" * 12},
                {**found[9], "message": None}, {name: found[10][name] for name in ("arm", "id", "right")},
                {**found[11], "prompt_tokens": NAN},
            ]
            struck.extend(line["id"] for line in found[:12])
            return [b"not JSON", b"[]", b"null", b"", b"  ", b"\xff\xfe", b"\0" * 40, lines[5][:100],
                    *(json.dumps(line).encode() for line in changed), *lines[12:]]

        self.edit(spoil)
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.OK, self.err)
            self.assertEqual(self.sent(server), sorted(("served", name) for name in struck))
        self.assertIn("12 answers are there; nothing can be read from line 1, 2, 3, 6, 7, 8, 9, 10 and 4 more\n",
                      self.err)
        self.assertEqual((len(self.lines()), self.left("served", "k0")), (24, []))
        self.assertEqual(self.verdicts, dict.fromkeys(("answers@k", "same-text@k", "requests"), kit.PASS))

    def test_of_two_answers_to_one_question_the_later_one_counts(self):
        self.cut("k0", 12)

        def twice(lines: list[bytes]) -> list[bytes]:
            by_id = {read(line)["id"]: read(line) for line in lines[:12]}
            wrong = {**by_id["quote-000"], "message": {"role": "assistant", "content": "I do not know."}}
            failed = {name: by_id["json-000"][name] for name in ("arm", "id", "kind", "digest", "right", "refusals")}
            # A judge that nobody asked: what counts is what the message says.
            vain = {**by_id["json-001"], "right": False, "reason": "wrong value"}
            return [*lines, *(json.dumps(one).encode() for one in (wrong, {**failed, "error": "HTTP 500"}, vain))]

        self.edit(twice)
        with nemo(step_s=0) as server:
            self.go(server, "--compare", "k", "--resume")
            self.assertEqual(self.sent(server), [], "there is an answer, so the request that failed says nothing")
        self.assertIn("24 answers are there; 2 answers were given twice, and the later one counts", self.err)
        self.assertNotIn("sent again", self.err)
        self.assertEqual(self.rows()["quote-000"]["reason"], "not in the form asked for")
        self.assertTrue(self.rows()["json-000"]["right"] and self.rows()["json-001"]["right"])
        self.assertEqual((len(self.lines()), self.left("served", "k0")), (24, []), "one line for each question")
        self.assertEqual(self.results["compared"]["k"]["all"]["lost"], ["quote-000"])

    # Runs that do not fit.

    def test_a_run_that_was_not_like_this_one_is_refused_and_left_alone(self):
        for folder in ("old", "older"):
            with nemo(step_s=0) as server:
                self.go(server, "--compare", "none", "--label", folder, folder=folder)
        self.cut("k0", 3, "--before", self.scratch / "old")
        files = self.files()
        usual = {"--compare": "k", "--before": self.scratch / "old"}
        for server, changed, said in (
            ({}, {"--seed": 2}, "`seed` was 1 there and is 2 here"),
            ({}, {"--items": 5}, "`items` was 4 there and is 5 here"),
            ({}, {"--suites": "json"}, '`suites` was ["tools", "json", "quote"] there and is ["json"] here'),
            ({}, {"--document-tokens": 2300}, f"`document_tokens` was {TOKENS} there and is 2300 here"),
            ({}, {"--streams": 4}, "`streams` was 8 there and is 4 here"),
            ({}, {"--sampling": "stock"}, "`sampling.temperature` was 0.0 there and is 1.0 here"),
            ({}, {"--effort": "high"}, '`reasoning_effort` was "low" there and is "high" here'),
            ({}, {"--extra-body": '{"x_new": 1}'}, "`extra_body.x_new` was null there and is 1 here"),
            ({}, {"--compare": "k,cache"}, '`compare` was ["k"] there and is ["cache", "k"] here'),
            ({}, {"--before": self.scratch / "older"}, '`before.label` was "old" there and is "older" here'),
            ({"model": "other"}, {}, '`server.model` was "mock" there and is "other" here'),
            ({"git_sha": "b2"}, {}, '`server.build_info.git_sha` was "mock" there and is "b2" here'),
            ({"mtp_k": 1}, {}, '`server.x_sparkplug.mtp_k` was "auto" there and is 1 here'),
            ({"max_model_len": 9000}, {}, "`server.max_model_len` was 131072 there and is 9000 here"),
            ({"owner": "vllm", "model": "nemochonk"}, {}, '`server.server` was "sparkplug" there and is "vllm" here'),
        ):
            # Some of them would not fit the earlier report either, and that is said first.
            given = {**usual, **changed}
            if "--compare" not in changed and "--before" not in changed and changed:
                del given["--before"]
            with self.subTest(said), nemo(step_s=0, **server) as running:
                for more in ((), ("--overwrite",)):
                    self.assertEqual(self.go(running, *itertools.chain(*given.items()), "--resume", *more), kit.USAGE)
                    self.assertIn(said, self.err)
                    self.assertIn("Choose another --out-dir, or start over with --overwrite instead", self.err)
                    self.assertEqual((running.seen, self.out), ([], ""), "nothing is asked, and nothing reported")
                    self.assertEqual(self.files(), files, "and nothing is lost")
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, *itertools.chain(*usual.items()), "--resume"), kit.OK, self.err)

    def test_questions_that_have_changed_since(self):
        self.cut()
        path = self.scratch / "out" / "paired.run.json"
        state = read(path.read_bytes())
        path.write_text(json.dumps({**state, "asked": {**state["asked"], "questions": "0" * 16}}), encoding="utf-8")
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.USAGE)
            self.assertEqual(server.seen, [])
        self.assertIn("these were other questions: suites.py has changed since", self.err)

    def test_answers_that_nobody_knows_the_questions_of(self):
        self.cut()
        path = self.scratch / "out" / "paired.run.json"
        state = path.read_bytes()
        lines = (self.scratch / "out" / "paired.jsonl").read_bytes()
        for content, said in (
            (None, "paired.run.json, which says how the answers there were asked for, is missing"),
            (b"", "paired.run.json cannot be read"), (state[:50], "paired.run.json cannot be read"),
            (b"[]", "paired.run.json cannot be read"), (b"{}", "paired.run.json cannot be read"),
            (b'{"asked": 5, "sessions": [], "sent_again": 0, "counted": {}, "gsm8k": []}', "cannot be read"),
        ):
            path.unlink(missing_ok=True)
            if content is not None:
                path.write_bytes(content)
            with self.subTest(content), nemo(step_s=0) as server:
                self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.USAGE)
                self.assertIn(said, self.err)
                self.assertEqual((server.seen, (self.scratch / "out" / "paired.jsonl").read_bytes()), ([], lines))

    def test_nothing_to_go_on_with(self):
        self.assertEqual(self.run_tool(paired, "--resume"), kit.USAGE)
        self.assertIn("--resume goes on with what is in --out-dir: name it", self.err)
        for name, content in (("nowhere", None), ("empty", b""), ("blank", b"\n\n")):
            if content is not None:
                (self.scratch / name).mkdir()
                (self.scratch / name / "paired.jsonl").write_bytes(content)
            with self.subTest(name), nemo(step_s=0) as server:
                self.assertEqual(self.go(server, "--compare", "none", "--resume", folder=name), kit.OK, self.err)
                self.assertIn("no answer is there yet, so the run starts from its beginning", self.err)
                self.assertEqual((len(self.lines(name)), self.results["resumed"]), (12, None))
        # A report whose lines are gone is no run to go on with, and it is not written over.
        (self.scratch / "nowhere" / "paired.jsonl").unlink()
        files = self.files("nowhere")
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "none", "--resume", folder="nowhere"), kit.USAGE)
            self.assertEqual((server.seen, self.files("nowhere")), ([], files))
        self.assertIn("already holds paired.json, paired.md: choose another or pass --overwrite", self.err)
        self.assertNotIn("go on with that run", self.err)

    @unittest.skipIf(paired.fcntl is None, "there are no locks here")
    def test_a_run_that_is_still_writing_is_not_gone_on_with(self):
        self.cut("k0", 3)
        files = self.files()
        with nemo(step_s=0) as server:
            with paired.only_one(self.scratch / "out"):
                for how in ("--resume", "--overwrite"):
                    self.assertEqual(self.go(server, "--compare", "k", how), kit.USAGE)
                    self.assertIn("another run is writing there", self.err)
                self.assertEqual((server.seen, self.files()), ([], files))
            with mock.patch.object(paired.fcntl, "flock", side_effect=OSError(95, "Operation not supported")):
                self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.OK, "not every file system has any")

    @unittest.skipIf(not hasattr(os, "geteuid") or os.geteuid() == 0, "nothing is closed to an administrator")
    def test_a_folder_that_lets_nobody_in(self):
        self.cut("k0", 3)
        folder, files = self.scratch / "out", self.files()
        self.addCleanup(folder.chmod, 0o700)
        for mode, how in ((0o000, ()), (0o000, ("--resume",)), (0o000, ("--overwrite",)), (0o500, ("--resume",)),
                          (0o500, ("--overwrite",))):
            folder.chmod(mode)
            with self.subTest(oct(mode), how=how), nemo(step_s=0) as server:
                self.assertEqual(self.run_tool(paired, "--url", server.url, "--out-dir", folder, *how), kit.USAGE)
                self.assertEqual((self.err, server.seen), (f"error: --out-dir {folder}: Permission denied\n", []))
            folder.chmod(0o700)
            self.assertEqual(self.files(), files)

    def test_starting_over_forgets_what_was_there(self):
        self.cut("k0", 3)
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "k", "--overwrite"), kit.OK, self.err)
            self.assertEqual(len(self.sent(server)), 24)
        self.assertEqual((len(self.lines()), self.results["resumed"]), (24, None))
        self.assertEqual(len(read(self.files()["paired.run.json"])["sessions"]), 1)

    def test_a_disk_that_is_full(self):
        write, count = paired.write_whole, itertools.count(1)

        def full(path, data):
            if next(count) > 3:
                raise OSError(28, "No space left on device")
            write(path, data)

        with nemo(step_s=0) as server, mock.patch.object(paired, "write_whole", full):
            self.assertEqual(self.go(server, "--compare", "k"), kit.RUN_FAILED)
        self.assertRegex(self.err, r"error: .*paired\.run\.json could not be written: No space left on device")
        with nemo(step_s=0) as server:
            left = self.left("served", "k0")
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.OK, self.err)
            self.assertEqual(self.sent(server), left)
        never = mock.patch.object(paired, "write_whole", side_effect=OSError(28, "No space left"))
        with nemo(step_s=0) as server, never:
            self.assertEqual(self.go(server, "--compare", "k", "--resume"), kit.USAGE)
            self.assertIn("No space left", self.err)
            self.assertEqual(self.sent(server), [])

    # GSM8K, which prod-bench asks.

    def test_an_arm_that_prod_bench_is_through_with_is_not_asked_again(self):
        binary, dataset = self.scratch / "prod-bench", self.scratch / "test.jsonl"
        binary.write_text(PROD_BENCH.format(python=sys.executable), encoding="utf-8")
        binary.chmod(0o755)
        dataset.write_text('{"question": "2 + 2?", "gold": "4"}\n' * 20, encoding="utf-8")
        args = ("--compare", "k", "--suites", "json", "--gsm8k", dataset, "--prod-bench", binary, "--gsm8k-items", 20)

        def runs() -> int:
            return len((self.scratch / "asked.jsonl").read_text(encoding="utf-8").splitlines())

        with nemo(step_s=0) as server, cut_off("k0", 2):
            self.assertEqual(self.go(server, *args), 130, self.err)
        self.assertEqual(runs(), 1)
        rows = self.scratch / "out" / "gsm8k-served.jsonl"
        kept = rows.read_text(encoding="utf-8")
        for content, more in ((kept, 0), (kept[:-40], 1), (kept.partition("\n")[2], 1), ("", 1), (None, 1)):
            rows.unlink() if content is None else rows.write_text(content, encoding="utf-8")
            before = runs()
            with self.subTest(content and content[-60:]), nemo(step_s=0) as server, cut_off("k0", 1):
                self.assertEqual(self.go(server, *args, "--resume"), 130, self.err)
                self.assertEqual(runs() - before, more)
                self.assertEqual("served: GSM8K is asked again: prod-bench gsm8k wrote" in self.err, bool(more))
            self.edit(lambda lines: lines[:5])  # Something is left to ask, so the next one is cut off again.
        before = runs()
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, *args, "--resume"), kit.GATE_FAILED, self.err)
        self.assertEqual(runs() - before, 1, "only the arm without drafts")
        self.assertEqual(self.results["compared"]["k"]["suites"]["gsm8k"]["items"], 19)
        dataset.write_text('{"question": "3 + 3?", "gold": "6"}\n' * 20, encoding="utf-8")
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, *args, "--resume"), kit.USAGE)
        self.assertIn("`gsm8k.sha256` was", self.err)


class JournalTest(HarnessTest):
    """The files alone, without a server."""

    def setUp(self):
        super().setUp()
        self.questions, self.arm, self.said = asked("--items", 1), paired.ARMS["served"], []
        quiet = mock.patch.object(kit, "log", self.said.append)
        quiet.start()
        self.addCleanup(quiet.stop)
        self.answers = []
        for item in self.questions.items:
            body = right(item)
            body["choices"][0]["message"]["note"] = "échéance 🚚"
            with mock.patch.object(kit.Client, "post", return_value=kit.Reply(200, {}, json.dumps(body).encode(), 0.1)):
                self.answers.append(paired.ask(TARGET, self.questions, self.arm, item))

    def journal(self) -> paired.Journal:
        report = kit.Report("paired", argparse.Namespace(out_dir=self.scratch, overwrite=True, label=None))
        return paired.Journal(report, self.questions, self.questions.config)

    def test_a_line_that_was_cut_off_at_any_byte(self):
        with self.journal() as journal:
            for answer in self.answers:
                journal.add(self.arm, *answer)
        path = self.scratch / "paired.jsonl"
        whole = path.read_bytes()
        last = whole.split(b"\n")[-2]
        self.assertIn("échéance 🚚".encode(), last)
        head = whole[:-len(last) - 1]
        with mock.patch.object(paired.os, "fsync"):  # A disk that is waited for a thousand times takes its time.
            for cut in range(len(last) + 1):
                path.write_bytes(head + last[:cut])
                self.said.clear()
                journal = self.journal()
                journal.resume()
                whole_line = cut == len(last)
                kept = self.answers[:3 if whole_line else 2]
                self.assertEqual(journal.answered(self.arm), {row["id"]: row for row, _ in kept}, cut)
                self.assertEqual("line 3, the last, was cut off" in self.said[-1], 0 < cut < len(last), self.said)
                with journal:
                    self.assertEqual(path.read_bytes(), whole if whole_line else head)

    def test_a_state_with_anything_wrong_in_it_is_refused_or_does_no_harm(self):
        counts = {"wall_s": 1.0, "steps": 10.0, "drafted": 30, "mean_batch": 2.0, "acceptance": 0.5, "cancelled": 1,
                  "modes": ["speculative"]}
        with self.journal() as journal:
            for answer in self.answers:
                journal.add(self.arm, *answer)
            journal.has_gsm8k(self.arm)
            journal.count(self.arm, counts)
        lines, path = (self.scratch / "paired.jsonl").read_bytes(), self.scratch / "paired.run.json"
        state, seen = read(path.read_bytes()), {"refused": 0, "used": 0}
        with mock.patch.object(paired.os, "fsync"):
            for damage in damaged(state):
                path.write_text(json.dumps(state), encoding="utf-8")
                journal = self.journal()
                with self.subTest(damage):
                    try:
                        journal.resume()
                    except kit.UsageError:
                        seen["refused"] += 1
                        continue
                    seen["used"] += 1
                    with journal:
                        journal.has_gsm8k(self.arm)
                        facts = {**NOTHING, **journal.count(self.arm, counts)}
                    self.assertGreaterEqual(facts["steps"], counts["steps"], "what this session counted is in it")
                    for axis in paired.AXES:
                        paired.lacking(axis, facts)
                        paired.spoiled(axis, facts)
                    said = f"{paired.arm_row('served', {'rows': [], 'facts': facts})}"
                    self.assertNotRegex(said + paired.about_sessions(journal.history()), r"\b(nan|inf)\b")
                    self.assertEqual(len(journal.answered(self.arm)), 3)
                    read(path.read_bytes())
                self.assertEqual((self.scratch / "paired.jsonl").read_bytes(), lines)
        self.assertTrue(all(count > 50 for count in seen.values()), seen)

    def test_an_answer_is_judged_again_by_the_rules_of_today(self):
        with self.journal() as journal:
            for answer in self.answers:
                journal.add(self.arm, *answer)
        journal = self.journal()
        with mock.patch.object(suites, "judge", return_value=suites.Verdict("no call", "said nothing")):
            journal.resume()
        self.assertEqual({row["reason"] for row in journal.answered(self.arm).values()}, {"no call"})

    def test_a_file_is_the_old_one_or_the_new_one(self):
        path = self.scratch / "file"
        paired.write_whole(path, b"old")
        with mock.patch.object(paired.os, "replace", side_effect=OSError(5, "Input/output error")):
            self.assertRaises(OSError, paired.write_whole, path, b"new")
        self.assertEqual(path.read_bytes(), b"old")
        paired.write_whole(path, b"new")
        self.assertEqual(path.read_bytes(), b"new")

    def test_where_two_runs_differ(self):
        self.assertEqual(paired.changes({"a": 1, "b": {"c": [1]}}, {"b": {"c": [1]}, "a": 1.0}), [])
        self.assertEqual(paired.changes({"a": None}, {}), [])
        self.assertEqual(paired.changes({"a": 1, "b": {"c": 1}}, {"b": {"c": 2, "d": "x"}}), [
            "`a` was 1 there and is null here", "`b.c` was 1 there and is 2 here",
            '`b.d` was null there and is "x" here',
        ])


# --- Numbers ------------------------------------------------------------------------------------

class CacheEvidenceTest(HarnessTest):
    """The real paired run and journal, with replies supplied in memory."""

    def run_case(self, served, *, cold=None, folder="out", resume=False, wrong=0, gsm=False):
        path = self.scratch / folder
        args = ["--profile", "nemochonk-nano", "--compare", "cache", "--suites", "json", "--items", str(len(served)),
                "--document-tokens", str(TOKENS), "--out-dir", str(path)]
        if resume:
            args.append("--resume")
        if gsm:
            args.extend(("--gsm8k", "unused.jsonl"))
        questions = asked("--suites", "json", "--items", len(served))
        by_messages = {json.dumps(item.messages): (i, item) for i, item in enumerate(questions.items)}
        self.sent = []

        def post(_path, body):
            index, item = by_messages[json.dumps(body["messages"])]
            bypass = body.get("x_cache") == "bypass"
            self.sent.append((bypass, item.id, body["max_tokens"] == 1))
            pairs = cold if bypass else served
            prompt, cached = pairs[index] if pairs is not None else (100, 0)
            answer = right(item)
            answer["usage"] = {"prompt_tokens": prompt, "prompt_tokens_details": {"cached_tokens": cached},
                               "completion_tokens": 9}
            if not bypass and index < wrong:
                answer["choices"][0]["message"]["content"] = "wrong"
            return kit.Reply(200, {}, json.dumps(answer).encode(), 0.1), 0

        gsm8k = mock.Mock(config={})
        gsm8k.run.return_value = [{"id": "gsm8k-000", "right": True, "text": "4", "prompt_tokens": 10_000,
                                   "cached_tokens": 0, "completion_tokens": 2}]
        with (mock.patch.object(paired, "reached", return_value=TARGET),
              mock.patch.object(paired, "check_server", return_value=None),
              mock.patch.object(TARGET, "metrics", return_value=None),
              mock.patch.object(TARGET.client, "post_patiently", side_effect=post),
              mock.patch.object(paired, "Gsm8k", return_value=gsm8k),
              mock.patch.object(paired.os, "fsync")):
            self.run_tool(paired, *args)
        result = self.report("paired", folder)
        self.gates = {gate["id"]: gate for gate in result["gates"]}
        return result["results"]

    def test_masking_a_low_hit_prompt_cannot_admit_cold(self):
        for last, reason in (((100, 0), "only 48 %"), ((None, None), "1 of 2 successful suite replies"),
                             ((100, None), "1 of 2 successful suite replies"), ((None, 0), "1 of 2 successful suite replies")):
            with self.subTest(last=last):
                result = self.run_case([(100, 95), last], folder=f"served-{last}")
                self.assertNotIn("cold", result["arms"])
                self.assertFalse(any(bypass for bypass, _, _ in self.sent))
                self.assertIn(reason, result["unasked"]["cache"])
                served = result["arms"]["served"]
                self.assertTrue(all(row["right"] for row in served["rows"]))
                evidence = served["facts"]["cache_evidence"]
                self.assertEqual((evidence["cached_tokens"], evidence["prompt_tokens"]),
                                 (95, 200 if last == (100, 0) else 100))

    def test_ninety_percent_is_enough_and_eighty_nine_is_not(self):
        for cached in (90, 89):
            with self.subTest(cached=cached):
                result = self.run_case([(100, cached)], folder=f"threshold-{cached}")
                self.assertEqual(any(bypass for bypass, _, _ in self.sent), cached == 90)
                self.assertEqual("cold" in result["arms"], cached == 90)
                if cached == 90:
                    self.assertEqual(self.gates["same-text@cache"]["verdict"], kit.PASS)
                else:
                    self.assertIn("only 89 %", result["unasked"]["cache"])

    def test_bypass_must_be_explicit_and_contamination_survives_missing_counts(self):
        for pairs, expected, reason in (
            ([(100, None)], kit.UNJUDGED, "1 missing, 0 invalid"), ([(None, 0)], kit.UNJUDGED, "1 missing, 0 invalid"),
            ([(100, 101)], kit.UNJUDGED, "0 missing, 1 invalid"), ([(100, 0)], kit.PASS, ""),
            ([(100, 1)], kit.UNJUDGED, "1 tokens came from the cache"),
            ([(100, 1), (100, None)], kit.UNJUDGED, "1 tokens came from the cache although it was to be passed by; cache usage could be verified for 1 of 2"),
            ([(None, 1)], kit.UNJUDGED, "1 cached tokens reported without a valid usage pair"),
            ([(100, 101)], kit.UNJUDGED, "101 cached tokens reported without a valid usage pair"),
        ):
            with self.subTest(pairs=pairs):
                result = self.run_case([(100, 95)] * len(pairs), cold=pairs, folder=f"cold-{pairs}")
                gate = self.gates["same-text@cache"]
                self.assertEqual(gate["verdict"], expected)
                self.assertIn(reason, gate["reason"] or "")
                self.assertEqual(result["compared"]["cache"]["all"]["texts"], len(pairs))
                self.assertEqual(self.gates["requests"]["verdict"], kit.PASS)

    def test_impossible_pairs_keep_the_score_and_malformed_replies_keep_the_error(self):
        result = self.run_case([(100, 99), (100, 101), (0, 0), (100, True), (100, -1), (100, "0")])
        self.assertNotIn("cold", result["arms"])
        served = result["arms"]["served"]
        self.assertEqual([row["right"] for row in served["rows"]], [True] * 3 + [False] * 3)
        self.assertEqual(self.gates["requests"]["verdict"], kit.FAIL)
        self.assertEqual((served["facts"]["failed"], served["facts"]["malformed"]), (3, 3))
        self.assertEqual(served["facts"]["cache_evidence"], dict(eligible=3, valid=1, missing=0, invalid=2,
                                                               prompt_tokens=100, cached_tokens=99, unverified_cached_tokens=101))

    def test_resume_reuses_successes_with_unknown_cache_evidence_on_either_arm(self):
        cases = (([(100, 95), (None, None)], None), ([(100, 95)], [(100, None)]))
        for served, cold in cases:
            with self.subTest(cold=cold):
                folder = "resume-cold" if cold else "resume-served"
                fresh = self.run_case(served, cold=cold, folder=folder)
                fresh_gates = self.gates
                if cold:
                    self.assertEqual(fresh_gates["same-text@cache"]["verdict"], kit.UNJUDGED)
                else:
                    self.assertNotIn("cold", fresh["arms"])
                path = self.scratch / folder / "paired.jsonl"
                lines = [read(line) for line in path.read_bytes().splitlines()]
                for line in lines:
                    for field in ("cached_tokens", "prompt_tokens"):
                        if line.get(field) is None:
                            line.pop(field, None)
                path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
                resumed = self.run_case(served, cold=cold, folder=folder, resume=True)
                self.assertEqual(self.sent, [])
                self.assertEqual((resumed["unasked"], resumed["compared"], self.gates),
                                 (fresh["unasked"], fresh["compared"], fresh_gates))
                for arm, initial in fresh["arms"].items():
                    self.assertEqual(resumed["arms"][arm]["rows"], initial["rows"])
                    self.assertEqual(resumed["arms"][arm]["facts"]["cache_evidence"], initial["facts"]["cache_evidence"])

    def test_resumed_and_new_rows_share_the_same_denominator(self):
        served = [(100, 95), (100, 0)]
        fresh = self.run_case(served)
        path = self.scratch / "out" / "paired.jsonl"
        first = path.read_bytes().splitlines(keepends=True)[0]
        kept = read(first)["id"]
        path.write_bytes(first)
        resumed = self.run_case(served, resume=True)
        self.assertEqual(len(self.sent), 2)
        self.assertTrue(all(not bypass and item != kept for bypass, item, _ in self.sent))
        self.assertEqual(resumed["unasked"], fresh["unasked"])
        self.assertEqual(resumed["arms"]["served"]["facts"]["cache_evidence"],
                         fresh["arms"]["served"]["facts"]["cache_evidence"])

    def test_gsm8k_is_excluded_and_significant_paired_loss_keeps_precedence(self):
        result = self.run_case([(100, 95)] * 8, cold=[(100, None)] * 8, wrong=6, gsm=True)
        self.assertEqual(result["arms"]["served"]["facts"]["cache_evidence"], dict(eligible=8, valid=8, missing=0, invalid=0,
                                                                                prompt_tokens=800, cached_tokens=760, unverified_cached_tokens=0))
        self.assertEqual([*result["compared"]["cache"]["suites"]], ["json"])
        self.assertEqual(len(result["compared"]["cache"]["all"]["lost"]), 6)
        self.assertEqual(self.gates["answers@cache"]["verdict"], kit.FAIL)
        self.assertEqual(self.gates["same-text@cache"]["verdict"], kit.UNJUDGED)


NOTHING = {
    "streams": 8, "requests": 0, "failed": 0, "malformed": 0, "prompt_tokens": 0, "cached_tokens": 0,
    "completion_tokens": 0, "refusals": 0, "wall_s": 0.0, "drafted": 0,
}
"""The facts of an arm that was asked nothing."""


def verdicts(*right: bool | None, suite: str = "tools") -> list[dict]:
    """The rows of a suite. ``None`` is a request that failed."""
    return [
        {"id": f"{suite}-{index:03}", "right": bool(one), "error": "HTTP 500"} if one is None else
        {"id": f"{suite}-{index:03}", "right": one, "reason": None if one else "no call", "detail": "", "text": "t"}
        for index, one in enumerate(right)
    ]


class NumbersTest(unittest.TestCase):
    def judged(self, plain: list[dict], changed: list[dict], axis: str = "k") -> tuple[dict[str, kit.Gate], str]:
        """The gates and the page of a run with two arms."""
        axis = paired.AXES[axis]
        arms = {}
        for name, rows in ((axis.changed, changed), (axis.plain, plain)):
            failed = sum("error" in row for row in rows)
            arms[name] = {"rows": rows, "facts": {**NOTHING, "requests": len(rows), "failed": failed}}
        with contextlib.redirect_stderr(io.StringIO()):
            compared = {axis.name: paired.compare(axis, arms[axis.plain], arms[axis.changed])}
        gates = paired.judge_all(TARGET, arms, compared, {}, 5.0, None)
        first = paired.answer(compared, gates, True, None)
        page = paired.render(first, {"server": "sparkplug"}, arms, compared, {}, None)
        json.dumps(paired.clean(compared), allow_nan=False)
        self.assertNotRegex(page + repr(gates), r"\b(nan|inf)\b")
        return {gate.id: gate for gate in gates}, page

    def test_a_comparison_without_a_pair_says_nothing(self):
        good, gone = verdicts(*[True] * 30), verdicts(*[None] * 30)
        for name, plain, changed in (
            ("nothing at all", [], []), ("one arm is empty", good, []), ("the other is", [], good),
            ("nothing answered the plain way", gone, good), ("nothing answered at all", gone, gone),
            ("no suite in common", good, verdicts(*[True] * 30, suite="json")),
        ):
            with self.subTest(name):
                gates, page = self.judged(plain, changed)
                self.assertEqual({gates[f"{what}@k"].verdict for what in ("answers", "same-text")}, {kit.UNJUDGED})
                self.assertIn("none was answered both ways", gates["answers@k"].reason)
                self.assertIn("0 questions, lost 0, gained 0, p = 1.0000", gates["answers@k"].value)
                self.assertIn("| 0 of 0 |", page)
        gates, _ = self.judged(good, gone)
        self.assertEqual((gates["answers@k"].verdict, gates["same-text@k"].verdict), (kit.FAIL, kit.UNJUDGED),
                         "users got no answer at all, and there is no text to compare")
        gates, _ = self.judged([], [])
        self.assertEqual((gates["requests"].verdict, gates["requests"].reason), (kit.UNJUDGED, "nothing was asked"))

    def test_ties_and_small_numbers(self):
        for right_too in (True, False):
            for count in (1, 2, 5, 6, 200):
                rows = verdicts(*[right_too] * count)
                found = paired.pair(rows, rows, 0.05)
                self.assertEqual((found["p"], found["worse"], found["better"], found["lost"]), (1.0, False, False, []))
                self.assertEqual(found["visible_loss"] is None, count < 6, "five questions cannot show a thing")
                gates, _ = self.judged(rows, rows)
                self.assertEqual(gates["answers@k"].verdict, kit.PASS if right_too and count == 200 else kit.UNJUDGED)
                self.assertEqual(gates["same-text@k"].value, f"{count} of {count} texts are the same")
        # Everything changes sides, as often one way as the other: there is no room left for a loss.
        found = paired.pair(verdicts(*[True, False] * 100), verdicts(*[False, True] * 100), 0.05)
        self.assertEqual((found["p"], found["worse"], found["visible_loss"]), (1.0, False, None))

    def test_every_run_of_up_to_three_questions(self):
        kinds = (True, False, None)
        for count in range(4):
            for pairs in itertools.product(itertools.product(kinds, repeat=2), repeat=count):
                plain, changed = (verdicts(*(one[side] for one in pairs)) for side in (0, 1))
                found = paired.pair(plain, changed, 0.05)
                answered = [one for one in pairs if one[0] is not None]
                self.assertEqual((found["items"], found["texts"]),
                                 (len(answered), sum(one[1] is not None for one in answered)))
                self.assertEqual(len(found["lost"]), sum(bool(a) and not b for a, b in answered))
                self.assertEqual(len(found["gained"]), sum(not a and bool(b) for a, b in answered))
                self.assertTrue(0 < found["p"] <= 1 and not found["worse"] and not found["better"], found)
                self.assertIsNone(found["visible_loss"])
                gates, _ = self.judged(plain, changed)
                self.assertEqual(gates["answers@k"].verdict, kit.UNJUDGED)
                other = paired.pair(changed, plain, 0.05)
                if not any(None in one for one in pairs):
                    self.assertEqual((other["lost"], other["gained"], other["p"]),
                                     (found["gained"], found["lost"], found["p"]))

    def test_thousands_of_questions(self):
        found = paired.pair(verdicts(*[True] * 5000), verdicts(*[False] * 3000, *[True] * 2000), 0.05)
        self.assertEqual((found["p"], found["worse"]), (0.0, True), "smaller than a float can be")
        self.assertEqual(paired.p_of(found), "p < 0.0001")

    def test_what_json_has(self):
        value = {"a": NAN, "b": [INF, -INF, 1.5, 0, True, None, 10**30], "c": ({"d": NAN},), "\ud800": "x\udfff🚚"}
        self.assertEqual(paired.clean(value), {
            "a": None, "b": [None, None, 1.5, 0, True, None, 10**30], "c": [{"d": None}], "\\ud800": "x\\udfff🚚",
        })
        self.assertIs(paired.clean(True), True)
        self.assertEqual(paired.clean(nested(paired.DEEPEST)), nested(paired.DEEPEST))
        self.assertRaises(RecursionError, paired.clean, nested(paired.DEEPEST + 1))

    def test_counters_that_cannot_be(self):
        steps, lanes = "sparkplug_batch_size_count", "sparkplug_batch_size_sum"
        drafted, accepted = "sparkplug_mtp_drafted_total", "sparkplug_mtp_accepted_total"

        def counted(before: dict, after: dict) -> dict:
            return paired.counted(*(kit.Metrics("".join(f"{name} {value}\n" for name, value in page.items()))
                                    for page in (before, after)))

        sound = {steps: 10, lanes: 40, drafted: 20, accepted: 15}
        self.assertEqual(counted({}, sound), {"mean_batch": 4.0, "steps": 10.0, "drafted": 20, "acceptance": 0.75})
        self.assertEqual(counted(sound, sound), {"drafted": 0}, "no step, so nothing to divide by")
        self.assertEqual((counted({}, {}), paired.counted(None, None)), ({}, {}))
        self.assertEqual(paired.counted(kit.Metrics(""), None), {})
        later = {steps: 20, lanes: 80, drafted: 40, accepted: 30}
        for name in (steps, lanes, drafted):
            for value in ("NaN", "+Inf", "-Inf"):
                self.assertEqual(counted(sound, {**later, name: value}), {}, (name, value))
                self.assertEqual(counted({**sound, name: value}, later), {}, (name, value))
        self.assertEqual(counted({}, {steps: 10}), {}, "a count without its sum")
        restarted = counted({**sound, steps: 500, lanes: 900, drafted: 700}, sound)
        self.assertEqual(restarted, {}, "less than before: the server was started again in between")
        # It counts all from zero then, also what has more than before by now.
        slow, fast = (f'sparkplug_requests_by_mode_total{{mode="{mode}"}}' for mode in ("lossless_k0", "speculative"))
        self.assertEqual(counted({**sound, slow: 5, fast: 5}, {**later, slow: 5, fast: 9})["modes"], ["speculative"])
        for before, after in (
            (sound, {**later, accepted: 14}), (sound, {name: later[name] for name in (steps, lanes, drafted)}),
            ({**sound, slow: 5, fast: 5}, {**later, slow: 4, fast: 9}), ({**sound, slow: 5}, {**later, fast: 9}),
        ):
            self.assertEqual(counted(before, after), {}, (before, after))

    def test_the_counters_of_several_sessions(self):
        one = {"wall_s": 1.0, "steps": 10.0, "drafted": 30, "mean_batch": 2.0, "acceptance": 0.5,
               "modes": ["speculative"]}
        two = {"wall_s": 2.0, "steps": 30.0, "drafted": 10, "mean_batch": 6.0, "acceptance": 0.9, "modes": ["lossy"],
               "cancelled": 1}
        self.assertEqual(paired.together([one, two]), {
            "wall_s": 3.0, "steps": 40.0, "drafted": 40, "cancelled": 1, "mean_batch": 5.0, "acceptance": 0.6,
            "modes": ["lossy", "speculative"],
        })
        self.assertEqual(paired.together([]), {})
        self.assertEqual(paired.together([{}, one]), one)
        silent = {"wall_s": 1.0}
        self.assertEqual(paired.together([one, silent]), {**one, "wall_s": 2.0}, "the server says nothing any more")
        nothing = {"wall_s": 1.0, "drafted": 0}
        self.assertEqual(paired.together([nothing, nothing]), {"wall_s": 2.0, "drafted": 0})
        self.assertEqual(paired.together([{"new": 1}, {"new": 2}, nothing]), {**nothing, "new": 2}, "not known here")
        lost = {"wall_s": 1.0, "uncounted": True}
        for parts in ([one, lost], [lost, one], [lost, {"wall_s": 1.0, "drafted": 0}]):
            self.assertEqual(paired.together(parts), {"wall_s": 2.0, "uncounted": True})

    def test_the_share_of_nothing(self):
        self.assertEqual(paired.cached_share(NOTHING), 0.0)
        for check in (paired.lacking, paired.spoiled):
            self.assertEqual(check("cache", NOTHING), "no cache usage evidence for the suite replies")


class EndTest(ShortRunTest):
    """How a run ends: what it says, and with which exit code."""

    def failing(self, *arms: str, status: int = 500):
        """A server on which every request of some arms fails."""

        def twist(body, whole):
            if arm_of(body) in arms:
                raise ApiError(status, "engine_failed", "the engine has failed")
            return whole

        return twisted(twist)

    def test_one_way_of_asking_fails_altogether(self):
        with self.failing("k0") as server:
            self.assertEqual(self.go(server, "--compare", "k"), kit.GATE_FAILED, self.err)
        self.assertEqual(self.verdicts, {
            "answers@k": kit.UNJUDGED, "same-text@k": kit.UNJUDGED, "requests": kit.FAIL,
        })
        self.assertEqual(self.gates["requests"]["value"], "12 of 48 failed")
        self.assertIn("in k0; the first was tools-000: HTTP 500 engine_failed", self.gates["requests"]["reason"])
        self.assertIn("| the request failed | – | 12 |", self.out)
        with self.failing("served") as server:
            self.assertEqual(self.go(server, "--compare", "k", "--overwrite"), kit.GATE_FAILED, self.err)
        self.assertEqual(self.verdicts["answers@k"], kit.FAIL)
        self.assertIn("**Answers are lost** with drafts.", self.out)

    def test_everything_fails(self):
        with self.failing("served", "k0", "cold", "held") as server:
            self.assertEqual(self.go(server, "--compare", "k,constraint,cache"), kit.RUN_FAILED)
            self.assertIn("HTTP 500 engine_failed: the engine has failed", self.err, "the probe finds it out")
            self.assertEqual(self.out, "")
            self.assertEqual(self.go(server, "--compare", "k,cache"), kit.GATE_FAILED, self.err)
        self.assertEqual(self.verdicts, {
            "answers@k": kit.UNJUDGED, "same-text@k": kit.UNJUDGED, "answers@cache": kit.UNJUDGED, "requests": kit.FAIL,
        })
        self.assertEqual(len(self.lines()), 24)
        self.assertIn("| served | as users get it | 8 | 24 | 12 | 0 | 0 of 12 | 0 | unknown | 0 |", self.out)

    def test_nothing_to_ask(self):
        for args in (("--suites", ""), ("--suites", " , "), ("--items", 0), ("--items", -1), ("--gsm8k-items", 0)):
            self.assertEqual(self.go("http://127.0.0.1:9", *args), kit.USAGE)
        with nemo(step_s=0) as server, mock.patch.object(suites, "build", return_value=[]):
            self.assertEqual(self.go(server, "--compare", "k,streams"), kit.OK, self.err)
            self.assertEqual(server.seen, [])
            self.assertEqual(set(self.verdicts.values()), {kit.UNJUDGED})
            self.assertEqual(self.gates["requests"]["reason"], "nothing was asked")
            self.assertEqual(self.go(server, "--compare", "k,streams", "--resume", "--gate"), kit.NOT_JUDGED, self.err)

    def test_the_exit_codes(self):
        with nemo(step_s=0) as server:
            for args, code in (
                (("--compare", "k", "--gate"), kit.OK), (("--compare", "k", "--gate", "--must-see", 5), kit.NOT_JUDGED),
                (("--compare", "k", "--must-see", 5), kit.OK), (("--compare", "none", "--gate"), kit.OK),
                (("--effort", "none"), kit.USAGE), (("--before", self.scratch / "nowhere"), kit.USAGE),
            ):
                with self.subTest(args):
                    self.assertEqual(self.go(server, *args, "--overwrite"), code, self.err)
            with cut_off("served", 3):
                self.assertEqual((self.go(server, "--compare", "k", folder="cut"), self.out), (130, ""))
        self.assertEqual(self.go(server, "--compare", "k", folder="gone"), kit.RUN_FAILED)
        with twisted(lambda _, whole: calling(None) if name_of(_) == "json-000" else whole) as server:
            self.assertEqual(self.go(server, "--compare", "none", folder="malformed"), kit.GATE_FAILED)

    def test_options_that_make_no_sense(self):
        for args, said in (
            (("--must-see", "nan"), "'nan' is not a number of points"),
            (("--must-see", "inf"), "'inf' is not a number of points"),
            (("--must-see", "-1"), "'-1' is not a number of points"),
            (("--must-see", "x"), "'x' is not a number of points"),
            (("--must-see", "0"), "'0' is not a number of points above 0"),
            (("--must-see", "101"), "'101' is not a number of points above 0 and up to 100"),
            (("--request-timeout", "nan"), "--request-timeout: nan is not between 0 and 1,000,000 seconds"),
            (("--request-timeout", "0"), "--request-timeout: 0 is not between"),
            (("--request-timeout", "-5"), "--request-timeout: -5 is not between"),
            (("--request-timeout", "inf"), "--request-timeout: inf is not between"),
            (("--request-timeout", "4294967.35"), "--request-timeout: 4.29497e+06 is not between"),
            (("--plan", "--extra-body", '{"x": NaN}'), "argument --extra-body: not JSON: NaN is not JSON"),
            (("--plan", "--extra-body", '{"x": [Infinity]}'), "argument --extra-body: not JSON: Infinity is not JSON"),
            (("--plan", "--extra-body", '{"x": "\\ud800"}'), "argument --extra-body: not JSON: "),
            (("--plan", "--extra-body", json.dumps({"x": nested(200)})),
             "--extra-body or the sampling has a value that no request can carry"),
        ):
            with self.subTest(args):
                self.assertEqual(self.run_tool(paired, *args), kit.USAGE)
                self.assertIn(said, self.err)
        for value in (0.001, 100):
            self.assertEqual(paired.arguments(["--must-see", f"{value}"]).must_see, value)

    def test_a_label_that_is_no_text(self):
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "none", "--label", "caf\udce9"), kit.OK, self.err)
        self.assertEqual(self.whole["label"], "caf\\udce9")


class DamagedBeforeTest(ShortRunTest):
    """An earlier report that lacks something is refused before the first question, and not after the last."""

    def setUp(self):
        super().setUp()
        with nemo(step_s=0) as server:
            self.assertEqual(self.go(server, "--compare", "none", folder="old"), kit.OK, self.err)
        self.old = self.whole

    def test_what_a_report_has_to_have(self):
        def rows(change):
            def one(report):
                change(report["results"]["arms"]["served"]["rows"][3])
            return one

        with nemo(step_s=0) as server:
            for name, change in (
                ("no text", rows(lambda row: row.pop("text"))), ("no verdict", rows(lambda row: row.pop("right"))),
                ("a verdict that is none", rows(lambda row: row.update(right="yes"))),
                ("no digest", rows(lambda row: row.pop("digest"))), ("no name", rows(lambda row: row.pop("id"))),
                ("a name that is none", rows(lambda row: row.update(id=5))),
                ("no row", lambda report: report["results"]["arms"]["served"]["rows"].append(None)),
                ("no rows", lambda report: report["results"]["arms"]["served"].update(rows=5)),
                ("no facts", lambda report: report["results"]["arms"]["served"].pop("facts")),
                ("no date", lambda report: report.update(started_unix=None)),
                ("a date that no calendar has", lambda report: report.update(started_unix=10**30)),
                ("no target", lambda report: report.update(target=[])),
                ("a build that is none", lambda report: report["target"].update(build_info="b1")),
                ("no budgets", lambda report: report["config"].update(max_tokens=[1024])),
                ("no fingerprint of GSM8K", lambda report: report["config"].update(gsm8k={"items": 5})),
                ("no end", lambda report: report.update(more=nested(300))),
            ):
                report = copy.deepcopy(self.old)
                change(report)
                (self.scratch / "damaged.json").write_text(json.dumps(report), encoding="utf-8")
                with self.subTest(name):
                    args = ("--compare", "none", "--before", self.scratch / "damaged.json", "--overwrite")
                    self.assertEqual(self.go(server, *args), kit.USAGE)
                    self.assertIn("not a report of paired_eval.py with its first arm finished", self.err)
                    self.assertEqual(server.seen, [])

    def test_a_report_with_anything_wrong_in_it_is_refused_or_does_no_harm(self):
        with nemo(step_s=0) as server:
            code = self.go(server, "--compare", "none", "--items", 1, folder="small")
        self.assertEqual(code, kit.OK, self.err)
        arms, questions, path = self.results["arms"], asked("--items", 1), self.scratch / "damaged.json"
        report = copy.deepcopy({name: self.whole[name] for name in ("label", "started_unix", "target", "config")})
        report["results"] = {"arms": copy.deepcopy(arms)}
        seen = {"refused": 0, "used": 0}
        with mock.patch.object(kit, "log"):
            for damage in damaged(report):
                path.write_text(json.dumps(report), encoding="utf-8")
                with self.subTest(damage):
                    try:
                        before = paired.load_before(str(path), questions, None, False)
                    except kit.UsageError:
                        seen["refused"] += 1
                        continue
                    seen["used"] += 1
                    compared = {"before": paired.compare(paired.AXES["before"], before, arms["served"])}
                    gates = paired.judge_all(TARGET, arms, compared, {}, 5.0, None)
                    first = paired.answer(compared, gates, True, None)
                    page = paired.render(first, self.whole["target"], arms, compared, {}, before)
                    self.assertNotRegex(page + repr(gates), r"\b(nan|inf)\b")
                    read(json.dumps(paired.clean(before["about"])))
        self.assertTrue(all(count > 50 for count in seen.values()), seen)

    def test_a_report_with_numbers_that_are_none(self):
        """Without its tokens a text is right all the same, and nobody knows whether calls were cut off."""
        for spoilt, code, items in ((EACH, kit.OK, 11), (0, kit.NOT_JUDGED, 10)):
            report = copy.deepcopy(self.old)
            served = report["results"]["arms"]["served"]
            served["rows"][spoilt]["prompt_tokens"] = served["facts"]["prompt_tokens"] = NAN
            report["target"]["max_model_len"], report["label"] = INF, "\ud800"
            failed = {name: served["rows"][1][name] for name in ("id", "digest", "kind")}
            served["rows"][1] = {**failed, "right": False, "error": "gone"}
            (self.scratch / "old" / "paired.json").write_text(json.dumps(report), encoding="utf-8")
            with self.subTest(IDS[spoilt]), nemo(step_s=0) as server:
                found = self.go(server, "--compare", "none", "--before", self.scratch / "old", "--gate", "--overwrite")
                self.assertEqual(found, code, self.err)
                whole = self.results["compared"]["before"]["all"]
                self.assertEqual((whole["items"], whole["undecided"]), (items, [] if spoilt else IDS[:1]))
                self.assertIsNone(self.results["before"]["target"]["max_model_len"])

    def test_what_was_cut_off_before_was_not_right_then(self):
        """In a report from when that did not matter. Now every reply is whole, and none is lost for it."""
        report = copy.deepcopy(self.old)
        rows, limit = report["results"]["arms"]["served"]["rows"], report["target"]["max_model_len"]
        rows[EACH].update(finish_reason="length", completion_tokens=1024)
        rows[0].update(prompt_tokens=limit - rows[0]["completion_tokens"])
        (self.scratch / "old" / "paired.json").write_text(json.dumps(report), encoding="utf-8")
        with nemo(step_s=0) as server:
            code = self.go(server, "--compare", "none", "--before", self.scratch / "old", "--gate")
        self.assertEqual(code, kit.NOT_JUDGED, self.err)
        whole = self.results["compared"]["before"]["all"]
        self.assertEqual((whole["lost"], whole["gained"], whole["undecided"]), ([], [IDS[EACH]], IDS[:1]))
        self.assertNotIn("whole-replies", self.gates, "that is about the replies of now")


if __name__ == "__main__":
    unittest.main()
