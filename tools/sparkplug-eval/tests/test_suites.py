"""Tests of the suites: the questions are fixed and can be answered, a right answer passes in every form that is right,
and each way of being wrong is caught under its own name."""

from __future__ import annotations

import json
import re
import time
import unittest

from support import HarnessTest  # noqa: I001 - it makes the tools importable, so it comes first

import evalkit as kit
import suites

ALL = {name: suites.build(name) for name in suites.SUITES}
PINNED = {"tools": "2e6bd4352805feb8", "json": "a9cd1633ccbbde1c", "quote": "997ac7b94309359f"}


def message_of(solution: dict) -> dict:
    """An answer as the message of a chat completion."""
    calls = [{"id": f"call_{i}", "type": "function", "function": call} for i, call in enumerate(solution["calls"])]
    return {"role": "assistant", "content": solution["content"], **({"tool_calls": calls} if calls else {})}


def calling(*calls: tuple[str, object], content: str | None = None) -> dict:
    """A message with calls. Arguments that are not a string yet are written as JSON."""
    made = [{"name": name, "arguments": given if isinstance(given, str) else json.dumps(given)}
            for name, given in calls]
    return message_of({"content": content, "calls": made})


def saying(content) -> dict:
    return {"role": "assistant", "content": content if isinstance(content, (str, type(None))) else json.dumps(content)}


def leaves(value, schema: dict, path: str = ""):
    """Every single value in a value, with the schema of its place."""
    if isinstance(value, dict):
        for name, inner in value.items():
            yield from leaves(inner, schema["properties"][name], f"{path}.{name}")
    elif isinstance(value, list):
        for inner in value:
            yield from leaves(inner, schema["items"], path)
    else:
        yield path, value, schema


def spellings(value) -> list[str]:
    """The ways in which a question may write a value."""
    if isinstance(value, str):
        date, _, time = value.partition("T")
        if found := re.fullmatch(r"(\d{4})-(\d\d)-(\d\d)", date):
            year, month, day = found[1], suites.MONTHS[int(found[2]) - 1], int(found[3])
            return [f"{day} {month} {year}", f"{month} {day}, {year}"]
        if re.fullmatch(r"\d\d:\d\d", value):
            hour = int(value[:2])
            return [value, f"{(hour - 1) % 12 + 1}{value[2:]} {'am' if hour < 12 else 'pm'}"]
        return [value]
    words = {1: "One", 2: "Two", 3: "Three", **suites.LONGER}
    minus = [f"minus {-value:g}"] if value < 0 else []
    return [f"{value:g}", f"{value:,}", f"{value:,.2f}", *minus, words.get(value, f"{value}")]


class QuestionsTest(unittest.TestCase):
    def test_each_suite_asks_more_than_200_different_questions(self):
        for name, items in ALL.items():
            self.assertGreaterEqual(len(items), 200)
            self.assertEqual(len({item.messages[-1]["content"] for item in items}), len(items), name)
            self.assertEqual([item.id for item in items], [f"{name}-{i:03}" for i in range(len(items))])
        for name, kinds in (("tools", suites.TOOL_KINDS), ("json", tuple(suites.RECORDS))):
            found = [item.kind for item in ALL[name]]
            self.assertEqual({kind: found.count(kind) for kind in kinds}, dict.fromkeys(kinds, 240 // len(kinds)))

    def test_no_question_is_asked_twice_whatever_the_seed(self):
        for seed in range(2, 30):
            items = suites.build("tools", seed)
            self.assertEqual(len({item.messages[-1]["content"] for item in items}), len(items), seed)

    def test_the_questions_never_change_by_accident(self):
        # A report can only be compared with one that asked the same. Change these when the questions are meant to.
        self.assertEqual({name: suites.fingerprint(items) for name, items in ALL.items()}, PINNED)

    def test_a_short_run_asks_the_first_questions_of_a_long_one(self):
        for name, items in ALL.items():
            self.assertEqual(suites.build(name, count=50), items[:50])
            others = suites.build(name, seed=2)
            self.assertLess(len({item.digest for item in items} & {item.digest for item in others}), 5, name)

    def test_a_question_says_all_that_its_answer_needs(self):
        currencies = {"base", "target"}  # They are named in words and asked for as codes.
        for item in ALL["tools"]:
            asked = item.messages[-1]["content"]
            parameters = {tool["name"]: tool["parameters"] for tool in item.tools}
            for call in item.expected:
                for path, value, schema in leaves(call["arguments"], parameters[call["name"]]):
                    self.check_said(item, asked, path, value, schema, path[1:] in currencies)
        for item in ALL["json"]:
            asked = item.messages[-1]["content"].partition("The note:\n")[2]
            for path, value, schema in leaves(item.expected, item.schema):
                self.check_said(item, asked, path, value, schema, False)

    def check_said(self, item, asked: str, path: str, value, schema: dict, coded: bool) -> None:
        if value is None:
            self.assertIn("null", schema["type"], f"{item.id}{path}")
        elif coded:
            self.assertTrue(any(name in asked for name in suites.MONEY[value]), f"{item.id}{path}")
        elif not (isinstance(value, bool) or "enum" in schema or value == 0):  # Those are asked for in other words.
            self.assertTrue(any(form in asked for form in spellings(value)), f"{item.id}{path}: {value!r} in {asked}")

    def test_a_request_that_fits_no_function_is_for_another_toolbox(self):
        names = [name for box in suites.BOXES.values() for name in box]
        self.assertEqual(len(set(names)), len(names))
        self.assertEqual(suites.LOOKALIKES.keys(), suites.BOXES.keys())
        for box, others in suites.LOOKALIKES.items():
            self.assertTrue(others <= set(names) - suites.BOXES[box].keys(), box)

    def test_schemas_ask_for_no_more_than_a_strict_server_takes(self):
        def check(schema: dict, path: str) -> None:
            self.assertLessEqual(schema.keys(), suites.KEYWORDS, path)
            if schema["type"] == "object":
                self.assertEqual(schema["required"], [*schema["properties"]], path)
                self.assertIs(schema["additionalProperties"], False, path)
            for name, inner in {**schema.get("properties", {}), "[]": schema.get("items")}.items():
                if inner:
                    check(inner, f"{path}.{name}")

        for box in suites.BOXES.values():
            for one in box.values():
                check(one.parameters, one.name)
        for name, kind in suites.RECORDS.items():
            check(kind.schema, name)

    def test_a_constraint_is_only_asked_for_when_it_is_to_hold(self):
        tools, form = ALL["tools"][0], ALL["json"][0]
        self.assertEqual(tools.fields().keys(), {"messages", "tools"})
        self.assertTrue(all("strict" not in tool["function"] for tool in tools.fields()["tools"]))
        self.assertTrue(all(tool["function"]["strict"] for tool in tools.fields(constrained=True)["tools"]))
        self.assertEqual(form.fields().keys(), {"messages"})
        self.assertEqual(form.fields(constrained=True)["response_format"], {
            "type": "json_schema", "json_schema": {"name": form.kind, "strict": True, "schema": form.schema},
        })


class DocumentsTest(unittest.TestCase):
    def test_the_sentence_asked_for_is_there_once_and_has_the_answer(self):
        for item in ALL["quote"]:
            sentence, answers = item.expected["quote"], item.expected["answers"]
            self.assertEqual(item.document.count(sentence), 1, item.id)
            self.assertIn(answers[0], sentence)
            self.assertTrue(all(answer in sentence for answer in answers), item.id)
            asked = item.messages[0]["content"].removeprefix(item.document)
            self.assertNotIn(sentence, asked)
            station = next(name for name in suites.STATION_NAMES if name in asked)
            self.assertIn(station, sentence)

    def test_each_document_is_asked_about_at_every_depth(self):
        documents: dict[str, list] = {}
        for item in ALL["quote"]:
            documents.setdefault(item.document, []).append(item)
        self.assertEqual([len(items) for items in documents.values()], [12] * 20)
        for text, items in documents.items():
            self.assertAlmostEqual(suites.about_tokens(text), suites.DOCUMENT_TOKENS, delta=150)
            depths = sorted(12 * text.index(item.expected["quote"]) // len(text) for item in items)
            # A question's part is counted in stations and not in letters, so it may be one off.
            self.assertTrue(all(abs(depth - part) <= 1 for part, depth in enumerate(depths)), depths)

    def test_four_documents_take_turns(self):
        first = [item.document for item in ALL["quote"][:8]]
        self.assertEqual(len(set(first)), 4)
        self.assertEqual(first[:4], first[4:], "so that each is still in the prefix cache when it comes up again")

    def test_a_document_as_long_as_asked_for(self):
        for tokens in (2016, 9000, 50_000):
            item = suites.build("quote", count=1, document_tokens=tokens)[0]
            self.assertAlmostEqual(suites.about_tokens(item.document) / tokens, 1, delta=0.05)
        with self.assertRaisesRegex(kit.UsageError, "a document has 53,760 tokens at most"):
            suites.build("quote", count=1, document_tokens=60_000)

    def test_counting_tokens_without_a_tokenizer(self):
        self.assertEqual(suites.about_tokens("Hello, world 2027!"), 8)
        self.assertEqual(suites.about_tokens("reasonableness snake_case"), 3 + 3)
        self.assertEqual(suites.about_tokens(""), 0)


# --- Verdicts -----------------------------------------------------------------------------------

HOME = [suites.BOXES["home"][name].declare() for name in ("set_thermostat", "switch_light", "set_alarm")]
HEAT = ("set_thermostat", {"room": "hall", "celsius": 20.0, "until": None})
WAKE = ("set_alarm", {"time": "06:30", "days": ["mon", "wed"], "label": None})
TWO_CALLS = suites.Item(
    "tools-t", "tools", "several", [{"role": "user", "content": "?"}],
    [{"name": name, "arguments": given} for name, given in (HEAT, WAKE)], tools=HOME,
)
NO_CALL = suites.Item("tools-n", "tools", "none", [{"role": "user", "content": "?"}], [], tools=HOME)

ORDER = suites.Item(
    "json-t", "json", "order", [{"role": "user", "content": "?"}],
    {"name": "Ada", "price": 5.0, "steps": ["cut", "glue"], "colours": ["red", "blue"], "gift": True, "due": None},
    schema=suites.record(
        name=suites.text(""), price=suites.number(""), steps=suites.listed(suites.text(""), ""),
        colours=suites.listed(suites.one_of(("red", "green", "blue"), ""), ""), gift=suites.flag(""),
        due=suites.maybe(suites.text("")),
    ),
)

REPORT = "# Report\n\nAda led the visit to Oak Weir. The pump at Oak Weir ran for 7.5 hours. It rained."
PUMP = suites.Item(
    "quote-t", "quote", "quote", [{"role": "user", "content": f"{REPORT}\n\n?"}],
    {"quote": "The pump at Oak Weir ran for 7.5 hours.", "answers": ["7.5 hours", "7.5"]}, document=REPORT,
)


class VerdictsTest(unittest.TestCase):
    def test_the_right_answer_to_every_question_passes(self):
        for items in ALL.values():
            for item in items:
                message = message_of(item.solution())
                self.assertEqual(suites.judge(item, message, "stop"), suites.RIGHT, item.id)
                self.assertIsNone(suites.nonconforming(item, message), item.id)

    def test_the_right_answer_to_another_question_does_not(self):
        for items in ALL.values():
            for item, other in zip(items, items[len(items) // 2:]):
                if item.solution() != other.solution():
                    self.assertFalse(suites.judge(item, message_of(other.solution())).right, item.id)

    def test_a_right_answer_may_be_written_in_other_ways(self):
        order = ORDER.expected
        for item, message in (
            (TWO_CALLS, calling(WAKE, HEAT)),
            (TWO_CALLS, calling(("set_thermostat", {"celsius": 20, "room": "hall"}), WAKE)),
            (TWO_CALLS, calling(HEAT, ("set_alarm", {"time": "06:30", "days": ["wed", "mon"]}))),
            (TWO_CALLS, calling(HEAT, WAKE, content="I set both.")),
            (NO_CALL, saying("No function does that.")),
            (ORDER, saying(dict(reversed(order.items())))),
            (ORDER, saying({**order, "price": 5, "colours": ["blue", "red"]})),
            (ORDER, saying(f"\n{json.dumps(order, indent=2)}\n")),
            (ORDER, saying(f"```json\n{json.dumps(order)}\n```")),
            (ORDER, saying(f"```\n{json.dumps(order)}\n```")),
            (PUMP, saying("QUOTE: The pump at Oak Weir ran for 7.5 hours\nANSWER: 7.5 hours.")),
            (PUMP, saying('Quote: "The pump at Oak Weir ran for 7.5 hours."\n\nAnswer: 7.5')),
            (PUMP, saying("**QUOTE:** The pump at Oak Weir ran for 7.5 hours.\n**ANSWER:** 7.5 HOURS")),
            (PUMP, saying("Here it is.\n- QUOTE: “The pump at Oak Weir ran for 7.5 hours.”\n- ANSWER: `7.5 hours`")),
        ):
            self.assertEqual(suites.judge(item, message, "stop"), suites.RIGHT, message)

    def test_each_way_of_being_wrong_has_its_name(self):
        order = ORDER.expected
        pump = PUMP.expected["quote"]
        for reason, item, message in (
            ("no call", TWO_CALLS, saying("Done.")),
            ("arguments are not JSON", TWO_CALLS, calling(HEAT, ("set_alarm", '{"time": "06:30"'))),
            ("arguments are not JSON", TWO_CALLS, calling(HEAT, ("set_alarm", "[1]"))),
            ("arguments are not JSON", TWO_CALLS, calling(HEAT, ("set_alarm", '{"time": 1, "time": 2}'))),
            ("a call is missing", TWO_CALLS, calling(HEAT)),
            ("a call too many", TWO_CALLS, calling(HEAT, WAKE, WAKE)),
            ("wrong function", TWO_CALLS, calling(HEAT, ("switch_light", {"room": "hall"}))),
            ("wrong function", TWO_CALLS, calling(HEAT, WAKE, ("open_window", {}))),
            ("wrong arguments", TWO_CALLS, calling(("set_thermostat", {"room": "hall", "celsius": 21}), WAKE)),
            ("wrong arguments", TWO_CALLS, calling(("set_thermostat", {"room": "hall", "celsius": "20"}), WAKE)),
            ("wrong arguments", TWO_CALLS, calling(("set_thermostat", {"room": "Hall", "celsius": 20}), WAKE)),
            ("wrong arguments", TWO_CALLS, calling(HEAT, ("set_alarm", {"time": "06:30", "days": ["mon"]}))),
            ("wrong arguments", TWO_CALLS, calling(HEAT, ("set_alarm", {**WAKE[1], "snooze": 5}))),
            ("wrong arguments", TWO_CALLS, calling(HEAT, ("set_alarm", {**WAKE[1], "snooze": None}))),
            ("a call where none fits", NO_CALL, calling(HEAT)),
            ("no answer", NO_CALL, saying(None)),
            ("no answer", ORDER, saying(" ")),
            ("not JSON", ORDER, saying(f"Here it is: {json.dumps(order)}")),
            ("not JSON", ORDER, saying(json.dumps(order).replace("5.0", "NaN"))),
            ("not JSON", ORDER, saying('{"name": "Ada", "name": "Ada"}')),
            ("breaks the schema", ORDER, saying({k: v for k, v in order.items() if k != "due"})),
            ("breaks the schema", ORDER, saying({**order, "note": "x"})),
            ("breaks the schema", ORDER, saying({**order, "price": "5"})),
            ("breaks the schema", ORDER, saying([order])),
            ("wrong value", ORDER, saying({**order, "price": 5.01})),
            ("wrong value", ORDER, saying({**order, "steps": ["glue", "cut"]})),
            ("wrong value", ORDER, saying({**order, "gift": False})),
            ("wrong value", ORDER, saying({**order, "due": ""})),
            ("no answer", PUMP, saying("")),
            ("not in the form asked for", PUMP, saying("7.5 hours")),
            ("not in the form asked for", PUMP, saying(f"QUOTE: {pump}")),
            ("misquoted", PUMP, saying("QUOTE: The pump at Oak Weir ran 7.5 hours.\nANSWER: 7.5 hours")),
            ("misquoted", PUMP, saying(f"QUOTE: {pump.lower()}\nANSWER: 7.5 hours")),
            ("part of the sentence", PUMP, saying("QUOTE: ran for 7.5 hours.\nANSWER: 7.5 hours")),
            ("more than the sentence", PUMP, saying(f"QUOTE: {pump} It rained.\nANSWER: 7.5 hours")),
            ("another sentence", PUMP, saying("QUOTE: It rained.\nANSWER: 7.5 hours")),
            ("wrong answer", PUMP, saying(f"QUOTE: {pump}\nANSWER: 7 hours")),
            ("control token", NO_CALL, saying("No.</s>")),
            ("control token", ORDER, saying(f"{json.dumps(order)}</s>")),
        ):
            verdict = suites.judge(item, message, "stop", ("<s>", "</s>"))
            self.assertEqual(verdict.reason, reason, f"{message}: {verdict}")
            self.assertTrue(verdict.detail)

    def test_a_model_that_only_writes_line_feeds_is_refused_at_once(self):
        item = ALL["json"][0]
        blank = "\n" * 5000
        for content in (f"```json{blank}{{", f"```{blank}{{}}```", f"```json\n{{{blank}``"):
            started = time.process_time()
            self.assertEqual(suites.judge(item, saying(content)).reason, "not JSON")
            self.assertLess(time.process_time() - started, 5)
        right = json.dumps(item.expected)
        for fenced in (f"```json\n{right}\n```", f"```\n\n  {right}\n\n```", f"```json  \r\n{right}\r\n  ```\n"):
            self.assertTrue(suites.judge(item, saying(fenced)).right, fenced)

    def test_a_model_that_repeats_a_bracket_has_no_answer(self):
        for deep in ("[" * 3000 + "]" * 3000, '{"a":' * 3000 + "1" + "}" * 3000, "[" * 200_000):
            self.assertEqual(suites.judge(ALL["json"][0], saying(deep)).reason, "not JSON")
            self.assertIn("the content is not JSON", suites.nonconforming(ALL["json"][0], saying(deep)))
            item = next(item for item in ALL["tools"] if item.expected)
            called = calling((item.expected[0]["name"], deep))
            self.assertEqual(suites.judge(item, called).reason, "arguments are not JSON")
            self.assertIn("it has more than 256 levels", suites.nonconforming(item, called))

    def test_an_answer_that_was_cut_off_is_not_right(self):
        cut = suites.judge(ORDER, saying('{"name": "Ada", "pri'), "length")
        self.assertEqual(cut.reason, "cut off")
        self.assertIn("max_tokens ended the reply", cut.detail)
        for item in (PUMP, ORDER, ALL["tools"][0]):
            whole = message_of(item.solution())
            for finish, tokens, right in (
                ("stop", 20, True), ("stop", 64, True), ("tool_calls", 20, True), (None, None, True),
                ("tool_calls", 64, True), ("length", 64, False), ("length", 20, False), ("length", None, False),
            ):
                with self.subTest(item.id, finish=finish, tokens=tokens):
                    self.assertEqual(suites.judge(item, whole, finish, (), tokens, 64).right, right)
        no_room = suites.judge(PUMP, message_of(PUMP.solution()), "length", (), 20, 64)
        self.assertEqual((no_room.reason, no_room.detail), (
            "cut off", "the server ended the reply after 20 of 64 tokens; what there is of it would be right"))

    def test_what_a_cut_hides_would_have_been_wrong(self):
        """Each begins with a right answer. Whole they are wrong, so what is left of them after a cut proves nothing."""
        form, quote = ALL["json"][0], ALL["quote"][0]
        tool = next(item for item in ALL["tools"] if len(item.expected) == 1)
        twice = message_of({**tool.solution(), "calls": tool.solution()["calls"] * 2})
        for item, begun, whole in (
            (form, message_of(form.solution()), saying(form.solution()["content"] + "\nOr perhaps not.")),
            (quote, message_of(quote.solution()), saying(quote.solution()["content"] + " or perhaps not")),
            (tool, message_of(tool.solution()), twice),
        ):
            with self.subTest(item.id):
                self.assertFalse(suites.judge(item, whole, "stop").right)
                self.assertEqual(suites.judge(item, begun, "length").reason, "cut off")

    def test_where_two_values_differ(self):
        for expected, given, said in (
            (1, True, "the value is true, not 1"),
            (None, False, "the value is false, not null"),
            ({"a": {"b": [1, 2]}}, {"a": {"b": [1, 3]}}, "a.b[1] is 3, not 2"),
            ({"a": [1]}, {"a": [1, 2]}, "a is [1, 2], not [1]"),
            ({"days": ["mon", "tue"]}, {"days": ["tue", "wed"]}, 'days is ["tue", "wed"], not ["mon", "tue"]'),
            ({"a": 1}, {"a": 1, "b": 2}, "b is 2, not null"),
            ({"a": 0.1}, {"a": 0.1, "b": None}, None),
            ("Ada ", "Ada", None),
            (70, 70.0, None),
        ):
            self.assertEqual(suites.difference(expected, given), said)

    def test_where_a_value_breaks_a_schema(self):
        whole, name = suites.whole(""), suites.one_of(("red", "green"), "")
        for value, schema, broken in (
            (3, whole, []), (3.0, whole, []), (3.5, whole, ["the value is 3.5, not integer"]),
            (True, whole, ["the value is true, not integer"]),
            (True, suites.number(""), ["the value is true, not number"]),
            (None, suites.maybe(whole), []), ("3", suites.maybe(whole), ['the value is "3", not integer or null']),
            (None, suites.maybe(name), []), ("blue", name, ['the value is "blue", not one of ["red", "green"]']),
            ([1, "2"], suites.listed(whole, ""), ['[1] is "2", not integer']),
            ({"a": 1, "c": 2}, suites.record(a=whole, b=whole),
             ["the value has no `b`", "the value has `c`, which the schema does not know"]),
            ({"a": {"b": "x"}}, suites.record(a=suites.record(b=whole)), ['a.b is "x", not integer']),
        ):
            self.assertEqual(suites.violations(value, schema), broken)
        with self.assertRaisesRegex(ValueError, "a schema uses pattern, which nothing here checks"):
            suites.violations("x", {"type": "string", "pattern": "y"})

    def test_a_held_reply_has_to_have_the_form_and_may_have_wrong_values(self):
        for item, message, said in (
            (ORDER, saying({**ORDER.expected, "price": 9, "name": "Bob"}), None),
            (ORDER, saying({**ORDER.expected, "price": "9"}), "price is \"9\", not number"),
            (ORDER, saying("Hello."), "the content is not JSON"),
            (ORDER, saying(f"```json\n{json.dumps(ORDER.expected)}\n```"), "the content is not JSON"),
            (ORDER, saying(None), "the content is not JSON"),
            (TWO_CALLS, saying("I would rather not."), None),
            (TWO_CALLS, calling(("set_thermostat", {"room": "office", "celsius": 3, "until": None})), None),
            (TWO_CALLS, calling(("set_thermostat", {"room": "cellar", "celsius": 3, "until": None})), "room is"),
            (TWO_CALLS, calling(("set_thermostat", {"room": "office", "celsius": 3})), "has no `until`"),
            (TWO_CALLS, calling(("open_window", {})), "called open_window, which was not declared"),
            (TWO_CALLS, calling(("set_alarm", "{")), "set_alarm: "),
        ):
            broken = suites.nonconforming(item, message)
            self.assertEqual(broken is None, said is None, broken)
            self.assertIn(said or "", broken or "")


class ScriptTest(HarnessTest):
    def test_the_questions_can_be_read(self):
        self.assertEqual(self.run_tool(suites, "json", "--items", 3, "--seed", 5), kit.OK)
        shown = [json.loads(line) for line in self.out.splitlines()]
        self.assertEqual([one["id"] for one in shown], ["json-000", "json-001", "json-002"])
        self.assertEqual(shown[0]["expected"], suites.build("json", 5, 1)[0].expected)
        self.assertEqual(self.run_tool(suites, "essays"), kit.USAGE)

    def test_the_first_ones_can_be_read_alone(self):
        process = self.start("suites.py", "json", "--items", 240)
        self.assertEqual(json.loads(process.stdout.readline())["id"], "json-000")
        process.stdout.close()  # as `head -1` does
        self.assertEqual((process.stderr.read(), process.wait(60)), ("", kit.OK))
        process.stderr.close()


if __name__ == "__main__":
    unittest.main()
