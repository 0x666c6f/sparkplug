#!/usr/bin/env python3
"""tests/golden/ttok: are the fixtures what the generator wrote, do they fit together, and does the generator notice
when they do not?

Only `mistral_common` can say what the ids have to be (`generate.py --check`), and crates/sparkplug-server/tests/ttok.rs
holds sparkplug to them. These tests need neither. They find a file that was edited by hand, a case that is in `cases.py`
and not in the corpus, or ids that do not spell the text beside them.

    python3 -B -m unittest discover -s tests -p 'test_ttok*.py'
"""
import base64
import collections
import contextlib
import copy
import functools
import io
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import types
import unittest
from unittest import mock

from support import PATIENCE, ROOT, TESTS, load, own_directory, read

GOLDEN = TESTS / "golden/ttok"
generate = load(GOLDEN / "generate.py", "ttok_generate")
cases = load(GOLDEN / "cases.py", "ttok_cases")
FIXTURES = ("corpus.jsonl", "long.jsonl", "numbers.jsonl", "tekken_mini.json", "tokenizer.jsonl")
MANIFEST = json.loads(read(GOLDEN / "manifest.json"))
SPECIAL = MANIFEST["mini_tekken"]["special_tokens"]
IDS, REFUSAL = {"real": [int], "mini": [int]}, {"type": str, "message": str}
DIGEST = {"count": int, "crc32": int, "head": [int], "tail": [int]}
CHAT = {"id": str, "category": str, "note": str, "entry": str, "request": dict, "source": str}
LONG = {"id": str, "note": str, "parts": [(str, int)], "chars": int, "bytes": int}
# What a record of each file can be: its keys, in this order, and what they have (see `fits`).
RECORDS = {
    "corpus.jsonl": ({**CHAT, "segments": [dict], "tokens": IDS}, {**CHAT, "error": REFUSAL}),
    "tokenizer.jsonl": ({"id": str, "note": str, "text": str, "tokens": IDS},),
    "numbers.jsonl": ({"literal": str, "dumped": str, "kind": str},),
    "long.jsonl": ({**LONG, "tokens": {"real": DIGEST, "mini": DIGEST}}, {**LONG, "error": REFUSAL}),
}
# A prompt, with a T for each text in it. Only thoughts may be open, and only a call that sparkplug forces has no arguments.
PROMPT = re.compile(
    r"""<s>(?: \[(SYSTEM_PROMPT|AVAILABLE_TOOLS|MODEL_SETTINGS|INST|TOOL_RESULTS)\] T? \[/\1\]
        | \[THINK\] T? (?:\[/THINK\])? | T | \[TOOL_CALLS\] T \[ARGS\] T | </s> )* (?P<forced> \[TOOL_CALLS\] (?:T \[ARGS\])? )?""",
    re.X,
)


@functools.lru_cache(maxsize=None)
def records(name):
    """The records of a .jsonl file. The tests share them: whoever changes one takes a copy."""
    return [json.loads(line) for line in read(GOLDEN / name).splitlines()]


@functools.lru_cache(maxsize=None)
def mini():
    return json.loads(read(GOLDEN / "tekken_mini.json"))


@functools.lru_cache(maxsize=None)
def vocabulary():
    """The bytes of each regular token of the mini tokenizer, by rank."""
    return [base64.b64decode(token["token_bytes"], validate=True) for token in mini()["vocab"]]


def spelled(ids):
    """The bytes that ids of the mini tokenizer stand for."""
    return b"".join(vocabulary()[i - SPECIAL] for i in ids)


def encoded(text):
    """The bytes of a text as tiktoken sees it: half a surrogate pair is no character, and becomes U+FFFD."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace").encode()


def fits(value, shape):
    """Whether a value out of a file has this shape: {…} is an object with these keys in this order, [a] a list of any length,
    (a, b) one of these two."""
    if isinstance(shape, dict):
        return isinstance(value, dict) and list(value) == list(shape) and all(fits(value[key], each) for key, each in shape.items())
    if isinstance(shape, list):
        return isinstance(value, list) and all(fits(each, shape[0]) for each in value)
    if isinstance(shape, tuple):
        return isinstance(value, list) and len(value) == len(shape) and all(map(fits, value, shape))
    return type(value) is shape  # and not isinstance: for that one, True is a number


def between(record):
    """The special tokens of a prompt, and the texts that stand before, between and after them."""
    names, texts = [], [[]]
    for segment in record["segments"]:
        if "special" in segment:
            names.append(segment["special"])
            texts.append([])
        else:
            texts[-1].append(segment["text"])
    return names, texts


def whole(jsonable):
    """What is left of a Python value in a file: tuples are lists there."""
    return json.loads(json.dumps(jsonable))


class Case(unittest.TestCase):
    def same(self, ours, theirs, what):
        """Compares one by one, and says where the first difference is. Of two lists with some thousand entries
        assertEqual makes a diff, and that takes minutes."""
        for number, (one, other) in enumerate(itertools.zip_longest(ours, theirs), 1):
            self.assertEqual(one, other, f"{what}:{number}")


class Files(Case):
    def test_the_manifest_has_their_hashes(self):
        # First of all: with another file under the same name, nothing below says anything about the corpus.
        self.assertEqual({name: generate.sha256((GOLDEN / name).read_bytes()) for name in FIXTURES}, MANIFEST["sha256"])

    def test_nothing_else_is_there_and_the_readme_names_all(self):
        there = {path.name for path in GOLDEN.iterdir() if not path.name.startswith((".", "__"))}
        self.assertEqual(there, {*FIXTURES, "manifest.json", "cases.py", "generate.py", "pictures.py", "pictures.jsonl", "README.md"})
        self.assertEqual(set(re.findall(r"^\| `([\w.]+)` \|", read(GOLDEN / "README.md"), re.M)), there - {"README.md"})

    def test_each_line_is_as_the_generator_writes_it(self):
        for name in FIXTURES + ("manifest.json", "cases.py"):
            raw = (GOLDEN / name).read_bytes()
            self.assertTrue(raw.isascii() and raw.endswith(b"\n") and b"\r" not in raw, f"{name}: ASCII, and lines that end with \\n")
        for name in FIXTURES:
            if name.endswith(".jsonl"):
                lines = read(GOLDEN / name).splitlines()
                self.same((generate.dump_line(json.loads(line)) for line in lines), lines, name)

    def test_what_a_record_has(self):
        for name, shapes in RECORDS.items():
            for number, record in enumerate(records(name), 1):
                self.assertTrue(any(fits(record, shape) for shape in shapes), f"{name}:{number}")
                self.assertTrue(record.get("note", "-").strip(), f"{name}:{number}: a case says what it is for")
                self.assertLessEqual(len(record.get("error", {}).get("message", "")), 200, f"{name}:{number}")

    def test_a_record_that_has_something_else(self):
        good = {"id": "a", "note": "b", "text": "c", "tokens": {"real": [1], "mini": []}}
        (shape,) = RECORDS["tokenizer.jsonl"]
        self.assertTrue(fits(good, shape))
        for wrong in ({"text": None}, {"more": 1}, {"tokens": {"mini": [], "real": [1]}}, {"tokens": {"real": [True], "mini": []}}, {"tokens": []}):
            self.assertFalse(fits({**good, **wrong}, shape), wrong)
        self.assertFalse(fits({key: good[key] for key in ("id", "note", "text")}, shape))
        for parts in ([], [["a", 1]], [["a", 1], ["b", 2]]):
            self.assertTrue(fits(parts, LONG["parts"]), parts)
        for parts in ([["a"]], [[1, "a"]], ["a", 1], [["a", 1, "b", 2]], {"a": 1}, None):
            self.assertFalse(fits(parts, LONG["parts"]), parts)

    def test_each_one_has_a_reader(self):
        # A fixture that no test reads is one that nobody would miss, and it would go stale without a sound.
        reader = read(ROOT / "crates/sparkplug-server/tests/ttok.rs")
        for name in FIXTURES + ("manifest.json",):
            self.assertIn(f'"{name}"', reader)
        self.assertIn("tests/golden/ttok/", read(ROOT / "NOTICE"))


class Manifest(Case):
    def test_counts(self):
        corpus = records("corpus.jsonl")
        rejected = sum("error" in record for record in corpus)
        categories = collections.Counter(record["category"] for record in corpus)
        expected = {"chat": len(corpus), "chat_rendered": len(corpus) - rejected, "chat_rejected": rejected, "by_category": dict(categories)}
        expected.update({name: len(records(f"{name}.jsonl")) for name in ("tokenizer", "numbers", "long")})
        self.assertEqual(MANIFEST["counts"], expected)

    def test_the_rest(self):
        self.assertEqual((MANIFEST["format"], MANIFEST["tokenizer_version"]), (1, mini()["config"]["version"]))
        self.assertTrue((ROOT / MANIFEST["generator"]).is_file())
        self.assertEqual(MANIFEST["mini_tekken"], {"regular_tokens": len(vocabulary()), "special_tokens": len(mini()["special_tokens"])})
        self.assertEqual(MANIFEST["model_settings_builder"], generate.SETTINGS_BUILDER)
        self.assertEqual(MANIFEST["model_tekken"]["special_tokens"], generate.NUM_SPECIAL)
        self.assertRegex(MANIFEST["model_tekken"]["sha256"], "^[0-9a-f]{64}$")
        self.assertEqual(set(MANIFEST["environment"]), {"python", "mistral_common", "tiktoken", "pydantic", "regex"})

    def test_the_readme_gives_the_same_figures(self):
        readme = read(GOLDEN / "README.md")
        self.assertIn(f"`mistral_common` ({MANIFEST['environment']['mistral_common']} was used", readme)
        regular = MANIFEST["mini_tekken"]["regular_tokens"]
        self.assertIn(f"{regular} regular tokens (the 256 bytes, and {regular - 256} merges", readme)
        self.assertIn(f"{SPECIAL:,} special tokens", readme)


class Cases(Case):
    """`cases.py` is where a case is added. Until the generator has run, the corpus does not have it."""

    def test_the_chat_cases_are_those_of_the_corpus(self):
        ours = [{key: record[key] for key in ("id", "category", "note", "entry", "request")} for record in records("corpus.jsonl")]
        self.same(whole(cases.chat_cases()), ours, "corpus.jsonl")
        self.assertEqual({record["entry"] for record in ours}, {"openai", "native"})

    def test_the_strings_are_those_of_the_differential(self):
        ours = [{key: record[key] for key in ("id", "note", "text")} for record in records("tokenizer.jsonl")]
        self.same(whole(cases.tokenizer_cases()), ours, "tokenizer.jsonl")
        ours = [{key: record[key] for key in ("id", "note", "parts")} for record in records("long.jsonl")]
        self.same(whole(cases.long_cases()), ours, "long.jsonl")

    def test_the_numbers_are_those_that_python_writes(self):
        self.same(map(generate.dump_line, generate.build_number_cases()), read(GOLDEN / "numbers.jsonl").splitlines(), "numbers.jsonl")
        kinds = collections.Counter()
        for record in records("numbers.jsonl"):
            value, again = json.loads(record["literal"]), json.loads(record["dumped"])
            # Whoever reads what was written has the same number, to its last bit and its sign, and would write it the same.
            self.assertEqual((type(value).__name__, repr(value)), (record["kind"], repr(again)), record["literal"])
            self.assertEqual(json.dumps(again), record["dumped"])
            kinds[record["kind"]] += 1
        self.assertEqual(set(kinds), {"int", "float"})
        self.assertEqual(len({record["literal"] for record in records("numbers.jsonl")}), len(records("numbers.jsonl")))

    def test_an_id_means_one_case(self):
        for name in ("corpus.jsonl", "tokenizer.jsonl", "long.jsonl"):
            twice = [key for key, n in collections.Counter(record["id"] for record in records(name)).items() if n > 1]
            self.assertEqual(twice, [], name)
        for record in records("corpus.jsonl"):
            self.assertEqual(record["id"].split("/")[0], record["category"])

    def test_the_id_of_a_rejected_case_says_so(self):
        for record in records("corpus.jsonl") + records("long.jsonl"):
            self.assertEqual(record["id"].endswith("-rejected"), "error" in record, record["id"])
            self.assertNotEqual("error" in record, "tokens" in record, record["id"])
            if "error" in record:
                self.assertEqual(list(record["error"]), ["type", "message"])
                self.assertTrue(record["error"]["message"] and "\n" not in record["error"]["message"], record["id"])
                self.assertNotEqual(record["error"]["type"], "AssertionError", "a check of the generator is no rejection")


class MiniTokenizer(Case):
    def test_the_generator_writes_this_file(self):
        # What it learns needs the module `regex`. The rest needs none: the pattern, the special tokens, the layout.
        # A merge can give a token that another one has given before.
        with mock.patch.object(generate, "train_bpe", lambda text, merges: [b"a", *vocabulary()[256:], *vocabulary()[256:300]]):
            self.same(generate.build_mini_tekken(cases).splitlines(), read(GOLDEN / "tekken_mini.json").splitlines(), "tekken_mini.json")

    def test_the_vocabulary(self):
        tokens = vocabulary()
        self.assertEqual(tokens[:256], [bytes([b]) for b in range(256)])
        self.assertLessEqual(len(tokens) - 256, generate.MINI_MERGES)
        for rank, token in enumerate(tokens[256:], 256):
            # A merge joins two tokens that were there before it, or no text could ever reach it.
            earlier = set(tokens[:rank])
            self.assertNotIn(token, earlier)
            self.assertTrue(any(token[:i] in earlier and token[i:] in earlier for i in range(1, len(token))), f"rank {rank}: {token}")

    def test_the_special_tokens(self):
        names = [token["token_str"] for token in mini()["special_tokens"]]
        self.assertEqual(len(set(names)), generate.NUM_SPECIAL)
        self.assertEqual([token["rank"] for token in mini()["special_tokens"]], list(range(generate.NUM_SPECIAL)))

    def test_its_config(self):
        self.assertEqual(list(mini()), ["config", "vocab", "special_tokens", "model_settings_builder"])
        total = len(vocabulary()) + generate.NUM_SPECIAL
        config = {name: value for name, value in mini()["config"].items() if name != "pattern"}
        self.assertEqual(config, {"num_vocab_tokens": total, "default_vocab_size": total, "default_num_special_tokens": SPECIAL, "version": "v15"})
        self.same([token["rank"] for token in mini()["vocab"]], range(len(vocabulary())), "vocab")

        def as_text(data):
            try:
                return data.decode()
            except UnicodeDecodeError:  # some bytes are none by themselves
                return None

        self.same([token["token_str"] for token in mini()["vocab"]], map(as_text, vocabulary()), "vocab")

    def test_what_it_learns(self):
        # `regex` is not needed for this: pieces of a text by another rule are merged the same way.
        text = "abab abab abab cdcd cdcd x xy"
        with mock.patch.dict(sys.modules, {"regex": types.SimpleNamespace(findall=lambda pattern, text: re.findall(r" ?\w+", text))}):
            # `ab` is there six times, `cd` four and then `abab` three. What is left is there twice: the smaller pair comes first.
            self.assertEqual(generate.train_bpe(text, 9), [b"ab", b"cd", b"abab", b" abab", b" cd", b" x", b" cdcd"])
            self.assertEqual(generate.train_bpe(text, 2), [b"ab", b"cd"])
            self.assertEqual(generate.train_bpe("a b c", 9), [], "a pair that is there once is not worth a token")


class Ids(Case):
    def test_a_prompt_is_well_formed(self):
        forced = set()
        for record in records("corpus.jsonl"):
            if "error" in record:
                continue
            segments = record["segments"]
            found = PROMPT.fullmatch("".join(segment.get("special", "T") for segment in segments))
            self.assertTrue(found, f"{record['id']}: {segments}")
            forced |= {record["source"]} if found["forced"] else set()
            for before, segment in zip(segments, segments[1:]):
                kind = {"[MODEL_SETTINGS]": dict, "[AVAILABLE_TOOLS]": list, "[ARGS]": object}.get(before.get("special"))
                if kind and "text" in segment:
                    self.assertIsInstance(json.loads(segment["text"]), kind, record["id"])
        self.assertEqual(forced, {f"mistral_common + tool_choice rule ({rule})" for rule in ("required", "named")})

    def test_a_text_has_the_same_ids_wherever_it_stands(self):
        # Of the model's ids nobody can say more without its tokenizer. Texts at several places have almost half of them.
        first, again = {}, collections.Counter()

        def has(side, text, ids, where):
            other, theirs = first.setdefault((side, text), (where, ids))
            self.assertEqual(ids, theirs, f"{side}: {where} and {other} have {text[:80]!r}")
            again[side] += other != where

        for record in records("tokenizer.jsonl"):
            for side, ids in record["tokens"].items():
                has(side, record["text"], ids, record["id"])
        for record in records("corpus.jsonl"):
            for side, ids in record.get("tokens", {}).items():
                runs = [list(run) for special, run in itertools.groupby(ids, lambda i: i < SPECIAL) if not special]
                texts = [texts for texts in between(record)[1] if texts]
                self.assertEqual(len(runs), len(texts), record["id"])
                for run, (text, *more) in zip(runs, texts):
                    if not more:
                        has(side, text, run, record["id"])
        self.assertEqual(set(again), {"real", "mini"})
        self.assertGreater(min(again.values()), 200)

    def test_a_prompt_is_its_segments(self):
        specials = [token["token_str"] for token in mini()["special_tokens"]]
        top = {"mini": SPECIAL + len(vocabulary()), "real": SPECIAL + MANIFEST["model_tekken"]["regular_tokens"]}
        for record in records("corpus.jsonl"):
            if "error" in record:
                continue
            for segment in record["segments"]:
                ((kind, said),) = segment.items()
                self.assertIn(kind, ("special", "text"))
                self.assertTrue(said, f"{record['id']}: an empty text leaves no segment")
            # Two texts can be neighbours.
            names, between_them = between(record)
            self.assertEqual(set(record["tokens"]), set(top))
            for side, ids in record["tokens"].items():
                self.assertTrue(all(0 <= i < top[side] for i in ids), record["id"])
                runs = [[]]
                for i in ids:
                    runs += [specials[i], []] if i < SPECIAL else []
                    if i >= SPECIAL:
                        runs[-1].append(i)
                self.assertEqual(runs[1::2], names, f"{record['id']}, {side}: the special tokens")
                for run, texts in zip(runs[::2], between_them):
                    if side == "mini":
                        self.assertEqual(spelled(run), b"".join(map(encoded, texts)), record["id"])
                    # The words of the model's tokenizer are not here. But each text has its ids, and none has too many.
                    size = sum(len(encoded(text)) for text in texts)
                    self.assertTrue(len(texts) <= len(run) <= size, f"{record['id']}, {side}: {len(run)} ids for {size} bytes")

    def test_a_string_is_its_ids(self):
        for record in records("tokenizer.jsonl"):
            self.assertEqual(spelled(record["tokens"]["mini"]), encoded(record["text"]), record["id"])
            # Text never turns into a special token, whatever it says.
            for ids in record["tokens"].values():
                self.assertTrue(all(i >= SPECIAL for i in ids), record["id"])
                self.assertLessEqual(len(ids), len(encoded(record["text"])), record["id"])

    def test_a_long_text_is_what_its_digest_says(self):
        for record in records("long.jsonl"):
            text = "".join(piece * times for piece, times in record["parts"])
            data = encoded(text)
            self.assertEqual((record["chars"], record["bytes"]), (len(text), len(data)), record["id"])
            for side, digest in record.get("tokens", {}).items():
                self.assertEqual(list(digest), ["count", "crc32", "head", "tail"])
                self.assertTrue(8 < digest["count"] <= len(data) and len(digest["head"]) == len(digest["tail"]) == 8, record["id"])
                if side == "mini":
                    self.assertTrue(data.startswith(spelled(digest["head"])), record["id"])
                    self.assertTrue(data.endswith(spelled(digest["tail"])), record["id"])

    def test_sparkplugs_own_rule_for_a_tool_choice(self):
        rules = collections.Counter()
        for record in records("corpus.jsonl"):
            # A request that is rejected does not come so far, and its choice may be the reason.
            rule, name = (None, None) if "error" in record else generate.tool_choice_rule(record["request"])
            self.assertEqual(record["source"], f"mistral_common + tool_choice rule ({rule})" if rule else "mistral_common", record["id"])
            forced = {"required": [{"special": "[TOOL_CALLS]"}], "named": [{"special": "[TOOL_CALLS]"}, {"text": name}, {"special": "[ARGS]"}]}
            if rule in forced:
                self.assertEqual(record["segments"][-len(forced[rule]) :], forced[rule], record["id"])
            if rule == "none":
                self.assertNotIn({"special": "[AVAILABLE_TOOLS]"}, record["segments"], record["id"])
            rules[rule] += 1
        self.assertEqual(set(rules), {None, "none", "required", "named"}, "each rule has a case")


class Helpers(Case):
    """The parts of the generator that need nobody."""

    def test_differences(self):
        old = {"a": 1, "b": {"c": [1, 2], "d": None}, "e": 5}
        self.assertEqual(generate.differences(old, copy.deepcopy(old)), [])
        self.assertEqual(generate.differences(old, {"a": 2, "b": {"c": [1, 3], "d": None}, "f": 5}), ["/a", "/b/c", "/e", "/f"])
        self.assertEqual(generate.differences({"a": {}}, {"a": 1}), ["/a"])

    def test_digest(self):
        # The CRC of what crates/sparkplug-server/tests/ttok.rs computes: the ids as u32, the low byte first.
        self.assertEqual(generate.digest([]), {"count": 0, "crc32": 0, "head": [], "tail": []})
        self.assertEqual(generate.digest([0x34333231, 0x38373635])["crc32"], 0x9AE0DAAF, "the CRC-32 of 12345678")
        self.assertEqual(generate.digest(list(range(20)))["head"] + generate.digest(list(range(20)))["tail"], [*range(8), *range(12, 20)])

    def test_strip_real(self):
        text = '{"id": "a", "tokens": {"real": [1], "mini": [2]}}\n{"id": "b", "error": {}}\n'
        self.assertEqual(generate.strip_real(text), '{"id": "a", "tokens": {"mini": [2]}}\n{"id": "b", "error": {}}\n')

    def test_error_record(self):
        self.assertEqual(generate.error_record(ValueError("one\ntwo")), {"type": "ValueError", "message": "one"})
        self.assertEqual(len(generate.error_record(ValueError("x" * 999))["message"]), 200)

    def test_tool_choice_rule(self):
        for choice, rule in ((None, None), ("auto", None), ("none", "none"), ("required", "required"), ("any", "required")):
            self.assertEqual(generate.tool_choice_rule({"tool_choice": choice}), (rule, None))
        self.assertEqual(generate.tool_choice_rule({}), (None, None))
        self.assertEqual(generate.tool_choice_rule({"tool_choice": cases.named("f")}), ("named", "f"))

    def test_forced_call_request(self):
        asked = {"messages": [cases.U("hello")]}
        answered = {"messages": [cases.U("hello"), cases.A("well", tool_calls=[cases.TC("1", "g", "{}")])]}
        for request, calls in ((asked, ["f"]), (answered, ["g", "f"])):
            before = copy.deepcopy(request)
            forced = generate.forced_call_request(request, "f")
            self.assertEqual(request, before, "the case itself stays as it is")
            self.assertEqual([call["function"]["name"] for call in forced["messages"][-1]["tool_calls"]], calls)
            self.assertEqual((len(forced["messages"]), forced["continue_final_message"]), (2, True))


class Toy:
    """In the place of a `Side`: an id for each byte, and a template that has a text for each message and each call."""

    def __init__(self, name="mini"):
        self.name, self.asked = name, []

    def special(self, name):
        return next(rank for rank, each in generate.NAMED_SPECIALS.items() if each == name)

    def encode_text(self, text):
        return [SPECIAL + byte for byte in text.encode()]

    def ids(self, segments):
        return [i for each in segments for i in ([self.special(each["special"])] if "special" in each else self.encode_text(each["text"]))]

    def render(self, request, entry):
        self.asked.append(request)
        segments = [{"special": "<s>"}]
        if request.get("tools"):
            segments += [{"special": "[AVAILABLE_TOOLS]"}, {"text": json.dumps(request["tools"])}, {"special": "[/AVAILABLE_TOOLS]"}]
        for message in request["messages"]:
            if message["role"] == "nobody":
                raise ValueError("no such role\nand a long story")
            segments += [{"text": message["content"]}] if message["content"] else []
            for call in message.get("tool_calls", []):
                segments += self.call(call["function"]["name"], call["function"]["arguments"])
        return self.ids(segments), segments

    def call(self, name, arguments):
        return [{"special": "[TOOL_CALLS]"}, {"text": name}, {"special": "[ARGS]"}, {"text": arguments}]


class Rendering(Case):
    """What the generator makes of the answers of `mistral_common`, and that it stops where something cannot be."""

    TOOLS = [cases.WEATHER, cases.SEARCH]
    NAMES = [tool["function"]["name"] for tool in TOOLS]

    def case(self, name="a/case", role="user", **request):
        request = {"messages": [{"role": role, "content": "hello"}], **request}
        return {"id": name, "category": "a", "note": "for a test", "entry": "openai", "request": request}

    def corpus(self, case, *sides):
        return generate.build_corpus(types.SimpleNamespace(chat_cases=lambda: [case]), sides or [Toy("real"), Toy("mini")])

    def fails(self, why, function, *arguments):
        with self.assertRaisesRegex(AssertionError, why):
            function(*arguments)

    def test_a_tool_choice_is_added_to_what_the_reference_says(self):
        call = Toy().call(self.NAMES[1], "")
        for choice, rule, added in (
            ("auto", None, []),
            ("none", "none", []),
            ("any", "required", call[:1]),
            ("required", "required", call[:1]),
            (cases.named(self.NAMES[1]), "named", call[:3]),
        ):
            side, case = Toy(), self.case(tools=self.TOOLS, tool_choice=choice)
            before = copy.deepcopy(case)
            found = generate.render_case(side, case)
            self.assertEqual(case, before)
            _, segments = Toy().render({**case["request"], "tools": [] if rule == "none" else self.TOOLS}, "openai")
            source = "mistral_common" + (f" + tool_choice rule ({rule})" if rule else "")
            self.assertEqual(found, {"source": source, "tokens": side.ids(segments + added), "segments": segments + added})
            # Without its tools a request may be good that is not good with them. So the whole one is asked first.
            self.assertEqual([bool(request.get("tools")) for request in side.asked], {None: [True], "none": [True, False]}.get(rule, [True, True]))

    def test_a_tool_choice_that_cannot_be(self):
        self.fails("^a/case: a forced tool choice needs tools$", generate.render_case, Toy(), self.case(tool_choice="any"))
        choice = {"tools": self.TOOLS, "tool_choice": cases.named("nothing")}
        self.fails("^a/case: nothing is not a declared tool$", generate.render_case, Toy(), self.case(**choice))
        side = Toy()
        side.call = lambda name, arguments: [{"special": "[TOOL_CALLS]"}, {"text": f"{name} {arguments}"}]
        wrong = "^a/case: the forced prefix is not a prefix of the written-out call$"
        self.fails(wrong, generate.render_case, side, self.case(tools=self.TOOLS, tool_choice="required"))

    def test_a_record_of_the_corpus(self):
        ((record,), stats) = self.corpus(self.case(name="a/hello"))
        self.assertTrue(fits(record, RECORDS["corpus.jsonl"][0]), record)
        self.assertEqual((record["segments"], stats), ([{"special": "<s>"}, {"text": "hello"}], {"rendered": 1, "category:a": 1}))
        ((record,), stats) = self.corpus(self.case(name="a/nobody-rejected", role="nobody"))
        self.assertTrue(fits(record, RECORDS["corpus.jsonl"][1]), record)
        self.assertEqual((record["error"], stats), ({"type": "ValueError", "message": "no such role"}, {"rejected": 1, "category:a": 1}))

    def test_what_is_no_record_of_the_corpus(self):
        def refuses(request, entry):
            raise ValueError("for want of a word")

        def fails(request, entry):
            raise AssertionError("an encode result is not where the walk expects it")

        def splits(request, entry):
            return [1], [{"special": "<s>"}, {"text": "hel"}, {"text": "lo"}]

        for wrong, name, sides in (
            ("real and mini disagree on the rejection", "a/case", {"mini": refuses}),
            ("real and mini disagree on the rejection", "a/case-rejected", {"mini": refuses}),
            ("the segments depend on the tokenizer", "a/case", {"mini": splits}),
            ("a check of this generator failed, and no rejection", "a/case-rejected", {"mini": fails, "real": fails}),
            ("but its id does not say so", "a/case", {"mini": refuses, "real": refuses}),
            ("but its id says rejected", "a/case-rejected", {}),
        ):
            toys = [Toy("mini"), Toy("real")]
            for toy in toys:
                toy.render = sides.get(toy.name, toy.render)
            self.fails(f"^{name}.*{wrong}", self.corpus, self.case(name=name), *toys)

    def test_a_record_of_the_strings(self):
        strings = [{"id": "a", "note": "for a test", "text": "ä"}]
        with_them = types.SimpleNamespace(tokenizer_cases=lambda: strings)
        (record,) = generate.build_tokenizer_cases(with_them, [Toy("real"), Toy("mini")])
        self.assertTrue(fits(record, RECORDS["tokenizer.jsonl"][0]), record)
        self.assertEqual(record["tokens"]["real"], [SPECIAL + 0xC3, SPECIAL + 0xA4])
        strings *= 2
        self.fails("^duplicate tokenizer case ids$", generate.build_tokenizer_cases, with_them, [Toy()])

    def test_a_record_of_the_long_texts(self):
        def gives_up(text):
            raise ValueError("Regex error while tokenizing\nat length")

        long = [{"id": "a", "note": "for a test", "parts": [("ä", 3), ("b", 6)]}]
        with_them, sides = types.SimpleNamespace(long_cases=lambda: long), [Toy("real"), Toy("mini")]
        (record,) = generate.build_long_cases(with_them, sides)
        self.assertTrue(fits(record, RECORDS["long.jsonl"][0]), record)
        self.assertEqual((record["chars"], record["bytes"], record["tokens"]["mini"]["count"]), (9, 12, 12))
        sides[0].encode_text = gives_up
        self.fails("^a: the tokenizers disagree", generate.build_long_cases, with_them, sides)
        sides[1].encode_text = gives_up
        self.fails("^a: the id must say", generate.build_long_cases, with_them, sides)
        long[0]["id"] = "a-rejected"
        (record,) = generate.build_long_cases(with_them, sides)
        self.assertTrue(fits(record, RECORDS["long.jsonl"][1]), record)
        self.assertEqual(record["error"], {"type": "ValueError", "message": "Regex error while tokenizing"})
        # Two reasons, and a record has the place for one.
        sides[1].encode_text = lambda text: 1 / 0
        self.fails("^$", generate.build_long_cases, with_them, sides)

    def test_a_prompt_is_split_where_texts_were_encoded(self):
        toy = Toy()
        side = generate.Side.__new__(generate.Side)  # without `mistral_common` there is no tokenizer to begin with
        side.tok = types.SimpleNamespace(id_to_piece=generate.NAMED_SPECIALS.get)
        side._encode = lambda text, bos, eos: toy.encode_text(text)

        def split(tokens, *texts):
            side.calls = [(text, toy.encode_text(text.encode("utf-16", "surrogatepass").decode("utf-16", "replace"))) for text in texts]
            return side._segments(tokens)

        a, b, start = toy.encode_text("a"), toy.encode_text("bc"), [1]
        self.assertEqual(split([]), [])
        self.assertEqual(split(start + a + b + start, "a", "", "bc"), [{"special": "<s>"}, {"text": "a"}, {"text": "bc"}, {"special": "<s>"}])
        self.assertEqual(split(toy.encode_text("\ufffd"), "\ud800"), [{"text": "\ufffd"}], "half a surrogate pair is no character")
        self.fails("^regular tokens that no recorded encode explains$", split, start + a)
        self.fails("^an encode result is not where the walk expects it$", split, a + b, "bc", "a")
        self.fails("^an encode result is not where the walk expects it$", split, b[:1], "bc")
        self.fails("^a recorded encode does not appear in the output$", split, start + a, "a", "bc")
        # The text that would be stored has other ids than the one that was encoded.
        side.calls = [("\ud800", a)]
        self.fails("^$", side._segments, a)

    def test_a_tokenizer_of_the_model_that_has_changed(self):
        # The mini tokenizer has a copy of all that is compared, so it passes for the one of the model.
        file = own_directory(self) / "tekken.json"
        raw = (GOLDEN / "tekken_mini.json").read_bytes()
        file.write_bytes(raw)
        expected = {"sha256": MANIFEST["sha256"]["tekken_mini.json"], "bytes": len(raw), **MANIFEST["mini_tekken"]}
        self.assertEqual(generate.check_real(file), expected)
        for old, new, wrong in (
            (r"\\p{N}{1,3}", r"\\p{N}{1,4}", "the model's split pattern changed"),
            ('"v15"', '"v16"', ""),
            ('"default_num_special_tokens": 1000', '"default_num_special_tokens": 1024', ""),
            ('"[TOOL_CALLS]"', '"[CALLS]"', "the model's special tokens changed"),
            ('"token_str": "[THINK]", "is_control": false', '"token_str": "[THINK]", "is_control": true', "the model's special tokens changed"),
            ('"default": "high"', '"default": "max"', "the model's settings builder changed"),
        ):
            changed = raw.replace(old.encode(), new.encode(), 1)
            self.assertNotEqual(changed, raw, old)
            file.write_bytes(changed)
            self.fails(f"^{wrong}$", generate.check_real, file)


class Generator(Case):
    """Its command, with the records of the corpus in the place of what `mistral_common` says."""

    def setUp(self):
        self.out = own_directory(self) / "ttok"
        # Whatever a test does with a copy, and whatever comes of it: what is here stays as it is.
        before = self.here()
        self.addCleanup(lambda: self.assertEqual(self.here(), before, "the fixtures themselves have changed"))

    def here(self):
        return {path.name: generate.sha256(path.read_bytes()) for path in GOLDEN.iterdir() if path.is_file()}

    def generate(self, *words):
        def those(name):
            return lambda *_: copy.deepcopy(records(name))

        def corpus(*_):
            stats = collections.Counter("rejected" if "error" in record else "rendered" for record in records("corpus.jsonl"))
            stats.update("category:" + record["category"] for record in records("corpus.jsonl"))
            return those("corpus.jsonl")(), stats

        instead = {
            "environment": lambda: dict(MANIFEST["environment"]),
            "build_mini_tekken": lambda _: read(GOLDEN / "tekken_mini.json"),
            "check_real": lambda _: dict(MANIFEST["model_tekken"]),
            "Side": lambda *_: None,
            "build_corpus": corpus,
            "build_tokenizer_cases": those("tokenizer.jsonl"),
            "build_long_cases": those("long.jsonl"),
        }
        said = io.StringIO()
        with mock.patch.multiple(generate, **instead), mock.patch.object(sys, "argv", ["generate.py", "--out", str(self.out), *words]):
            with contextlib.redirect_stdout(said):
                code = generate.main()
        return code, said.getvalue()

    def test_what_it_writes_is_what_is_here(self):
        # The manifest as well, with its counts and hashes: nothing in it is kept by hand.
        code, said = self.generate("--tekken", str(GOLDEN / "tekken_mini.json"))
        self.assertEqual(code, 0, said)
        for name in FIXTURES + ("manifest.json",):
            self.assertEqual((self.out / name).read_bytes(), (GOLDEN / name).read_bytes(), name)
        self.assertEqual(len(list(self.out.iterdir())), len(FIXTURES) + 1)

    def test_a_check_changes_nothing_and_finds_nothing(self):
        for words in (["--mini-only"], ["--tekken", str(GOLDEN / "tekken_mini.json")]):
            shutil.copytree(GOLDEN, self.out, dirs_exist_ok=True)
            code, said = self.generate("--check", *words)
            self.assertEqual(code, 0, said)
            self.assertRegex(said, r"(?m)^the fixtures are reproduced exactly \(")
            for path in GOLDEN.glob("*.json*"):
                self.assertEqual((self.out / path.name).read_bytes(), path.read_bytes())

    def test_a_check_notices_damage(self):
        damages = [
            # An id of the model, which `--mini-only` cannot compute: the manifest knows the file.
            ("corpus.jsonl", '"real": [1, 36, ', '"real": [1, 37, ', "in: /sha256/corpus.jsonl"),
            ("corpus.jsonl", '"text": "Hello"', '"text": "Hallo"', "first differing ids: single/hello"),
            ("tokenizer.jsonl", '{"id": "empty", ', '{"id": "nothing", ', "first differing ids: empty, nothing"),
            ("numbers.jsonl", "\n", "\r\n", "in: /sha256/numbers.jsonl"),
            ("tekken_mini.json", "\n", "\r\n", "in: /sha256/tekken_mini.json"),
            ("manifest.json", '"chat": 4', '"chat": 5', "in: /counts/chat"),
            ("manifest.json", '"regular_tokens": 765', '"regular_tokens": 768', "in: /mini_tekken/regular_tokens"),
        ]
        for name, old, new, where in damages:
            shutil.copytree(GOLDEN, self.out, dirs_exist_ok=True)
            raw = (GOLDEN / name).read_bytes()
            damaged = raw.replace(old.encode(), new.encode(), 1)
            self.assertNotEqual(damaged, raw, name)
            (self.out / name).write_bytes(damaged)
            code, said = self.generate("--check", "--mini-only")
            files = {name, "manifest.json"} - ({name} if '"real"' in old else set())
            self.assertEqual((code, set(re.findall(r"^DIFFERS  (\S+)$", said, re.M))), (1, files), said)
            self.assertIn(where, said)
            self.assertIn("FAILED: the fixtures are not reproduced", said)
        shutil.copytree(GOLDEN, self.out, dirs_exist_ok=True)
        (self.out / "long.jsonl").unlink()
        code, said = self.generate("--check", "--mini-only")
        self.assertEqual(code, 1)
        self.assertIn("MISSING long.jsonl\n", said)

    def test_another_environment_is_no_damage(self):
        shutil.copytree(GOLDEN, self.out)
        manifest = json.loads(read(GOLDEN / "manifest.json"))
        manifest["environment"]["tiktoken"] = "0.0.1"
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        code, said = self.generate("--check", "--mini-only")
        self.assertEqual(code, 0, said)
        self.assertIn("is not the one that produced the corpus", said)


class Command(Case):
    def run_it(self, *words, python=("-I", "-S", "-B")):
        # Whoever runs this may have `mistral_common` (-S leaves it out) and the model.
        env = {name: value for name, value in os.environ.items() if name != "SPARKPLUG_TEKKEN_JSON"}
        command = [sys.executable, *python, str(GOLDEN / "generate.py"), *words]
        done = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=PATIENCE)
        return done.returncode, done.stdout + done.stderr

    def test_help(self):
        code, said = self.run_it("--help")
        self.assertEqual(code, 0)
        for flag in ("--tekken", "--out", "--check", "--mini-only"):
            self.assertIn(flag, said)

    def test_a_run_that_compared_nothing_is_neither_good_nor_bad(self):
        # 0 would say that the fixtures are reproduced, and 1 that they are not.
        for words, python, why in (
            (["--mini-only"], ["-I", "-S", "-B"], "--mini-only is only valid with --check"),
            (["--check", "--mini-only"], ["-I", "-S", "-B"], "README.md says which Python this needs"),
            (["--check", "--mini-only"], ["-I", "-S", "-B", "-O"], "not with -O"),
            (["--check"], ["-I", "-S", "-B"], "the model's tekken.json is needed"),
            (["--check", "--tekken", "/no/such/tekken.json"], ["-I", "-S", "-B"], "/no/such/tekken.json is no file"),
        ):
            code, said = self.run_it(*words, python=python)
            self.assertEqual(code, 2, said)
            self.assertIn(why, said)
            self.assertNotIn("Traceback", said)


if __name__ == "__main__":
    unittest.main()
