"""Unit tests for build_prompts.py (stdlib only, no network)."""

import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_prompts as bp  # noqa: E402
import generate_onpolicy as gen  # noqa: E402


def _read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class BuildPromptsTest(unittest.TestCase):
    def test_quotas_exact(self):
        for n in (1, 7, 200, 5000, 50001):
            q = bp.quotas(n, bp.DEFAULT_MIX)
            self.assertEqual(sum(q.values()), n)
        self.assertEqual(bp.quotas(200, bp.DEFAULT_MIX), {"code": 60, "math": 50, "json": 40, "chat": 50})

    def test_parse_mix(self):
        self.assertAlmostEqual(sum(bp.parse_mix("code=3,math=1").values()), 1.0)
        with self.assertRaises(ValueError):
            bp.parse_mix("poetry=1")

    def test_hash_normalizes(self):
        self.assertEqual(bp.prompt_hash(" Hello   World "), bp.prompt_hash("hello world"))

    def test_extract_text(self):
        self.assertEqual(bp.extract_text({"q": "x?"}, ("q",)), "x?")
        conv = {"conversations": [{"from": "system", "value": "s"}, {"from": "human", "value": "hi"}]}
        self.assertEqual(bp.extract_text(conv, ("conversations",)), "hi")
        self.assertEqual(bp.extract_text({"messages": [{"role": "user", "content": "m"}]}, ()), "m")

    def _smoke(self, d, count=200, seed=0):
        return bp.build(bp.parse_args(["--out-dir", d, "--builtin-smoke", "--count", str(count),
                                       "--seed", str(seed)]))

    def test_builtin_smoke_split(self):
        with tempfile.TemporaryDirectory() as d:
            stats = self._smoke(d)
            train, val = _read(Path(d) / "train.jsonl"), _read(Path(d) / "val.jsonl")
            self.assertEqual(len(train) + len(val), 200)
            self.assertEqual(stats["val_by_category"], {"code": 3, "math": 2, "json": 2, "chat": 2})
            allr = train + val
            self.assertEqual(len({r["sha256"] for r in allr}), 200)
            self.assertEqual(len({r["id"] for r in allr}), 200)
            self.assertFalse({r["id"] for r in train} & {r["id"] for r in val})
            for r in allr:
                self.assertIn(r["category"], bp.CATEGORIES)
                self.assertEqual(r["messages"][0]["role"], "user")
                self.assertTrue(r["messages"][0]["content"])
            counts = {c: sum(r["category"] == c for r in allr) for c in bp.CATEGORIES}
            self.assertEqual(counts, bp.quotas(200, bp.DEFAULT_MIX))

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            self._smoke(a, seed=7)
            self._smoke(b, seed=7)
            for name in ("train.jsonl", "val.jsonl"):
                self.assertEqual((Path(a) / name).read_bytes(), (Path(b) / name).read_bytes())

    def test_local_input_dedup_and_filter(self):
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.jsonl"
            rows = [{"prompt": "What is two plus two, exactly?"}, {"prompt": "what is two  plus two, exactly?"},
                    {"prompt": "short"}, {"prompt": "Integrate x squared from zero to one."}]
            src.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            stats = bp.build(bp.parse_args(["--out-dir", d, "--input", f"math={src}", "--mix", "math=1",
                                            "--count", "2", "--val-frac", "0"]))
            self.assertEqual(stats["prompts"], 2)
            with self.assertRaises(RuntimeError):
                bp.build(bp.parse_args(["--out-dir", d, "--input", f"math={src}", "--mix", "math=1",
                                        "--count", "3", "--val-frac", "0"]))

    def test_schema_matches_generate_onpolicy(self):
        # generate_onpolicy.py reads "id" + "messages" (or "prompt"); extra keys are ignored.
        with tempfile.TemporaryDirectory() as d:
            self._smoke(d, count=40)
            written = _read(Path(d) / "train.jsonl")
            for r in written:
                self.assertIsInstance(r["id"], str)
                self.assertIsInstance(r["messages"], list)
            self.assertEqual(gen._load_prompts(Path(d) / "train.jsonl", None),
                             [{"id": r["id"], "messages": r["messages"]} for r in written])


class HardeningTest(unittest.TestCase):
    """What a file, a data set or a command line can have that no prompt set can use."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        fsync = mock.patch("os.fsync")  # The disk may be busy, and no test here pulls the plug.
        fsync.start()
        self.addCleanup(fsync.stop)

    def build(self, *lines, count, mix="math=1", category="math", extra=()):
        """The prompts that `count` of these lines give, and what was said about the others."""
        src = self.dir / "in.jsonl"
        src.write_bytes(b"\n".join(x if isinstance(x, bytes) else json.dumps(x).encode() for x in lines) + b"\n")
        args = ["--out-dir", str(self.dir), "--input", f"{category}={src}" if category else str(src), "--mix", mix]
        with contextlib.redirect_stderr(io.StringIO()) as err:
            bp.build(bp.parse_args([*args, "--count", str(count), "--val-frac", "0", *extra]))
        return sorted(r["messages"][0]["content"] for r in _read(self.dir / "prompts.jsonl")), err.getvalue()

    def main(self, *args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()) as err:
            try:
                code = bp.main(["--out-dir", str(self.dir / "out"), *args])
            except SystemExit as exc:
                code = exc.code
        return code, err.getvalue()

    def test_a_mix_is_weights(self):
        for mix in ("code=2,math=-1", "code=nan", "code=inf", "code=1,code=2", "code", "code=", "code=1,", "code=0", "code=x"):
            with self.subTest(mix), self.assertRaises(ValueError):
                bp.parse_mix(mix)
        self.assertEqual(bp.parse_mix(" code = 1 ,math=3,json=0"), {"code": 0.25, "math": 0.75, "json": 0.0})

    def test_lines_that_are_no_object_are_counted_and_left_out(self):
        good = [{"prompt": f"What is {n} plus {n}, exactly?"} for n in range(3)]
        got, err = self.build(good[0], b"{broken", b"", b'{"prompt": "\xff"}', b"17", good[1], ["a list"], good[2], count=3)
        self.assertEqual(got, [g["prompt"] for g in good])
        self.assertIn("in.jsonl: left out 4 lines that are no JSON object, the first of them line 2", err)

    def test_rows_that_give_no_prompt_are_counted(self):
        rows = [{"category": "math", "prompt": "What is two plus two, exactly?"}, {"prompt": "Which category does this have?"},
                {"category": "math", "prompt": None}, {"category": ["math"], "prompt": "A list is no category at all."}]
        got, err = self.build(*rows, count=1, category=None)
        self.assertEqual(got, ["What is two plus two, exactly?"])
        self.assertIn("in.jsonl: left out 3 of 4 rows", err)

    def test_what_an_assistant_says_is_no_prompt(self):
        ask, answer = "How do I sort a list in place?", "You can call its sort method."
        for user, other in (("prompter", "assistant"), ("user", "system"), ("human", "gpt")):
            self.assertEqual(bp.extract_text({"role": user, "text": ask}, ("text",)), ask)
            self.assertIsNone(bp.extract_text({"role": other, "text": answer}, ("text",)))
        self.assertEqual(bp.extract_text({"role": "teacher", "prompt": ask}, ()), ask)
        for row in (None, 3, "text", [ask], {}, {"messages": "text"}, {"messages": [None, {"role": "user", "content": None}]}):
            with self.subTest(row):
                self.assertIsNone(bp.extract_text(row, ("text",)))

    def test_the_templates_end_before_the_patience_of_the_user(self):
        with mock.patch.object(bp, "prompt_hash", side_effect=bp.prompt_hash) as tried:
            found = bp.builtin_prompts(5000, seed=0)
        self.assertEqual([len(found[c]) for c in ("code", "math")], [5000, 5000])
        self.assertLess(tried.call_count, 100_000)  # and not 50 times 5,000 for each of the other two

    def test_half_a_surrogate_pair_is_no_prompt(self):
        got, _ = self.build({"prompt": "What does this mean: \ud83d ?"}, {"prompt": "What does that mean: é ?"}, count=1)
        self.assertEqual(got, ["What does that mean: é ?"])
        with self.assertRaisesRegex(RuntimeError, "only 1/2"):
            self.build({"prompt": "What does this mean: \ud83d ?"}, {"prompt": "What does that mean: é ?"}, count=2)

    def test_a_write_that_fails_leaves_the_old_file(self):
        path = self.dir / "train.jsonl"
        bp.write_jsonl(path, [{"id": "old"}])

        def records():
            yield {"id": "new"}
            raise OSError("disk full")

        with self.assertRaises(OSError):
            bp.write_jsonl(path, records())
        self.assertEqual((_read(path), list(self.dir.iterdir())), ([{"id": "old"}], [path]))

    def test_a_parquet_file(self):
        """With something in the place of pyarrow, which is optional."""
        rows = [{"prompt": f"What is {n} plus {n}, exactly?"} for n in range(3)]
        whole = mock.Mock(**{"ParquetFile.return_value.iter_batches.return_value": [
            mock.Mock(**{"to_pylist.return_value": part}) for part in (rows[:2], rows[2:])]})
        broken = mock.Mock(**{"ParquetFile.side_effect": ValueError("no magic bytes")})  # as pyarrow.ArrowInvalid is
        for pq, code, message in ((None, 1, "in.parquet: a Parquet file needs pyarrow"), (broken, 1, "error: no magic bytes"), (whole, 0, "")):
            with self.subTest(message), mock.patch.dict(sys.modules, {"pyarrow": pq and mock.Mock(parquet=pq), "pyarrow.parquet": pq}):
                got = self.main("--input", f"math={self.dir / 'in.parquet'}", "--mix", "math=1", "--count", "3", "--val-frac", "0")
                self.assertEqual((got[0], message in got[1]), (code, True), got)
        self.assertEqual(sorted(r["messages"][0]["content"] for r in _read(self.dir / "out" / "prompts.jsonl")), [r["prompt"] for r in rows])

    def test_the_command_line_says_what_is_wrong(self):
        for args, message in (
            (["--builtin-smoke", "--mix", "code=2,math=-1"], "--mix: the weight of 'math'"),
            (["--builtin-smoke", "--min-chars", "50", "--max-chars", "40"], "--min-chars 50 is above --max-chars 40"),
            (["--builtin-smoke", "--count", "0"], "--count must be > 0"),
            (["--builtin-smoke", "--val-frac", "nan"], "--val-frac < 1"),
            ([], "choose at least one source"),
        ):
            with self.subTest(args):
                code, err = self.main(*args)
                self.assertEqual(code, 2)
                self.assertIn(message, err)
        for args, message in (
            (["--input", str(self.dir / "gone.jsonl")], "gone.jsonl"),
            (["--builtin-smoke", "--count", "2000", "--mix", "json=1"], "error: category 'json': only"),
        ):
            with self.subTest(args):
                code, err = self.main(*args)
                self.assertEqual(code, 1)
                self.assertIn(message, err)
        self.assertFalse((self.dir / "out").exists())


class HuggingFaceTest(unittest.TestCase):
    """hf_candidates against data sets that are only in memory."""

    def candidates(self, sets, need=100, seed=0):
        asked = []

        def fetch(dataset, config, split, offset, length):
            asked.append((dataset, offset))
            rows = sets[dataset]
            if callable(rows):
                rows = rows(offset)
            return rows[offset : offset + length]

        sources = [("math", name, "default", "train", ("question",)) for name in sets]
        with mock.patch.object(bp, "HF_SOURCES", sources), mock.patch.object(bp, "fetch_hf_rows", fetch):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                got = list(bp.hf_candidates("math", need, random.Random(seed)))
        self.assertEqual(len(set(asked)), len(asked), "no rows are read twice")
        return [text for text, _ in got], asked, err.getvalue()

    def test_a_set_smaller_than_what_is_wanted_is_read_once(self):
        rows = [{"question": f"q{i}"} for i in range(950)]
        within = next(s for s in range(10_000) if 0 < random.Random(s).randint(0, 2000) < 9)
        for seed in (within, 0):  # from a row in the middle of it, and from one far beyond its end
            got, _, _ = self.candidates({"small": rows}, need=1000, seed=seed)
            self.assertEqual(sorted(got), sorted(r["question"] for r in rows))

    def test_it_goes_on_at_the_beginning_when_it_reaches_the_end(self):
        size = 60_000
        rows = [{"question": f"q{i}"} for i in range(size)]
        start = next(s for s in range(10_000) if random.Random(s).randint(0, 2000) * 100 in range(size - 300, size))
        got, asked, _ = self.candidates({"large": rows}, need=200, seed=start)
        self.assertEqual(len(set(got)), 600)
        self.assertGreaterEqual(asked[0][1], size - 300)
        self.assertLess(asked[-1][1], 600)

    def test_a_set_without_text_is_given_up_at_once(self):
        got, asked, err = self.candidates({"other fields": [{"prompt text": "x"}] * 300_000, "good": [{"question": "q"}] * 100})
        self.assertEqual(got, ["q"] * 100)
        self.assertLessEqual(len([d for d, _ in asked if d == "other fields"]), 2)
        self.assertIn("other fields@0: no text in 100 rows", err)

    def test_a_set_that_cannot_be_read_does_not_stop_the_others(self):
        def broken(offset):
            raise OSError("HTTP 503")

        got, asked, err = self.candidates({"broken": broken, "good": [{"question": "q"}] * 100})
        self.assertEqual((got, [d for d, _ in asked].count("broken")), (["q"] * 100, 2))
        self.assertIn("broken@0: HTTP 503", err)


if __name__ == "__main__":
    unittest.main()
