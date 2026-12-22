"""Unit tests for build_prompts.py (stdlib only, no network)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_prompts as bp  # noqa: E402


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
            for r in _read(Path(d) / "train.jsonl"):
                self.assertIsInstance(r["id"], str)
                self.assertIsInstance(r["messages"], list)


if __name__ == "__main__":
    unittest.main()
