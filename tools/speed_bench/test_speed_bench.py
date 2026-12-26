#!/usr/bin/env python3
"""speed_bench.py and compare_outputs.py from end to end, against a server that this test runs (fake_sparkplug.py)."""
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_outputs  # noqa: E402
import fixture_rows  # noqa: E402
import speed_bench  # noqa: E402
from fake_sparkplug import FakeSparkplug, answer_tokens  # noqa: E402


class Case(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.rows = self.path("rows.jsonl")
        self.write_rows(fixture_rows.rows())

    def path(self, name):
        return os.path.join(self.dir.name, name)

    def write_rows(self, rows, name="rows.jsonl"):
        with open(self.path(name), "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        return self.path(name)

    def run_bench(self, fake, *args, rows=None, name="run"):
        """Runs main() against `fake`. Returns (exit status, the JSON it wrote or None, stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        argv = ["--base-url", fake if isinstance(fake, str) else fake.url, "--dataset-file", rows or self.rows, "--json-out", self.path(name + ".json"), *args]
        with contextlib.suppress(OSError):
            os.remove(self.path(name + ".json"))
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = speed_bench.main(argv)
            except SystemExit as e:  # argparse
                code = e.code
        try:
            with open(self.path(name + ".json")) as f:
                written = json.load(f)
        except OSError:
            written = None
        return code, written, out.getvalue(), err.getvalue()


def expected(steps):
    """Acceptance figures from a list of (k, accepted) steps, computed the long way."""
    depth = max((k for k, _ in steps), default=0)
    positions = []
    for i in range(1, depth + 1):
        drafted = sum(1 for k, _ in steps if k >= i)
        accepted = sum(1 for k, a in steps if k >= i and a >= i)
        reached = sum(1 for k, a in steps if k >= i and a >= i - 1)
        positions.append((drafted, accepted, reached))
    return positions, 1 + sum(a for _, a in steps) / len(steps)


class Run(Case):
    def test_acceptance_by_category_and_position_is_what_the_server_did(self):
        with FakeSparkplug(k=2, pattern=(2, 1, 0, 2, 2)) as fake:
            code, out, stdout, stderr = self.run_bench(fake, "--turns", "first", "--warmup", "0")
            self.assertEqual((code, stderr.count("failed")), (0, 0), stderr)
            self.assertEqual(list(out["categories"]), ["coding", "math", "writing"])
            all_steps = []
            for category in out["categories"]:
                steps = fake.steps_of(f"of {category}:")
                all_steps += steps
                a = out["categories"][category]["acceptance"]
                positions, length = expected(steps)
                self.assertEqual([(p["drafted"], p["accepted"], p["reached"]) for p in a["positions"]], positions, category)
                self.assertAlmostEqual(a["acceptance_length"], length)
                self.assertEqual(a["verify_steps"], len(steps))
                self.assertEqual(a["server_decode_tokens"], out["categories"][category]["completion_tokens"])
                self.assertEqual(a["source"], "by_shape")
                for p in a["positions"]:
                    self.assertAlmostEqual(p["conditional"], p["accepted"] / p["reached"])
                    self.assertAlmostEqual(p["joint"], p["accepted"] / p["drafted"])
            positions, length = expected(all_steps)
            overall = out["overall"]["acceptance"]
            self.assertEqual([(p["drafted"], p["accepted"], p["reached"]) for p in overall["positions"]], positions)
            self.assertAlmostEqual(overall["acceptance_length"], length)
            self.assertAlmostEqual(overall["acceptance_length"], out["overall"]["completion_tokens"] / len(all_steps))
            self.assertEqual(fake.scrapes, 6, "a scrape before and one after each category")

    def test_the_output_has_its_schema(self):
        with FakeSparkplug() as fake:
            code, out, stdout, _ = self.run_bench(fake, "--label", "k2", "--seed", "7", "--max-tokens", "64", "--max-per-category", "2")
        self.assertEqual(code, 0)
        self.assertEqual(sorted(out), ["categories", "dataset", "finished_at", "label", "overall", "requests", "rows", "schema", "scrape_errors", "server",
                                       "settings", "started_at"])
        self.assertEqual((out["schema"], out["label"]), ("sparkplug.speed_bench/1", "k2"))
        with open(self.rows, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(out["dataset"], {"repo": "nvidia/SPEED-Bench", "revision": None, "split": "qualitative", "origin": "file",
                                          "files": [{"path": self.rows, "bytes": os.path.getsize(self.rows), "sha256": digest}], "resolved_file": None,
                                          "mask_placeholder": fixture_rows.MASK})
        self.assertEqual(out["server"]["model"], "fake-model")
        self.assertEqual(out["server"]["models_entry"]["x_sparkplug"]["mtp_k"], 2)
        self.assertEqual(out["settings"], {"concurrency": 1, "temperature": 0.0, "max_tokens": 64, "seed": 7, "turns": "all", "continue_after_truncation": False,
                                           "stream": True, "extra_body": {}, "warmup": 1, "max_per_category": 2, "categories": ["coding", "math", "writing"],
                                           "masked": "skip", "scrape": True})
        self.assertEqual(sorted(out["overall"]), sorted(out["categories"]["coding"]))
        self.assertEqual(sorted(out["overall"]), ["acceptance", "cached_prompt_tokens", "completion_tokens", "conversations", "decode_output_tps", "decode_s",
                                                  "errors", "mean_active_streams", "output_tps", "prompt_tokens", "requests", "stream_decode_tps", "truncated",
                                                  "ttft_s", "wall_s"])
        self.assertEqual(sorted(out["overall"]["acceptance"]),
                         ["acceptance_length", "acceptance_length_drafted_steps", "acceptance_length_eq1", "acceptance_rate", "accepted_draft_tokens",
                          "by_source", "drafted_steps", "exact", "gamma", "positions", "proposed_draft_tokens", "server_decode_tokens",
                          "server_decode_tokens_per_second", "server_mean_accepted_tokens", "source", "step_ms_by_k", "steps_by_k",
                          "verify_steps"])
        self.assertEqual(sorted(out["requests"][0]),
                         ["cached_tokens", "category", "chunks", "completion_tokens", "decode_tps", "done_s", "error", "finish_reason", "first_s", "last_s", "ok",
                          "prompt_tokens", "question_id", "sent_s", "status", "tokens_estimated", "ttft_s", "turn"])
        self.assertFalse(any("content" in r for r in out["requests"]), "no text of the dataset or of an answer in the results")
        self.assertEqual(out["overall"]["conversations"], 6)
        self.assertEqual(sum(c["requests"] for c in out["categories"].values()), out["overall"]["requests"])
        self.assertEqual(sum(c["completion_tokens"] for c in out["categories"].values()), out["overall"]["completion_tokens"])
        self.assertAlmostEqual(sum(c["wall_s"] for c in out["categories"].values()), out["overall"]["wall_s"])

    def test_masked_rows_are_counted_in_the_output_and_on_the_terminal(self):
        with FakeSparkplug() as fake:
            code, out, stdout, _ = self.run_bench(fake, "--turns", "first")
            sent = fake.prompts()
        self.assertEqual(code, 0)
        self.assertEqual(out["rows"]["categories"]["math"], {"total": 4, "masked": 2, "resolved": 0, "unmasked": 2, "skipped_masked": 2, "selected": 2})
        self.assertEqual(out["rows"]["all"], {"total": 12, "masked": 3, "resolved": 0, "unmasked": 9, "skipped_masked": 3, "selected": 9})
        lines = stdout.splitlines()
        self.assertEqual(lines[0].split(), ["category", "total", "masked", "resolved", "unmasked", "skipped", "selected"])
        self.assertEqual([line.split() for line in lines[1:5]],
                         [["coding", "4", "0", "0", "4", "0", "4"], ["math", "4", "2", "0", "2", "2", "2"], ["writing", "4", "1", "0", "3", "1", "3"],
                          ["all", "12", "3", "0", "9", "3", "9"]])
        self.assertFalse(any(fixture_rows.MASK in p for p in sent), "a placeholder is never sent as a prompt")
        self.assertEqual(out["overall"]["conversations"], 9)

    def test_masked_rows_can_be_refused(self):
        with FakeSparkplug() as fake:
            code, out, _, stderr = self.run_bench(fake, "--masked", "fail")
            self.assertEqual((code, out, fake.requests), (2, None, []))
        self.assertIn("3 rows are masked and not resolved (--masked fail)", stderr)

    def test_a_resolved_file_brings_masked_rows_back(self):
        resolved = self.write_rows([{"question_id": "q07", "turns": ["Resolved prompt 7 of math: what is 7 times 7?"]}], "resolved.jsonl")
        with FakeSparkplug() as fake:
            code, out, _, _ = self.run_bench(fake, "--resolved-file", resolved, "--categories", "math")
            sent = fake.prompts()
        self.assertEqual(code, 0)
        self.assertEqual(out["rows"]["categories"], {"math": {"total": 4, "masked": 2, "resolved": 1, "unmasked": 3, "skipped_masked": 1, "selected": 3}})
        self.assertIn("Resolved prompt 7 of math: what is 7 times 7?", sent)
        self.assertEqual(out["dataset"]["resolved_file"], resolved)

    def test_categories_and_the_cap_choose_what_is_sent(self):
        with FakeSparkplug() as fake:
            code, out, _, _ = self.run_bench(fake, "--categories", "writing,coding", "--max-per-category", "1", "--turns", "first", "--warmup", "0")
            self.assertEqual(fake.prompts(), ["Prompt 0 of coding: say something about item 0.", "Prompt 2 of writing: say something about item 2."])
        self.assertEqual((code, list(out["categories"])), (0, ["coding", "writing"]))
        with FakeSparkplug() as fake:
            code, out, _, stderr = self.run_bench(fake, "--categories", "coding,poetry")
        self.assertEqual((code, out), (2, None))
        self.assertIn("unknown category poetry", stderr)

    def test_every_turn_is_sent_with_the_answers_before_it(self):
        with FakeSparkplug() as fake:
            code, out, _, _ = self.run_bench(fake, "--categories", "writing", "--warmup", "0")
            bodies = [r for r in fake.requests if "item 5" in r["messages"][0]["content"]]
        self.assertEqual(code, 0)
        self.assertEqual([len(b["messages"]) for b in bodies], [1, 3, 5])
        self.assertEqual([m["role"] for m in bodies[2]["messages"]], ["user", "assistant", "user", "assistant", "user"])
        first = "".join(answer_tokens(bodies[0]["messages"], 0, None))
        self.assertEqual(bodies[1]["messages"][1]["content"], first, "the model's own answer is the history of the next turn")
        self.assertEqual(bodies[2]["messages"][4]["content"], "A third turn.")
        turns = [(r["question_id"], r["turn"]) for r in out["requests"]]
        self.assertEqual(turns, [("q02", 0), ("q05", 0), ("q05", 1), ("q05", 2), ("q08", 0)])
        self.assertEqual((out["categories"]["writing"]["conversations"], out["categories"]["writing"]["requests"]), (3, 5))

    def test_only_the_first_turn_on_request(self):
        with FakeSparkplug() as fake:
            code, out, _, _ = self.run_bench(fake, "--categories", "writing", "--turns", "first", "--warmup", "0")
            self.assertEqual([len(b["messages"]) for b in fake.requests], [1, 1, 1])
        self.assertEqual(out["settings"]["turns"], "first")

    def test_a_conversation_ends_at_an_answer_that_the_budget_cut(self):
        rows = self.write_rows([{"question_id": "a", "category": "c", "turns": ["LONG first", "second", "third"]},
                                {"question_id": "b", "category": "c", "turns": ["short first", "second"]}], "long.jsonl")
        with FakeSparkplug() as fake:
            code, out, _, _ = self.run_bench(fake, "--max-tokens", "30", "--warmup", "0", rows=rows)
            self.assertEqual([b["messages"][-1]["content"] for b in fake.requests], ["LONG first", "short first", "second"])
        self.assertEqual((code, out["overall"]["truncated"], out["requests"][0]["finish_reason"], out["requests"][0]["completion_tokens"]), (0, 1, "length", 30))
        with FakeSparkplug() as fake:
            code, out, _, _ = self.run_bench(fake, "--max-tokens", "30", "--warmup", "0", "--continue-after-truncation", rows=rows)
            self.assertEqual(len(fake.requests), 5)
        self.assertTrue(out["settings"]["continue_after_truncation"])

    def test_what_a_request_carries(self):
        with FakeSparkplug() as fake:
            self.run_bench(fake, "--temperature", "1.0", "--seed", "42", "--max-tokens", "17", "--extra-body", '{"x_cache": "bypass", "top_p": 0.9}',
                           "--max-per-category", "1", "--categories", "coding", "--model", "fake-model", "--warmup", "0")
            body = fake.requests[0]
        self.assertEqual(body, {"model": "fake-model", "messages": [{"role": "user", "content": "Prompt 0 of coding: say something about item 0."}],
                                "max_tokens": 17, "temperature": 1.0, "stream": True, "stream_options": {"include_usage": True}, "seed": 42,
                                "x_cache": "bypass", "top_p": 0.9})
        with FakeSparkplug() as fake:
            self.run_bench(fake, "--max-per-category", "1", "--categories", "coding", "--warmup", "0", "--no-stream")
            self.assertEqual(sorted(fake.requests[0]), ["max_tokens", "messages", "model", "stream", "temperature"], "no seed unless one is given")

    def test_the_warm_up_is_sent_and_not_counted(self):
        with FakeSparkplug() as fake:
            code, out, _, _ = self.run_bench(fake, "--concurrency", "3", "--warmup", "2", "--categories", "coding", "--turns", "first")
            self.assertEqual(len(fake.requests), 6 + 4)
            self.assertEqual([r["max_tokens"] for r in fake.requests[:6]], [32] * 6)
            warm = fake.steps_of("Count from one")
        self.assertEqual((code, out["overall"]["requests"]), (0, 4))
        self.assertGreater(len(warm), 0)
        self.assertEqual(out["overall"]["acceptance"]["verify_steps"], sum(1 for _ in fake.steps_of("of coding:")))

    def test_streams_run_side_by_side_up_to_the_concurrency(self):
        rows = self.write_rows([{"question_id": f"q{i}", "category": "c", "turns": [f"LONG {i}"]} for i in range(8)], "eight.jsonl")
        with FakeSparkplug(step_delay=0.002) as fake:
            code, out, _, _ = self.run_bench(fake, "--concurrency", "4", "--max-tokens", "60", "--warmup", "0", rows=rows)
            self.assertEqual(fake.peak, 4)
        t = out["overall"]
        self.assertEqual((code, t["requests"], t["completion_tokens"]), (0, 8, 480))
        self.assertGreater(t["mean_active_streams"], 2.5)
        self.assertLessEqual(t["mean_active_streams"], 4.0)
        self.assertGreater(t["decode_output_tps"], 2.5 * t["stream_decode_tps"]["median"])
        self.assertLess(t["decode_s"], t["wall_s"])
        self.assertEqual(t["stream_decode_tps"]["n"], 8)
        with FakeSparkplug(step_delay=0.002) as fake:
            code, out, _, _ = self.run_bench(fake, "--concurrency", "1", "--max-tokens", "60", "--warmup", "0", rows=rows)
            self.assertEqual(fake.peak, 1)
        self.assertAlmostEqual(out["overall"]["mean_active_streams"], 1.0)

    def test_tokens_of_the_first_chunk_are_not_counted_as_decoded_after_it(self):
        rows = self.write_rows([{"question_id": "a", "category": "c", "turns": ["LONG"]}], "one.jsonl")
        with FakeSparkplug(k=2, pattern=(2,), step_delay=0.001) as fake:
            _, out, _, _ = self.run_bench(fake, "--max-tokens", "90", "--warmup", "0", rows=rows)
        r = out["requests"][0]
        self.assertEqual((r["completion_tokens"], r["chunks"]), (90, 30))
        self.assertAlmostEqual(r["decode_tps"], 87 / (r["last_s"] - r["first_s"]), delta=r["decode_tps"] * 1e-3)
        self.assertAlmostEqual(r["ttft_s"], r["first_s"] - r["sent_s"], places=5)

    def test_one_answer_instead_of_a_stream(self):
        with FakeSparkplug() as fake:
            code, out, stdout, _ = self.run_bench(fake, "--no-stream", "--categories", "coding", "--warmup", "0")
            self.assertFalse(any(r["stream"] for r in fake.requests))
        t = out["overall"]
        self.assertEqual((code, t["decode_output_tps"], t["ttft_s"], t["stream_decode_tps"]), (0, None, None, None))
        self.assertGreater(t["output_tps"], 0)
        self.assertEqual(t["acceptance"]["server_decode_tokens"], t["completion_tokens"])

    def test_a_server_without_the_series_gives_rates_and_no_acceptance(self):
        with FakeSparkplug(by_shape=False, totals=False) as fake:
            code, out, _, _ = self.run_bench(fake, "--categories", "coding", "--warmup", "0")
        a = out["overall"]["acceptance"]
        self.assertEqual((code, a["source"], a["acceptance_length"], a["positions"]), (0, None, None, []))
        with FakeSparkplug() as fake:
            code, out, stdout, _ = self.run_bench(fake, "--categories", "coding", "--warmup", "0", "--no-metrics")
            self.assertEqual(fake.scrapes, 0)
        self.assertEqual((code, out["overall"]["acceptance"], out["categories"]["coding"]["acceptance"]), (0, None, None))
        self.assertIn(" - ", stdout)

    def test_the_totals_of_the_mtp_drafter_are_enough(self):
        with FakeSparkplug(by_shape=False, k=3, pattern=(3, 0, 1, 2)) as fake:
            code, out, _, _ = self.run_bench(fake, "--categories", "coding", "--warmup", "0", "--turns", "first")
            positions, length = expected(fake.steps_of("of coding:"))
        a = out["overall"]["acceptance"]
        self.assertEqual((code, a["source"], a["gamma"]), (0, "mtp_totals", 3))
        self.assertEqual([(p["drafted"], p["accepted"], p["reached"]) for p in a["positions"]], positions)
        self.assertAlmostEqual(a["acceptance_length"], length)

    def test_an_engine_that_picks_its_draft_length_step_by_step(self):
        with FakeSparkplug(k_of_step=lambda step: step % 3, pattern=(2, 2, 2), mtp_k="auto") as fake:
            code, out, _, _ = self.run_bench(fake, "--categories", "coding", "--warmup", "0", "--turns", "first")
            steps = fake.steps_of("of coding:")
        a = out["overall"]["acceptance"]
        positions, length = expected(steps)
        self.assertEqual(code, 0)
        self.assertEqual([(p["drafted"], p["accepted"], p["reached"]) for p in a["positions"]], positions)
        self.assertAlmostEqual(a["acceptance_length"], length)
        self.assertEqual(sorted(a["steps_by_k"]), ["0", "1", "2"])
        self.assertLess(a["drafted_steps"], a["verify_steps"])
        self.assertEqual(out["server"]["models_entry"]["x_sparkplug"]["mtp_k"], "auto")

    def test_a_server_without_usage_has_its_chunks_counted(self):
        with FakeSparkplug(usage=False, one_token_chunks=True) as fake:
            code, out, _, _ = self.run_bench(fake, "--categories", "coding", "--warmup", "0", "--turns", "first")
            tokens = sum(1 + a for _, a in fake.steps_of("of coding:"))
        self.assertEqual((code, out["overall"]["completion_tokens"]), (0, tokens))
        self.assertTrue(all(r["tokens_estimated"] for r in out["requests"]))


class Reply(FakeSparkplug):
    """Serve the specified JSON response or sequence of stream events."""
    def complete(self, h, body, leave):
        leave()
        if body["stream"]:
            events = "".join(f"data: {json.dumps(event)}\n\n" for event in self.reply)
            self.send(h, 200, events + "data: [DONE]\n\n", "text/event-stream")
        else:
            self.send(h, 200, json.dumps(self.reply))


class SingleAnswer(Case):
    def test_extensions_do_not_replace_the_workload(self):
        reserved = ("model", "messages", "max_tokens", "max_completion_tokens", "seed", "temperature", "stream", "stream_options")
        with FakeSparkplug() as fake:
            for body in [{name: None} for name in reserved] + [{"n": n} for n in (2, 0, "1", True, 1.0, None)]:
                code, out, _, err = self.run_bench(fake, "--extra-body", json.dumps(body))
                self.assertEqual((code, out), (2, None), body)
                self.assertIn("--extra-body", err)
            self.assertEqual(fake.requests, [])
            self.assertEqual(self.run_bench(fake, "--extra-body", '{"n":1, "x_mtp_k":0}', "--turns", "first")[0], 0)

    def test_an_incomplete_or_mixed_answer_cannot_start_the_next_turn(self):
        rows = self.write_rows([{"question_id": "q", "category": "c", "turns": ["one", "two"]}])
        first = {"index": 0, "delta": {"content": "partial"}}
        last = {"delta": {}, "finish_reason": "stop"}
        whole = {"message": {"content": ""}, "finish_reason": "stop"}
        usage = {"choices": [], "usage": {"completion_tokens": 11}}
        error = {"error": {"message": "aborted"}}
        streams = [[], [error], [usage], [{"choices": [first]}], [{"choices": [first, last]}],
                   [{"choices": [first]}, {"choices": [dict(last, index=1)]}, usage],
                   [{"choices": [last]}, {"choices": [first]}], [{"choices": [dict(last, finish_reason="abort")]}],
                   [{"choices": [dict(last, delta={"content": []})]}], [{"choices": [last]}, dict(usage, usage={"completion_tokens": True})]]
        answers = [error, {}, [], {"object": "error", "choices": [whole]}, {"choices": [dict(whole, message={})]}, {"choices": []}, {"choices": [whole, whole]}, {"choices": [None]},
                   {"choices": [dict(whole, index=False)]}, {"choices": [dict(whole, message=None)]},
                   {"choices": [dict(whole, finish_reason="error")]}, {"choices": [dict(whole, finish_reason=None)]},
                   {"choices": [dict(whole, message={"reasoning": 1})]}, {"choices": [whole], "usage": {"prompt_tokens": -1}}]
        with Reply() as fake:
            for flags, replies in [([], streams), (["--no-stream"], answers)]:
                for fake.reply in replies:
                    with self.subTest(reply=fake.reply):
                        before = len(fake.requests)
                        code, out, _, _ = self.run_bench(fake, *flags, "--warmup", "0", "--no-metrics", rows=rows)
                        self.assertEqual((code, len(fake.requests) - before), (1, 1))
                        self.assertEqual((out["overall"]["errors"], out["overall"]["completion_tokens"]), (1, 0))
                        self.assertTrue(out["requests"][0]["error"])
            fake.reply = []
            code, out, _, err = self.run_bench(fake, rows=rows)
            self.assertEqual((code, out), (2, None))
            self.assertIn("warm-up failed", err)

    def test_a_terminal_answer_can_be_empty_or_only_reasoning(self):
        with Reply() as fake:
            for flags in ([], ["--no-stream"]):
                for thought in ("", "thought"):
                    message = {"role": "assistant", "reasoning_content": thought, "content": None}
                    if flags:
                        fake.reply = {"choices": [{"message": message, "finish_reason": "stop"}]}
                    else:
                        fake.reply = [{"choices": [{"delta": {"role": "assistant"}}]}, {"choices": [{"delta": message}]},
                                      {"choices": [{"delta": {}, "finish_reason": "stop"}]}, {"choices": [], "usage": {"completion_tokens": 0}}]
                    output = self.path("answers.jsonl")
                    code, _, _, err = self.run_bench(fake, *flags, "--turns", "first", "--save-outputs", output)
                    self.assertEqual(code, 0, err)
                    for row in compare_outputs.load(output).values():
                        self.assertEqual((row["content"], row["reasoning"]), ("", thought))


class Failures(Case):
    def test_a_request_that_fails_is_counted_and_the_rest_goes_on(self):
        rows = self.write_rows([{"question_id": "a", "category": "c", "turns": ["fine"]}, {"question_id": "b", "category": "c", "turns": ["FAIL", "never sent"]},
                                {"question_id": "d", "category": "c", "turns": ["DROP LONG"]}, {"question_id": "e", "category": "c", "turns": ["fine too"]}], "bad.jsonl")
        with FakeSparkplug() as fake:
            code, out, _, stderr = self.run_bench(fake, "--warmup", "0", "--max-tokens", "40", rows=rows)
            self.assertEqual(len(fake.requests), 4)
        self.assertEqual((code, out["overall"]["requests"], out["overall"]["errors"]), (1, 4, 2))
        by = {r["question_id"]: r for r in out["requests"]}
        self.assertEqual((by["b"]["ok"], by["b"]["status"]), (False, 500))
        self.assertIn("HTTP 500", by["b"]["error"])
        self.assertIn("the engine failed", by["b"]["error"])
        self.assertEqual(by["d"]["error"], "the stream ended without [DONE]")
        self.assertTrue(by["a"]["ok"] and by["e"]["ok"])
        self.assertEqual(out["overall"]["completion_tokens"], by["a"]["completion_tokens"] + by["e"]["completion_tokens"])
        self.assertIn("failed: c b turn 0: HTTP 500", stderr)

    def test_no_server_is_a_usage_error_before_anything_is_written(self):
        code, out, stdout, stderr = self.run_bench("http://127.0.0.1:9")
        self.assertEqual((code, out), (2, None))
        self.assertIn("GET http://127.0.0.1:9/v1/models", stderr)
        code, out, _, stderr = self.run_bench("ftp://example.invalid")
        self.assertEqual(code, 2)
        self.assertIn("expected http://HOST:PORT", stderr)

    def test_a_server_that_restarts_in_a_category_is_reported(self):
        with FakeSparkplug() as fake:
            scrape = fake.metrics

            def restarted():
                text = scrape()
                if fake.scrapes == 2:
                    fake.steps.clear()
                return text

            fake.metrics = restarted
            code, out, _, stderr = self.run_bench(fake, "--categories", "coding", "--warmup", "0")
        self.assertEqual(code, 0, stderr)
        with FakeSparkplug() as fake:
            scrape = fake.metrics
            fake.metrics = lambda: scrape() if fake.scrapes < 1 else "sparkplug_decode_step_by_shape_seconds_count{streams=\"1\",k=\"2\",source=\"mtp\"} 0\n"
            # A first category leaves counts behind; the scrape after the second one starts again from nothing.
            fake.decode("x", ["a "] * 9)
            code, out, _, stderr = self.run_bench(fake, "--categories", "coding", "--warmup", "0")
        self.assertEqual((code, out["categories"]["coding"]["acceptance"], out["overall"]["acceptance"]), (1, None, None))
        self.assertEqual(out["scrape_errors"][0]["category"], "coding")
        self.assertIn("the server was restarted during the run", out["scrape_errors"][0]["error"])

    def test_bad_flags_are_usage_errors(self):
        with FakeSparkplug() as fake:
            for args in (["--concurrency", "0"], ["--max-tokens", "0"], ["--max-per-category", "0"], ["--temperature", "-1"], ["--extra-body", "[1]"],
                         ["--extra-body", "{"], ["--categories", ","], ["--split", "quantitative"], ["--turns", "second"]):
                code, out, _, stderr = self.run_bench(fake, *args)
                self.assertEqual((code, out), (2, None), args)
                self.assertIn("usage:", stderr)
            self.assertEqual(fake.requests, [])

    def test_a_file_of_rows_that_is_not_there(self):
        with FakeSparkplug() as fake:
            code, out, _, stderr = self.run_bench(fake, rows=self.path("nowhere.jsonl"))
        self.assertEqual((code, out), (2, None))
        self.assertIn("nowhere.jsonl", stderr)

    def test_nothing_left_to_send(self):
        rows = self.write_rows([{"question_id": "a", "category": "c", "turns": [fixture_rows.MASK]}], "masked.jsonl")
        with FakeSparkplug() as fake:
            code, out, stdout, stderr = self.run_bench(fake, rows=rows)
        self.assertEqual((code, out), (2, None))
        self.assertIn("no row is left to send", stderr)
        self.assertIn("c", stdout)


class Hub(Case):
    def test_the_split_comes_from_the_hub_into_the_cache(self):
        import test_dataset

        data = fixture_rows.parquet("V2_GZIP_PLAIN")
        test_dataset.Hub.files = {"throughput_2k/test-00000-of-00001.parquet": data}
        test_dataset.Hub.listed = {"throughput_2k/test-00000-of-00001.parquet": (len(data), hashlib.sha256(data).hexdigest())}
        import http.server
        import threading
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), test_dataset.Hub)
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        out, err = io.StringIO(), io.StringIO()
        with FakeSparkplug() as fake, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = speed_bench.main(["--base-url", fake.url, "--split", "throughput_2k", "--hf-endpoint", f"http://127.0.0.1:{httpd.server_address[1]}/",
                                     "--cache-dir", self.path("cache"), "--revision", test_dataset.REV, "--json-out", self.path("hub.json"), "--max-per-category", "1"])
        self.assertEqual(code, 0, err.getvalue())
        with open(self.path("hub.json")) as f:
            written = json.load(f)
        self.assertEqual(written["dataset"]["origin"], "hub")
        self.assertEqual(written["dataset"]["revision"], test_dataset.REV)
        self.assertEqual(written["dataset"]["files"], [{"path": "throughput_2k/test-00000-of-00001.parquet", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}])
        self.assertTrue(os.path.isfile(self.path(f"cache/{test_dataset.REV}/throughput_2k/test-00000-of-00001.parquet")))
        self.assertIn("downloading http://127.0.0.1", err.getvalue())


class Outputs(Case):
    def answers(self, fake_args, name, *args):
        with FakeSparkplug(**fake_args) as fake:
            code, out, _, stderr = self.run_bench(fake, "--save-outputs", self.path(name + ".jsonl"), "--warmup", "0", *args, name=name)
        self.assertEqual(code, 0, stderr)
        return self.path(name + ".jsonl")

    def compare(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = compare_outputs.main(list(args))
        return code, out.getvalue()

    def test_answers_are_saved_one_a_line_with_their_text(self):
        path = self.answers({}, "k2", "--categories", "writing")
        with open(path) as f:
            lines = [json.loads(line) for line in f]
        self.assertEqual([(r["question_id"], r["turn"]) for r in lines], [("q02", 0), ("q05", 0), ("q05", 1), ("q05", 2), ("q08", 0)])
        self.assertEqual(sorted(lines[0]), ["category", "completion_tokens", "content", "finish_reason", "ok", "question_id", "reasoning", "tokens_estimated", "turn"])
        self.assertFalse(lines[0]["tokens_estimated"])
        first = [{"role": "user", "content": "Prompt 2 of writing: say something about item 2."}]
        self.assertEqual(lines[0]["content"], "".join(answer_tokens(first, 0, None)))

    def test_every_draft_length_gives_the_same_answers_at_temperature_0(self):
        k0 = self.answers({"k": 0}, "k0")
        k2 = self.answers({"k": 2, "pattern": (2, 1, 0)}, "k2")
        k7 = self.answers({"k": 7, "pattern": (7, 3, 0, 1)}, "k7")
        auto = self.answers({"k_of_step": lambda step: step % 3, "pattern": (1, 2)}, "auto")
        code, text = self.compare(k0, k2, k7, auto, "--json-out", self.path("same.json"))
        self.assertEqual(code, 0, text)
        self.assertEqual(text.count("identical: 13 of 13 answers identical, 0 different"), 3)
        with open(self.path("same.json")) as f:
            written = json.load(f)
        self.assertTrue(written["same"])
        self.assertEqual(written["schema"], "sparkplug.speed_bench_compare/2")
        self.assertEqual(written["others"][k7], {"answers": 13, "identical": 13, "different": 0, "after_divergence": 0, "missing": 0, "extra": 0, "failed": 0,
                                                 "unknown_counts": 0, "first_differences": [], "same": True})

    def test_sampled_answers_of_another_seed_differ_and_are_told_apart_from_what_follows(self):
        a = self.answers({}, "seed1", "--temperature", "1", "--seed", "1")
        b = self.answers({}, "seed2", "--temperature", "1", "--seed", "2")
        code, text = self.compare(a, b)
        self.assertEqual(code, 1)
        # Nine conversations differ at their first turn; the four later turns of q01, q05 and q09 had another history.
        self.assertIn("DIFFERENT: 0 of 13 answers identical, 9 different, 4 after a divergence, 0 missing, 0 extra, 0 failed", text)
        self.assertIn("q05 turn 0: content", text)
        self.assertNotIn("q05 turn 1", text)
        self.assertEqual(self.compare(a, a)[0], 0)

    def test_one_changed_answer_is_found(self):
        a = self.answers({}, "a", "--turns", "first")
        with open(a) as f:
            lines = [json.loads(line) for line in f]
        lines[3]["content"] = lines[3]["content"][:-1]
        lines[5]["completion_tokens"] += 1
        del lines[7]
        lines.append(dict(lines[0], question_id="new"))
        b = self.write_rows(lines, "b.jsonl")
        code, text = self.compare(a, b)
        self.assertEqual(code, 1)
        self.assertIn("6 of 9 answers identical, 2 different, 0 after a divergence, 1 missing, 1 extra, 0 failed", text)
        self.assertIn(f"{lines[3]['question_id']} turn 0: content", text)
        self.assertIn(f"{lines[5]['question_id']} turn 0: completion_tokens", text)

    def test_unverified_counts_do_not_create_or_conceal_text_divergence(self):
        def row(turn, text, count, estimated):
            return dict(question_id="q", category="c", turn=turn, ok=True, content=text, reasoning="",
                        finish_reason="length", completion_tokens=count, tokens_estimated=estimated)

        first = [row(0, "same", 6, True), row(1, "original", 6, False)]
        other = [row(0, "same", 3, True), row(1, "changed", 6, False)]
        a, b = self.write_rows(first, "a.jsonl"), self.write_rows(other, "b.jsonl")
        result = compare_outputs.compare(compare_outputs.load(a), compare_outputs.load(b))
        self.assertEqual(result["first_differences"], [{"question_id": "q", "turn": 1, "fields": ["content"]}])
        self.assertEqual(result["unknown_counts"], 1)
        self.assertEqual(result["after_divergence"], 0)
        self.assertFalse(result["same"])
        legacy = {k: v for k, v in first[0].items() if k != "tokens_estimated"}
        for x, y in [(first[0], first[0]), (first[0], dict(first[0], tokens_estimated=False)),
                     (legacy, first[0]), (legacy, legacy), (legacy, dict(first[0], tokens_estimated=False))]:
            a, b = self.write_rows([x], "a.jsonl"), self.write_rows([y], "b.jsonl")
            result = compare_outputs.compare(compare_outputs.load(a), compare_outputs.load(b))
            self.assertEqual((result["unknown_counts"], result["different"], result["same"]), (1, 0, False))
            self.assertEqual(self.compare(a, b)[0], 1)
        a, b = self.write_rows([first[0]], "a.jsonl"), self.write_rows([dict(other[0], reasoning="changed")], "b.jsonl")
        result = compare_outputs.compare(compare_outputs.load(a), compare_outputs.load(b))
        self.assertEqual(result["first_differences"], [{"question_id": "q", "turn": 0, "fields": ["reasoning"]}])
        self.assertEqual(result["unknown_counts"], 0)
        a = self.write_rows([row(0, "", 0, False)], "a.jsonl")
        self.assertEqual(self.compare(a, a)[0], 0)
        b = self.write_rows([row(0, "", 1, False)], "b.jsonl")
        self.assertEqual(compare_outputs.compare(compare_outputs.load(a), compare_outputs.load(b))["different"], 1)

    def test_saved_count_provenance_survives_stream_grouping_and_whole_replies(self):
        self.write_rows([dict(fixture_rows.rows()[0], turns=["LONG", "Follow-up"])])
        args = ("--max-tokens", "6", "--continue-after-truncation")
        a = self.answers({"k": 0, "usage": False}, "k0", *args)
        b = self.answers({"k": 2, "usage": False}, "k2", *args)
        whole = self.answers({"k": 2, "usage": False}, "whole", *args, "--no-stream")
        ref, other, nonstream = map(compare_outputs.load, (a, b, whole))
        first = ("q00", 0)
        self.assertEqual([x[first]["completion_tokens"] for x in (ref, other, nonstream)], [6, 3, 0])
        self.assertTrue(all(x[first]["tokens_estimated"] for x in (ref, other, nonstream)))
        self.assertEqual(ref[first]["content"], other[first]["content"])
        self.assertEqual(ref[first]["content"], nonstream[first]["content"])
        result = compare_outputs.compare(ref, other)
        self.assertEqual((result["unknown_counts"], result["different"], result["same"]), (2, 0, False))
        self.assertIn("UNVERIFIED", self.compare(a, b)[1])

    def test_only_complete_records_can_agree(self):
        key = {"question_id": "q", "turn": 0}
        good = dict(key, category="c", ok=True, content="", reasoning="", finish_reason="stop", completion_tokens=0, tokens_estimated=False)
        changes = [{"question_id": []}, {"category": ""}, {"turn": -1}, {"turn": False}, {"ok": 1}, {"content": None},
                   {"reasoning": []}, {"finish_reason": "abort"}, {"completion_tokens": True}, {"completion_tokens": -1}, {"tokens_estimated": 0}, {"tokens_estimated": None}]
        for rows in [[], [key], [good, good]] + [[dict(good, **change)] for change in changes] + [
                [{k: v for k, v in good.items() if k != missing}] for missing in good if missing != "tokens_estimated"]:
            file = self.write_rows(rows)
            code, text = self.compare(file, file)
            self.assertEqual(code, 2, rows)
            self.assertIn(file + ":", text)
        file = self.write_rows([dict(good, ok=False, finish_reason=None, completion_tokens=None)])
        code, text = self.compare(file, file)
        self.assertEqual(code, 1)
        self.assertIn("1 failed", text)
        file = self.write_rows([good])
        self.assertEqual(self.compare(file, file)[0], 0)

    def test_a_file_that_is_no_outputs_file(self):
        a = self.answers({}, "a", "--turns", "first", "--categories", "coding")
        bad = self.path("bad.jsonl")
        with open(bad, "w") as f:
            f.write('{"question_id": "x"}\n')
        code, text = self.compare(a, bad)
        self.assertEqual(code, 2)
        self.assertIn("bad.jsonl:1: not a line of --save-outputs", text)
        self.assertEqual(self.compare(a, self.path("nowhere.jsonl"))[0], 2)


class Help(unittest.TestCase):
    def test_every_flag_is_in_the_help_and_in_the_readme(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as e:
            speed_bench.main(["--help"])
        self.assertEqual(e.exception.code, 0)
        text = out.getvalue()
        readme = (Path(__file__).resolve().parent / "README.md").read_text()
        flags = ["--base-url", "--model", "--api-key", "--timeout", "--no-metrics", "--split", "--categories", "--max-per-category", "--turns",
                 "--continue-after-truncation", "--cache-dir", "--revision", "--hf-endpoint", "--dataset-file", "--resolved-file", "--masked", "--concurrency",
                 "--temperature", "--max-tokens", "--seed", "--no-stream", "--extra-body", "--warmup", "--json-out", "--save-outputs", "--label", "--quiet"]
        for flag in flags:
            self.assertIn(flag, text)
            self.assertIn(f"`{flag}", readme, f"{flag} is not documented in README.md")
        self.assertEqual(text.count("\n  --"), len(flags), "a flag was added: document it in README.md and list it here")

    def test_the_readme_names_the_sources_and_the_pinned_revision(self):
        readme = (Path(__file__).resolve().parent / "README.md").read_text()
        import dataset
        for needle in ("https://huggingface.co/datasets/nvidia/SPEED-Bench", "https://arxiv.org/abs/2604.09557", "https://huggingface.co/blog/nvidia/speed-bench",
                       "https://github.com/ai-dynamo/aiperf", "https://github.com/NVIDIA/Model-Optimizer/tree/main/examples/specdec_bench", dataset.REVISION,
                       "NVIDIA Evaluation Dataset License Agreement", speed_bench.SCHEMA):
            self.assertIn(needle, readme)


if __name__ == "__main__":
    unittest.main()
