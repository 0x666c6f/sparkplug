"""Tests of the paired runs: a loss shows on the axis it is on and on no other, and what cannot be judged says why."""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import json
import sys
import time
import unittest
from unittest import mock

from support import TOOLS, HarnessTest  # noqa: I001 - it makes the tools importable, so it comes first

import evalkit as kit
import model_settings
import paired_eval as paired
import suites
from mock_openai import MockServer

ITEMS, TOKENS = 12, 2100
QUESTIONS = [item for name in suites.SUITES for item in suites.build(name, count=ITEMS, document_tokens=TOKENS)]
SHORT = ("--items", ITEMS, "--document-tokens", TOKENS, "--must-see", 40)
"""Few questions, so that a run takes a second. The 24 that a constraint applies to show a loss of 31 points."""
SWITCHES = ("k", "streams", "cache")
EVERY_GATE = {f"{what}@{axis}" for what in ("answers", "same-text") for axis in SWITCHES} | {
    "answers@constraint", "conforms@constraint", "requests",
}


def nemo(**more) -> MockServer:
    """A server that says it serves the baseline, and that knows the answers."""
    usual = {"arch": "nemochonk_nano", "recipe": "w25-int4-mxfp8", "mtp_k": "auto", "step_s": 0.0005}
    # The mock keeps one prompt per lane. When a cache fault is injected, another
    # stream must not evict the primed prompt before its question is scored.
    # The client still uses eight streams and the serial comparison still uses one.
    if any(fault.startswith("cache_") for fault in more.get("faults", ())):
        usual["max_concurrency"] = len(QUESTIONS)
    return MockServer(**{**usual, "items": QUESTIONS, **more})


class PairedTest(HarnessTest):
    def run_paired(self, server: MockServer, *args, folder: str = "out") -> int:
        """Runs the tool and reads its report, if there is one, into ``self.verdicts`` and ``self.results``."""
        code = self.run_tool(
            paired, "--url", server.url, "--out-dir", self.scratch / folder, "--overwrite", *SHORT, *args,
        )
        if (self.scratch / folder / "paired.json").exists():
            report = self.report("paired", folder)
            self.verdicts = {gate["id"]: gate["verdict"] for gate in report["gates"]}
            self.reasons = {gate["id"]: gate["reason"] or "" for gate in report["gates"]}
            self.results = report["results"]
        return code


# --- Whole runs ---------------------------------------------------------------------------------


class RunTest(PairedTest):
    def test_a_server_that_loses_nothing_passes_everything(self):
        with nemo(wrong=10) as server:
            self.assertEqual(self.run_paired(server, "--gate"), kit.OK, self.err)
            seen = server.seen
        self.assertEqual(self.verdicts, dict.fromkeys(EVERY_GATE, kit.PASS))
        arms = self.results["arms"]
        self.assertEqual({name: arm["facts"]["requests"] for name, arm in arms.items()},
                         {"served": 72, "held": 48, "k0": 72, "cold": 36, "alone": 72})
        self.assertEqual(len(seen), 300 + 2, "and two that find out whether the server holds replies to a schema")
        self.assertTrue(all(0 < sum(row["right"] for row in arm["rows"]) < len(arm["rows"]) for arm in arms.values()))
        self.assertIn("None are lost with drafts, with several requests at once, with the prefix cache and with a "
                      "constraint.", self.out)
        self.assertIn("takes a run from before the change", self.out)
        with (self.scratch / "out" / "paired.jsonl").open(encoding="utf-8") as file:
            lines = [json.loads(line) for line in file]
        self.assertEqual(len(lines), 36 + 24 + 36 + 36 + 36)
        self.assertTrue(all(line["message"] for line in lines), "every reply can be read again")

        # Check what each arm sent on this run, including the requests that warm the cache.
        for item in QUESTIONS:
            asked = [body for body in seen if body["messages"] == item.messages]
            usual = {"model": "mock", **item.fields(), "max_tokens": 1024, "reasoning_effort": "low",
                     "temperature": 0.0}
            first = {**usual, "max_tokens": 1}
            held = {**usual, **item.fields(constrained=True)}
            expected = [
                first, usual,  # served: once for the cache, and then the one that counts
                *([{**held, "max_tokens": 1}, held] if item.suite in suites.CONSTRAINED else []),
                {**first, "x_mtp_k": 0}, {**usual, "x_mtp_k": 0},
                {**usual, "x_cache": "bypass"},
                first, usual,  # alone
            ]
            self.assertEqual(asked, expected, item.id)

    def test_a_loss_shows_on_its_own_axis_and_on_no_other(self):
        for fault, axis in (("drafts_hurt", "k"), ("batch_hurts", "streams"), ("cache_hurts", "cache"),
                            ("constraint_hurts", "constraint")):
            with self.subTest(fault), nemo(faults=[fault]) as server:
                self.assertEqual(self.run_paired(server), kit.GATE_FAILED, self.err)
                failed = {f"answers@{axis}"} | ({f"same-text@{axis}"} if axis in SWITCHES else set())
                self.assertEqual(self.verdicts, {gate: kit.FAIL if gate in failed else kit.PASS for gate in EVERY_GATE})
                self.assertIn(f"**Answers are lost** {paired.AXES[axis].way}.", self.out)
                whole = self.results["compared"][axis]["all"]
                self.assertGreater(len(whole["lost"]), 5)
                self.assertEqual((whole["gained"], whole["visible_loss"]), ([], None))
                self.assertIn(whole["lost"][0], self.out, "the first ones are in the report, with what was wrong")

    def test_other_words_that_mean_the_same_are_no_loss_and_still_a_broken_promise(self):
        for fault, axis in (("drafts_reword", "k"), ("batch_rewords", "streams"), ("cache_rewords", "cache")):
            with self.subTest(fault), nemo(faults=[fault]) as server:
                self.assertEqual(self.run_paired(server, "--compare", ",".join(SWITCHES)), kit.GATE_FAILED, self.err)
                failed = [gate for gate, verdict in self.verdicts.items() if verdict != kit.PASS]
                self.assertEqual(failed, [f"same-text@{axis}"])
                self.assertIn(f"**Something else failed**: same-text@{axis}.", self.out)

    def test_a_switch_that_does_nothing_is_not_judged(self):
        for faults, axis, said in (
            (["k_ignored"], "k", r"the server drafted [\d,]+ tokens although it was asked for none"),
            (["bypass_ignored"], "cache", r"[\d,]+ tokens came from the cache although it was to be passed by"),
            (["strict_ignored"], "constraint", 'does not hold tools to a schema: paint: colour is "blue"'),
            (["format_ignored"], "constraint", "does not hold json to a schema: the content is not JSON"),
            (["constraint_hurts", "format_ignored"], "constraint", "does not hold json to a schema"),
        ):
            with self.subTest(faults), nemo(faults=faults) as server:
                self.assertEqual(self.run_paired(server, "--compare", axis, "--gate"), kit.NOT_JUDGED, self.err)
                self.assertEqual(self.verdicts[f"answers@{axis}"], kit.UNJUDGED)
                self.assertRegex(self.reasons[f"answers@{axis}"], said)

    def test_a_server_that_refuses_constraints(self):
        with nemo(without=["format"]) as server:
            self.assertEqual(self.run_paired(server, "--compare", "constraint"), kit.OK, self.err)
            self.assertIn("the server refuses `response_format`: HTTP 400", self.reasons["answers@constraint"])
            self.assertEqual([*self.results["arms"]], ["served"], "nothing is asked for a comparison that says nothing")
            # Strict tools alone are held, so they can be judged.
            code = self.run_paired(server, "--compare", "constraint", "--suites", "tools", "--must-see", 60, "--gate")
            self.assertEqual(code, kit.OK, self.err)

    def test_a_constraint_is_compared_for_every_model(self):
        """sparkplug holds all three chat formats to a schema (adef490: `Layout` in sparkplug-grammar has Mistral's,
        Qwen4's and Muse-Glimmer's). So no model's file may say that the axis does not apply to it."""
        for arch, recipe in (("nemochonk_nano", "w25-int4-mxfp8"), ("dense_gqa", "packed-int4"), ("qwen4_moe", "fp8")):
            with self.subTest(arch), nemo(arch=arch, recipe=recipe) as server:
                code = self.run_paired(server, "--compare", "constraint", "--gate")
                self.assertEqual(code, kit.OK, self.err)
                self.assertEqual(self.results["skipped"], {})
                self.assertEqual([*self.results["arms"]], ["served", "held"])
                gates = ("answers@constraint", "conforms@constraint", "requests")
                self.assertEqual(self.verdicts, dict.fromkeys(gates, kit.PASS))

    def test_a_server_that_was_started_without_drafts(self):
        with nemo(mtp_k=0) as server:
            self.assertEqual(self.run_paired(server, "--compare", "k"), kit.OK, self.err)
        self.assertEqual(self.reasons["answers@k"], "the server was started with K = 0")
        self.assertEqual([*self.results["arms"]], ["served"])

    def test_another_server_is_only_asked_what_it_can_be(self):
        with nemo(owner="vllm", model="nemochonk/NemoChonk-Nano", faults=["batch_rewords"]) as server:
            self.assertEqual(self.run_paired(server), kit.OK, self.err)
        self.assertEqual(self.verdicts, {
            "answers@streams": kit.PASS, "answers@constraint": kit.PASS, "conforms@constraint": kit.PASS,
            "requests": kit.PASS,
        }, "only sparkplug promises the same text")
        self.assertEqual(self.results["skipped"], dict.fromkeys(("k", "cache"), "only sparkplug can be asked for it"))

    def test_the_mock_is_a_dry_run(self):
        with MockServer(items=QUESTIONS, mtp_k="auto", step_s=0.0005, faults=["drafts_hurt"]) as server:
            self.assertEqual(self.run_paired(server, "--compare", "k"), kit.OK, self.err)
            self.assertEqual(set(self.verdicts.values()), {kit.UNJUDGED})
            self.assertEqual(set(self.reasons.values()), {paired.DRY_RUN})
            self.assertEqual(self.run_paired(server, "--compare", "k", "--gate"), kit.NOT_JUDGED)

    def test_the_makers_sampling_draws_the_same_way_in_every_arm(self):
        with nemo() as server:
            args = ("--suites", "json", "--sampling", "stock", "--effort", "high", "--compare", "k")
            self.assertEqual(self.run_paired(server, *args), kit.OK, self.err)
            seen = server.seen
        fields = ("temperature", "top_p", "min_p", "reasoning_effort")
        self.assertEqual({tuple(body[name] for name in fields) for body in seen}, {(1.0, 1.0, 0.005, "high")})
        seeds: dict[str, set[int]] = {}
        for body in seen:
            seeds.setdefault(body["messages"][0]["content"], set()).add(body["seed"])
        self.assertTrue(all(len(one) == 1 for one in seeds.values()))
        self.assertEqual(len(set.union(*seeds.values())), ITEMS, "and every question has a seed of its own")


class BeforeTest(PairedTest):
    def test_a_change_to_the_engine(self):
        with nemo(git_sha="old") as server:
            self.assertEqual(self.run_paired(server, "--compare", "none", "--label", "old", folder="old"), kit.OK)
            self.assertEqual([*self.results["arms"]], ["served"])
            self.assertIn("This report can be the one: give it to a later run with `--before`.", self.out)
        before = ("--compare", "none", "--before", self.scratch / "old", "--gate")

        with nemo(git_sha="new") as server:
            self.assertEqual(self.run_paired(server, *before), kit.OK, self.err)
        self.assertEqual(self.verdicts, {"answers@before": kit.PASS, "requests": kit.PASS})
        self.assertIn("**The answers did not get worse.** Of 36 questions, 0 were right before and are wrong now, and "
                      "0 the other way round (p = 1.0000). A loss of 21.1 points would have shown in 80 % of runs.",
                      self.out)
        self.assertIn("The run before, `old` of 20", self.out)
        self.assertNotIn("the same build", self.out)

        with nemo(git_sha="new", faults=["cache_hurts"]) as server:
            self.assertEqual(self.run_paired(server, *before), kit.GATE_FAILED, self.err)
        self.assertRegex(self.out, r"\*\*The answers got worse\*\*, in all suites together.* \d+ were right before and "
                                   r"are wrong now")
        self.assertEqual(self.verdicts["answers@before"], kit.FAIL)

        with nemo(git_sha="old") as server:
            self.assertEqual(self.run_paired(server, *before), kit.OK, self.err)
        self.assertIn("**That is the same build as now**", self.out)

    def test_a_change_that_makes_the_answers_better(self):
        with nemo(git_sha="old", faults=["cache_hurts"]) as server:
            self.run_paired(server, "--compare", "none", folder="old")
        with nemo(git_sha="new") as server:
            code = self.run_paired(server, "--compare", "none", "--before", self.scratch / "old/paired.json")
        self.assertIn("**The answers got better.**", self.out)
        self.assertEqual((code, self.verdicts["answers@before"]), (kit.OK, kit.PASS))

    def test_too_few_questions_never_say_that_all_is_well(self):
        with nemo() as server:
            self.run_paired(server, "--compare", "none", folder="old")
            args = ("--compare", "none", "--before", self.scratch / "old", "--must-see", 5, "--gate")
            self.assertEqual(self.run_paired(server, *args), kit.NOT_JUDGED)
        self.assertIn("**Not judged whether the answers got worse**: too few questions to see a loss of 5 points: "
                      "raise --items.", self.out)

    def test_a_run_that_was_not_like_this_one_is_refused(self):
        settings = model_settings.named("nemochonk-nano")

        def asked(*args) -> paired.Questions:
            return paired.Questions(paired.arguments([str(arg) for arg in (*SHORT, *args)]), settings)

        def report_of(questions: paired.Questions, arch: str = "nemochonk_nano", **config) -> str:
            rows = [{"id": item.id, "digest": item.digest, "right": True, "text": "t"} for item in questions.items]
            path = self.scratch / f"{len([*self.scratch.iterdir()])}.json"
            path.write_text(json.dumps({
                "label": "x", "started_unix": 0, "config": {**questions.config, "gsm8k": None, **config},
                "target": {"x_sparkplug": {"arch": arch}}, "results": {"arms": {"served": {"rows": rows, "facts": {}}}},
            }), encoding="utf-8")
            return str(path)

        here, changed = asked(), asked()
        changed.items[5] = dataclasses.replace(changed.items[5], expected=[])
        for path, said in (
            (report_of(asked("--seed", 2)), "`seed` was 2 there and is 1 here"),
            (report_of(asked("--effort", "high")), '`reasoning_effort` was "high" there and is "low" here'),
            (report_of(asked("--sampling", "stock")), "`sampling` was"),
            (report_of(asked("--streams", 4)), "`streams` was 4 there and is 8 here"),
            (report_of(asked("--document-tokens", 3000)), "`document_tokens` was 3000"),
            (report_of(here, profile="qwen4"), '`profile` was "qwen4"'),
            (report_of(here, max_tokens={"tools": 512}), "`max_tokens` for tools was 512"),
            (report_of(asked("--items", 8)), "tools-008 was not asked there"),
            (report_of(changed), "tools-005 was another question there: suites.py has changed since"),
            (report_of(here, arch="mock"), "one of the two runs is a dry run on the mock server"),
        ):
            with self.subTest(said):
                self.check_refused(path, here, said)
        self.check_refused(str(self.scratch / "nowhere"), here, "No such file")
        for content in ("", "[]", '{"config": {}}'):
            (self.scratch / "broken.json").write_text(content, encoding="utf-8")
            self.check_refused(str(self.scratch / "broken.json"), here, "not a report of paired_eval.py")

        # A longer run asked these questions too, and a field may be what is to be tried.
        for path in (report_of(asked("--items", 14)), report_of(asked("--extra-body", '{"x_new": 1}'))):
            self.assertEqual(len(paired.load_before(path, here, None, dry=False)["rows"]) >= 36, True)

    def test_an_earlier_report_is_looked_through_before_the_first_question(self):
        # What the page needs of it is needed when all has been asked, which is hours later.
        with nemo() as server:
            self.assertEqual(self.run_paired(server, "--compare", "none", folder="old"), kit.OK, self.err)
            whole = json.loads((self.scratch / "old/paired.json").read_text(encoding="utf-8"))
            asked = len(server.seen)
            for what, damage in (
                ("a row without its verdict", lambda one: one["results"]["arms"]["served"]["rows"][3].pop("right")),
                ("a row without its text", lambda one: one["results"]["arms"]["served"]["rows"][3].pop("text")),
                ("a row that is none", lambda one: one["results"]["arms"]["served"]["rows"].append("x")),
                ("no counts", lambda one: one["results"]["arms"]["served"].pop("facts")),
                ("no date", lambda one: one.update(started_unix=None)),
                ("a date that no calendar has", lambda one: one.update(started_unix=10**30)),
                ("no label", lambda one: one.pop("label")),
                ("no server", lambda one: one.update(target="old")),
                ("no fields", lambda one: one["config"].pop("extra_body")),
            ):
                with self.subTest(what):
                    damaged = json.loads(json.dumps(whole))
                    damage(damaged)
                    (self.scratch / "old/paired.json").write_text(json.dumps(damaged), encoding="utf-8")
                    self.assertEqual(self.run_paired(server, "--before", self.scratch / "old"), kit.USAGE)
                    self.assertIn("not a report of paired_eval.py with its first arm finished", self.err)
            for text in ("[" * 100_000, json.dumps(whole)[:-20]):
                (self.scratch / "old/paired.json").write_text(text, encoding="utf-8")
                self.assertEqual(self.run_paired(server, "--before", self.scratch / "old"), kit.USAGE)
            self.assertEqual(len(server.seen), asked, "nothing was asked for any of them")

    def test_the_first_difference_is_the_one_that_is_named(self):
        settings = model_settings.named("nemochonk-nano")
        here, there = (paired.Questions(paired.arguments([*map(str, SHORT), *more]), settings)
                       for more in ((), ("--seed", "2", "--streams", "4", "--effort", "high")))
        report = {"config": there.config, "target": {}, "results": {"arms": {"served": {"rows": []}}}}
        self.assertEqual(paired.unlike(report, here, None, dry=False), "`seed` was 2 there and is 1 here")

    def check_refused(self, path: str, here: paired.Questions, said: str) -> None:
        with self.assertRaisesRegex(kit.UsageError, said):
            paired.load_before(path, here, None, dry=False)


class RefusedTest(PairedTest):
    def test_what_is_known_to_fail_is_refused_before_the_first_question(self):
        own = self.scratch / "own.json"
        settings = json.loads((model_settings.FOLDER / "nemochonk-nano.json").read_text(encoding="utf-8"))
        del settings["suites"]["quote"]
        own.write_text(json.dumps(settings), encoding="utf-8")
        for server, args, said in (
            ({}, ("--streams", 16), "the server runs 8 requests at once: give --streams that many"),
            ({"max_model_len": 3000}, (), "the server takes 3000 tokens: choose a smaller --document-tokens"),
            ({}, ("--effort", "medium"), "--effort medium: NemoChonk-Nano knows low, high and max"),
            ({}, ("--profile", own), "the suite quote does not apply to NemoChonk-Nano"),
            ({"arch": "tiny_fixture"}, (), "no settings are known for tiny_fixture: name some with --profile"),
            ({"recipe": "w4-custom"}, (), "`w4-custom` is not a judged recipe of NemoChonk-Nano"),
            ({"arch": "qwen4_moe", "recipe": "int4-fp8"}, (), "out of the stock-only scope. --reference-only runs it"),
            ({}, ("--extra-body", '{"x_mtp_k": 1}'), "x_mtp_k is set by the runs themselves"),
            ({}, ("--extra-body", '{"model": "other"}'), "model is set by the runs themselves"),
            ({}, ("--extra-body", '{"stream_options": {}}'), "stream_options is set by the runs themselves"),
            ({"max_model_len": 3000}, ("--document-tokens", 500),
             "the server takes 3000 tokens: leave out `quote`, whose documents have 2,016 at least"),
            *(({}, ("--must-see", points), "--must-see: ") for points in ("0", "-1", "nan", "inf", "100.5", "all")),
            ({}, ("--gsm8k", own, "--extra-body", '{"ignore_eos": true}'), "does not take ignore_eos"),
            ({}, ("--compare", "k,speed"), "there is no speed"),
            ({}, ("--gsm8k", "test.jsonl", "--prod-bench", "no-such-tool"), "no-such-tool: there is no such program"),
            ({}, ("--gsm8k", "test.jsonl", "--prod-bench", sys.executable), "test.jsonl: No such file"),
            ({}, ("--gsm8k", own, "--prod-bench", sys.executable), "questions, not 300"),
        ):
            with self.subTest(said), nemo(**server) as running:
                self.assertEqual(self.run_paired(running, *args), kit.USAGE)
                self.assertIn(said, self.err)
                self.assertEqual(running.seen, [])

    def test_prod_bench_cannot_ask_over_https(self):
        args = paired.arguments(["--gsm8k", "test.jsonl"])
        settings = model_settings.named("nemochonk-nano")
        for scheme, refused in (("http", False), ("https", True)):
            entry = {"id": "m", "x_sparkplug": {"arch": "nemochonk_nano", "recipe": "w25-int4-mxfp8"}}
            target = kit.Target(kit.Client(f"{scheme}://host"), entry)
            with self.assertRaisesRegex(kit.UsageError, "http:// only") if refused else contextlib.nullcontext():
                self.assertIsNone(paired.check_server(target, args, settings))

    def test_a_recipe_for_reference_only_runs_and_is_not_judged(self):
        with nemo(arch="qwen4_moe", recipe="int4-fp8", mtp_k=0, faults=["cache_hurts"]) as server:
            args = ("--reference-only", "--compare", "cache", "--suites", "json")
            self.assertEqual(self.run_paired(server, *args), kit.OK, self.err)
            self.assertEqual(self.run_paired(server, *args, "--gate"), kit.NOT_JUDGED)
        self.assertEqual(set(self.verdicts.values()), {kit.UNJUDGED})
        self.assertIn("for reference only: `int4-fp8` is not a judged recipe", self.reasons["answers@cache"])
        self.assertIn("**Answers are lost** with the prefix cache.", self.out, "it is said all the same")


class TroubleTest(PairedTest):
    def failing(self, arm: str, *ids: str):
        """``ask``, with the requests of one arm failing: all of them, or those of some questions."""
        ask, self.sent = paired.ask, []

        def one(target, questions, way, item):
            if way.name == arm and (not ids or item.id in ids):
                self.sent.append(item.id)
                if len(self.sent) > paired.GIVE_UP:
                    time.sleep(0.2)  # So the run has time to notice that the server is dead.
                row = {"id": item.id, "kind": item.kind, "digest": item.digest, "right": False}
                return {**row, "error": "HTTP 500"}, {}
            return ask(target, questions, way, item)

        return mock.patch.object(paired, "ask", one)

    def test_a_failed_request_fails_the_run_and_nothing_is_made_of_its_answer(self):
        with nemo() as server, self.failing("k0", "json-003"):
            self.assertEqual(self.run_paired(server, "--compare", "k"), kit.GATE_FAILED, self.err)
        self.assertEqual(self.verdicts, {"answers@k": kit.PASS, "same-text@k": kit.PASS, "requests": kit.FAIL})
        self.assertEqual(self.reasons["requests"], "in k0; the first was json-003: HTTP 500")
        self.assertEqual(self.results["compared"]["k"]["all"]["items"], 35)
        with nemo() as server, self.failing("served", "json-003"):
            self.assertEqual(self.run_paired(server, "--compare", "k"), kit.GATE_FAILED, self.err)
        self.assertEqual(self.results["compared"]["k"]["all"]["lost"], ["json-003"], "users would not have got it")
        self.assertIn("| with drafts | json-003 | HTTP 500 |", self.out)

    def test_a_server_that_dies_costs_only_what_was_not_asked_yet(self):
        with nemo() as server, self.failing("cold"):
            self.assertEqual(self.run_paired(server), kit.RUN_FAILED)
        self.assertIn("**The run stopped before its end**: 16 requests failed in a row, the last with HTTP 500.",
                      self.out)
        self.assertLess(len(self.sent), len(QUESTIONS), "the rest is not sent to a dead server")
        self.assertEqual([*self.results["arms"]], ["served", "held", "k0"])
        self.assertEqual((self.verdicts["answers@k"], self.verdicts["answers@constraint"]), (kit.PASS, kit.PASS))
        for axis in ("cache", "streams"):
            self.assertEqual(self.reasons[f"answers@{axis}"], "the run stopped before it")
        with nemo() as server, self.failing("served"):
            self.assertEqual(self.run_paired(server, folder="none"), kit.RUN_FAILED)
        self.assertEqual(self.out, "", "a run without one whole arm has nothing to report")

    def test_an_interrupted_run_reports_what_it_has(self):
        run_arm = paired.run_arm

        def interrupted(target, questions, arm, *rest):
            if arm.name == "k0":
                raise KeyboardInterrupt
            return run_arm(target, questions, arm, *rest)

        with nemo() as server, mock.patch.object(paired, "run_arm", interrupted):
            self.assertEqual(self.run_paired(server, "--compare", "k", "--suites", "json"), 130)
        self.assertIn("**The run stopped before its end**: interrupted.", self.out)
        self.assertEqual(self.reasons["answers@k"], "the run stopped before it")

    def test_what_goes_wrong_for_no_known_reason_does_not_cost_what_is_known(self):
        run_arm = paired.run_arm

        def broken(target, questions, arm, *rest):
            if arm.name == "k0":
                raise LookupError("nobody thought of this")
            return run_arm(target, questions, arm, *rest)

        with nemo() as server, mock.patch.object(paired, "run_arm", broken):
            with self.assertRaisesRegex(LookupError, "nobody thought of this"):
                self.run_paired(server, "--compare", "k", "--suites", "json")
        report = self.report("paired")["results"]
        self.assertEqual(([*report["arms"]], report["stopped"]), (["served"], "nobody thought of this"))

    def test_a_disk_that_fills_up_costs_only_what_was_not_asked_yet(self):
        enter = paired.Journal.__enter__

        def small(journal):
            write = enter(journal).sink.write

            def until_full(line: bytes) -> int:
                if b'"arm": "k0"' in line:
                    raise OSError(errno.ENOSPC, "No space left on device")
                return write(line)

            journal.sink.write = until_full
            return journal

        with nemo() as server, mock.patch.object(paired.Journal, "__enter__", small):
            self.assertEqual(self.run_paired(server, "--compare", "k", "--suites", "json"), kit.RUN_FAILED)
        said = f"{self.scratch / 'out/paired.jsonl'} could not be written: No space left on device"
        self.assertEqual((self.results["stopped"], [*self.results["arms"]]), (said, ["served"]))
        self.assertIn(f"**The run stopped before its end**: {said}", self.out)

    def test_replies_that_have_no_place_to_go_are_an_error_before_the_first_question(self):
        (self.scratch / "out/paired.jsonl").mkdir(parents=True)
        with nemo() as server:
            self.assertEqual(self.run_paired(server, "--compare", "none"), kit.USAGE)
            self.assertRegex(self.err, "error: .*/out/paired.jsonl: Is a directory")
            self.assertEqual((server.seen, self.out), ([], ""))

    def answered(self, body, suite: str = "json", arm: str = "cold") -> tuple[dict, dict]:
        """The row and the message for one question that the server answers like this."""
        settings = model_settings.named("nemochonk-nano")
        questions = paired.Questions(paired.arguments(["--items", "1", "--suites", suite]), settings)
        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m"})
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        with mock.patch.object(kit.Client, "post", return_value=kit.Reply(200, {}, body, 0.1)):
            return paired.ask(target, questions, paired.ARMS[arm], questions.items[0])

    @staticmethod
    def right(finish: str | None = "stop", **more) -> dict:
        """A completion with the right answer to the first question of ``json``."""
        message = {"role": "assistant", "content": suites.build("json", count=1)[0].solution()["content"]}
        return {"choices": [{"index": 0, "message": message, "finish_reason": finish}], **more}

    def test_a_reply_that_is_no_chat_completion(self):
        for message in (
            None, "x", {"content": ["x"]}, {"content": 5}, {"content": {"text": "x"}}, {"content": False},
            {"content": None, "tool_calls": {"function": {"name": "f"}}}, {"tool_calls": ["f"]}, {"tool_calls": [None]},
            {"tool_calls": [{"function": "f"}]}, {"tool_calls": [{"function": {"name": ["f"], "arguments": "{}"}}]},
            {"tool_calls": [{"function": {"name": "f", "arguments": None}}]},
            {"tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]},
        ):
            with self.subTest(message):
                row, said = self.answered({"choices": [{"message": message, "finish_reason": "stop"}]})
                self.assertEqual((row["right"], said), (False, {}))
                self.assertIn("is not a chat completion", row["error"])
        for body in (b"[]", b'{"choices": []}', b'{"choices": {"0": 1}}', b"Bad Gateway", b"[" * 200_000,
                     b'{"choices": [{"message": {"content": NaN}}]}'):
            row, said = self.answered(body)
            self.assertEqual((row["right"], said), (False, {}))
            self.assertRegex(row["error"], "is not a chat completion|is not JSON")

    def test_a_request_that_the_server_gave_up_failed_whatever_it_had_written(self):
        self.assertTrue(self.answered(self.right())[0]["right"])
        self.assertTrue(self.answered(self.right(error=None))[0]["right"])
        for answer, said in (
            (self.right("abort"), "the server gave the request up (finish_reason `abort`)"),
            (self.right("error"), "the server gave the request up (finish_reason `error`)"),
            (self.right(error={"message": "device lost"}), 'the reply carried an error: {"message": "device lost"}'),
        ):
            for arm in ("cold", "held"):
                row, message = self.answered(answer, arm=arm)
                self.assertEqual((row["right"], row["error"], message), (False, said, {}))

    def test_what_a_model_writes_is_judged_however_odd_it_is(self):
        deep, long = "[" * 3000 + "]" * 3000, "9" * 5000
        for arguments in (deep, "[" * 200_000, '{"a": NaN}', '{"a": 1e999}', long):
            call = {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}
            choice = {"message": {"content": None, "tool_calls": [call]}, "finish_reason": "tool_calls"}
            for arm in ("cold", "held"):
                row, message = self.answered({"choices": [choice]}, "tools", arm)
                self.assertEqual((row["right"], row.get("error"), message["tool_calls"]), (False, None, [call]))
                self.assertIn(row["reason"], ("arguments are not JSON", "wrong function"))
                self.assertEqual(bool(row.get("broken")), arm == "held")
        half = self.answered({"choices": [{"message": {"content": "\ud83d"}, "finish_reason": "stop"}]})[0]
        self.assertEqual(half["reason"], "not JSON")

    def test_a_usage_that_is_not_one_is_left_out_of_the_sums(self):
        counts = ("prompt_tokens", "completion_tokens", "cached_tokens")
        for usage, said in (
            ([1], "`usage` is [1], not an object"), ("9", '`usage` is "9", not an object'),
            ({"prompt_tokens": "9", "completion_tokens": [5], "prompt_tokens_details": 4},
             "`usage.prompt_tokens_details` is 4, not an object"),
            ({"prompt_tokens": 9, "completion_tokens": True}, "`usage.completion_tokens` is true, not a count"),
            ({"prompt_tokens": -9, "prompt_tokens_details": {"cached_tokens": 4.5}},
             "`usage.prompt_tokens` is -9, not a count"),
        ):
            row, _ = self.answered(self.right(usage=usage))
            self.assertIn(f"the reply is not a chat completion: {said}", row["error"])
            self.assertEqual((row["right"], row.keys() & {*counts}), (False, set()))
        whole = {"prompt_tokens": 9, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 4}}
        for usage, said in ((None, [None, None, None]), (whole, [9, 5, 4])):
            row, _ = self.answered(self.right(usage=usage))
            self.assertEqual((row["right"], [row[name] for name in counts]), (True, said))


# --- Pairing and judging ------------------------------------------------------------------------


def rows(*right: bool | None, suite: str = "tools") -> list[dict]:
    """Rows of a suite. ``None`` is a request that failed."""
    return [{"id": f"{suite}-{i:03}", "right": bool(one), "text": "t", **({"error": "cut"} if one is None else {})}
            for i, one in enumerate(right)]


FACTS = {"streams": 8, "drafted": 500, "mean_batch": 7.5, "prompt_tokens": 1000, "cached_tokens": 990}


class PairingTest(unittest.TestCase):
    def test_who_is_lost_and_who_is_gained(self):
        plain, changed = rows(True, True, False, None, True, False), rows(True, False, True, True, None, False)
        found = paired.pair(plain, changed, 0.05)
        self.assertEqual((found["lost"], found["gained"]), (["tools-001", "tools-004"], ["tools-002"]))
        self.assertEqual((found["items"], found["plain_right"], found["changed_right"]), (5, 3, 2))
        self.assertEqual((found["p"], found["worse"], found["better"]), (1.0, False, False))
        self.assertIsNone(found["visible_loss"], "five questions can show nothing")

    def test_what_changes_sides_both_ways_hides_a_loss(self):
        still = paired.pair(rows(*[True] * 240), rows(*[True] * 240), 0.05)["visible_loss"]
        restless = paired.pair(rows(*[True, False] * 12, *[True] * 216), rows(*[False, True] * 12, *[True] * 216), 0.05)
        self.assertAlmostEqual(still, kit.detectable_loss(240, 0, 0.05))
        self.assertAlmostEqual(restless["visible_loss"], kit.detectable_loss(240, 12 / 240, 0.05))
        self.assertGreater(restless["visible_loss"], 2 * still)

    def test_a_loss_is_more_than_chance_from_six_on(self):
        for lost, worse in ((5, False), (6, True)):
            found = paired.pair(rows(*[True] * 100), rows(*[False] * lost, *[True] * (100 - lost)), 0.05)
            other = paired.pair(rows(*[False] * lost, *[True] * (100 - lost)), rows(*[True] * 100), 0.05)
            self.assertEqual((found["worse"], found["better"]), (worse, False))
            self.assertEqual((other["worse"], other["better"]), (False, worse))
            for one in (found, other):
                self.assertEqual(one["visible_loss"] is None, worse, "it is for runs that found no difference")

    def test_a_text_that_changed_is_told_from_one_that_never_came(self):
        plain, changed = rows(True, True, True), rows(True, True, None)
        changed[0]["text"] = "u"
        self.assertEqual(paired.pair(plain, changed, 0.05)["changed_text"], ["tools-000"])

    def test_a_text_that_never_came_is_not_the_same(self):
        for changed, value, verdict in (
            ([True] * 100, "100 of 100", kit.PASS), ([True] * 60 + [None] * 40, "60 of 60", kit.PASS),
            ([None] * 100, "0 of 0", kit.UNJUDGED), ([], "0 of 0", kit.UNJUDGED),
        ):
            more = {"requests": 200, "failed": 0, "refusals": 0, "completion_tokens": 9, "wall_s": 1.0}
            served = {"rows": rows(*changed), "facts": {**FACTS, **more}}
            with mock.patch.object(kit, "log"):
                without = {"rows": rows(*[True] * 100), "facts": {**FACTS, "drafted": 0}}
                found = paired.compare(paired.AXES["k"], without, served)
            gate = paired.judge_text(paired.AXES["k"], found, None)
            self.assertEqual((gate.value, gate.verdict), (f"{value} texts are the same", verdict))
            page = paired.render("", {"server": "sparkplug"}, {"served": served}, {"k": found}, {}, None)
            self.assertIn(f"| {value} |", page)

    def judged(self, axis: str, plain: list, changed: list, facts=None, off=None) -> kit.Gate:
        with mock.patch.object(kit, "log"):
            found = paired.compare(paired.AXES[axis], {"rows": plain, "facts": facts or {**FACTS, "drafted": 0}},
                                   {"rows": changed, "facts": FACTS})
        return paired.judge(paired.AXES[axis], found, 5.0, off)

    def test_a_loss_in_one_suite_is_not_made_up_for_by_the_others(self):
        plain = rows(*[True] * 120) + rows(*[False] * 8, *[True] * 112, suite="json")
        changed = rows(*[False] * 8, *[True] * 112) + rows(*[True] * 120, suite="json")
        gate = self.judged("k", plain, changed)
        self.assertEqual((gate.verdict, gate.reason), (kit.FAIL, "answers were lost in tools"))
        self.assertIn("240 questions, lost 8, gained 8, p = 1.0000", gate.value)
        # Six are more than chance in a run of one suite (p = 0.031), and not in one of two, which is tested at 0.025.
        plain = rows(*[True] * 120) + rows(*[False] * 6, *[True] * 114, suite="json")
        changed = rows(*[False] * 6, *[True] * 114) + rows(*[True] * 120, suite="json")
        self.assertEqual(self.judged("k", plain, changed).verdict, kit.UNJUDGED)

    def test_the_verdicts(self):
        good, bad = [True] * 200, [False] * 20 + [True] * 180
        drafted = {**FACTS, "drafted": 40}
        for expected, reason, plain, changed, facts, off in (
            (kit.PASS, None, good, good, None, None),
            (kit.PASS, None, bad, good, None, None),
            (kit.FAIL, "answers were lost in all suites together and tools", good, bad, None, None),
            (kit.FAIL, "answers were lost", good, bad, drafted, None),
            (kit.UNJUDGED, "the server drafted 40 tokens", good, good, drafted, None),
            (kit.UNJUDGED, "too few questions to see a loss of 5 points", good[:100], good[:100], None, None),
            (kit.UNJUDGED, "too few questions to see a loss of 5 points", [], [], None, None),
            (kit.UNJUDGED, "only 3 answers were right to begin with", [i < 3 for i in range(200)],
             [i < 3 for i in range(200)], None, None),
            (kit.UNJUDGED, "a dry run", good, bad, None, "a dry run"),
        ):
            gate = self.judged("k", rows(*plain), rows(*changed), facts, off)
            self.assertEqual(gate.verdict, expected, gate)
            self.assertIn(reason or "", gate.reason or "")
        same, better = self.judged("k", rows(*good), rows(*good)), self.judged("k", rows(*bad), rows(*good))
        self.assertIn("a loss of 3.9 points would show in 80 % of runs", same.value)
        self.assertIn("lost 0, gained 20, p < 0.0001: better, and more than chance", better.value)

    def test_a_held_reply_that_breaks_its_schema_fails_the_run(self):
        target = kit.Target(kit.Client("http://127.0.0.1:9"), {"id": "m", "owned_by": "sparkplug"})
        held = rows(True, True, False, suite="json")
        for broken, verdict, reason in ((None, kit.PASS, None),
                                        ("`name` is missing", kit.FAIL, "json-002: `name` is missing")):
            held[2]["broken"] = broken
            arms = {"held": {"rows": held, "facts": {"failed": 0, "requests": 6}}}
            conforms, requests = paired.judge_all(target, arms, {}, {}, 5.0, None)
            self.assertEqual((conforms.id, conforms.verdict, conforms.reason), ("conforms@constraint", verdict, reason))
            self.assertEqual((requests.id, requests.verdict), ("requests", kit.PASS))
            self.assertEqual(conforms.value, f"{int(broken is None)} of 1 do", "the others were cut off")
        del held[2]["broken"]
        conforms, _ = paired.judge_all(target, arms, {}, {}, 5.0, None)
        self.assertEqual((conforms.value, conforms.verdict), ("0 of 0 do", kit.UNJUDGED))
        self.assertEqual(conforms.reason, "no reply was whole")

    def test_an_axis_without_a_loss_is_called_worse_in_5_percent_of_runs_at_most(self):
        # Each test errs on the side of a loss in half of its alpha at most, and those of an axis add up to 0.05.
        for items, churn in ((240, 0.01), (240, 0.1), (720, 0.02), (720, 0.2)):
            for alpha in (paired.ALPHA, paired.ALPHA / 3):
                self.assertLessEqual(kit.chance_to_see(0.0, items, churn, alpha), alpha / 2)

    def test_an_arm_has_to_be_what_its_name_says(self):
        def with_cache(facts: dict) -> dict:
            given = {**FACTS, **facts}
            return {**given, "cache_evidence": paired.cache_evidence([given])}

        for axis, facts, said in (
            ("k", {}, None),
            ("k", {"drafted": 0}, "the engine drafted nothing on its own"),
            ("k", {"drafted": None}, "the server does not say how many tokens it drafts"),
            ("streams", {}, None),
            ("streams", {"mean_batch": 2.5}, "only 2.50 requests ran at once on average, not 8"),
            ("streams", {"mean_batch": None}, "the server does not say how many requests it runs at once"),
            ("cache", {}, None),
            ("cache", {"cached_tokens": 640}, "only 64 % of the prompts came from the cache"),
            ("constraint", {}, None),
        ):
            self.assertEqual(paired.lacking(axis, with_cache(facts)), said)
        for axis, facts, said in (
            ("k", {"drafted": 0}, None), ("k", {}, "the server drafted 500 tokens although it was asked for none"),
            ("streams", {"mean_batch": 1.0}, None),
            ("streams", {"mean_batch": 1.4},
             "1.40 requests ran at once in the arm of one: the server had other clients"),
            ("k", {"drafted": None},
             "the server did not say afterwards how many tokens it had drafted: was it started anew?"),
            ("streams", {"mean_batch": None},
             "the server did not say afterwards how many requests it had run at once: was it started anew?"),
            ("cache", {"cached_tokens": 0}, None),
            ("cache", {}, "990 tokens came from the cache although it was to be passed by"),
        ):
            self.assertEqual(paired.spoiled(axis, with_cache(facts)), said)

    def test_a_question_drawn_at_the_servers_own_temperature_has_a_seed(self):
        settings = model_settings.named("nemochonk-nano")
        args = paired.arguments(["--items", "1", "--suites", "json", "--sampling", "stock"])
        for sampling, seeded in (({"top_p": 0.9}, True), ({"temperature": 0.7}, True), ({"temperature": 0}, False)):
            questions = paired.Questions(args, dataclasses.replace(settings, sampling=sampling))
            body = questions.body(questions.items[0], paired.ARMS["served"])
            self.assertEqual(("seed" in body, {name: body[name] for name in sampling}), (seeded, sampling))


# --- What a run takes, and GSM8K ----------------------------------------------------------------


class PlanTest(PairedTest):
    def planned(self, *args) -> dict[str, list[str]]:
        self.assertEqual(self.run_tool(paired, "--plan", *args), kit.OK, self.err)
        cells = [[cell.strip() for cell in line.split("|")[1:-1]] for line in self.out.splitlines() if line[:1] == "|"]
        return {row[0]: row[3:] for row in cells[2:]}

    def test_a_plan_counts_requests_and_tokens_without_a_server(self):
        whole = self.planned()
        self.assertEqual({arm: row[0] for arm, row in whole.items()}, {
            "served": "1,440", "held": "960", "k0": "1,440", "cold": "720", "alone": "1,440", "all": "6,000",
        })
        self.assertEqual(whole["served"][3:], ["219,600", "737,280"], "720 answers of 305 tokens, or of 1,024")
        read = {arm: int(row[1].replace(",", "")) for arm, row in whole.items()}
        self.assertGreater(read["cold"], 2 * read["served"], "without the cache every document is read twelve times")
        self.assertEqual([*self.planned("--compare", "none")], ["served", "all"])
        # Its file leaves out `k`. A constraint applies to it as to the others.
        self.assertEqual([*self.planned("--profile", "qwen4")], ["served", "held", "cold", "alone", "all"])
        self.assertEqual(self.planned("--compare", "none", "--gsm8k", "test.jsonl")["all"][0], "1,740")

    def test_a_plan_for_one_stream_leaves_out_the_arm_that_a_run_skips(self):
        """It counted `alone`, 1,440 requests of 6,000: a run with --streams 1 skips that arm, "--streams is 1"."""
        alone = self.planned("--streams", 1)
        self.assertEqual({arm: row[0] for arm, row in alone.items()}, {
            "served": "1,440", "held": "960", "k0": "1,440", "cold": "720", "all": "4,560",
        })
        self.assertIn("alone", self.planned("--streams", 2))

    def test_what_a_run_is_like_unless_told_otherwise(self):
        usual = paired.arguments([])
        self.assertEqual((usual.items, usual.streams, usual.sampling, usual.must_see), (240, 8, "greedy", 5.0))
        self.assertEqual((usual.suites, usual.compare), ([*suites.SUITES], [*model_settings.COMPARISONS]))

    def test_the_document_has_the_figures_of_the_plan(self):
        text = (TOOLS.parents[1] / "docs" / "EVAL_HARNESS.md").read_text(encoding="utf-8")
        for compared in ("none", "k,streams,cache", "k,streams,cache,constraint"):
            requests, read, alone, thought, most = (
                int(cell.replace(",", "")) for cell in self.planned("--compare", compared)["all"]
            )
            row = f"| {requests:,} | {round(read, -3):,} | {round(alone, -3):,}–{round(thought, -3):,} | {most:,} |"
            self.assertIn(row, text, compared)


PROD_BENCH = '''#!{python} -I
"""Stands in for prod-bench: writes rows as its `gsm8k` does, and what it was asked."""
import json, os, sys
from pathlib import Path

given = dict(zip(sys.argv[2::2], sys.argv[3::2]))
with Path(sys.argv[0]).with_name("asked.jsonl").open("a") as file:
    file.write(json.dumps({{**given, "command": sys.argv[1], "key": os.environ.get("PROD_BENCH_API_KEY")}}) + "\\n")
if given["--gsm8k-max-tokens"] == "7":
    sys.exit("the server is gone")
drafts = json.loads(given.get("--extra-body", "{{}}")).get("x_mtp_k") != 0
with open(given["--out-jsonl"], "w") as file:
    for idx in range(int(given["--gsm8k-limit"])):
        right = not (drafts and idx < 9)
        row = {{
            "idx": idx, "gold": "4", "pred": "4" if right else None if idx else "5", "correct": right,
            "finish_reason": "stop", "truncated": False, "completion_tokens": 100, "content": "4" if right else "",
            "reasoning_len": 10,
        }}
        if idx == 19 and not drafts:
            row.update(pred=None, correct=False, finish_reason="error", completion_tokens=0, content="", error="boom")
        file.write(json.dumps(row) + "\\n")
'''


class Gsm8kTest(PairedTest):
    def setUp(self):
        super().setUp()
        self.binary = self.scratch / "prod-bench"
        self.binary.write_text(PROD_BENCH.format(python=sys.executable), encoding="utf-8")
        self.binary.chmod(0o755)
        self.dataset = self.scratch / "test.jsonl"
        self.dataset.write_text('{"question": "2 + 2?", "gold": "4"}\n' * 20, encoding="utf-8")
        self.args = ("--suites", "json", "--gsm8k", self.dataset, "--prod-bench", self.binary, "--gsm8k-items", 20)

    def test_prod_bench_asks_and_scores_and_the_rows_are_paired(self):
        with nemo(api_key="secret") as server:
            args = (*self.args, "--compare", ",".join(SWITCHES), "--api-key", "secret", "--extra-body", '{"x_new": 1}')
            self.assertEqual(self.run_paired(server, *args), kit.GATE_FAILED, self.err)
        found = self.results["compared"]["k"]
        gsm8k = found["suites"]["gsm8k"]
        self.assertEqual((gsm8k["items"], len(gsm8k["lost"]), gsm8k["gained"]), (19, 9, []), "one failed: no evidence")
        self.assertEqual(self.reasons["requests"], "in k0; the first was gsm8k-019: boom")
        self.assertEqual(self.reasons["answers@k"], "answers were lost in all suites together and gsm8k")
        self.assertEqual([*self.results["compared"]["cache"]["suites"]], ["json"], "GSM8K has no document to keep")
        self.assertIn("| with drafts | gsm8k-000 | wrong answer: 5, not 4 |", self.out)
        self.assertIn("| with drafts | gsm8k-001 | no answer: None, not 4 |", self.out)
        self.assertEqual(self.results["arms"]["served"]["facts"]["requests"], 24 + 20)
        asked = [json.loads(line) for line in (self.scratch / "asked.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(one["--extra-body"], one["--gsm8k-concurrency"]) for one in asked],
                         [('{"x_new": 1}', "8"), ('{"x_new": 1, "x_mtp_k": 0}', "8"), ('{"x_new": 1}', "1")])
        for one in asked:
            self.assertEqual((one["command"], one["key"], one["--url"]), ("gsm8k", "secret", server.url))
            self.assertEqual(one["--gsm8k-limit"], "20")
        self.assertTrue((self.scratch / "out" / "gsm8k-k0.jsonl").exists(), "prod-bench's own rows are kept")

    def with_budget(self, max_tokens: int) -> Path:
        """The baseline's settings with another budget for an answer of GSM8K."""
        settings = json.loads((model_settings.FOLDER / "nemochonk-nano.json").read_text(encoding="utf-8"))
        settings["suites"]["gsm8k"] = max_tokens
        path = self.scratch / "nemochonk-nano.json"
        path.write_text(json.dumps(settings), encoding="utf-8")
        return path

    def test_an_earlier_run_is_compared_on_the_gsm8k_that_it_was_asked(self):
        old, again = self.scratch / "old", (*self.args, "--compare", "none", "--before", self.scratch / "old")
        with nemo() as server:
            self.run_paired(server, *self.args, "--compare", "none", folder="old")
            self.assertEqual(self.run_paired(server, *again), kit.OK, self.err)
            self.assertEqual([*self.results["compared"]["before"]["suites"]], ["json", "gsm8k"])
            self.assertNotIn("GSM8K was not asked", self.out)

            self.assertEqual(self.run_paired(server, *again, "--profile", self.with_budget(512)), kit.USAGE)
            self.assertIn(f"--before {old / 'paired.json'}: `max_tokens` for gsm8k was 1024", self.err)
            self.dataset.write_text('{"question": "3 + 3?", "gold": "6"}\n' * 20, encoding="utf-8")
            self.assertEqual(self.run_paired(server, *again), kit.USAGE)
            self.assertIn("GSM8K was another file there", self.err)

            self.run_paired(server, "--suites", "json", "--compare", "none", folder="old")
            self.assertEqual(self.run_paired(server, *again), kit.OK, self.err)
        self.assertEqual([*self.results["compared"]["before"]["suites"]], ["json"])
        self.assertIn("GSM8K was not asked then, so this comparison leaves it out.", self.out)

    def gsm8k(self, count: int) -> paired.Gsm8k:
        args = paired.arguments([str(arg) for arg in (*self.args[:-1], count)])
        return paired.Gsm8k(args, 1024, self.scratch)

    @staticmethod
    def line(idx, **more) -> bytes:
        usual = {
            "idx": idx, "gold": "4", "pred": "4", "correct": True, "finish_reason": "stop", "truncated": False,
            "completion_tokens": 100, "content": "4", "reasoning_len": 10,
        }
        return json.dumps({**usual, **more}).encode() + b"\n"

    def test_a_request_that_failed_is_no_answer_whatever_its_row_says(self):
        rows = self.gsm8k(6).read(b"\n".join([
            self.line(5), self.line(4, finish_reason="abort"), self.line(3, finish_reason=None, error="cut"),
            self.line(2, finish_reason="error"), self.line(1, error=""), self.line(0, completion_tokens="9"),
        ]))
        self.assertEqual([(row["id"], row["right"], row.get("error")) for row in rows], [
            ("gsm8k-000", True, None), ("gsm8k-001", False, 'the reply carried an error: ""'),
            ("gsm8k-002", False, "the server gave the request up (finish_reason `error`)"), ("gsm8k-003", False, "cut"),
            ("gsm8k-004", False, "the server gave the request up (finish_reason `abort`)"), ("gsm8k-005", True, None),
        ])
        self.assertIsNone(rows[0]["completion_tokens"])

    def test_rows_that_cannot_be_paired_are_refused(self):
        lacking = json.loads(self.line(1))
        del lacking["gold"]
        for second, said in (
            (self.line(0), "wrote two rows for question 0"), (b"", "wrote 1 rows, not 2"),
            (self.line(1) + self.line(2), "wrote 3 rows, not 2"),
            (self.line(1)[:40], "wrote no row in line 2: {\"idx\": 1"),
            (b"[1]", r"wrote no row in line 2: \[1\]"), (b"\xff", "wrote no row in line 2"),
            (json.dumps(lacking).encode(), "wrote no row in line 2"), (self.line("1"), "wrote no row in line 2"),
            (self.line(-1), "wrote no row in line 2"), (self.line(1, correct="yes"), "wrote no row in line 2"),
        ):
            with self.subTest(said, second=second[:40]), self.assertRaisesRegex(kit.RunFailed, said):
                self.gsm8k(2).read(self.line(0) + second)

    def test_a_prod_bench_that_does_not_do_its_work(self):
        target = kit.Target(kit.Client("http://127.0.0.1:9", timeout=0.3), {"id": "m"})
        gsm8k = self.gsm8k(2)
        command = gsm8k.command(target, paired.ARMS["served"], 8, self.scratch / "rows")
        self.assertEqual(command[command.index("--request-timeout") + 1], "1", "0 seconds are no time at all")
        (self.scratch / "gsm8k-served.jsonl").write_bytes(self.line(0) + self.line(1))
        for script, said in (
            (f"#!{sys.executable}\n", "prod-bench gsm8k wrote no rows: .*No such file"),
            (f"#!{sys.executable}\nimport sys; sys.stderr.buffer.write(b'caf\\xe9'); sys.exit(3)",
             "ended with exit code 3 and said: caf\ufffd"),
            ("\x7fELF, but for another machine", "prod-bench gsm8k could not be run: .*Exec format error"),
        ):
            self.binary.write_text(script, encoding="utf-8")
            with self.subTest(said), mock.patch.object(kit, "log"), self.assertRaisesRegex(kit.RunFailed, said):
                gsm8k.run(target, paired.ARMS["served"], 8)
        earlier = self.scratch / "gsm8k-served.jsonl"
        self.assertFalse(earlier.exists(), "or the rows of an earlier run would be taken for its own")

    def test_a_prod_bench_that_fails_is_quoted(self):
        with nemo() as server:
            args = (*self.args, "--compare", "none", "--profile", self.with_budget(7))
            self.assertEqual(self.run_paired(server, *args), kit.RUN_FAILED)
        self.assertIn("prod-bench gsm8k ended with exit code 1 and said: the server is gone", self.err)


class ProcessTest(HarnessTest):
    def test_a_dry_run_from_the_shell(self):
        server = self.start(
            "tests/mock_openai.py", "--port", 0, "--suites", "--items", ITEMS, "--wrong", 10, "--step-ms", 0.5,
        )
        url = server.stdout.readline().strip()
        args = ("--url", url, "--items", ITEMS, "--out-dir")
        out, err = self.start("paired_eval.py", *args, "one", "--compare", "none").communicate(timeout=60)
        self.assertIn("**Whether the answers got worse takes a run from before the change**", out, err)
        process = self.start("paired_eval.py", *args, "two", "--before", "one", "--gate")
        out, err = process.communicate(timeout=60)
        self.assertEqual(process.returncode, kit.NOT_JUDGED, err)
        self.assertIn("**Not judged whether the answers got worse**: a dry run on the mock server.", out)
        self.assertEqual(self.report("paired", "two")["results"]["compared"].keys(),
                         {"before", "k", "streams", "cache", "constraint"})
        server.kill()
        server.communicate(timeout=60)


if __name__ == "__main__":
    unittest.main()
