"""Tests of the settings in ``models/``: the files are whole, a broken one is refused, a server gets its own, and
``docs/EVAL_HARNESS.md`` says what is in them. Its commands are tested here too."""

from __future__ import annotations

import copy
import importlib
import json
import os
import re
import shlex
import unittest

from support import TOOLS, HarnessTest  # noqa: I001 - it makes the tools importable, so it comes first

import evalkit as kit
import model_settings
import suites


def serving(model: str, **x_sparkplug) -> kit.Target:
    entry = {"id": model, "owned_by": "vllm", **({"x_sparkplug": x_sparkplug} if x_sparkplug else {})}
    return kit.Target(kit.Client("http://127.0.0.1:9"), entry)


class FilesTest(unittest.TestCase):
    def test_there_is_a_file_for_each_model(self):
        self.assertEqual({one.name: one.arch for one in model_settings.every()}, {
            "nemochonk-nano": "nemochonk_nano", "muse-glimmer": "dense_gqa", "qwen4": "qwen4_moe",
        })
        self.assertLessEqual(set(suites.SUITES), set(model_settings.SUITES))

    def test_the_suites_ask_every_model_to_think_as_little_as_it_can_and_still_think(self):
        for one in model_settings.every():
            self.assertEqual(one.reasoning["suites"], "low", one.name)
            self.assertLessEqual({"tools", "json", "quote", "gsm8k"}, one.suites.keys())

    def test_which_recipes_are_judged(self):
        judged = {one.name: [*one.recipes["stock"]] for one in model_settings.every()}
        self.assertEqual(judged, {"nemochonk-nano": ["w25-int4-mxfp8"], "muse-glimmer": ["packed-int4"], "qwen4": ["fp8", "nvfp4"]})
        qwen = model_settings.named("qwen4")
        self.assertIsNone(qwen.not_judged("fp8"))
        self.assertIsNone(qwen.not_judged("nvfp4"))
        self.assertIsNone(qwen.not_judged(None), "a server that is not sparkplug does not name a recipe")
        self.assertIn("out of the stock-only scope", qwen.not_judged("int4-fp8"))
        self.assertIn("no stock form", model_settings.named("muse-glimmer").not_judged("int4"))
        self.assertEqual(qwen.not_judged("int3"), "models/qwen4.json does not list it")

    def test_every_comparison_applies_or_says_why_not(self):
        for one in model_settings.every():
            reasons = {name for name, applies in one.comparisons.items() if applies is not True}
            expected = {"nemochonk-nano": set(), "muse-glimmer": {"constraint"}, "qwen4": {"k", "constraint"}}
            self.assertEqual(reasons, expected[one.name], one.name)


class BrokenFilesTest(HarnessTest):
    def setUp(self):
        super().setUp()
        self.good = json.loads((model_settings.FOLDER / "qwen4.json").read_text(encoding="utf-8"))

    def test_a_typing_error_is_not_a_setting(self):
        def changed(path: str, value=None) -> dict:
            """The good file with a value put in, or with a name taken out."""
            found = copy.deepcopy(self.good)
            *parents, last = path.split(".")
            place = found
            for name in parents:
                place = place[name]
            if value is None:
                del place[last]
            else:
                place[last] = value
            return found

        self.assertEqual(model_settings.problems(self.good), [])
        for found, said in (
            ([], "it is not a JSON object"),
            (changed("context"), "`context` is missing"),
            (changed("temprature", 1), "`temprature` is not a setting"),
            (changed("context", "1M"), "`context` does not have the right form"),
            (changed("context", True), "`context` does not have the right form"),
            (changed("served_as", "qwen"), "`served_as` does not have the right form"),
            (changed("sampling.top_p", "0.95"), "`sampling` does not have the right form"),
            (changed("reasoning.reply_fields"), "`reasoning` does not have the right form"),
            (changed("recipes.maybe", {}), "`recipes` does not have the right form"),
            (changed("reasoning.suites", "lowest"), "`reasoning.suites` is not one of the efforts"),
            (changed("reasoning.default", "max"), "`reasoning.default` is not one of the efforts"),
            (changed("end_tokens.<eos>", 3), "the end tokens <eos> are not among the markers"),
            (changed("suites.essays", 9), "there is no suite essays"),
            (changed("comparisons.k"), "`comparisons` has to name k, streams, cache, constraint"),
            (changed("comparisons.k", False), "a comparison that does not apply needs its reason, not false"),
            (changed("recipes.reference_only.fp8", "x"), "fp8 cannot be judged and for reference only"),
            (changed("title", ""), "`title` has an empty text"),
            (changed("served_as", ["qwen4", ""]), "`served_as` has an empty text"),
            (changed("markers", [*self.good["markers"], ""]), "`markers` has an empty text"),
            (changed("comparisons.k", " "), "`comparisons` has an empty text"),
            (changed("context", 0), "`context` is 0, and no number of tokens"),
            (changed("suites.json", -1), "`suites.json` is -1, and no number of tokens"),
            (changed("sampling.temperature", float("inf")), "`sampling.temperature` is not a finite number"),
            (changed("sampling.temperature", float("nan")), "`sampling.temperature` is not a finite number"),
        ):
            self.assertEqual(model_settings.problems(found), [said])

    def test_a_file_that_cannot_be_used_is_named(self):
        good = json.dumps(self.good)
        for content, said in (
            ("{", r"bad\.json: Expecting"), ("{}", r"bad\.json: `title` is missing; "),
            (good[:-1] + ', "context": 9}', r"bad\.json: a name occurs twice in an object"),
            (good[:-1] + ', "context": NaN}', r"bad\.json: NaN is not JSON"),
            ("[" * 100_000, r"bad\.json: it has more than 256 levels"),
        ):
            path = self.scratch / "bad.json"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(kit.UsageError, said):
                model_settings.named(str(path))
        with self.assertRaisesRegex(kit.UsageError, "none.json: No such file"):
            model_settings.named(str(self.scratch / "none.json"))
        with self.assertRaisesRegex(kit.UsageError, "qwen5: there is muse-glimmer, nemochonk-nano, qwen4, or the path"):
            model_settings.named("qwen5")

    def test_a_file_of_ones_own(self):
        path = self.scratch / "llama.json"
        path.write_text(json.dumps({**self.good, "title": "A Llama"}), encoding="utf-8")
        found = model_settings.named(str(path))
        self.assertEqual((found.name, found.title), ("llama", "A Llama"))


class ServedTest(unittest.TestCase):
    def test_a_server_gets_the_settings_of_its_model(self):
        for target, name in (
            (serving("spark", arch="nemochonk_nano"), "nemochonk-nano"),
            (serving("anything", arch="qwen4_moe"), "qwen4"),
            (serving("mock", arch="mock"), "nemochonk-nano"),
            (serving("Qwen/Qwen4-35B-A3B-FP8"), "qwen4"),
            (serving("meta-models/Muse-Glimmer-1.5-30B"), "muse-glimmer"),
            (serving("/models/nemochonk-nano-v3"), "nemochonk-nano"),
        ):
            self.assertEqual(model_settings.of(target).name, name)

    def test_the_settings_of_an_unknown_model_are_not_guessed(self):
        for target, said in ((serving("mistral-small"), "mistral-small"), (serving("qwen4", arch="tiny"), "tiny")):
            with self.assertRaisesRegex(kit.UsageError, f"no settings are known for {said}: name some with --profile"):
                model_settings.of(target)


class DocumentTest(HarnessTest):
    def setUp(self):
        super().setUp()
        self.text = (TOOLS.parents[1] / "docs" / "EVAL_HARNESS.md").read_text(encoding="utf-8")

    def test_every_command_is_one_that_its_script_takes(self):
        commands = re.findall(r"\$E/([a-z_]+)\.py([^`\n]*)", self.text.replace("\\\n", " "))
        self.assertEqual({script for script, _ in commands}, {
            "paired_eval", "needle_suite", "openai_parity", "concurrency_probe", "suites",
        })
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.scratch)
        for script, options in commands:
            self.assertNotRegex(options, r"--out-dir\s+/", "this test would write there")
            args = shlex.split(options, comments=True)
            if script != "suites":
                args += ["--url", "http://127.0.0.1:9"]  # Nobody answers there. The last one named counts.
            code = self.run_tool(importlib.import_module(script), *args)
            # Either it needs no server, or a server is the first thing it misses.
            self.assertIn(code, (kit.OK, kit.RUN_FAILED), f"{script}{options}: {self.err}")

    def test_the_table_of_the_models_says_what_their_files_say(self):
        table = self.text.partition("## 4. The models")[2].partition("### 4.1")[0]
        rows = [re.split(r" ?(?<!\\)\| ?", line)[1:-1] for line in table.splitlines() if line.startswith("|")]
        titles, columns = rows[0][1:], {row[0]: row[1:] for row in rows[2:]}
        by_title = {one.title: one for one in model_settings.every()}
        self.assertEqual({*titles}, {*by_title})
        for column, title in enumerate(titles):
            one = by_title[title]
            says = {name: cells[column] for name, cells in columns.items()}
            reasoning = one.reasoning
            efforts = f"{', '.join(reasoning['efforts'])}; default {reasoning['default']}"
            ends = ", ".join(f"`{name}` ({token})" for name, token in one.end_tokens.items())
            applies = [f"`{name}`" for name, reason in one.comparisons.items() if reason is True]
            for name, expected in (
                ("File", f"`{one.name}.json`"),
                ("Stock recipe", ", ".join(f"`{name}`" for name in one.recipes["stock"]) or "none yet"),
                ("For reference only", ", ".join(f"`{name}`" for name in one.recipes["reference_only"])),
                ("Makers' sampling", ", ".join(f"{name} {value}" for name, value in one.sampling.items())),
                ("`reasoning_effort`", efforts),
                ("In the suites", reasoning["suites"]),
                ("End tokens", ends.replace("|", "\\|")),
                ("Axes", "all" if len(applies) == len(one.comparisons) else ", ".join(applies)),
            ):
                self.assertEqual(says[name], expected, f"{title}: {name}")
            for budget in one.suites.values():
                self.assertIn(f"{budget:,}", says["Tokens for an answer"], title)


if __name__ == "__main__":
    unittest.main()
