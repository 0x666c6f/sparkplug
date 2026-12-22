#!/usr/bin/env python3
"""Tests of cpu_suite.py's judge, on logs as cargo and libtest write them.

Usage:
    python3 -I tools/ci/test_cpu_suite.py
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpu_suite import NEED_MODEL_FILES, ROOT, judge  # noqa: E402

TTOK = "token_ids_equal_mistral_common_with_the_model_tokenizer"


def binary(name, tests, output=(), stray=()):
    """The log of one test binary: `tests` maps names to verdicts, `output` is (test, line) pairs."""
    count = {v: sum(w.startswith(v) for w in tests.values()) for v in ("ok", "FAILED", "ignored")}
    log = [f"     Running tests/{name}.rs (target/debug/deps/{name}-0123456789abcdef)", "", f"running {len(tests)} tests"]
    log += [*stray, *(f"test {t} ... {v}" for t, v in tests.items()), "", "successes:", ""]
    for t, line in output:
        log += [f"---- {t} stdout ----", line, ""]
    log += ["", "successes:", *(f"    {t}" for t, v in tests.items() if v == "ok"), ""]
    log.append(f"test result: ok. {count['ok']} passed; {count['FAILED']} failed; {count['ignored']} ignored; 0 measured; 0 filtered out; finished in 0.01s")
    return [line + "\n" for line in log]


def exe(name):
    return str(ROOT / f"target/debug/deps/{name}-0123456789abcdef")


class Judge(unittest.TestCase):
    def problems(self, log, test_files=None, may_skip=frozenset()):
        return judge(log, test_files or {}, may_skip)[0]

    def test_a_clean_log_passes(self):
        log = binary("a", {"one": "ok", "two": "ok"}, [("one", "617 cases, all equal")]) + binary("b", {"three": "ok"})
        self.assertEqual(judge(log, {exe("a"): "tests/a.rs", exe("b"): "tests/b.rs"}), ([], [], 3))

    def test_a_skip_fails_and_names_the_test(self):
        for line in (
            "skipped: /models/tekken.json not present",
            "SKIPPED: /models/tekken.json is not readable",
            "verbs_layout: skipped, no C compiler",
            "this filesystem cannot punch holes; nothing to check",
        ):
            log = binary("a", {"one": "ok", "two": "ok"}, [("one", "fine"), ("two", line)])
            self.assertEqual(self.problems(log), [f"two did not run: {line}"])

    def test_a_skip_printed_past_the_capture_fails(self):
        # A child process or a second thread writes straight to the terminal.
        log = binary("a", {TTOK: "ok"}, stray=["skipped: no file"])
        self.assertEqual(len(self.problems(log, may_skip=NEED_MODEL_FILES)), 1)

    def test_only_the_named_tests_may_skip(self):
        log = binary("a", {TTOK: "ok", "other": "ok"}, [(TTOK, "SKIPPED: no file"), ("other", "skipped: no file")])
        problems, excused, passed = judge(log, {}, NEED_MODEL_FILES)
        self.assertEqual((problems, excused, passed), (["other did not run: skipped: no file"], [f"{TTOK}: SKIPPED: no file"], 2))
        self.assertEqual(len(self.problems(log)), 2)

    def test_a_test_named_after_skipping_is_not_a_skip(self):
        self.assertEqual(self.problems(binary("a", {"probe::skipped": "ok", "skipped": "ok", "src/skipped.rs - run (line 3)": "ok"})), [])

    def test_an_ignored_test_fails(self):
        log = binary("a", {"one": "ok", "slow": "ignored, needs the drafter", "slower": "ignored"})
        self.assertEqual(self.problems(log), ["ignored: slow, slower"])
        # The totals decide, also if libtest names the tests in another way.
        self.assertEqual(self.problems([line for line in log if "... ignored" not in line]), ["ignored: 2 tests"])

    def test_a_file_without_tests_fails(self):
        log = binary("a", {"one": "ok"}) + binary("gated", {})
        self.assertEqual(self.problems(log, {exe("a"): "tests/a.rs", exe("gated"): "tests/gated.rs"}), ["tests/gated.rs runs no test"])
        self.assertEqual(self.problems(log, {exe("a"): "tests/a.rs"}), [])

    def test_a_log_without_results_fails(self):
        self.assertEqual(self.problems(["error: could not compile `sparkplug-core`\n"]), ["no test ran"])


if __name__ == "__main__":
    unittest.main()
