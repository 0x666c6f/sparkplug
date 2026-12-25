#!/usr/bin/env python3
"""Tests of cpu_suite.py's judge, on logs as cargo and libtest write them.

Usage:
    python3 -I tools/ci/test_cpu_suite.py
"""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cpu_suite import NEED_MODEL_FILES, ROOT, WAIVED, judge, opt_in, shards  # noqa: E402

TTOK = "token_ids_equal_mistral_common_with_the_model_tokenizer"
DRAFTER = "the_published_file_is_what_the_inventory_says"
PTXAS = "l2hint::tests::ptxas_accepts_every_generated_form"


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


class Shards(unittest.TestCase):
    def test_the_matrix_covers_every_target_once_including_new_crates_and_shared_names(self):
        def crate(name, *tests):
            return {"id": name, "name": name, "features": {}, "targets": [{"name": t, "kind": ["test"], "test": True} for t in tests]}

        packages = [
            crate("sparkplug-cli", "shared"), crate("sparkplug-cuda"), crate("sparkplug-diag"),
            crate("sparkplug-server", "shared", "api"), crate("sparkplug-dashboard"), crate("sparkplug-tp"),
            crate("sparkplug-models", "api", "a", "b", "c", "d"), crate("new", "shared", "a", "extra"),
        ]
        packages[-1]["features"] = {"cuda": [], "extra": []}
        packages[-1]["targets"].extend([
            {"name": "demo", "kind": ["example"], "test": False},
            {"name": "tested", "kind": ["example"], "test": True},
        ])
        parts = shards({"packages": packages})
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        matrix = re.search(r"^ +shard: \[(.*)\]$", workflow, re.M)[1].split(", ")
        self.assertCountEqual(matrix, parts.keys())
        self.assertEqual(parts.pop("units"), [["--workspace", "--lib", "--bins", "--example", "tested"], ["--workspace", "--doc"]])
        self.assertEqual(parts.pop("features"), [["-p", "new", "--features", "extra"]])
        names = []
        for (args,) in parts.values():
            self.assertEqual(args.pop(0), "--workspace")
            self.assertTrue(args)
            self.assertEqual(args[::2], ["--test"] * len(args[1::2]))
            names.extend(args[1::2])
        self.assertCountEqual(names, ["shared", "api", "a", "b", "c", "d", "extra"])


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

    def test_a_waived_test_may_be_ignored_or_skip_and_is_listed(self):
        ignored = "ignored, reads the published 220 MB drafter file"
        skipped = "skipped: SPARKPLUG_CUDA_BIN is not set"
        log = binary("a", {DRAFTER: ignored, PTXAS: "ok"}, [(PTXAS, skipped)])
        self.assertEqual(judge(log, {}, WAIVED), ([], [f"{PTXAS}: {skipped}", f"{DRAFTER}: {ignored}"], 1))
        self.assertEqual(self.problems(log), [f"{PTXAS} did not run: {skipped}", f"ignored: {DRAFTER}"])
        # A waiver is for one test, not for the file it is in, and not for a machine that lacks the model.
        log = binary("a", {DRAFTER: ignored, "slow": "ignored"})
        self.assertEqual(self.problems(log, may_skip=WAIVED), ["ignored: slow"])
        self.assertFalse(WAIVED & NEED_MODEL_FILES)
        # Nor for a number of tests: one that is not named in the log may be any.
        self.assertEqual(self.problems([line for line in log if "slow ..." not in line], may_skip=WAIVED), ["ignored: 2 tests"])

    def test_what_a_crate_leaves_out_without_a_feature_is_judged_with_it(self):
        gated, says = "gated", "skipped: the mock adapters, which need `--features rdma`"
        without = binary("whole", {}) + binary(gated, {"skipped_without_the_rdma_feature": "ok"}, [("skipped_without_the_rdma_feature", says)])
        files = {exe("whole"): "tests/whole.rs", exe(gated): "tests/gated.rs"}
        again = {e: ["mocks", "rdma"] for e in files}
        self.assertEqual(judge(without, files, frozenset(), again), ([], [], 1))
        self.assertEqual(self.problems(without, files), [f"skipped_without_the_rdma_feature did not run: {says}", "tests/whole.rs runs no test"])
        # Any other reason to skip counts there as everywhere, also another feature.
        for line in ("skipped: no readelf", "skipped: needs `--features cuda`"):
            log = binary(gated, {"one": "ok"}, [("one", line)])
            self.assertEqual(judge(log, {}, frozenset(), again)[0], [f"one did not run: {line}"])

    def test_the_opt_in_features_are_those_this_machine_can_test(self):
        crate = lambda name, *features: {"id": f"path+file:///{name}#0.1.0", "name": name, "features": {f: [] for f in features}}
        metadata = {"packages": [crate("cli", "default", "cuda"), crate("core"), crate("tp", "rdma", "default", "mocks")]}
        self.assertEqual(opt_in(metadata), {"path+file:///tp#0.1.0": ("tp", ["mocks", "rdma"])})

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

    def test_a_binary_that_ends_without_the_result_of_its_tests_fails(self):
        # One of them called `std::process::exit(0)`: cargo is content, and goes on to the next binary.
        tests, ended = {"one": "ok", "two": "ok", "three": "ok"}, "tests/cut.rs (target/debug/deps/cut-0123456789abcdef) ended without the result of its 3 tests"
        begun, whole = binary("cut", tests)[:3], binary("whole", {"four": "ok"})
        for log in (begun + whole, whole + begun, whole + begun + ["test one ... ok\n"]):
            self.assertEqual(self.problems(log), [ended])
            # It is not a file without tests, and more features do not excuse it.
            self.assertEqual(self.problems(log, {exe("cut"): "tests/cut.rs"}), [ended])
            self.assertEqual(judge(log, {}, WAIVED, {exe("cut"): ["rdma"]})[0], [ended])
        doc = ["   Doc-tests sparkplug_core\n", "\n", "running 2 tests\n"]
        self.assertEqual(self.problems(whole + doc), ["Doc-tests sparkplug_core ended without the result of its 2 tests"])

    def test_a_child_that_runs_tests_is_not_the_binary(self):
        # A test that starts its own binary again; one child ends well, one is killed.
        child, result = "running 1 test", "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.00s"
        log = binary("a", {"one": "ok", "two": "ok", "three": "ok"}, stray=[child, "test one ... ok", "", result, child])
        self.assertEqual(self.problems(log + binary("b", {"four": "ok"}), {exe("a"): "tests/a.rs"}), [])
        self.assertEqual(len(self.problems(log[:8] + binary("b", {"four": "ok"}))), 1, "the child's result is not the binary's")
        # What a passing test printed is not a run either.
        self.assertEqual(self.problems(binary("a", {"one": "ok"}, [("one", "running 5 tests")])), [])

    def test_a_child_cannot_supply_parent_totals_or_add_passes(self):
        child = [line.rstrip() for line in binary("child", {"nested": "ok"})[2:]]
        for tests in ({"one": "ok"}, {"one": "ok", "two": "ok"}):
            log = binary("parent", tests, stray=child)
            with self.subTest(tests):
                self.assertEqual(judge(log, {}), ([], [], len(tests)))
        log = binary("parent", {"one": "ignored"}, stray=child)
        self.assertEqual(self.problems(log), ["ignored: one"])
        cut = binary("parent", {"one": "ok"}, stray=child)[:-1]
        problems, _, count = judge(cut + binary("whole", {"other": "ok"}), {})
        self.assertTrue(any("parent" in p and "without the result" in p for p in problems))
        self.assertEqual(count, 1)
        # A child which itself launched an unfinished run can still report totals.
        child.insert(1, "running 2 tests")
        cut = binary("parent", {"one": "ok"}, stray=child)[:-1]
        self.assertTrue(any("parent" in p for p in self.problems(cut)))

    def test_a_log_without_results_fails(self):
        self.assertEqual(self.problems(["error: could not compile `sparkplug-core`\n"]), ["no test ran"])


if __name__ == "__main__":
    unittest.main()
