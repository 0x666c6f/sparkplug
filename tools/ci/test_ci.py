#!/usr/bin/env python3
"""Tests of ci.sh: a stage whose Python tests did not run, or failed, has to fail, and every suite has to be in a stage. On
copies of the script, in trees of toy files.

Usage:
    python3 -IB tools/ci/test_ci.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CI = Path(__file__).resolve().with_name("ci.sh")
ROOT = CI.parents[2]

TESTS = """import os, unittest
class T(unittest.TestCase):
    def test_one(self):
        {body}
"""
MAIN = "if __name__ == '__main__':\n    unittest.main()\n"
GOOD = TESTS.format(body="pass") + MAIN
SKIPS = TESTS.format(body="self.skipTest('no recording')") + MAIN
FAILS = TESTS.format(body="self.fail('it is wrong')") + MAIN
# Python ends with status 0 for each of them.
SILENT = {
    "no unittest.main()": TESTS.format(body="self.fail('nobody runs this')"),
    "a test that ends the process": TESTS.format(body="os._exit(0)") + MAIN,
    "one that ends it after the tests of another process": TESTS.format(body="os.write(2, b'\\nRan 1 test in 0.1s\\n'); os._exit(0)") + MAIN,
    "a file without tests, before Python 3.12": "import sys\nsys.stderr.write('\\nRan 0 tests in 0.000s\\n\\nOK\\n')\n",
    "nothing at all": "",
}

# Every suite in tests/, tools/ and harness/, including files not yet added to Git.
SUITES = subprocess.run(
    ["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", ":(glob)tests/**/test_*.py", ":(glob)tools/**/test_*.py", ":(glob)harness/**/test_*.py"],
    stdout=subprocess.PIPE, text=True, check=True,
).stdout.split("\0")[:-1]
# Those that `tools` leaves out, or their directory, and the stage that has them.
NOT_IN_TOOLS = {
    "tools/ci/test_cpu_suite.py": "test",
    "tools/ci/test_hygiene.py": "hygiene",
    "tools/kernel_lab/test_certified_select.py": "kernels",  # g++, and half a minute of selections in Python
    "tools/kernel_lab/test_k06_order.py": "kernels",  # half a minute of g++ and what it makes
    "tools/kernel_lab/test_scan_order.py": "kernels",  # g++, and all 2^32 scores
    "tools/kernel_lab/test_l2_hints.py": "kernels",  # all of its tests need a compiler
    # The drafter trainer's suites that import NumPy or PyTorch, which CI does not install. Its others run in `tools`.
    **dict.fromkeys(
        f"tools/eagle3_hass_train/test_{name}.py"
        for name in ("taps", "convert_taps", "dataset", "trunk", "pipeline", "model", "rollout", "train", "eagle3_hass")
    ),
}
IN_TOOLS = [suite for suite in SUITES if not suite.startswith(tuple(NOT_IN_TOOLS))]

PROGRAM = "#!/bin/sh\n"
# What the stages with Python tests start. The CPU suite is a toy too, and so is cargo: no stage here needs Rust.
TREE = {
    **dict.fromkeys(SUITES, GOOD),
    "tools/ci/cpu_suite.py": "import sys\nprint('the suite ran', *sys.argv[1:])\n",
    "tools/ci/hygiene.py": "print('hygiene ran')\n",
    "tools/kernel_lab/report.py": "print('the budget was checked')\n",
    "tools/p4_p5_proto/proto.py": "import sys\nprint('the prototypes ran', *sys.argv[1:])\n",
    "tools/prod_bench/ledger.py": "print('the ledger was checked')\n",
    # Not an importable directory: discovery finds its tests by their files.
    "sdk/python/tests/test_client.py": GOOD,
    "bin/cargo": PROGRAM + 'echo "cargo ran $*"\n',
}
HOST_TESTS = "cargo ran test --manifest-path crates/sparkplug-cuda/prototypes/hosttest/Cargo.toml --locked"
HYGIENE = "tools/ci/test_hygiene.py"  # a stage with one suite
# For what `kernels` does around its suites, one of them is enough.
ONE_KERNEL_SUITE = {suite: None for suite in SUITES if suite.startswith("tools/kernel_lab/") and not suite.endswith("/test_plan.py")}
# Lists the toolchains of $HAS, and fails a command that has $FAILS in it.
RUSTUP = PROGRAM + """case $1 in
  toolchain) printf '%s\\n' $HAS ;;
  run) echo "ran $*"; case "$*" in *"$FAILS"*) exit 101 ;; esac ;;
esac
"""


class Stages(unittest.TestCase):
    def ci(self, *args, files={}, script="{root}/tools/ci/ci.sh", **variables):
        """(exit status, output) of ci.sh in a tree where `files` are not as in TREE, and in an environment where
        `variables` are not as in this one. `{root}` in either is that tree. What is None is not there."""
        with tempfile.TemporaryDirectory() as root:
            for name, text in {**TREE, **files}.items():
                path = Path(root) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                if text is not None:
                    path.write_text(text)
                    path.chmod(0o755 if text.startswith("#!") else 0o644)
            shutil.copy(CI, Path(root) / "tools/ci")
            env = {**os.environ, **dict.fromkeys(("CARGO_BUILD_JOBS", "CDPATH", "CUDA_HOME", "CUDA_PATH")), "NVCC": f"{root}/no-nvcc", "PATH": f"{root}/bin:{os.environ['PATH']}"}
            env |= {name: value and value.replace("{root}", root) for name, value in variables.items()}
            env = {name: value for name, value in env.items() if value is not None}
            command = ["bash", script.replace("{root}", root), *args]
            done = subprocess.run(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return done.returncode, done.stdout

    def test_tools_refuses_a_missing_mandatory_harness_suite(self):
        status, out = self.ci("--no-model-files", "tools", files={"harness/test_harness.py": None})
        self.assertNotEqual(status, 0, out)

    def test_good_tests_pass_and_every_suite_is_in_a_stage(self):
        stages = ("test", "kernels", "sdk", "tools", "hygiene")
        status, out = self.ci("--no-model-files", *stages, files={HYGIENE: SKIPS})
        self.assertEqual((status, out.splitlines()[-1]), (0, "== ci: passed: test kernels sdk tools hygiene"), out)
        self.assertIn("skipped 'no recording'\nOK (skipped=1)\n", out)
        for line in ("the suite ran --no-model-files", "no nvcc: the kernel budget was not checked", "the prototypes ran test --quick", HOST_TESTS, "the ledger was checked", "hygiene ran"):
            self.assertIn(line, out)
        self.assertTrue((ROOT / HOST_TESTS.split()[4]).is_file())
        # A new file of tests that no stage runs is one that nobody runs.
        ran = {}
        for part in out.split("== ci: ")[1:]:
            stage, _, report = part.partition("\n")
            ran[stage] = re.findall(r"^-- (\S+): Ran 1 test in ", report, re.M)
        self.assertEqual(sorted(ran["tools"]), sorted(IN_TOOLS))
        self.assertEqual(ran["tools"].count("harness/test_harness.py"), 1)
        for what, stage in NOT_IN_TOOLS.items():
            with self.subTest(what):
                self.assertTrue([suite for suite in SUITES if suite.startswith(what)], "there is no such suite any more")
                self.assertEqual([name for name in stages if what in ran[name]], [stage] if stage else [])

    def test_sdk_runs_the_reply_contract_even_if_the_cli_source_moves(self):
        # The stand-in has the real skip decorator and no Rust source files.
        tests = "sdk/python/tests/"
        files = {
            tests + "support.py": (ROOT / tests / "support.py").read_text(encoding="utf-8"),
            tests + "scripted.py": "",
            tests + "sparkplug_client.py": "AsyncClient = AsyncStream = Client = Stream = None\n",
            tests + "test_client.py": """import unittest
from support import needs_the_new_server

@needs_the_new_server
class Replies(unittest.TestCase):
    def test_replies(self):
        self.fail("reply contract failed")
""",
        }
        status, out = self.ci("sdk", files=files)
        self.assertEqual(status, 1, out)
        self.assertIn("AssertionError: reply contract failed", out)

    def test_a_file_that_ran_no_test_fails(self):
        for why, text in SILENT.items():
            with self.subTest(why):
                status, out = self.ci("hygiene", files={HYGIENE: text})
                self.assertEqual((status, out.splitlines()[-1]), (1, "== ci: FAILED: hygiene"), out)
                self.assertEqual((out.count(f"-- {HYGIENE}\n"), out.count("no result of any test")), (1, 1), out)

    def test_a_failure_that_the_exit_status_or_the_verdict_hides_fails(self):
        status, out = self.ci("hygiene", files={HYGIENE: FAILS.replace("main()", "main(exit=False)")})
        self.assertEqual((status, "AssertionError: it is wrong" in out, "no result" in out), (1, True, False), out)
        status, out = self.ci("hygiene", files={HYGIENE: GOOD.replace("main()", "main(exit=False)\n    os._exit(3)")})
        self.assertEqual((status, "\nOK\n" in out, "no result" in out), (1, True, False), out)

    def test_every_stage_with_python_tests_holds_them_to_that(self):
        for stage, name in (
            ("test", "tools/ci/test_cpu_suite.py"),
            ("kernels", "tools/kernel_lab/test_plan.py"),
            ("sdk", "sdk/python/tests/test_client.py"),
            ("tools", "tools/ci/test_analysis.py"),
        ):
            for text, says in (("", "no result of any test"), (FAILS, "AssertionError: it is wrong")):
                with self.subTest(stage, says=says):
                    status, out = self.ci(stage, files={**(ONE_KERNEL_SUITE if stage == "kernels" else {}), name: text})
                    self.assertEqual((status, says in out), (1, True), out)

    def test_every_suite_of_tools_can_fail_and_none_hides_another(self):
        toys = {suite: GOOD.replace("pass", f"self.fail('{suite} is wrong')") for suite in IN_TOOLS}
        status, out = self.ci("tools", files=toys)
        self.assertEqual((status, out.splitlines()[-1]), (1, "== ci: FAILED: tools"), out)
        self.assertEqual(sorted(re.findall(r"^AssertionError: (\S+) is wrong$", out, re.M)), sorted(IN_TOOLS))
        self.assertIn("the ledger was checked", out)

    def test_directly_under_tools_every_suite_runs_and_there_may_be_none(self):
        # Whether or not this tree has one there.
        none = {suite: None for suite in SUITES if re.fullmatch("tools/[^/]+", suite)}
        for files, passes, ran in (
            ({}, True, []),
            ({"tools/test_x.py": GOOD}, True, ["tools/test_x.py: Ran 1 test"]),
            ({"tools/test_x.py": GOOD, "tools/test_y.py": FAILS}, False, ["tools/test_x.py: Ran 1 test", "tools/test_y.py"]),
        ):
            with self.subTest(list(files)):
                status, out = self.ci("tools", files={**none, **files})
                listed = re.findall(r"^-- (tools/test_.*?)(?: in \S+)?$", out, re.M)
                self.assertEqual((status == 0, sorted(listed)), (passes, ran), out)
        # Where there have to be some, it is a failure that there are none.
        others = ["tests", "tools/p4_p5_proto", "tools/prod_bench", "tools/step_sim"]
        gone = {suite: None for suite in SUITES if os.path.dirname(suite) in others}
        status, out = self.ci("tools", files={**none, **gone})
        self.assertEqual((status, sorted(re.findall(r"^-- (.*)/test_\*\.py$", out, re.M))), (1, others), out)

    def test_one_failure_in_a_stage_is_enough(self):
        first, last = "tools/kernel_lab/test_anatomy.py", "tools/kernel_lab/test_report.py"
        for name, text, stages in (
            (first, FAILS, ("tools", "kernels")),
            (last, None, ("tools",)),
            ("tools/kernel_lab/report.py", "raise SystemExit(1)\n", ("kernels",)),
            ("tools/p4_p5_proto/proto.py", "raise SystemExit(1)\n", ("kernels",)),
            ("bin/cargo", PROGRAM + "exit 101\n", ("kernels",)),
            ("tools/prod_bench/ledger.py", "raise SystemExit(1)\n", ("tools",)),
        ):
            with self.subTest(name):
                status, out = self.ci(*stages, files={name: text, "bin/nvcc": PROGRAM}, NVCC="{root}/bin/nvcc")
                self.assertEqual((status, out.splitlines()[-1]), (1, f"== ci: FAILED: {' '.join(stages)}"), out)
                for stage, script, check in (
                    ("tools", "tools/prod_bench/ledger.py", "the ledger was checked"),
                    ("kernels", "tools/kernel_lab/report.py", "the budget was checked"),
                    ("kernels", "tools/p4_p5_proto/proto.py", "the prototypes ran"),
                    ("kernels", "bin/cargo", HOST_TESTS),
                ):
                    # The rest of the stage runs all the same.
                    self.assertEqual(check in out, stage in stages and script != name, out)

    def test_a_suite_has_what_lies_beside_it_and_nothing_of_the_callers(self):
        # Those of tests/ share a module, and do not put their directory on the path for it.
        uses = "import support, importlib.util; self.assertIsNone(importlib.util.find_spec('of_the_caller'))"
        files = {"tests/test_soak.py": GOOD.replace("pass", uses), "tests/support.py": "", "elsewhere/of_the_caller.py": ""}
        status, out = self.ci("tools", files=files, PYTHONPATH="{root}/elsewhere")
        self.assertEqual(status, 0, out)

    def test_only_the_kernels_stage_has_nvcc_and_recordings(self):
        # `tools` does the same with them and without.
        says = TESTS.format(body="self.skipTest('{NVCC} and {KLAB_EXPORTS}'.format_map(os.environ))") + MAIN
        files = {**ONE_KERNEL_SUITE, "tools/kernel_lab/test_limits.py": says}
        status, out = self.ci("kernels", "tools", files=files, NVCC="/bin/true", KLAB_EXPORTS="/recordings")
        self.assertEqual(re.findall(r"^test_one .* \.\.\. skipped '(.*)'", out, re.M), ["/bin/true and /recordings", "/nvcc-is-for-the-kernels-stage and "], out)

    def test_nvcc_is_looked_for_where_the_kernel_lab_looks(self):
        for checked, variables in (
            (True, {"NVCC": "{root}/bin/nvcc", "CUDA_HOME": "{root}/nowhere"}),
            (True, {"NVCC": None, "CUDA_HOME": "{root}"}),
            (True, {"NVCC": "", "CUDA_HOME": "", "CUDA_PATH": "{root}"}),
            (False, {"NVCC": "{root}/nowhere/nvcc", "CUDA_HOME": "{root}"}),
            (False, {"NVCC": None, "CUDA_HOME": "{root}/nowhere", "CUDA_PATH": "{root}"}),
            (False, {"NVCC": None, "CUDA_PATH": "{root}/nowhere"}),
        ):
            with self.subTest(variables):
                status, out = self.ci("kernels", files={**ONE_KERNEL_SUITE, "bin/nvcc": PROGRAM}, **variables)
                said = ["the budget was checked" in out, "no nvcc: the kernel budget was not checked" in out]
                self.assertEqual((status, said), (0, [checked, not checked]), out)

    def msrv(self, has, *stages, promised='rust-version = "1.8"\n', ci=None, fails="nothing"):
        files = {"Cargo.toml": f'[workspace.package]\n{promised}', "bin/rustup": RUSTUP}
        return self.ci("msrv", *stages, files=files, PATH="{root}/bin:" + os.environ["PATH"], HAS=has, FAILS=fails, CI=ci)

    def test_msrv_takes_the_rust_that_cargo_toml_names(self):
        for has, want in (
            ("stable-aarch64 1.8-aarch64 1.80-aarch64", "1.8-aarch64"),
            ("1.8.0-aarch64 1.8.1-aarch64 1.85.1-aarch64 118-aarch64", "1.8.1-aarch64"),
        ):
            with self.subTest(has):
                status, out = self.msrv(has, ci="true")
                self.assertEqual((status, out.splitlines()[-1]), (0, "== ci: passed: msrv"), out)
                ran = re.findall(r"^ran run (\S+) cargo check --workspace (.*)--all-targets --locked", out, re.M)
                self.assertEqual(ran, [(want, ""), (want, "--all-features ")], out)

    def test_msrv_fails_if_one_of_its_checks_does(self):
        for fails in ("--workspace --all-targets", "--all-features"):
            with self.subTest(fails):
                status, out = self.msrv("1.8-aarch64", fails=fails)
                self.assertEqual((status, out.splitlines()[-1], out.count("ran run ")), (1, "== ci: FAILED: msrv", 2), out)

    def test_without_the_oldest_rust_msrv_is_skipped_and_in_ci_it_fails(self):
        for has in ("stable-aarch64 1.80-aarch64 1.9.8-aarch64", ""):
            with self.subTest(has):
                status, out = self.msrv(has, "hygiene")
                self.assertEqual((status, out.splitlines()[-2:]), (0, ["== ci: skipped: msrv", "== ci: passed: hygiene"]), out)
                self.assertIn("no Rust 1.8: whether the workspace builds on it was not checked", out)
                status, out = self.msrv(has, "hygiene", ci="true")
                self.assertEqual((status, out.splitlines()[-1], "ran run" in out), (1, "== ci: FAILED: msrv", False), out)
        # Nothing is promised, or in a way that the stage does not read: also where nobody has set CI.
        status, out = self.msrv("1.8-aarch64", promised="")
        self.assertEqual((status, "Cargo.toml has no rust-version" in out), (1, True), out)

    def test_the_verdict_and_the_names_of_what_was_skipped_are_there(self):
        prints = TESTS.format(body="print('OK, says the test')") + MAIN
        status, out = self.ci("hygiene", files={HYGIENE: prints})
        self.assertRegex(out, rf"-- {HYGIENE}: Ran 1 test in \S+s\nOK\nhygiene ran\n")
        described = TESTS.format(body="'''What it (really) is about.'''\n        self.skipTest('no recording')") + MAIN
        status, out = self.ci("hygiene", files={HYGIENE: described})
        self.assertRegex(out, r"\ntest_one \(\S+\)\nWhat it \(really\) is about\. \.\.\. skipped 'no recording'\nOK \(skipped=1\)\n")

    def test_the_reports_of_files_that_fail_together_are_whole(self):
        # The first four, which run at the same time, wait for each other before they fail.
        body = """import glob, time
        open('MARK.there', 'w').close()
        until = time.monotonic() + 10
        while len(glob.glob('*.there')) < 4 and time.monotonic() < until: time.sleep(0.001)
        self.fail('\\n' + ('MARK' * 98 + '\\n') * 12000)"""
        files = {suite: TESTS.format(body=body.replace("MARK", mark)) + MAIN for suite, mark in zip(IN_TOOLS, "abcd")}
        status, out = self.ci("tools", files=files)
        self.assertEqual(status, 1)
        for mark in "abcd":
            self.assertEqual(out.count((mark * 98 + "\n") * 12000), 1, f"the report of {mark} is in pieces")

    def test_as_many_files_at_a_time_as_cargo_has_jobs(self):
        # Cargo takes `default` and negative numbers, and xargs does not; to xargs, 0 means all of them.
        files = {"bin/xargs": PROGRAM + 'cat >/dev/null\necho "xargs $*"\n'}
        for jobs, want in (("1", 1), ("16", 16), ("default", 4), ("-2", 4), ("0", 4), ("", 4), (None, 4)):
            with self.subTest(jobs):
                status, out = self.ci("tools", files=files, CARGO_BUILD_JOBS=jobs, PATH="{root}/bin:" + os.environ["PATH"])
                self.assertEqual((status, re.findall(r"^xargs (?:.* )?-P (\S+) ", out, re.M)), (0, [str(want)]), out)

    def test_it_runs_in_its_own_checkout(self):
        # Not in another one, where `cd` finds the same relative path if the caller has a CDPATH.
        with tempfile.TemporaryDirectory() as other:
            Path(other, "tools/ci").mkdir(parents=True)
            status, out = self.ci("hygiene", script="tools/ci/ci.sh", CDPATH=other)
        self.assertEqual((status, "hygiene ran" in out, other in out), (0, True, False), out)

    def test_a_service_without_a_home_can_run_it(self):
        status, out = self.ci("hygiene", HOME=None, PATH=f"{os.path.dirname(sys.executable)}:/usr/bin:/bin")
        self.assertEqual((status, out.splitlines()[-1]), (0, "== ci: passed: hygiene"), out)

    def test_the_other_stages_run_after_one_has_failed(self):
        status, out = self.ci("hygiene", "test", files={HYGIENE: FAILS})
        self.assertEqual((status, out.splitlines()[-1]), (1, "== ci: FAILED: hygiene"), out)
        self.assertIn("the suite ran", out)

    def test_whoever_edits_the_script_while_it_runs_does_not_change_the_run(self):
        # In place, as some editors save.
        saves = TESTS.format(body="open('tools/ci/ci.sh', 'r+').write('exit 7\\n' * 2000)") + MAIN
        status, out = self.ci("hygiene", "test", files={HYGIENE: saves})
        self.assertEqual((status, out.splitlines()[-1]), (0, "== ci: passed: hygiene test"), out)

    def test_an_unknown_stage_is_a_wrong_call(self):
        status, out = self.ci("tool")
        self.assertEqual((status, out.startswith("usage: ")), (2, True), out)

    def test_a_shard_still_runs_the_judge_and_gets_the_model_policy(self):
        status, out = self.ci("--no-model-files", "test", "--shard=units")
        self.assertEqual(status, 0, out)
        self.assertIn("-- tools/ci/test_cpu_suite.py: Ran 1 test", out)
        self.assertIn("the suite ran --no-model-files --shard=units", out)


class Workflow(unittest.TestCase):
    def test_every_stage_has_a_job_and_a_line_in_the_readme(self):
        script = CI.read_text(encoding="utf-8")
        stages = re.search(r"\|\| stages=\((.*)\)$", script, re.M)[1].split()
        for where, there in {
            "the head of ci.sh": re.findall(r"\[(\w+)\]", re.search(r"^#   tools/ci/ci\.sh (.*)$", script, re.M)[1]),
            "its usage": re.findall(r"\[(\w+)\]", re.search(r'echo "usage: (.*)" >&2$', script, re.M)[1]),
            "its arguments": re.search(r"^ +(fmt .*)\) stages\+=", script, re.M)[1].split(" | "),
        }.items():
            self.assertEqual(there, stages, where)
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        matrix = re.search(r"^ +stage: \[(.*)\]$", workflow, re.M)[1].split(", ")
        self.assertIn("test", stages)
        self.assertEqual(matrix, [stage for stage in stages if stage != "test"])
        self.assertIn("tools/ci/ci.sh --no-model-files test --shard=${{ matrix.shard }}", workflow)
        self.assertIn("  test:\n    needs: cpu\n    if: always()", workflow)
        self.assertIn('test "${{ needs.cpu.result }}" = success', workflow)
        table = (CI.parent / "README.md").read_text(encoding="utf-8").split("\n| Stage |")[1].split("\n\n")[0]
        self.assertEqual(sorted(re.findall(r"^\| `(\w+)` \|", table, re.M)), sorted(stages))

    def test_ci_has_the_oldest_rust_from_cargo_toml(self):
        command = re.search(r"rust=\$\((sed .*)\)$", CI.read_text(encoding="utf-8"), re.M)[1]
        self.assertIn(f'"$({command})"', (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
        said = subprocess.run(["bash", "-c", command], cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True).stdout
        self.assertRegex(said, r"\A1\.\d+(\.\d+)?\n\Z")


if __name__ == "__main__":
    unittest.main()
