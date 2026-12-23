#!/usr/bin/env python3
"""Tests of ci.sh: a stage whose Python tests did not run has to fail. On copies of the script, in trees of toy files.

Usage:
    python3 -IB tools/ci/test_ci.py
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

CI = Path(__file__).resolve().with_name("ci.sh")

TESTS = """import os, unittest
class T(unittest.TestCase):
    def test_one(self):
        {body}
"""
MAIN = "unittest.main()\n"
GOOD = TESTS.format(body="pass") + MAIN
SKIPS = TESTS.format(body="self.skipTest('no recording')") + MAIN
FAILS = TESTS.format(body="self.fail('it is wrong')") + MAIN
# Python ends with status 0 for each of them.
SILENT = {
    "no unittest.main()": TESTS.format(body="self.fail('nobody runs this')"),
    "a test that ends the process": TESTS.format(body="os._exit(0)") + MAIN,
    "nothing at all": "",
}
# What the stages with Python tests start. The CPU suite is a toy too: no stage here needs Rust.
TREE = {
    "tools/ci/test_ci.py": GOOD,
    "tools/ci/test_analysis.py": GOOD,
    "tools/ci/test_cpu_suite.py": GOOD,
    "tools/ci/cpu_suite.py": "import sys\nprint('the suite ran', *sys.argv[1:])\n",
    "tools/ci/test_hygiene.py": GOOD,
    "tools/ci/hygiene.py": "print('hygiene ran')\n",
    "tools/kernel_lab/test_plan.py": GOOD,
    "tools/step_sim/test_step_sim.py": GOOD,
    "tools/prod_bench/test_ledger.py": GOOD,
    "tools/prod_bench/ledger.py": "print('the ledger was checked')\n",
}


class Stages(unittest.TestCase):
    def ci(self, *args, files={}):
        """(exit status, output) of ci.sh in a tree where `files` are not as in TREE."""
        with tempfile.TemporaryDirectory() as root:
            for name, text in {**TREE, **files}.items():
                path = Path(root) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
            shutil.copy(CI, Path(root) / "tools/ci/ci.sh")
            env = {**os.environ, "NVCC": f"{root}/no-nvcc"}
            done = subprocess.run(["bash", f"{root}/tools/ci/ci.sh", *args], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            return done.returncode, done.stdout

    def test_good_tests_pass_and_what_they_skip_is_listed(self):
        status, out = self.ci("--no-model-files", "test", "kernels", "tools", "hygiene", files={"tools/step_sim/test_step_sim.py": SKIPS})
        self.assertEqual(status, 0, out)
        self.assertEqual(out.splitlines()[-1], "== ci: passed: test kernels tools hygiene")
        self.assertIn("skipped 'no recording'\nOK (skipped=1)\n", out)
        for line in ("the suite ran --no-model-files", "no nvcc: the kernel budget was not checked", "the ledger was checked", "hygiene ran"):
            self.assertIn(line, out)

    def test_a_file_that_ran_no_test_fails(self):
        for why, text in SILENT.items():
            with self.subTest(why):
                status, out = self.ci("tools", files={"tools/step_sim/test_step_sim.py": text})
                self.assertEqual((status, out.splitlines()[-1]), (1, "== ci: FAILED: tools"), out)
                self.assertIn("-- tools/step_sim/test_step_sim.py\n", out)
                self.assertEqual(out.count("no result of any test"), 1, out)

    def test_every_stage_with_python_tests_holds_them_to_that(self):
        for stage, name in (
            ("test", "tools/ci/test_cpu_suite.py"),
            ("kernels", "tools/kernel_lab/test_plan.py"),
            ("tools", "tools/ci/test_analysis.py"),
            ("hygiene", "tools/ci/test_hygiene.py"),
        ):
            for text, says in ((SILENT["nothing at all"], "no result of any test"), (FAILS, "it is wrong")):
                with self.subTest(stage, says=says):
                    status, out = self.ci(stage, files={name: text})
                    self.assertEqual((status, says in out), (1, True), out)

    def test_the_other_stages_run_after_one_has_failed(self):
        status, out = self.ci("tools", "hygiene", files={"tools/prod_bench/test_ledger.py": FAILS})
        self.assertEqual((status, out.splitlines()[-1]), (1, "== ci: FAILED: tools"), out)
        self.assertIn("hygiene ran", out)

    def test_an_unknown_stage_is_a_wrong_call(self):
        status, out = self.ci("tool")
        self.assertEqual((status, out.startswith("usage: ")), (2, True), out)


if __name__ == "__main__":
    unittest.main()
