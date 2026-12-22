#!/usr/bin/env python3
"""Tests of report.py and of the helpers in lab.py. The last class compiles two toy kernels, if nvcc is there."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lab  # noqa: E402
import report  # noqa: E402
from report import BUDGETED, CannotMeasure, compare, parse_ptxas  # noqa: E402

# nvcc 13.0.88 on k14_sample.cu, k03_batch.cu and k11_dsa.cu; the names shortened, and spills given to exp64.
PTXAS = """\
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Zk_sample_verify' for 'sm_121a'
ptxas info    : Function properties for _Zk_sample_verify
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 49 registers, used 1 barriers, 41224 bytes smem
ptxas info    : Compile time = 48.578 ms
ptxas info    : Function properties for _Zexp64Ed
    8 bytes stack frame, 4 bytes spill stores, 12 bytes spill loads
ptxas info    : Compiling entry function '_Zk_linear_u4_batch' for 'sm_121a'
ptxas info    : Function properties for _Zk_linear_u4_batch
    32 bytes stack frame, 40 bytes spill stores, 64 bytes spill loads
ptxas info    : Used 80 registers, used 2 barriers, 32 bytes cumulative stack size
ptxas info    : Compile time = 90.101 ms
ptxas info    : Compiling entry function '_Zk_pick' for 'sm_121a'
ptxas info    : Function properties for _Zk_pick
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 30 registers, used 1 barriers
"""


def numbers(**kw):
    return {**dict.fromkeys(BUDGETED, 0), "registers": 40, **kw}


class Names(unittest.TestCase):
    def test_kernel_name(self):
        for text, name in [
            ("void <unnamed>::k_expert_line<(int)0, (int)1, (unsigned int)3, (unsigned int)2>(<unnamed>::ExpP)", "k_expert_line<0,1,3,2>"),
            ("void (anonymous namespace)::k_gdp_step<(unsigned int)16, (unsigned int)3>((anonymous namespace)::GdpStepP)", "k_gdp_step<16,3>"),
            ("<unnamed>::k_pick_parts(const float *, unsigned int, unsigned int, Pick *)", "k_pick_parts"),
            ("k_plain", "k_plain"),
        ]:
            self.assertEqual(lab.kernel_name(text), name)


class Ptxas(unittest.TestCase):
    def test_numbers(self):
        k = parse_ptxas(PTXAS)
        self.assertEqual(list(k), ["_Zk_sample_verify", "_Zk_linear_u4_batch", "_Zk_pick"])
        self.assertEqual(k["_Zk_pick"], {"registers": 30, "stack": 0, "spill_stores": 0, "spill_loads": 0, "static_smem": 0})
        self.assertEqual(k["_Zk_linear_u4_batch"], {"registers": 80, "stack": 32, "spill_stores": 40, "spill_loads": 64, "static_smem": 0})

    def test_what_a_called_function_spills_counts_for_its_kernel(self):
        self.assertEqual(parse_ptxas(PTXAS)["_Zk_sample_verify"], {"registers": 49, "stack": 8, "spill_stores": 4, "spill_loads": 12, "static_smem": 41224})

    def test_a_kernel_without_a_register_count_is_an_error(self):
        with self.assertRaises(CannotMeasure):
            parse_ptxas(PTXAS.replace("Used 30 registers", "Used some registers"))


class Compare(unittest.TestCase):
    def setUp(self):
        self.budget = {"kernels": {"a.cu": {"k_a": numbers(), "k_b": numbers(dynamic_smem=None)}, "b.cu": {"k_a": numbers()}}}

    def measured(self, **kw):
        return {"a.cu": {"k_a": numbers(**kw), "k_b": numbers(dynamic_smem=None)}, "b.cu": {"k_a": numbers()}}

    def test_the_same(self):
        self.assertEqual(compare(self.measured(), self.budget), ([], []))

    def test_every_number_is_held(self):
        for key in BUDGETED:
            over, under = compare(self.measured(**{key: 48}), self.budget)
            self.assertEqual((over, under), ([f"a.cu k_a: {key} {40 if key == 'registers' else 0} -> 48"], []))

    def test_below_is_not_a_failure(self):
        self.assertEqual(compare(self.measured(registers=39), self.budget), ([], ["a.cu k_a: registers 40 -> 39"]))

    def test_a_kernel_the_launchers_start_to_use(self):
        now = self.measured()
        now["a.cu"]["k_b"]["dynamic_smem"] = 512
        self.assertEqual(compare(now, self.budget)[0], ["a.cu k_b: dynamic_smem 0 -> 512"])

    def test_new_and_removed_kernels(self):
        now = self.measured()
        now["b.cu"]["k_new"] = numbers()
        del now["a.cu"]["k_b"]
        self.assertEqual(compare(now, self.budget)[0], ["b.cu k_new: not in the budget", "a.cu k_b: in the budget, but no longer a kernel"])

    def test_a_part_of_the_sources(self):
        now = self.measured()
        del now["b.cu"]
        self.assertEqual(compare(now, self.budget, whole=False), ([], []))
        self.assertEqual(compare(now, self.budget)[0], ["b.cu k_a: in the budget, but no longer a kernel"])


class Budget(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "budget.json"
            now = {"a.cu": {"k_a<1,2>": numbers(), "k_b": numbers(dynamic_smem=None)}, "empty.cu": {}}
            report.write_budget(path, "13.0.88", "sm_121a", ["-O3"], now)
            self.assertEqual(report.read_budget(path), {"nvcc": "13.0.88", "arch": "sm_121a", "flags": ["-O3"], "kernels": now})
            self.assertEqual(len([line for line in path.read_text().splitlines() if '"registers"' in line]), 2)

    def test_a_budget_without_a_column(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "budget.json"
            old = numbers()
            del old["dynamic_smem"]
            path.write_text(json.dumps({"kernels": {"a.cu": {"k_a": old}}}))
            for text in (path, Path(d) / "none.json"):
                with self.assertRaises(CannotMeasure):
                    report.read_budget(text)

    def test_the_committed_budget_covers_every_source(self):
        kept, there = set(report.read_budget(report.BUDGET)["kernels"]), {s.name for s in report.sources()}
        self.assertEqual(kept - there, set())
        if there - kept:  # the file belongs to whoever changes the kernels
            self.skipTest(f"budget.json is behind, it has no {', '.join(sorted(there - kept))}: run report.py --write")


class Quiet(unittest.TestCase):
    def test_flag(self):
        with tempfile.TemporaryDirectory() as d:
            flag = Path(d) / "quiet"
            self.assertFalse(lab.quiet_flag_set(flag))
            flag.touch()
            self.assertTrue(lab.quiet_flag_set(flag))
            old = flag.stat().st_mtime - 31 * 60
            os.utime(flag, (old, old))
            self.assertFalse(lab.quiet_flag_set(flag))

    def test_a_folder_counts_by_its_newest_entry(self):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d).stat().st_mtime - 31 * 60
            (Path(d) / "gpu").touch()
            os.utime(d, (old, old))
            self.assertTrue(lab.quiet_flag_set(d))
            os.utime(Path(d) / "gpu", (old, old))
            self.assertFalse(lab.quiet_flag_set(d))

    def test_waiting(self):
        with tempfile.TemporaryDirectory() as d:
            flag, slept, log = Path(d) / "quiet", [], io.StringIO()
            flag.touch()

            def sleep(seconds):
                slept.append(seconds)
                if len(slept) == 2:
                    flag.unlink()

            lab.wait_until_quiet_flag_clears(flag, sleep=sleep, log=log)
            self.assertEqual(slept, [20, 20])
            self.assertEqual(log.getvalue().count("waiting"), 1)


TOY = """#include <cuda_runtime.h>
__global__ void k_toy(float* p) {{
  __shared__ float s[{shared}];
  s[threadIdx.x] = p[threadIdx.x];
  __syncthreads();
  p[threadIdx.x] = s[threadIdx.x ^ 1];
}}
"""


class Compiler(unittest.TestCase):
    """The check end to end, on a crate of one kernel."""

    @classmethod
    def setUpClass(cls):
        try:
            report.Toolchain().version()
        except CannotMeasure as e:
            raise unittest.SkipTest(f"no compiler: {e}") from None

    def run_report(self, crate, *argv):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = report.main([*argv, "--crate", str(crate), "--budget", str(Path(crate) / "budget.json"), "--no-wait"])
        return status, out.getvalue()

    def test_check(self):
        with tempfile.TemporaryDirectory() as d:
            toy = Path(d) / "kernels" / "toy.cu"
            toy.parent.mkdir()
            toy.write_text(TOY.format(shared=64))
            status, out = self.run_report(d, "--check")
            self.assertEqual((status, "no budget file" in out), (2, True), out)
            self.assertEqual(self.run_report(d, "--write")[0], 0)
            status, out = self.run_report(d, "--check")
            self.assertEqual((status, out.splitlines()[-1]), (0, "ok: 1 kernels of 1 sources, 0 over budget, 0 below"))
            toy.write_text(TOY.format(shared=65))
            status, out = self.run_report(d, "--check")
            self.assertEqual(status, 1, out)
            self.assertIn("OVER BUDGET   toy.cu k_toy: static_smem 256 -> 260", out)
            toy.write_text(TOY.format(shared="none"))
            status, out = self.run_report(d, "--check")
            self.assertEqual((status, "toy.cu does not compile" in out), (2, True), out)


if __name__ == "__main__":
    unittest.main()
