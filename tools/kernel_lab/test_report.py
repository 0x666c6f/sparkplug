#!/usr/bin/env python3
"""Tests of report.py. The last class compiles two toy kernels, if nvcc is there."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import limits  # noqa: E402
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

    def test_spills_that_ptxas_did_not_give_are_an_error(self):
        """They used to be 0, so a kernel that spills was within its budget. The same goes for a function it calls."""
        frame = "32 bytes stack frame, 40 bytes spill stores, 64 bytes spill loads"
        for old, new, kernel in [
            (frame, "32 bytes of stack, 40 bytes spilled, 64 bytes filled", "_Zk_linear_u4_batch"),
            ("    " + frame + "\n", "", "_Zk_linear_u4_batch"),
            ("    8 bytes stack frame, 4 bytes spill stores, 12 bytes spill loads\n", "", "_Zk_sample_verify"),
            ("ptxas info    : Function properties for _Zk_pick\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n", "", "_Zk_pick"),
        ]:
            with self.subTest(new), self.assertRaisesRegex(CannotMeasure, f"no stack frame and spills for {kernel}"):
                parse_ptxas(PTXAS.replace(old, new))
        self.assertEqual(parse_ptxas(PTXAS.replace("stack frame", "stack size")), parse_ptxas(PTXAS))  # an older ptxas

    def test_a_kernel_that_is_listed_twice(self):
        with self.assertRaisesRegex(CannotMeasure, "_Zk_sample_verify twice"):
            parse_ptxas(PTXAS + PTXAS)

    def test_no_kernel(self):
        self.assertEqual(parse_ptxas(""), {})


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

    def test_what_is_no_budget(self):
        """Such a file ended in a traceback, whose exit status is that of `over budget`, or was a limit nothing exceeds."""

        def kernel(**kw):
            return {"nvcc": "13.0.88", "arch": "sm_121a", "flags": ["-O3"], "kernels": {"a.cu": {"k_a": numbers(**kw)}}}

        good = json.dumps(kernel())
        cases = [
            ("[]", "nvcc"),
            ("7", "nvcc"),
            ("", "not a budget file"),
            (json.dumps({**kernel(), "flags": "-O3"}), "flags"),
            (json.dumps({**kernel(), "kernels": []}), "kernels"),
            (json.dumps({**kernel(), "kernels": {"a.cu": None}}), "a.cu"),
            (json.dumps({**kernel(), "kernels": {"a.cu": {"k_a": 40}}}), "a.cu k_a has 40; expected registers"),
            (json.dumps(kernel(more=1)), "more; expected registers"),
            (good.replace('"k_a": {', '"k_a": {"registers": 99, '), "registers is there twice"),
            (good.replace('{"a.cu": ', '{"a.cu": {}, "a.cu": '), "a.cu is there twice"),
            *((json.dumps({key: v for key, v in kernel().items() if key != gone}), gone) for gone in kernel()),
            *((json.dumps(kernel(registers=v)), "k_a: registers") for v in (float("nan"), float("inf"), "40", 40.5, True, None, -1, [])),
        ]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "budget.json"
            path.write_text(good)
            self.assertEqual(report.read_budget(path), kernel())
            for text, says in cases:
                path.write_text(text)
                with self.subTest(text):
                    with self.assertRaises(CannotMeasure) as e:
                        report.read_budget(path)
                    self.assertIn(says, str(e.exception))
                    self.assertIn("is not a budget file", str(e.exception))
            path.write_bytes(b"\xff\xfe")
            with self.assertRaisesRegex(CannotMeasure, "is not a budget file"):
                report.read_budget(path)
            with self.assertRaisesRegex(CannotMeasure, "no budget file"):
                report.read_budget(d)

    def test_the_committed_budget_covers_every_source(self):
        kept, there = set(report.read_budget(report.BUDGET)["kernels"]), {s.name for s in report.sources()}
        self.assertEqual(kept - there, set())
        if there - kept:  # the file belongs to whoever changes the kernels
            self.skipTest(f"budget.json is behind, it has no {', '.join(sorted(there - kept))}: run report.py --write")


class Tools(unittest.TestCase):
    def test_a_program_that_is_not_there(self):
        """nvcc may be, and cu++filt beside it not."""
        with tempfile.TemporaryDirectory() as d:
            tools = report.Toolchain({"NVCC": f"{d}/nvcc"})
            for call, name in ((tools.version, "nvcc"), (lambda: tools.demangle(["_Zk"]), "cu\\+\\+filt")):
                with self.subTest(name), self.assertRaisesRegex(CannotMeasure, f"cannot run .*/{name}: "):
                    call()
            self.assertEqual(tools.demangle([]), [])

    def test_a_message_of_any_bytes(self):
        """The compiler quotes the line that it cannot compile."""
        said = report.Toolchain({}).run([sys.executable, "-c", "import sys; sys.stderr.buffer.write(b'caf\\xe9'); sys.exit(1)"])
        self.assertEqual((said.returncode, said.stderr[:3], len(said.stderr)), (1, "caf", 4))  # what the last one becomes is up to the locale


ONE_KERNEL = """\
ptxas info    : Compiling entry function 'k_toy' for 'sm_121a'
ptxas info    : Function properties for k_toy
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, used 1 barriers, 256 bytes smem
"""


class Check(unittest.TestCase):
    """The command line, with a compiler that says what a test wants to hear."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.crate = Path(tmp.name)
        self.budget = self.crate / "budget.json"
        (self.crate / "kernels").mkdir()
        said = self.said = {}

        class Said(report.Toolchain):
            def version(self):
                return "13.0.88"

            def compile(self, src, out, *mode):
                return said[src.name]

            def demangle(self, names):
                return names

        self.enterContext(mock.patch.object(report, "Toolchain", Said))
        self.enterContext(mock.patch.dict(limits._compiled))
        self.source("toy.cu", ONE_KERNEL)

    def source(self, name, said):
        (self.crate / "kernels" / name).touch()
        self.said[name] = said

    def report(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = report.main([*args, "--crate", str(self.crate), "--budget", str(self.budget), "--no-wait"])
        return status, out.getvalue()

    def refused(self, says, *args):
        """Exit status 2, and the budget is what it was."""
        before = self.budget.read_bytes() if self.budget.is_file() else None
        status, out = self.report(*args)
        self.assertEqual((status, says in out), (2, True), out)
        self.assertEqual(self.budget.read_bytes() if self.budget.is_file() else None, before)

    def test_good_and_over(self):
        self.assertEqual(self.report("--write")[0], 0)
        self.assertEqual(self.report("--check"), (0, "ok: 1 kernels of 1 sources, 0 over budget, 0 below\n"))
        self.source("toy.cu", ONE_KERNEL.replace("0 bytes spill stores", "60 bytes spill stores"))
        status, out = self.report("--check")
        self.assertEqual(status, 1)
        self.assertIn("OVER BUDGET   toy.cu k_toy: spill_stores 0 -> 60", out)

    def test_a_report_in_other_words(self):
        self.report("--write")
        self.source("toy.cu", ONE_KERNEL.replace("0 bytes stack frame, 0 bytes spill stores", "64 bytes of stack, 60 bytes spill stores"))
        for act in "--check", "--write":
            self.refused("no stack frame and spills for k_toy", act)

    def test_no_kernel_at_all(self):
        """--write used to empty the budget then, and an empty budget is one that every --check meets."""
        self.report("--write")
        self.source("toy.cu", "")
        self.refused("ptxas names no kernel in toy.cu, so there is nothing to record", "--write")
        self.refused("ptxas names no kernel in toy.cu, so there is nothing to check", "--check")
        report.write_budget(self.budget, "13.0.88", "sm_121a", report.Toolchain().flags, {"toy.cu": {}})
        self.refused("nothing to check", "--check")
        self.assertEqual(self.report()[0], 0)  # the table may be empty

    def test_a_source_without_kernels_beside_one_with(self):
        self.source("glue.cu", "")
        self.assertEqual(self.report("--write")[0], 0)
        self.assertEqual(self.report("--check")[0], 0)
        self.refused("ptxas names no kernel in glue.cu", "--check", "glue")

    def test_every_prefix_has_a_source(self):
        """A mistyped one beside a good one used to be left out of the check without a word."""
        self.report("--write")
        self.assertEqual(self.report("--check", "toy")[0], 0)
        self.refused("no kernel source starts with k99", "--check", "toy", "k99")
        self.refused("no kernel source starts with k99, k98", "k99", "toy", "k98")

    def test_a_budget_it_cannot_write_or_read(self):
        self.budget.mkdir()
        self.refused("cannot write", "--write")
        self.refused("no budget file", "--check")

    def test_a_budget_that_nothing_is_over(self):
        self.report("--write")
        self.budget.write_text(self.budget.read_text().replace('"registers": 40', '"registers": NaN'))
        self.refused("k_toy: registers nan is not a limit", "--check")

    def test_a_kernel_nobody_has_measured(self):
        """limits.py launches one that is neither in the sources compiled here nor in budget.json."""
        limits._compiled.clear()
        (self.crate / "budget.json").write_text('{"kernels": {}}')
        with mock.patch.object(limits, "LAB", self.crate):
            self.refused("for a new kernel, run report.py --write")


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
