#!/usr/bin/env python3
"""Tests of fake_export.py: what it writes is read back as it was, and looks like a run of the plan it was made from.
The tests of plan.py and anatomy.py rest on it."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_export  # noqa: E402
import limits  # noqa: E402
from exports import Export  # noqa: E402
from lab import LAB, kernel_name  # noqa: E402
from plan import Prefill, Shape, Step  # noqa: E402

SHAPES = (1, 0, -1), (1, 2, 2), (8, 1, 1)


class Names(unittest.TestCase):
    def test_every_kernel_there_is(self):
        """Written as the compiler does, and read back as every tool here does."""
        there = {name for kernels in json.loads((LAB / "budget.json").read_text())["kernels"].values() for name in kernels}
        self.assertGreater(len(there), 100)
        for name in there:
            self.assertEqual(kernel_name(fake_export.demangled(name)), name)

    def test_as_the_compiler_writes_them(self):
        self.assertEqual(fake_export.demangled("k_a<16,3>"), "void <unnamed>::k_a<(int)16, (int)3>(<unnamed>::P)")
        self.assertEqual(fake_export.demangled("k_a"), "<unnamed>::k_a(<unnamed>::P)")


class Files(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run.sqlite"

    def test_what_is_written_is_read(self):
        kernels = fake_export.eager(Prefill(100)) + fake_export.play(Step(Shape(8, 2, 2)), at=100_000, correlation=5000)
        self.assertEqual(Export(fake_export.write(self.path, kernels)).kernels, sorted(kernels, key=lambda k: (k.start, k.end)))

    def test_a_step_is_read_as_the_plan_has_it(self):
        kernels = [k for i, shape in enumerate(SHAPES) for k in fake_export.play(Step(Shape(*shape)), at=100_000 * i, correlation=1 + 2 * i)]
        found = Export(fake_export.write(self.path, kernels)).steps()
        self.assertEqual(len(found), len(SHAPES))
        for graphs, shape in zip(found, SHAPES):
            step = Step(Shape(*shape))
            self.assertEqual(tuple(map(len, graphs)), step.graphs())
            self.assertEqual([(k.name, k.grid, k.threads, k.dynamic) for nodes in graphs for k in nodes], [(x.kernel, x.grid, x.threads, x.dynamic) for x in step.launches])


class Times(unittest.TestCase):
    def lanes(self, kernels):
        return [[k for k in kernels if k.stream == stream] for stream in (fake_export.MAIN, fake_export.SIDE)]

    def test_the_lanes_of_a_fork_run_side_by_side(self):
        step = Step(Shape(8, 2, 2))
        for gap in 1, 0, -3:
            kernels = fake_export.play(step, at=50, gap=gap)
            self.assertEqual(min(k.start for k in kernels), 50_000)
            self.assertEqual({k.end - k.start for k in kernels}, {10_000})
            self.assertEqual([k.stream == fake_export.SIDE for k in kernels], [c.lane == "side" for c in step.call_of_each])
            forks = {}
            for k, call in zip(kernels, step.call_of_each):
                if call.forked:
                    forks.setdefault(call.block, {}).setdefault(call.lane, []).append(k)
            self.assertEqual(len(forks), 30)  # 28 blocks with experts, two drafts
            for lanes in forks.values():
                self.assertEqual(lanes["main"][0].start, lanes["side"][0].start)
            for lane in self.lanes(kernels):  # one after the other, and at a join after the later of the two
                self.assertTrue(all(b.start - a.end >= gap * 1000 for a, b in zip(lane, lane[1:])))

    def test_a_kernel_takes_what_it_is_told_to(self):
        step = Step(Shape(1, 2, 2))
        kernels = fake_export.play(step, us=lambda call, x: 70 if x.kernel == "k_head_order" else 5)
        self.assertEqual({(k.name == "k_head_order", k.end - k.start) for k in kernels}, {(True, 70_000), (False, 5_000)})

    def test_kernels_launched_one_by_one(self):
        program = Prefill(limits.STEP_ROWS + 1)
        kernels = fake_export.eager(program, at=7, correlation=3)
        self.assertEqual([k.name for k in kernels], [x.kernel for x in program.launches])
        self.assertEqual([k.correlation for k in kernels], list(range(3, 3 + len(kernels))))
        self.assertEqual({k.node for k in kernels}, {0})
        self.assertTrue(all(a.end < b.start for a, b in zip(kernels, kernels[1:])))


if __name__ == "__main__":
    unittest.main()
