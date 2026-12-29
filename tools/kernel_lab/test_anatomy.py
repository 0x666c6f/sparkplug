#!/usr/bin/env python3
"""Tests of anatomy.py. The last class reads the exports in lab.EXPORTS, and skips those not there."""
import contextlib
import io
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anatomy  # noqa: E402
import fake_export  # noqa: E402
from anatomy import Kind, Played, joins, lane_by_name, parts, span, sweep  # noqa: E402
from exports import BadExport, Export  # noqa: E402
from lab import LAB, export  # noqa: E402
from plan import Build, Shape, Step  # noqa: E402


def run(*args):
    """(exit status, standard output, standard error)"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = anatomy.main([str(a) for a in args])
    return status, out.getvalue(), err.getvalue()


def by_ticks(kernels, lanes):
    """What `sweep` computes, one microsecond after the other. Times must be whole microseconds."""
    time, own, alone = dict.fromkeys(("both", "main", "side", "idle"), 0), [0] * len(kernels), [0] * len(kernels)
    for t in range(min(k.start for k in kernels), max(k.end for k in kernels), 1000):
        oldest = {}
        for i, k in enumerate(kernels):
            if k.start <= t < k.end:
                oldest.setdefault(lanes[i], i)
        time["both" if len(oldest) == 2 else next(iter(oldest), "idle")] += 1000
        for i in oldest.values():
            own[i] += 1000
            alone[i] += 1000 * (len(oldest) == 1)
    return time, own, alone


def played(shape=(1, 2, 2), build=Build(), **kw):
    step = Step(Shape(*shape), build)
    return Played("a step", fake_export.play(step, **kw), [c.lane for c in step.call_of_each], step.call_of_each, step)


class Time(unittest.TestCase):
    def test_sweep_against_ticks(self):
        rng = random.Random(6)
        for gap in (1, 0, -3, -9):  # negative: the next kernel of the lane starts before this one ends
            s = played(us=lambda c, x: rng.randint(10, 40), gap=gap, at=50)
            time, own, alone = sweep(s.kernels, s.lanes)
            self.assertEqual((time, own, alone), by_ticks(s.kernels, s.lanes), gap)
            self.assertEqual(sum(time.values()), span(s.kernels))
            for lane, only in (("main", "main"), ("side", "side")):
                self.assertEqual(sum(o for o, x in zip(own, s.lanes) if x == lane), time["both"] + time[only])
            traced = sum(k.end - k.start for k in s.kernels)
            self.assertEqual(sum(own) < traced, gap < 0)

    def test_random_overlaps_against_ticks(self):
        rng = random.Random(7)
        one = fake_export.play(Step(Shape(1, 0, -1)))[0]
        for _ in range(200):
            kernels = []
            for start in sorted(rng.randrange(60) for _ in range(rng.randint(1, 9))):
                kernels.append(one._replace(start=start * 1000, end=(start + rng.randint(0, 20)) * 1000))
            if not any(k.end > k.start for k in kernels):
                continue
            lanes = [rng.choice(("main", "side")) for _ in kernels]
            whole = [(k, x) for k, x in zip(kernels, lanes) if k.end > k.start]  # one of no length takes no time
            time, own, alone = sweep(*zip(*whole))
            self.assertEqual((time, own, alone), by_ticks(*zip(*whole)))
            self.assertEqual((time, sum(own), sum(alone)), (lambda t, o, a: (t, sum(o), sum(a)))(*sweep(kernels, lanes)))

    def test_joins(self):
        """Side lanes of the trunk 100 µs longer than the main ones, those of the drafter 30 µs shorter."""
        step = Step(Shape(1, 2, 2))
        length = {}
        for call, _ in zip(step.call_of_each, step.launches):
            if call.forked:
                key = call.block, call.lane
                length[key] = length.get(key, 0) + 11

        def us(call, launch):
            if not call.forked:
                return 10
            seen.add((call.block, call.lane))
            last = sum(1 for x in done if x == (call.block, call.lane)) + 1 == length[call.block, call.lane] // 11
            done.append((call.block, call.lane))
            if not last:
                return 10
            target = 2000 + {("b", "side"): 100, ("d", "main"): 30}.get((call.block[0], call.lane), 0)
            return 10 + target - length[call.block, call.lane]

        seen, done = set(), []
        s = played(us=us)
        self.assertEqual(len(seen), 2 * 30)
        self.assertEqual(joins(s.kernels, s.lanes, s.calls), {"side": 28 * 100_000, "main": 2 * 30_000})

    def test_a_join_ends_the_fork(self):
        """In a draft, latent_up runs after the join: a long one makes nobody late."""
        plain, long = (joins(s.kernels, s.lanes, s.calls) for s in (played(), played(us=lambda c, x: 500 if c.what == "latent_up" and c.lane == "main" else 10)))
        self.assertEqual(plain, long)

    def test_seven_drafts_are_the_drafters(self):
        s = played((1, 7, 7), us=lambda c, x: 10, gap=0)
        p = parts(s.kernels, s.calls)
        first = next(k.start for k, c in zip(s.kernels, s.calls) if c.block == "mtp rows")
        self.assertEqual(p["drafter"], max(k.end for k in s.kernels) - max(k.end for k, c in zip(s.kernels, s.calls) if c.block == "sampler"))
        self.assertGreaterEqual(p["drafter"], max(k.end for k in s.kernels) - first)

    def test_parts_add_up(self):
        s = played(us=lambda c, x: 50 if c.block == "head" else 10, gap=0)
        p = parts(s.kernels, s.calls)
        self.assertEqual(list(p), ["trunk", "head", "drafter"])
        self.assertEqual(sum(p.values()), span(s.kernels))
        self.assertEqual(p["head"], (4 * 50 + 10) * 1000)  # the screen's four launches, and K14
        self.assertNotIn("drafter", parts(*(lambda s: (s.kernels, s.calls))(played((1, 0, -1)))))

    def test_a_kind(self):
        """Means over the steady steps; one step in ten took twice as long."""
        steps = [played(at=i * 100_000, us=lambda c, x, d=20 if i == 4 else 10: d, gap=0) for i in range(10)]
        k = Kind(steps)
        self.assertEqual((k.steps, len(k.steady)), (10, 9))
        self.assertAlmostEqual(k.mean, k.median / 1e6)
        for what in ("kernel", "call", "block"):
            rows = k.by(what).values()
            self.assertEqual(sum(r[0] for r in rows), 569)
            self.assertAlmostEqual(sum(r[3] for r in rows) + k.lanes["idle"], k.mean)

    def test_steady_steps_are_near_one_that_ran(self):
        """Halfway between two short steps and two long ones lies none. All four used to count as steady then, with a mean
        that no step came near."""
        for took, steady, mean in (([10, 10, 100, 100], 2, 10), ([100, 10], 1, 10), ([10, 11], 2, 10.5), ([100, 10, 100], 2, 100), ([10], 1, 10)):
            steps = [played(at=i * 100_000, us=lambda c, x, us=us: us, gap=0) for i, us in enumerate(took)]
            k = Kind(steps)
            self.assertEqual((k.steps, len(k.steady)), (len(took), steady), took)
            self.assertAlmostEqual(k.mean, mean / 10 * span(played(gap=0).kernels) / 1e6)
            self.assertTrue(all(abs(span(s.kernels) - k.median) <= anatomy.STEADY * k.median for s in k.steady), took)

    def test_steps_of_a_kind_launch_the_same_kernels(self):
        """By name, 16 streams that make a draft and four of four rows that make two are both `16 rows, 815 kernels`.
        Their times were added up by place, whatever ran there."""
        steps = [fake_export.play(Step(Shape(*shape)), at=1) for shape in ((16, 0, 1), (4, 3, 2), (16, 0, 1))]
        found = anatomy.kinds([Played(f"{ks[0].grid[1]} rows, {len(ks)} kernels", ks, [lane_by_name(k) for k in ks], None, None) for ks in steps])
        self.assertEqual({k.name for k in found}, {"16 rows, 815 kernels"})
        self.assertEqual(sorted(k.steps for k in found), [1, 2])
        for k in found:
            ran = steps[0] if k.steps == 2 else steps[1]
            launched = {}
            for x in ran:
                launched[x.name, lane_by_name(x)] = launched.get((x.name, lane_by_name(x)), 0) + 1
            self.assertEqual({key: t[0] for key, t in k.by("kernel").items()}, launched)

    def test_one_lane(self):
        s = played(build=Build(dual=False))
        time, own, alone = sweep(s.kernels, s.lanes)
        self.assertEqual((time["both"], time["side"]), (0, 0))
        self.assertEqual(own, alone)


class CommandLine(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run.sqlite"
        self.kernels = []
        for i, streams in enumerate((1, 8, 8, 8)):
            self.kernels += fake_export.play(Step(Shape(streams, 2, 2)), i * 100_000, correlation=1 + 2 * i)

    def anatomy(self, *args):
        self.path.unlink(missing_ok=True)
        return run(fake_export.write(self.path, self.kernels), *args)

    def test_the_kind_that_took_most_time_comes_first(self):
        status, out, err = self.anatomy()
        self.assertEqual((status, err), (0, ""))
        self.assertIn("4 steps; lanes from plan.py; build: today's source", out)
        self.assertRegex(out, r"(?m)^1  8 x 3 rows, 2 drafts +3 +3 ")
        self.assertRegex(out, r"(?m)^2  1 x 3 rows, 2 drafts +1 +1 ")
        self.assertRegex(out, r"(?m)^step +827 ")
        self.assertRegex(self.anatomy("--step", 2)[1], r"(?m)^step +569 ")

    def test_by_call_and_block(self):
        by_call = self.anatomy("--by", "call")[1]
        self.assertRegex(by_call, r"(?m)^experts +side +90 .* [\d,.]+ +\d+$")
        step = Step(Shape(8, 2, 2))
        planned = sum(c.read + c.state for c in step.calls) / 1e6
        self.assertRegex(by_call, rf"(?m)^step +827 .* {planned:,.1f} +\d+$")
        blocks = [line.split()[0] for line in self.anatomy("--by", "block")[1].splitlines() if line.startswith("b") and line[1:3].isdigit()]
        self.assertEqual(blocks, sorted(blocks))
        self.assertEqual(len(set(blocks)), 40)

    def test_no_plan_means_lanes_by_name(self):
        """A kernel the plan has never heard of, as after a change to K06."""
        trunk = "k_expert_line<0", "k_expert_batch_w"
        self.kernels = [k._replace(name="k_expert_once<8>") if k.name.startswith(trunk) else k for k in self.kernels]
        status, out, _ = self.anatomy()
        self.assertEqual(status, 0)
        self.assertIn("no plan for these steps, lanes by kernel name", out)
        self.assertIn("NOT AS PLANNED: kernel", out)
        self.assertRegex(out, r"(?m)^1  24 rows, 827 kernels ")
        self.assertRegex(out, r"(?m)^k_router_gate_rows +side ")
        self.assertRegex(out, r"(?m)^k_linear_gemm<2> +side ")
        self.assertRegex(out, r"(?m)^k_expert_once<8> +side ")
        status, out, err = self.anatomy("--by", "call")
        self.assertEqual((status, out), (2, ""))
        self.assertIn("needs the plan", err)

    def test_refuses_an_export_without_the_boundary(self):
        self.kernels = [k for k in self.kernels if k.name != "k_head_order"]
        for lanes in ("plan", "name"):
            status, out, err = self.anatomy("--lanes", lanes)
            self.assertEqual((status, out), (2, ""))
            self.assertIn("none of its 3046 kernels is k_head_order", err)
            self.assertIn("k_expert_reduce", err)
        # Another kernel may serve, if every step has it.
        self.assertEqual(self.anatomy("--lanes", "name", "--boundary", "k_head_collect")[0], 0)
        self.assertEqual(self.anatomy("--boundary", "k_misspelt")[0], 2)

    def test_a_run_without_the_screen(self):
        """--no-head-screen: every step has the boundary kernel k_head_post. They had no plan, so no lanes nor calls either."""
        self.kernels = fake_export.play(Step(Shape(2, 2, 2, "full")), at=1)
        self.assertEqual(self.anatomy()[0], 2)
        status, out, err = self.anatomy("--boundary", "k_head_post", "--by", "call")
        self.assertEqual((status, err), (0, ""))
        self.assertIn("lanes from plan.py; build: today's source\n", out)
        self.assertRegex(out, r"(?m)^ *1 +2 x 3 rows, 2 drafts, whole head +1 ")
        self.assertRegex(out, r"(?m)^whole head +main +4 ")

    def test_batches_that_share_the_whole_head(self):
        """Its launches and bytes are those that ran, four reads or eight, whichever way the build has; the step of one stream
        has another check, and is a step all the same."""
        for build, says, launches, mb in ((Build(), "today's source", 4 + 1, "1,862.3"), (Build(full_head="by entry"), "full head by entry", 8 + 8, "3,724.5")):
            with self.subTest(says):
                self.kernels = []
                for i, shape in enumerate(((1, 2, 2), (8, 1, 1), (8, 1, 1))):
                    self.kernels += fake_export.play(Step(Shape(*shape, "full"), build), i * 100_000, correlation=1 + 2 * i)
                for boundary in "k_head_post", "k_head_check":
                    status, out, err = self.anatomy("--boundary", boundary, "--by", "call")
                    self.assertEqual((status, err), (0, ""))
                    self.assertIn(f"3 steps; lanes from plan.py; build: {says}\n", out)
                    self.assertRegex(out, r"(?m)^ *1 +8 x 2 rows, 1 draft, whole head +2 ")
                    self.assertRegex(out, r"(?m)^ *2 +1 x 3 rows, 2 drafts, whole head +1 ")
                    self.assertRegex(out, rf"(?m)^whole head +main +{launches} .* {mb} +\d+$")
                kernels = self.anatomy("--boundary", "k_head_post")[1]
                self.assertRegex(kernels, rf"(?m)^{'k_head_check +main +1' if launches == 5 else 'k_head_post +main +8'} ")
                self.assertNotRegex(kernels, rf"(?m)^{'k_head_post' if launches == 5 else 'k_head_check'} ")

    def test_refuses_a_boundary_outside_the_steps(self):
        self.kernels = [k._replace(node=0) if k.name == "k_head_order" else k for k in self.kernels]
        status, out, err = self.anatomy()
        self.assertEqual((status, out), (2, ""))
        self.assertIn("no whole decode step", err)

    def test_refuses_a_file_that_is_not_there(self):
        self.assertEqual(run(self.path)[:2], (2, ""))

    def test_a_call_that_never_had_its_lane(self):
        """An older kernel may run on until it is over, or it took no time at all: bytes, but no time to divide them by."""
        for us in 0, 2:
            self.kernels = fake_export.play(Step(Shape(1, 2, 2)), at=1, us=lambda c, x: us if c.what == "eagle" else 10, gap=-3 if us else 1)
            for by in "call", "block":
                status, out, err = self.anatomy("--by", by)
                self.assertEqual((status, err), (0, ""))
            self.assertRegex(self.anatomy("--by", "call")[1], r"(?m)^eagle +main +3 +0\.000 +0\.0 .* [\d,.]+ +-$")

    def test_a_step_that_took_no_time(self):
        """There are no shares of it."""
        self.kernels = [k._replace(end=k.start) for k in fake_export.play(Step(Shape(1, 2, 2)), at=1)]
        for lanes in "plan", "name":
            status, out, err = self.anatomy("--lanes", lanes)
            self.assertEqual((status, out), (2, ""))
            self.assertIn("a step whose 569 kernels all took no time", err)
        with self.assertRaises(BadExport):
            anatomy.play(Export(self.path))

    def test_a_step_without_the_boundary_is_there_to_be_seen(self):
        """The second of four. It counted as cut off by the end of the trace."""
        self.kernels = [k for k in self.kernels if not (k.name == "k_head_order" and k.correlation in (3, 4))]
        status, out, _ = self.anatomy()
        self.assertEqual(status, 0)
        self.assertIn("4 steps; lanes from plan.py", out)
        self.assertRegex(out, r"NOT AS PLANNED: kernel \d+ of 826 is k_rescore")
        self.assertRegex(out, r"(?m)^\d  24 rows, 826 kernels +1 ")


class Names(unittest.TestCase):
    def test_lane_by_name(self):
        """By name every kernel gets the plan's lane, but for the projections and norms that both lanes use."""
        for streams in (1, 8):
            step = Step(Shape(streams, 2, 2))
            for k, c in zip(fake_export.play(step), step.call_of_each):
                if c.what in ("latent_down", "latent_up", "shortcut norm"):
                    self.assertEqual(lane_by_name(k), "main")
                else:
                    self.assertEqual(lane_by_name(k), c.lane, (k.name, c.what))

    def test_every_kernel_of_the_experts(self):
        """The plan has none with packed scales (--packed-scales), so a step with these gets its lanes by name. This looked
        at the launches of a few calls, `k_expert` not among them, and asked for one of three kernels, which was the
        reduction. Now it is every kernel in the budget but L2's, which no step of the engine launches."""
        one = fake_export.play(Step(Shape(1, 0, -1)))[0]
        sources = json.loads((LAB / "budget.json").read_text())["kernels"]
        self.assertLessEqual({"k_s2_line<1,1,3>", "k_s2_wide<1,1>"}, set(sources["k08_s2.cu"]))
        self.assertIn("k_expert<1,1,4>", sources["k06_experts.cu"])
        for source, kernels in sources.items():
            if source == "l2_sparse_w2.cu":
                continue
            for name in kernels:
                gate = name in ("k_linear_gate_bf16", "k_linear_gemm<2>")
                lane = "side" if gate or source.startswith(("k05_", "k06_", "k07_", "k08_")) else "main"
                self.assertEqual(lane_by_name(one._replace(name=name)), lane, name)


class Recorded(unittest.TestCase):
    def kind(self, name, by_name=False):
        if not (path := export(name)):
            self.skipTest(f"no {name}.sqlite")
        return anatomy.kinds(anatomy.play(Export(path), by_name=by_name)[0])[0]

    def near(self, kind, step, both, main, side):
        for ran, said in ((kind.mean, step), (kind.lanes["both"], both), (kind.lanes["main"], main), (kind.lanes["side"], side)):
            self.assertLess(abs(ran - said), max(0.05 * said, 0.06), (ran, said))

    def test_the_backlogs_lanes(self):
        """§2.1 of the ideation backlog, from windows between two ends of the boundary kernel and lanes by name."""
        self.near(self.kind("h2a-c1", by_name=True), 18.7, 9.6, 8.5, 0.6)
        self.near(self.kind("g4b-c8", by_name=True), 60.6, 18.4, 25.0, 16.9)

    def test_eight_streams(self):
        """The experts run alone for long stretches, but it is the main lane that reaches the joins last."""
        k = self.kind("g4b-c8")
        self.assertEqual(k.name, "8 x 3 rows, 2 drafts")
        calls = k.by("call")
        self.assertGreater(calls["experts", "side"][2], 0.95 * k.lanes["side"])
        self.assertGreater(k.late["main"], 5 * k.late["side"])

    def test_one_lane(self):
        k = self.kind("one4")
        self.assertEqual((k.lanes["both"], k.lanes["side"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
