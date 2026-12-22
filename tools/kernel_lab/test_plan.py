#!/usr/bin/env python3
"""Tests of plan.py and exports.py. The last class reads the exports in lab.EXPORTS, and skips those not there."""
import contextlib
import io
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_export  # noqa: E402
import plan  # noqa: E402
from exports import BadExport, Export  # noqa: E402
from lab import EXPORTS  # noqa: E402
from plan import Build, Prefill, Shape, Step  # noqa: E402

TODAY = Build()
# Exports of one stream do not show how a build takes a batch: they count as the nearest to today's.
EAGLE_TWICE = Build(k03="reads eagle twice")  # main before b6f4d18
NO_QUEUE = replace(EAGLE_TWICE, expert_queue=False)  # main before a738908
B809F2A = replace(NO_QUEUE, dsa_batch=False)  # main before 20abb17
NO_FACTORS = replace(NO_QUEUE, k09="step, no factors")
OLD_K09 = replace(NO_QUEUE, k09="prep + scan")
ONE_LANE = replace(OLD_K09, dual=False)
K11_BY_ENTRY = replace(OLD_K09, dsa_batch=False)
HEADS_BY_ENTRY = replace(K11_BY_ENTRY, head_batch=False)
K03_BY_WINDOW = replace(HEADS_BY_ENTRY, k03="by window")

# Kernels in the two graphs of the steps that ran, [MEASURED] in nsys exports of 2026-12-21 and -22.
RECORDED = [
    (NO_FACTORS, (1, 0, 2), (16, 552)),  # h2a-c1
    (NO_FACTORS, (1, 1, 0), (16, 499)),
    (NO_FACTORS, (1, 2, 1), (16, 524)),
    (NO_FACTORS, (1, 2, 2), (16, 553)),
    (OLD_K09, (1, 0, 2), (18, 582)),  # g4b-c1
    (OLD_K09, (1, 0, 0), (18, 529)),
    (OLD_K09, (1, 2, 1), (18, 554)),
    (OLD_K09, (1, 2, 2), (18, 583)),
    (ONE_LANE, (1, 1, 0), (18, 529)),  # one4
    (ONE_LANE, (1, 2, 1), (18, 553)),
    (ONE_LANE, (1, 2, 2), (18, 581)),
    (K11_BY_ENTRY, (2, 1, 0), (24, 644)),  # g4b-c8
    (K11_BY_ENTRY, (3, 1, 0), (34, 874)),
    (K11_BY_ENTRY, (2, 2, 2), (30, 825)),
    (K11_BY_ENTRY, (3, 2, 2), (34, 1087)),
    (K11_BY_ENTRY, (4, 2, 2), (38, 1209)),
    (K11_BY_ENTRY, (5, 2, 2), (42, 1335)),
    (K11_BY_ENTRY, (6, 2, 2), (46, 1485)),
    (K11_BY_ENTRY, (7, 2, 2), (50, 1607)),
    (K11_BY_ENTRY, (8, 2, 2), (54, 1729)),
    (HEADS_BY_ENTRY, (3, 1, 0), (34, 882)),  # g4a-c8
    (HEADS_BY_ENTRY, (2, 2, 2), (30, 837)),
    (HEADS_BY_ENTRY, (5, 2, 2), (42, 1383)),
    (HEADS_BY_ENTRY, (8, 2, 2), (54, 1813)),
    (K03_BY_WINDOW, (2, 1, 0), (24, 648)),  # g3a-c8d
    (K03_BY_WINDOW, (2, 2, 2), (30, 838)),
    (K03_BY_WINDOW, (5, 2, 2), (60, 1632)),
    (K03_BY_WINDOW, (8, 2, 2), (90, 2392)),
]


def run(*args):
    """(exit status, what was printed)"""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        status = plan.main([str(a) for a in args])
    return status, out.getvalue()


def total(calls, field):
    return sum(getattr(c, field) for c in calls)


class Launches(unittest.TestCase):
    def test_recorded_steps(self):
        for build, shape, graphs in RECORDED:
            self.assertEqual(Step(Shape(*shape), build).graphs(), graphs, (str(build), shape))

    def test_todays_source(self):
        """No export is as new. The step's lists as they are, for whoever changes them."""
        for build, streams, k, drafts, launches in [(TODAY, 1, 0, 2, 568), (TODAY, 1, 2, 2, 569), (TODAY, 8, 1, 1, 795), (TODAY, 8, 2, 2, 827), (B809F2A, 1, 2, 2, 569), (B809F2A, 8, 2, 2, 1303)]:
            self.assertEqual(len(Step(Shape(streams, k, drafts), build).launches), launches, (str(build), streams, k))

    def test_only_the_sampler_still_grows_by_the_stream(self):
        """From three streams of three rows on, more streams add launches of K14, and of K03 where its groups split."""
        few, many = (Counter(c.what for c in Step(Shape(n, 2, 2)).calls for _ in c.launches) for n in (5, 8))
        self.assertEqual({w for w in few if few[w] != many[w]} - {w for w in few if plan.FAMILY_OF[w] == "K03 linear"}, {"sample", "verify"})

    def test_the_engines_default_drafts(self):
        self.assertEqual([plan.default_k(n) for n in range(1, 9)], [2, 2, 2, 1, 1, 1, 1, 1])

    def test_recorded_prefill(self):
        for rows, mtp, start, launches in [(4960, True, 0, 865), (4961, False, 0, 858), (33, False, 4961, 626), (5294, True, 0, 881), (5953, True, 0, 929), (7253, True, 0, 1009)]:
            self.assertEqual(len(Prefill(rows, mtp, start).launches), launches, rows)

    def test_calls_do_not_depend_on_the_streams(self):
        """A step program is one list of calls, however many slots it serves; only their launches grow."""
        for build in TODAY, B809F2A, K11_BY_ENTRY:
            calls = {tuple((c.lane, c.block, c.what) for c in Step(Shape(n, 2, 2), build).calls) for n in range(1, 9)}
            self.assertEqual(len(calls), 1)

    def test_side_lane(self):
        step = Step(Shape(8, 2, 2))
        side = {c.what for c in step.calls if c.lane == "side"}
        self.assertEqual(side, {"router", "latent_down", "experts", "latent_up", "shortcut norm"})
        self.assertEqual(len({c.block for c in step.calls if c.lane == "side"}), 28 + 2)
        self.assertTrue(all(c.forked for c in step.calls if c.lane == "side"))
        joined = [c.what for c in step.calls if c.block == "draft 1" and not c.forked]
        self.assertEqual(joined, ["embed", "eagle norms", "eagle", "latent_up", "shared_w2", "output norm", "draft head"])
        self.assertFalse([c for c in Step(Shape(8, 2, 2), ONE_LANE).calls if c.lane == "side"])

    def test_refuses_what_the_source_refuses(self):
        with self.assertRaises(ValueError):
            Step(Shape(9, 0, -1))
        with self.assertRaises(ValueError):
            Step(Shape(8, 3, 2))
        with self.assertRaises(plan.DoesNotFit):
            Step(Shape(1, 4, 2))  # five rows of a window in K09


class Bytes(unittest.TestCase):
    """Against the table of docs/CUDA_KERNELS.md §4.2: K = 2, one stream, the whole INT4 draft head."""

    def setUp(self):
        self.step = Step(Shape(1, 2, 2), Build(draft_screen=False))

    def mb(self, what, field="once", drafter=False):
        whats = plan.FAMILY.get(what, (what,))
        calls = [c for c in self.step.calls if c.what in whats and c.block.startswith(("mtp", "draft")) == drafter]
        return round(total(calls, field) / 1e6, 1)

    def test_weights(self):
        for family, documented in [("K03 linear", 2086.6), ("K05 router", 88.1), ("K06, K08 experts", 1098.9), ("K09 gdp", 23.2), ("K11 dsa index", 6.5), ("K13 head", 251.7)]:
            self.assertEqual(self.mb(family), documented, family)
        self.assertEqual(round(sum(c.once for c in self.step.calls if c.block.startswith(("mtp", "draft"))) / 1e6, 1), 352.9)
        self.assertEqual(round(total(self.step.calls, "once") / 1e6, 1), 3907.9)

    def test_state(self):
        kv = self.mb("attention", "state") + self.mb("attention", "state", drafter=True)
        self.assertAlmostEqual(kv, 30.3, places=1)
        scans = total([c for c in self.step.calls if c.what == "dsa top-k"], "state")
        self.assertEqual(scans, 10 * 5633 * 132)
        # One state read and three written a mixer; the table leaves out the conv windows, 101,376 B each.
        gdp = total([c for c in Step(Shape(1, 2, 2), OLD_K09).calls if c.what == "gdp"], "state")
        self.assertEqual(round((gdp - 32 * 4 * 101376) / 1e6, 1), 100.7)

    def test_factor_records_save_state(self):
        """Of a window of three, the second and third rows' states go out as 577 floats a head."""
        whole, factors = (total([c for c in Step(Shape(1, 2, 2), b).calls if c.what == "gdp"], "state") for b in (OLD_K09, TODAY))
        self.assertEqual(whole - factors, 32 * 2 * (786432 - 24 * 577 * 4))

    def test_the_line_kernels_read_shared_experts_again(self):
        """Eight streams, K = 2: per layer 203 routes on 82 different experts (the ideation backlog's R4)."""
        routes = 24 * plan.MEAN_ROUTES
        self.assertEqual(round(routes), 203)
        self.assertEqual(round(plan.distinct_experts(routes)), 82)
        one = next(c for c in Step(Shape(8, 2, 2)).calls if c.what == "experts")
        self.assertAlmostEqual(one.once, plan.distinct_experts(routes) * plan.W25_EXPERT)
        self.assertGreater(one.read, 1.8 * one.once)
        self.assertLess(one.read, routes * plan.W25_EXPERT)

    def test_a_batch_shares_the_passes_over_small_matrices(self):
        """24 rows: K11 projects four rows a pass and K05 scores eight, where each row or eight had a launch."""
        for build, projections, gates in ((TODAY, 6, 3), (B809F2A, 24, 3)):
            calls = {c.what: c for c in Step(Shape(8, 2, 2), build).calls[:40]}
            self.assertEqual((calls["dsa append"].read / calls["dsa append"].once, calls["router"].read / calls["router"].once), (projections, gates), str(build))

    def test_a_window_too_wide_for_its_kernel(self):
        """Since b6f4d18 three or four rows of `eagle` take one pass, not two: the window of one stream, and the second
        draft of three or four."""

        def passes(build, shape, block):
            return next(c.read / c.once for c in Step(Shape(*shape), build).calls if (c.what, c.block) == ("eagle", block))

        for shape, block, before in [((1, 1, 2), "mtp rows", 1), ((1, 2, 2), "mtp rows", 2), ((3, 2, 2), "draft 1", 2), ((4, 2, 2), "draft 1", 2), ((4, 2, 2), "mtp rows", 1)]:
            self.assertEqual((passes(TODAY, shape, block), passes(EAGLE_TWICE, shape, block)), (1, before), (shape, block))

    def test_groups_of_three(self):
        self.assertAlmostEqual(plan.groups_of_three(1e-6), 1e-6)  # a single route is a group
        self.assertGreater(plan.groups_of_three(203), plan.distinct_experts(203))
        self.assertAlmostEqual(plan.groups_of_three(9200) / 9200, 1 / 3, places=2)  # many routes fill their groups

    def test_against_measured_steps(self):
        """docs/ADRs/ADR-003, "The MTP policy, measured": ms a step on the GB10, by streams, K = 1 and K = 2. What a
        step loads takes 86 to 94 % of that at 225 GB/s, from 4 rows to 24."""
        measured = {2: (22.4, 25.5), 3: (26.2, 30.8), 4: (28.9, 36.2), 5: (33.3, 44.5), 6: (37.4, 49.7), 8: (44.2, 59.1)}
        for streams, steps in measured.items():
            for k, ms in zip((1, 2), steps):
                calls = Step(Shape(streams, k, k), NO_QUEUE).calls  # 4546809, which it measured
                planned = (total(calls, "read") + total(calls, "state")) / plan.PRACTICAL_BW * 1e3
                self.assertTrue(0.86 <= planned / ms <= 0.945, (streams, k, planned, ms))

    def test_a_single_row_reads_nothing_twice(self):
        for c in Step(Shape(1, 0, -1)).calls:
            self.assertEqual(c.once, c.read, c.what)


class AgainstAnExport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "run.sqlite"

    def steps(self, *steps, build=TODAY):
        kernels, at = [], 100_000
        for i, shape in enumerate(steps):
            kernels += fake_export.play(Step(Shape(*shape), build), at, correlation=1000 + 2 * i)
            at = kernels[-1].end // 1000 + 1000
        return kernels

    def check(self, kernels, **kw):
        return run("--check", fake_export.write(self.path, kernels, **kw))

    def test_as_planned(self):
        prefill = fake_export.eager(Prefill(100))
        status, out = self.check(prefill + self.steps((1, 0, 2), (8, 2, 2), (8, 2, 2), (3, 1, 0)))
        self.assertEqual(status, 0, out)
        self.assertIn("4 steps, 4 as planned; build: today's source", out)
        self.assertIn("8 x 3 rows, 2 drafts 2 827 24 + 803 24 + 803", " ".join(out.split()))
        self.assertIn(f"rows (kernels): 100 ({len(prefill)})", out)
        self.assertIn("0 in steps cut off by the trace, 0 others", out)

    def test_an_earlier_build(self):
        for build in EAGLE_TWICE, NO_QUEUE, B809F2A, ONE_LANE, K11_BY_ENTRY, HEADS_BY_ENTRY, K03_BY_WINDOW:
            self.path.unlink(missing_ok=True)
            status, out = self.check(self.steps((1, 2, 2), (4, 2, 2), build=build))
            self.assertEqual(status, 0, out)
            self.assertIn(f"build: {build}\n", out)

    def test_the_build_fits_every_step(self):
        """Eight streams do not show whether a build reads `eagle` twice; three do."""
        for shapes, build in ([(8, 2, 2)], TODAY), ([(8, 2, 2), (3, 2, 2)], EAGLE_TWICE):
            self.path.unlink(missing_ok=True)
            status, out = self.check(self.steps(*shapes, build=EAGLE_TWICE))
            self.assertEqual(status, 0, out)
            self.assertIn(f"build: {build}\n", out)

    def test_another_block_is_named(self):
        kernels = [k._replace(threads=256) if k.name == "k_dsa_select" else k for k in self.steps((1, 2, 2))]
        status, out = self.check(kernels)
        self.assertEqual(status, 0, out)
        self.assertIn("not all their grids and blocks", out)
        self.assertIn("ran k_dsa_select 3x1x1, 256 threads, 0 B; planned k_dsa_select 3x1x1, 512 threads, 0 B", out)

    def test_a_missing_launch(self):
        kernels = self.steps((1, 2, 2), (1, 2, 2))
        gone = next(i for i, k in enumerate(kernels) if k.name == "k_expert_reduce")
        status, out = self.check(kernels[:gone] + kernels[gone + 1 :])
        self.assertEqual(status, 1)
        self.assertIn("2 steps, 1 as planned", out)
        self.assertIn("NOT AS PLANNED: kernel", out)
        self.assertIn("has k_expert_reduce", out)

    def test_a_cut_elsewhere(self):
        """The same kernels, but the first graph ends one launch later."""
        kernels = self.steps((1, 2, 2))
        first = max(i for i, k in enumerate(kernels) if k.correlation == 1000)
        kernels[first + 1] = kernels[first + 1]._replace(correlation=1000, node=kernels[first].node + 1)
        status, out = self.check(kernels)
        self.assertEqual(status, 1)
        self.assertIn("1 steps, 0 as planned", out)

    def test_a_step_the_trace_cut_off(self):
        kernels = self.steps((1, 2, 2), (1, 2, 2))
        status, out = self.check(kernels[: 569 + 40])
        self.assertEqual(status, 0, out)
        self.assertIn("1 steps, 1 as planned", out)
        self.assertIn("40 in steps cut off by the trace", out)

    def test_refuses_an_export_without_the_boundary(self):
        kernels = [k for k in self.steps((1, 2, 2)) if k.name != "k_head_order"]
        status, out = self.check(kernels)
        self.assertEqual(status, 2)
        self.assertIn("none of its 568 kernels is k_head_order", out)
        self.assertIn("k_expert_reduce", out)  # what it does have
        self.assertNotIn("as planned", out)

    def test_refuses_an_export_without_graph_nodes(self):
        status, out = self.check(fake_export.eager(Prefill(100)), graph_nodes=False)
        self.assertEqual(status, 2)
        self.assertIn("--cuda-graph-trace=node", out)

    def test_refuses_what_is_no_export(self):
        self.assertEqual(run("--check", self.path)[0], 2)
        self.path.write_text("not a database, but long enough to look like something\n" * 40)
        self.assertEqual(run("--check", self.path)[0], 2)
        self.path.unlink()
        fake_export.sqlite3.connect(self.path).execute("create table other (x)").connection.close()
        status, out = run("--check", self.path)
        self.assertEqual(status, 2)
        self.assertIn("not an nsys export with CUDA kernels", out)


class CommandLine(unittest.TestCase):
    def test_tables(self):
        status, out = run()
        self.assertEqual(status, 0)
        lines = [line.split() for line in out.splitlines() if line.strip()[:1].isdigit()]
        self.assertEqual(len(lines), 12)
        self.assertEqual([words[:2] for words in lines if words[-1] == "yes"], [["1", "2"], ["2", "2"], ["4", "1"], ["8", "1"]])
        status, out = run("--streams", 8, "--k", 2)
        self.assertEqual(status, 0)
        self.assertIn("8 x 3 rows, 2 drafts: 439 launcher calls, 827 launches in graphs of 24 + 803", out)

    def test_list(self):
        status, out = run("--streams", 1, "--k", 2, "--list")
        self.assertEqual(status, 0)
        self.assertEqual(len(out.splitlines()), 569 + 4)

    def test_says_what_does_not_fit(self):
        status, out = run("--streams", "1,8", "--k", "2,3,4")
        self.assertEqual(status, 0)
        self.assertIn("K > 2 needs more ring entries", out)
        self.assertIn("streams 8, K 3: 8 x 4 rows: a step has at most 24 rows", out)
        self.assertIn("streams 1, K 4: K09: 5 rows need 114,640 B", out)
        self.assertEqual(run("--streams", 1, "--k", 4)[0], 2)


class Recorded(unittest.TestCase):
    def test_every_step_of_every_export(self):
        for name, build in [("h2a-c1", NO_FACTORS), ("g4b-c1", OLD_K09), ("dsa3", OLD_K09), ("k2-base", replace(OLD_K09, expert_queue=True)), ("one4", ONE_LANE), ("g4b-c8", K11_BY_ENTRY), ("g4a-c8", HEADS_BY_ENTRY), ("g3a-c8d", K03_BY_WINDOW)]:
            with self.subTest(name):
                path = EXPORTS / f"{name}.sqlite"
                if not path.is_file():
                    self.skipTest(f"no {path}")
                status, out = run("--check", path)
                self.assertEqual(status, 0, out)
                self.assertIn(f"build: {build}\n", out)
                # k2-base is older than K03's and K06's blocks of today: only its kernels are compared, and it counts
                # as the nearest build that has them. The others match to the byte.
                self.assertEqual("not all their grids and blocks" in out, name == "k2-base", out)

    def test_exports_are_opened_read_only(self):
        path = EXPORTS / "h2a-c1.sqlite"
        if not path.is_file():
            self.skipTest(f"no {path}")
        before = path.stat()
        self.assertEqual(len(Export(path).steps()), 242)
        self.assertEqual((before.st_mtime_ns, before.st_size), (path.stat().st_mtime_ns, path.stat().st_size))
        self.assertFalse(list(EXPORTS.glob("h2a-c1.sqlite-*")))
        with self.assertRaises(BadExport):
            Export(path).steps("k_no_such_kernel")


if __name__ == "__main__":
    unittest.main()
