#!/usr/bin/env python3
"""Tests of plan.py and exports.py. The last class reads the exports in lab.EXPORTS, and skips those not there."""
import contextlib
import io
import math
import random
import sys
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_export  # noqa: E402
import limits  # noqa: E402
import plan  # noqa: E402
from exports import BadExport, Export  # noqa: E402
from lab import export  # noqa: E402
from plan import Build, Prefill, Shape, Step  # noqa: E402

TODAY = Build()
FULL_BY_ENTRY = Build(full_head="by entry")  # main before k_head_check
A_ROW_ALONE = Build(k05="in flight", k11="one to four rows a copy")  # main before k_dsa_scan_step and k_dsa_select_step
COPIES = Build(k05="in flight", k11="one, three or four rows a copy")  # main before 6562d82
NO_ROOM = replace(COPIES, k03="48 blocks")  # main before 5fcf539
WIDE_SCREEN = replace(NO_ROOM, heads="512 threads")  # main before 6687771
SPILLING = replace(NO_ROOM, heads="spilling")  # main before 7a314ff
WARPS_24 = replace(SPILLING, k03="24 warps")  # main before 5b6fe71
BY_ROUTE = replace(WARPS_24, k06="by route")  # main before bbb05c4
FOUR_ROWS = replace(BY_ROUTE, k09="three records")  # main before 3a718e6
ONE_LOAD = replace(FOUR_ROWS, k05="one load at a time")  # main before 919bb23
EAGLE_TWICE = replace(ONE_LOAD, k03="reads eagle twice")  # main before 63a3761
NO_QUEUE = replace(EAGLE_TWICE, k06="by route, dealt out")  # main before 2c9914d
B809F2A = replace(NO_QUEUE, k05="by entry")  # main before cc72df5
K11_BY_ENTRY = replace(B809F2A, k09="prep + scan")
HEADS_BY_ENTRY = replace(K11_BY_ENTRY, heads="by entry")
K03_BY_WINDOW = replace(HEADS_BY_ENTRY, k03="by window")
# Exports of one stream do not show how a build takes a batch: they count as the nearest to today's.
NO_FACTORS = replace(NO_QUEUE, k09="step, no factors", heads="512 threads")
OLD_K09 = replace(NO_FACTORS, k09="prep + scan")
ONE_LANE = replace(OLD_K09, dual=False)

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
        """The step's lists as they are, for whoever changes them."""
        for build, streams, k, drafts, launches in [(TODAY, 1, 0, 2, 568), (TODAY, 1, 2, 2, 569), (TODAY, 1, 7, 7, 842), (TODAY, 8, 1, 1, 795), (TODAY, 8, 2, 2, 827), (B809F2A, 1, 2, 2, 569), (B809F2A, 8, 2, 2, 1303)]:
            self.assertEqual(len(Step(Shape(streams, k, drafts), build).launches), launches, (str(build), streams, k))

    def test_only_the_sampler_still_grows_by_the_stream(self):
        """From three streams of three rows on, more streams add launches of K14, and of K03 where its groups split."""
        few, many = (Counter(c.what for c in Step(Shape(n, 2, 2)).calls for _ in c.launches) for n in (5, 8))
        self.assertEqual({w for w in few if few[w] != many[w]} - {w for w in few if plan.FAMILY_OF[w] == "K03 linear"}, {"sample", "verify"})

    def test_the_engines_default_drafts(self):
        self.assertEqual([plan.default_k(n) for n in range(1, 9)], [2, 2, 2, 1, 1, 1, 1, 1])
        self.assertEqual([plan.most_k(n) for n in range(1, 9)], [7, 7, 7, 7, 5, 4, 3, 3])  # 32 rows, windows of eight

    def test_drafts_made(self):
        """The embeddings of a step tell how many drafts it made, whatever its build."""
        for shape in [(1, 0, -1), (1, 2, 0), (4, 1, 1), (8, 2, 2), (1, 7, 7)]:
            for build in TODAY, OLD_K09:
                if shape[1] <= 3 or build == TODAY:
                    self.assertEqual(plan.drafts_made(fake_export.play(Step(Shape(*shape), build))), shape[2], shape)

    def test_recorded_prefill(self):
        """In these passes each of the 32 mixers still had a launch for its records and one for the recurrence. In that of
        33 rows each of the 8 attentions was split over blocks, and had a launch that merged them."""
        for rows, mtp, start, launches in [(4960, True, 0, 865), (4961, False, 0, 858), (33, False, 4961, 626), (5294, True, 0, 881), (5953, True, 0, 929), (7253, True, 0, 1009)]:
            self.assertEqual(len(Prefill(rows, mtp, start).launches) + 32 + 8 * (rows <= 48), launches, rows)

    def test_calls_do_not_depend_on_the_streams(self):
        """A step program is one list of calls, however many slots it serves; only their launches grow."""
        for build in TODAY, B809F2A, K11_BY_ENTRY:
            calls = {tuple((c.lane, c.block, c.what) for c in Step(Shape(n, 2, 2), build).calls) for n in range(1, 9)}
            self.assertEqual(len(calls), 1)

    def test_an_audited_step(self):
        """device.rs splits a call with the whole head by entry, and the screen in the call goes with it. The plan had one
        screen for all entries, behind all the whole heads."""
        entry = "k_linear_u4_rows<2>", "k_head_post", "k_head_screen<2>", "k_head_collect", "k_head_order", "k_rescore_u4"
        for build in TODAY, HEADS_BY_ENTRY:
            steps = [Step(Shape(8, 1, 1, head), build) for head in ("audit", "full", "screen")]
            audited, whole, screen = (next(c for c in step.calls if c.block == "head") for step in steps)
            self.assertEqual([x.kernel for x in audited.launches], [*entry] * 8)
            self.assertEqual((audited.once, audited.read), (whole.once + screen.once, 8 * (whole.once + screen.once)))
            self.assertEqual(*([c for c in step.calls if c.block != "head"] for step in steps[::2]))

    def test_the_whole_head_of_a_batch(self):
        """Entries share its reads where that saves one, and then one check. Every other step, and every step of the build
        before, reads it entry by entry."""
        for n in range(1, plan.MAX_ENTRIES + 1):
            for w in range(1, min(plan.MAX_WINDOW, plan.STEP_ROWS // n) + 1):
                split, shared = n * -(-w // 4), -(-n * w // 4)
                for build, reads in (TODAY, min(split, shared)), (FULL_BY_ENTRY, split):
                    with self.subTest(streams=n, rows=w, build=str(build)):
                        call = next(c for c in Step(Shape(n, w - 1, -1, "full"), build).calls if c.block == "head")
                        self.assertEqual((call.once, call.read), (465_567_744, reads * 465_567_744))
                        ends = [x.kernel for x in call.launches if not x.kernel.startswith("k_linear_u4")]
                        self.assertEqual(ends, ["k_head_check"] if reads < split else ["k_head_post"] * n)
                        self.assertEqual(len(call.launches), reads + len(ends))
        for shape, less in ((8, 1, 1, "full"), 1_862_270_976), ((16, 1, 1, "full"), 3_724_541_952):
            one, by_entry = (sum(c.read for c in Step(Shape(*shape), build).calls if c.block == "head") for build in (TODAY, FULL_BY_ENTRY))
            self.assertEqual(by_entry - one, less)

    def test_only_the_bare_whole_head_is_shared(self):
        """Not that of an audit, nor the drafter's, nor one of another shape; and a screened step has none."""
        for shape in (8, 1, 1), (8, 1, 1, "audit"), (16, 1, 1, "audit"), (4, 3, 3, "full"), (2, 2, 2, "full"), (1, 7, 7, "full"):
            for older in {}, {"draft_screen": False}, {"heads": "by entry"}:
                with self.subTest(shape, **older):
                    one, by_entry = (Step(Shape(*shape), replace(build, **older)) for build in (TODAY, FULL_BY_ENTRY))
                    self.assertEqual(one.calls, by_entry.calls)
                    self.assertNotIn("k_head_check", {x.kernel for x in one.launches})
        drafter = [x.kernel for c in Step(Shape(8, 1, 1, "full"), replace(TODAY, draft_screen=False)).calls if c.what == "draft head" for x in c.launches]
        self.assertEqual(drafter, ["k_linear_u4", "k_head_post"] * 8)
        other = Step(Shape(8, 1, 1, "full"), g=replace(limits.NANO, vocab=limits.NANO.vocab // 2))
        self.assertNotIn("k_head_check", {x.kernel for x in other.launches})

    def test_only_who_samples_looks_at_the_logits(self):
        """Without the screen K14 makes a pre-pass over them. The plan had one in front of its verification too."""
        for drafts, what in (2, "sample"), (-1, "sample + verify"):
            step = Step(Shape(2, 2, drafts, "full"))
            self.assertEqual([c.what for c in step.calls for x in c.launches if x.kernel == "k_pick_parts"], [what] * 2)

    def test_routers_without_a_control_block(self):
        for streams, kernel in [(1, "k_linear_gate_bf16"), (2, "k_linear_gemm<2>"), (8, "k_linear_gemm<2>"), (9, "k_router_gate_rows")]:
            routers = [c for c in Step(Shape(streams, 2, 2)).calls if c.what == "router"]
            self.assertTrue(routers[0].launches[0].kernel.startswith("k_router_gate"))
            for c in routers[-2:]:
                self.assertEqual(c.launches[0].kernel, kernel)
                self.assertEqual(c.read, c.once * (2 if streams == 9 else 1))
        for build, kernel in [(TODAY, "k_linear_gate_bf16"), (Build(k05="draft GEMM"), "k_linear_gemm<2>"), (A_ROW_ALONE, "k_linear_gemm<2>")]:
            gate = next(c for c in Prefill(1, build=build).calls if c.what == "router")
            self.assertEqual(gate.launches[0].kernel, kernel)
            eager = fake_export.eager(Prefill(1, build=build))
            self.assertEqual(plan.prefill_passes(eager, build=build), ([(1, True, len(eager))], Counter()))

    def test_side_lane(self):
        step = Step(Shape(8, 2, 2))
        side = {c.what for c in step.calls if c.lane == "side"}
        self.assertEqual(side, {"router", "latent_down", "experts", "latent_up", "shortcut norm"})
        self.assertEqual(len({c.block for c in step.calls if c.lane == "side"}), 28 + 2)
        self.assertTrue(all(c.forked for c in step.calls if c.lane == "side"))
        joined = [c.what for c in step.calls if c.block == "draft 1" and not c.forked]
        self.assertEqual(joined, ["embed", "eagle norms", "eagle", "latent_up", "shared_w2", "output norm", "draft head"])
        self.assertFalse([c for c in Step(Shape(8, 2, 2), ONE_LANE).calls if c.lane == "side"])

    def test_the_first_matrix_behind_a_fork_leaves_sms_to_the_side_lane(self):
        """5fcf539: 36 blocks in a batch, for that one alone and only where there is a side lane."""

        def blocks(build, shape, block):
            calls = [c for c in Step(Shape(*shape), build).calls if c.block == block and c.lane == "main" and plan.FAMILY_OF[c.what] == "K03 linear"]
            return {c.what: math.prod(c.launches[0].grid) for c in calls}

        self.assertEqual(blocks(TODAY, (8, 1, 1), "b05"), blocks(NO_ROOM, (8, 1, 1), "b05") | {"wqkv_gate": 36})
        self.assertEqual(blocks(TODAY, (8, 1, 1), "draft 0"), blocks(NO_ROOM, (8, 1, 1), "draft 0") | {"shared_w1": 36})
        for build, shape, block in [(TODAY, (8, 1, 1), "b00"), (TODAY, (1, 2, 2), "b05"), (replace(TODAY, dual=False), (8, 1, 1), "b05")]:
            self.assertEqual(blocks(build, shape, block), blocks(replace(build, k03="48 blocks"), shape, block), (build, shape, block))

    def test_refuses_what_the_source_refuses(self):
        with self.assertRaises(ValueError):
            Step(Shape(17, 0, -1))
        with self.assertRaises(ValueError):
            Step(Shape(8, 4, 2))
        with self.assertRaises(plan.DoesNotFit):
            Step(Shape(1, 8, 2))  # nine rows of a window in K09
        with self.assertRaises(plan.DoesNotFit):
            Step(Shape(1, 4, 2), FOUR_ROWS)

    def test_refuses_what_is_no_step(self):
        """Less than none of something gave a plan of negative bytes."""
        for shape in (0, 2, 2), (-1, 2, 2), (1, -1, 2), (1, -2, 2), (1, 2, -2):
            with self.subTest(shape), self.assertRaisesRegex(ValueError, "no such step"):
                Step(Shape(*shape))
        with self.assertRaisesRegex(ValueError, "-5 positions"):
            Step(Shape(1, 2, 2), context=-5)
        self.assertEqual(total([c for c in Step(Shape(1, 2, 2), context=0).calls if c.what == "dsa top-k"], "state"), 0)


class Bytes(unittest.TestCase):
    """Against the table of docs/CUDA_KERNELS.md §4.2: K = 2, one stream, the whole INT4 draft head."""

    def setUp(self):
        self.step = Step(Shape(1, 2, 2), Build(draft_screen=False))

    def mb(self, what, field="once", drafter=False):
        whats = plan.FAMILY.get(what, (what,))
        calls = [c for c in self.step.calls if c.what in whats and c.block.startswith(("mtp", "draft")) == drafter]
        return round(total(calls, field) / 1e6, 1)

    def test_weights(self):
        for family, documented in [("K03 linear", 2086.6), ("K05 router", 88.1), ("K09 gdp", 23.2), ("K11 dsa index", 6.5), ("K13 head", 251.7)]:
            self.assertEqual(self.mb(family), documented, family)
        self.assertEqual(round(sum(c.once for c in self.step.calls if c.block.startswith(("mtp", "draft"))) / 1e6, 1), 352.9)
        # The document has 1,098.9 MB of experts, by a model of the study that gives 22.2 a layer. Counted were 19.3.
        self.assertEqual(self.mb("K06, K08 experts"), round(28 * plan.different_experts(1, 3) * plan.W25_EXPERT / 1e6, 1))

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

    def test_how_often_shared_experts_are_read(self):
        """Eight streams, K = 2: per layer 203 routes on 89 different experts. The batch kernels read an expert once for
        eight of its routes, so hardly any twice; the line kernels 1.7 times each."""
        routes = 24 * plan.MEAN_ROUTES
        self.assertEqual(round(routes), 203)
        self.assertEqual(round(plan.different_experts(8, 3)), 89)
        batch, line = (next(c for c in Step(Shape(8, 2, 2), b).calls if c.what == "experts") for b in (TODAY, BY_ROUTE))
        self.assertAlmostEqual(line.once, plan.different_experts(8, 3) * plan.W25_EXPERT)
        self.assertAlmostEqual(line.read / line.once, 1.7, delta=0.05)
        self.assertLess(line.read, routes * plan.W25_EXPERT)
        self.assertEqual(batch.once, line.once)
        self.assertTrue(1 <= batch.read / batch.once < 1.001, batch.read / batch.once)

    def test_streams_with_one_text_share_their_experts(self):
        """Eight streams at two places of one text: 16 rows, but the experts of four."""
        four, all_ = (next(c for c in step.calls if c.what == "experts") for step in (Step(Shape(1, 3, 3)), Step(Shape(8, 1, 1), same_text=True)))
        self.assertAlmostEqual(four.once, all_.once)
        self.assertGreater(all_.read, 1.01 * all_.once)  # an expert of three rows has twelve routes, two items
        self.assertLess(all_.read, 1.2 * all_.once)
        alone = Step(Shape(1, 1, 1)), Step(Shape(1, 1, 1), same_text=True)
        self.assertEqual(*(s.calls for s in alone))

    def test_a_batch_shares_the_passes_over_small_matrices(self):
        """24 rows: K11 projects four rows a pass and K05 scores eight, where each row or eight had a launch."""
        for build, projections, gates in ((TODAY, 6, 3), (B809F2A, 24, 3)):
            calls = {c.what: c for c in Step(Shape(8, 2, 2), build).calls[:40]}
            self.assertEqual((calls["dsa append"].read / calls["dsa append"].once, calls["router"].read / calls["router"].once), (projections, gates), str(build))

    def test_a_window_too_wide_for_its_kernel(self):
        """Since 63a3761 three or four rows of `eagle` take one pass, not two: the window of one stream, and the second
        draft of three or four."""

        def passes(build, shape, block):
            return next(c.read / c.once for c in Step(Shape(*shape), build).calls if (c.what, c.block) == ("eagle", block))

        for shape, block, before in [((1, 1, 2), "mtp rows", 1), ((1, 2, 2), "mtp rows", 2), ((3, 2, 2), "draft 1", 2), ((4, 2, 2), "draft 1", 2), ((4, 2, 2), "mtp rows", 1)]:
            self.assertEqual((passes(TODAY, shape, block), passes(EAGLE_TWICE, shape, block)), (1, before), (shape, block))

    def test_the_routes_of_an_expert(self):
        for texts, rows in ((1, 1), (1, 8), (2, 3), (8, 1), (8, 3)):
            with self.subTest(texts=texts, rows=rows):
                p = plan.routes_of_an_expert(texts, rows, plan.MEAN_ROUTES)
                self.assertAlmostEqual(sum(p), 1)
                self.assertAlmostEqual(plan.POOL * sum(n * x for n, x in enumerate(p)), texts * rows * plan.MEAN_ROUTES)

    def test_different_experts(self):
        """As many as were counted; a row alone has as many experts as routes. Another text shares some of them, and
        fewer than more rows of the first would."""
        for shape, counted in plan.COUNTED.items():
            error = plan.different_experts(*shape) / counted - 1
            self.assertLess(abs(error), 0.055 if shape in ((1, 3), (8, 2)) else 0.145, shape)
        self.assertAlmostEqual(plan.different_experts(1, 1), plan.MEAN_ROUTES)
        for texts in range(2, 9):
            several, one = plan.different_experts(texts, 2), plan.different_experts(1, texts * 2)
            self.assertTrue(one < several < texts * plan.different_experts(1, 2), (texts, one, several))
        self.assertLess(plan.different_experts(50, 8), plan.POOL)

    def test_groups(self):
        self.assertAlmostEqual(plan.groups_of(3, 1, 1), plan.MEAN_ROUTES)  # a row has an expert once
        self.assertAlmostEqual(plan.groups_of(1, 8, 3), 24 * plan.MEAN_ROUTES)  # a read for every route
        self.assertGreater(plan.groups_of(3, 8, 3), plan.groups_of(8, 8, 3))
        self.assertGreater(plan.groups_of(8, 8, 3), plan.different_experts(8, 3))
        for copies, reads in ((1, 1), (3, 1), (4, 2), (7, 3)):  # so many streams that make the same routes
            self.assertAlmostEqual(plan.groups_of(3, 1, 1, copies=copies), reads * plan.MEAN_ROUTES)
        for most in (3, 8):
            self.assertAlmostEqual(plan.groups_of(most, 8, 1000, 9.2) * most / 73600, 1, delta=0.05)  # 490 routes an expert fill their groups

    def test_against_measured_steps(self):
        """docs/ADRs/ADR-003, "The MTP policy, measured": ms a step on the GB10, by streams, K = 1 and K = 2. What a
        step loads takes 87 to 94 % of that at 225 GB/s, from 4 rows to 24."""
        measured = {2: (22.4, 25.5), 3: (26.2, 30.8), 4: (28.9, 36.2), 5: (33.3, 44.5), 6: (37.4, 49.7), 8: (44.2, 59.1)}
        for streams, steps in measured.items():
            for k, ms in zip((1, 2), steps):
                calls = Step(Shape(streams, k, k), NO_QUEUE).calls  # d97241c, which it measured
                planned = (total(calls, "read") + total(calls, "state")) / plan.PRACTICAL_BW * 1e3
                self.assertTrue(0.865 <= planned / ms <= 0.945, (streams, k, planned, ms))

    def test_a_single_row_reads_nothing_twice(self):
        for c in Step(Shape(1, 0, -1)).calls:
            self.assertAlmostEqual(c.once, c.read, 3, c.what)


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
        for build in A_ROW_ALONE, COPIES, NO_ROOM, WIDE_SCREEN, SPILLING, WARPS_24, BY_ROUTE, FOUR_ROWS, ONE_LOAD, EAGLE_TWICE, NO_QUEUE, B809F2A, replace(ONE_LANE, heads="spilling"), K11_BY_ENTRY, HEADS_BY_ENTRY, K03_BY_WINDOW:
            self.path.unlink(missing_ok=True)
            prefill = fake_export.eager(Prefill(102, build=build))
            status, out = self.check(prefill + self.steps((1, 2, 2), (4, 2, 2), build=build))
            self.assertEqual(status, 0, out)
            self.assertIn(f"build: {build}\n", out)
            self.assertIn(f"rows (kernels): 102 ({len(prefill)})", out)

    def test_any_mix_of_options_is_found(self):
        """Trial builds mix old and new ways. A step of 24 rows and one of three streams show every option but K05's
        gate for few rows, which the step of one stream shows, and the whole head's, which one without the screen does.
        Without a side lane there is no first matrix behind a fork."""
        rng = random.Random(12)
        for i in range(12):
            build = Build(**{name: rng.choice(ways) for name, ways in plan.HISTORY.items() if name != "full_head"}, full_head=plan.HISTORY["full_head"][i % 2])
            if not build.dual and build.k03 == "48 blocks":
                build = replace(build, k03="once")
            kinds = [fake_export.play(Step(Shape(*shape), build)) for shape in ((8, 2, 2), (4, 2, 2), (3, 2, 2), (3, 1, 1), (1, 2, 2), (8, 1, 1, "full"))]
            self.assertEqual(plan.Reading.find_build(kinds), (build, {id(ks): plan.EXACT for ks in kinds}))

    def test_the_build_fits_every_step(self):
        """Eight streams of three rows do not show K03's blocks for 9 to 16 rows; three streams do, and that a build
        reads `eagle` twice."""
        for shapes, build in ([(8, 2, 2)], replace(ONE_LOAD, k03="48 blocks")), ([(8, 2, 2), (3, 2, 2)], EAGLE_TWICE):
            self.path.unlink(missing_ok=True)
            status, out = self.check(self.steps(*shapes, build=EAGLE_TWICE))
            self.assertEqual(status, 0, out)
            self.assertIn(f"build: {build}\n", out)

    def test_wide_windows(self):
        """Windows of up to eight rows, with the drafts made on the device, on the host or by nobody."""
        status, out = self.check(self.steps((1, 7, 7), (1, 5, 5), (1, 7, 0), (4, 5, -1), (3, 7, 2)))
        self.assertEqual(status, 0, out)
        self.assertIn("5 steps, 5 as planned; build: today's source", out)
        for step in "1 x 8 rows, 7 drafts", "1 x 6 rows, 5 drafts", "1 x 8 rows, no drafts", "4 x 6 rows, no drafter", "3 x 8 rows, 2 drafts":
            self.assertRegex(out, rf"(?m)^{step} +1 ")

    def test_a_run_with_audited_steps(self):
        """By default every 128th step computes the whole head as well (--head-audit), so a run of that many was not as
        planned. A whole head in the drafter, as builds without its screen have one, does not make an audit."""
        for shape, name in ((1, 2, 2), "1 x 3 rows, 2 drafts"), ((8, 1, 1), "8 x 2 rows, 1 draft"), ((1, 7, 0), "1 x 8 rows, no drafts"), ((4, 0, -1), "4 x 1 row, no drafter"):
            for build in TODAY, replace(TODAY, draft_screen=False), replace(TODAY, heads="by entry"):
                with self.subTest(name, build=str(build)):
                    self.path.unlink(missing_ok=True)
                    status, out = self.check(self.steps(shape, (*shape, "audit"), shape, build=build))
                    self.assertEqual(status, 0, out)
                    self.assertIn("3 steps, 3 as planned", out)
                    self.assertRegex(out, rf"(?m)^{name} +2 ")
                    self.assertRegex(out, rf"(?m)^{name}, audited +1 ")

    def whole_heads(self, kernels, status, *says):
        """--check of a run without the screen."""
        self.path.unlink(missing_ok=True)
        got, out = run("--check", fake_export.write(self.path, kernels), "--boundary", "k_head_post")
        self.assertEqual(got, status, out)
        for text in says:
            self.assertIn(text, out)
        return out

    def test_a_run_without_the_screen(self):
        """Steps of one stream end their head in k_head_post and most batches in k_head_check. Neither is in every step, and
        16 rows can be eight streams, sixteen or four. A build before k_head_check is known by its batches."""
        shapes = {"1 x 3 rows, 2 drafts": (1, 2, 2), "8 x 2 rows, 1 draft": (8, 1, 1), "16 x 1 row, 1 draft": (16, 0, 1), "4 x 4 rows, 3 drafts": (4, 3, 3), "16 x 2 rows, 1 draft": (16, 1, 1)}
        for older in {}, {"draft_screen": False}:
            for build in replace(TODAY, **older), replace(FULL_BY_ENTRY, **older):
                with self.subTest(str(build)):
                    out = self.whole_heads(self.steps(*((*shape, "full") for shape in shapes.values()), build=build), 0, f"5 steps, 5 as planned; build: {build}\n")
                    for name in shapes:
                        self.assertRegex(out, rf"(?m)^{name}, whole head +1 ")
                    self.assertIn("0 in steps cut off by the trace", out)

    def test_a_screened_run_does_not_tell_how_the_whole_head_was_read(self):
        """An audit is split in either build, so such a run counts as of the nearest one."""
        for build in TODAY, FULL_BY_ENTRY:
            self.path.unlink(missing_ok=True)
            status, out = self.check(self.steps((8, 1, 1), (8, 1, 1, "audit"), (8, 1, 1), build=build))
            self.assertEqual(status, 0, out)
            self.assertIn("3 steps, 3 as planned; build: today's source\n", out)
            self.assertRegex(out, r"(?m)^8 x 2 rows, 1 draft, audited +1 ")
            self.assertNotIn("whole head", out)

    def test_the_head_of_a_step(self):
        """By the kernels up to the sampler, in every build."""
        for build in TODAY, FULL_BY_ENTRY, replace(TODAY, draft_screen=False), replace(FULL_BY_ENTRY, draft_screen=False):
            for shape in (1, 2, 2), (8, 1, 1), (16, 1, 1), (4, 3, 3):
                for head in "screen", "full", "audit":
                    self.assertEqual(plan.head_of(fake_export.play(Step(Shape(*shape, head), build))), head, (str(build), shape))

    def test_whole_heads_that_no_build_has(self):
        """The two ways are not mixed in a step, no read goes missing, and nobody shares the head of an audit or where it
        saves nothing. Each is reported, and not taken for the plan that is next to it."""
        one, by_entry, fours = (self.steps((*shape, "full"), build=build) for shape, build in (((8, 1, 1), TODAY), ((8, 1, 1), FULL_BY_ENTRY), ((4, 3, 3), TODAY)))
        at = next(i for i, k in enumerate(one) if k.name == "k_head_check")
        posts, four = ([i for i, k in enumerate(kernels) if k.name == "k_head_post"] for kernels in (by_entry, fours))
        self.assertEqual((len(posts), len(four)), (8, 4))
        for name, kernels in {
            "one window, and the check of an entry": [k._replace(name="k_head_post") if i == at else k for i, k in enumerate(one)],
            "one window without one of its reads": one[: at - 1] + one[at:],
            "one window without its check, which another step has": [k for i, k in enumerate(one) if i != at],
            "a read an entry, and one check": [k._replace(name="k_head_check") if i == posts[-1] else k for i, k in enumerate(by_entry) if i not in posts[:-1]],
            "a check for all, of rows that save no read": [k._replace(name="k_head_check") if i == four[-1] else k for i, k in enumerate(fours) if i not in four[:-1]],
        }.items():
            with self.subTest(name):
                good = [k._replace(start=k.start + 10**9, end=k.end + 10**9, correlation=k.correlation + 10) for k in one]
                self.whole_heads(kernels + good, 1, "2 steps, 1 as planned", "NOT AS PLANNED: kernel")
        audit = self.steps((8, 1, 1, "audit"))
        shared = [k._replace(name="k_head_check") if k.name == "k_head_post" else k for k in audit]
        self.assertEqual(plan.head_of(shared), "audit")
        self.path.unlink(missing_ok=True)
        status, out = self.check(shared)
        self.assertEqual(status, 1, out)
        self.assertIn("is k_head_check", out)

    def test_a_whole_head_behind_a_screened_step(self):
        """The head a step runs again when its screen did not serve it is a graph of its own, without an embedding. It is no
        step with a whole head, and it hides in none: the step it follows is not as planned."""
        first = self.steps((8, 1, 1))
        last = [k._replace(start=k.start + 10**9, end=k.end + 10**9, correlation=k.correlation + 10) for k in first]
        head = [k for k, c in zip(self.steps((8, 1, 1, "full")), Step(Shape(8, 1, 1, "full")).call_of_each) if c.block == "head"]
        self.assertEqual(len(head), 5)
        again = [k._replace(start=first[-1].end + 1000 * (i + 1), end=first[-1].end + 1000 * (i + 2), correlation=1005, node=100 + i) for i, k in enumerate(head)]
        self.assertEqual(plan.head_of(first + again), "screen")
        self.path.unlink(missing_ok=True)
        status, out = self.check(first + again + last)
        self.assertEqual(status, 1, out)
        self.assertIn("2 steps, 1 as planned", out)
        self.assertNotIn("whole head", out)

    def test_the_trace_cut_off_a_whole_head(self):
        """Without its check the step is left out as one that never ended, behind it as the start of a plan. By entry the first
        check is there long before the last."""
        for build in TODAY, FULL_BY_ENTRY:
            kernels = self.steps((8, 1, 1, "full"), (8, 1, 1, "full"), build=build)
            one = len(kernels) // 2
            ends = [i for i, k in enumerate(kernels) if k.name in ("k_head_post", "k_head_check") and i >= one]
            self.assertEqual(len(ends), 1 if build == TODAY else 8)
            for ran in ends[0] - 1, ends[0], ends[0] + 1, ends[-1], ends[-1] + 1, ends[-1] + 3:
                with self.subTest(str(build), ran=ran - one):
                    self.whole_heads(kernels[:ran], 0, f"1 steps, 1 as planned; build: {build}\n", f"{ran - one} in steps cut off by the trace")

    def test_the_boundary_of_a_run_without_the_screen(self):
        """It has no k_head_order, and a screened run has no whole head: each is refused by the other's boundary."""
        whole = self.steps((8, 1, 1, "full"))
        status, out = self.check(whole)
        self.assertEqual(status, 2, out)
        self.assertIn(f"none of its {len(whole)} kernels is k_head_order", out)
        for boundary in "k_head_post", "k_head_check":
            self.path.unlink()
            status, out = run("--check", fake_export.write(self.path, self.steps((8, 1, 1))), "--boundary", boundary)
            self.assertEqual(status, 2, out)
            self.assertIn(f"none of its 795 kernels is {boundary}", out)

    def test_the_trace_cut_off_an_audited_step(self):
        """Every entry has a boundary kernel of its own there, so the step may lack the heads of the others."""
        kernels = self.steps((8, 1, 1), (8, 1, 1, "audit"))
        ends = [i for i, k in enumerate(kernels) if k.name == "k_head_order"]
        self.assertEqual(len(ends), 1 + 8)
        for ran in ends[1] - 1, ends[1] + 1, ends[2] - 1, ends[8] + 1, ends[8] + 20:
            with self.subTest(ran):
                self.path.unlink(missing_ok=True)
                status, out = self.check(kernels[:ran])
                self.assertEqual(status, 0, out)
                self.assertIn("1 steps, 1 as planned", out)
                self.assertIn(f"{ran - 795} in steps cut off by the trace", out)

    def test_a_step_no_build_has(self):
        """It does not keep the others from being planned."""
        odd = [k._replace(name="k_new") if i == 40 else k for i, k in enumerate(self.steps((4, 2, 2)))]
        status, out = self.check(odd + [k._replace(correlation=k.correlation + 10, start=k.start + 10**9, end=k.end + 10**9) for k in self.steps((3, 2, 2), build=BY_ROUTE)])
        self.assertEqual(status, 1)
        self.assertIn(f"2 steps, 1 as planned; build: {BY_ROUTE}\n", out)
        self.assertRegex(out, r"NOT AS PLANNED: kernel \d+ of 815 is k_")

    def test_names_with_more_or_fewer_arguments(self):
        for a, b, same in [("k_a", "k_a", True), ("k_a<2>", "k_a", True), ("k_a<2,3>", "k_a<2>", True), ("k_a<2,3>", "k_a<3>", False), ("k_a<21>", "k_a<2>", False), ("k_ab", "k_a", False), ("k_a<1,8>", "k_a<1,80>", False)]:
            self.assertEqual((plan.same_kernel(a, b), plan.same_kernel(b, a)), (same, same), (a, b))

    def test_another_block_is_named(self):
        kernels = [k._replace(threads=256) if k.name == "k_dsa_select_step" else k for k in self.steps((1, 2, 2))]
        status, out = self.check(kernels)
        self.assertEqual(status, 0, out)
        self.assertIn("not all their grids and blocks", out)
        self.assertIn("ran k_dsa_select_step 3x1x1, 256 threads, 42,128 B; planned k_dsa_select_step 3x1x1, 512 threads, 42,128 B", out)

    def test_a_trial_with_other_blocks_in_some_steps(self):
        """One more block of W1 an SM: the steps of few rows are as planned to the byte, the others by their kernels."""
        few, many = self.steps((1, 2, 2), build=BY_ROUTE), [k._replace(start=k.start + 10**9, end=k.end + 10**9, correlation=k.correlation + 10) for k in self.steps((4, 1, 1), build=BY_ROUTE)]
        many = [k._replace(name="k_expert_line<0,1,3,2,9>", grid=(480, 1, 1)) if k.name == "k_expert_line<0,1,3,2>" else k for k in many]
        status, out = self.check(few + many)
        self.assertEqual(status, 0, out)
        self.assertIn(f"2 steps, 2 as planned; build: {replace(BY_ROUTE, k03='once')}\n", out)
        self.assertIn("not all their grids and blocks", out)
        self.assertRegex(out, r"(?m)^ran k_expert_line<0,1,3,2,9> 480x1x1, .*; planned k_expert_line<0,1,3,2> 384x1x1, ")

    def test_a_trial_of_another_shape(self):
        """anatomy.py can tell what its kernels do; as planned it is not."""
        kernels = [k._replace(name="k_linear_u4_batch<4,16>", threads=512) if k.name == "k_linear_u4_batch<4,24>" else k for k in self.steps((4, 1, 1))]
        path = fake_export.write(self.path, kernels)
        status, out = run("--check", path)
        self.assertEqual(status, 1, out)
        self.assertIn("1 steps, 0 as planned; build: today's source\n", out)
        self.assertRegex(out, r"(?m)^4 x 2 rows, 1 draft +1 +674 .* NO: other template arguments$")
        self.assertRegex(out, r"(?m)^ran k_linear_u4_batch<4,16> .* 512 threads, .*; planned k_linear_u4_batch<4,24> .* 768 threads, ")
        self.assertNotIn("NOT AS PLANNED", out)
        ((_, step),) = plan.Reading(Export(path)).steps
        self.assertEqual(str(step.shape), "4 x 2 rows, 1 draft")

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

    def test_a_step_the_trace_cut_off_in_the_drafter(self):
        """It has the boundary kernel, so it was one more step, and a run of good steps was not as planned."""
        kernels = self.steps((1, 2, 2), (1, 2, 2))
        step = Step(Shape(1, 2, 2))
        side = [i for i, c in enumerate(step.call_of_each) if c.block == "draft 1" and c.forked and c.lane == "side"]
        main = [i for i, c in enumerate(step.call_of_each) if c.block == "draft 1" and c.forked and c.lane == "main"]
        self.assertEqual((side[-1] + 1, kernels[569 + 504].name), (main[0], "k_head_order"))
        # What had ended: so many kernels, or in the last fork the first ones of either lane.
        cuts = [range(n) for n in (505, 506, 510, side[0], side[-1], main[-1], 568)]
        cuts += [[*range(side[n]), *main[:m]] for n, m in ((0, 1), (3, 2), (len(side) - 1, len(main)))]
        for ran in cuts:
            with self.subTest(len(ran)):
                self.path.unlink(missing_ok=True)
                status, out = self.check(kernels[:569] + [kernels[569 + i] for i in ran])
                self.assertEqual(status, 0, out)
                self.assertIn("1 steps, 1 as planned", out)
                self.assertIn(f"{len(ran)} in steps cut off by the trace", out)
                self.assertNotIn("NOT AS PLANNED", out)

    def test_a_step_the_trace_cut_off_between_two_samplers(self):
        """K14 runs once for each entry. After two of eight the step has the kernels of one of two streams, whose windows
        have as many rows together, but for template arguments or blocks: it was one more step, and not as planned."""
        for shape in (8, 1, 1), (4, 2, 0), (4, 3, 3):
            kernels = self.steps((1, 2, 2), shape)
            samplers = [i for i, k in enumerate(kernels) if k.name == "k_sample_verify"][2:][: shape[0]]
            for last in samplers[:-1]:  # behind all of them it is a whole step without a drafter, for all one can see
                with self.subTest(shape, samplers=last - samplers[0] + 1):
                    self.path.unlink(missing_ok=True)
                    status, out = self.check(kernels[: last + 1])
                    self.assertEqual(status, 0, out)
                    self.assertIn("1 steps, 1 as planned; build: today's source\n", out)
                    self.assertNotIn("not all their grids and blocks", out)

    def test_a_step_without_drafts_or_of_a_trial_that_the_trace_cut_off(self):
        """Its drafter only stores the KV rows, so K14 verifies at another place; there may be none at all. And the last step
        is held to no more than the others were."""
        for drafts in 0, -1:
            kernels = self.steps((8, 1, 1), (8, 1, drafts))
            status, out = self.check(kernels[:-3])
            self.assertEqual(status, 0, out)
            self.assertIn("1 steps, 1 as planned", out)
            self.path.unlink()
        two = self.steps((1, 2, 2), (1, 2, 2))[:-3]
        trial = [k._replace(threads=256) if k.name == "k_dsa_select_step" else k for k in two]
        status, out = self.check(trial)
        self.assertEqual(status, 0, out)
        self.assertIn("1 steps, 1 as planned", out)
        self.path.unlink()
        self.assertEqual(self.check(two[:569] + trial[569:])[0], 1)

    def test_a_last_step_that_went_wrong_is_not_cut(self):
        """The trace ends once: nothing runs behind what it lost."""
        kernels = self.steps((1, 2, 2), (1, 2, 2))
        side, main, side1, main1 = ([569 + i for i, c in enumerate(Step(Shape(1, 2, 2)).call_of_each) if (c.block, c.forked, c.lane) == (block, True, lane)] for block in ("draft 0", "draft 1") for lane in ("side", "main"))
        for name, ran in {
            "a kernel of the drafter is missing": [*range(569 + 520), *range(569 + 521, 1138)],
            "the end of a side lane is, and the main one went on behind the fork": [*range(side[-1]), *range(main[0], main[-1] + 2)],
            "it is, and one of the main lane": [*range(side1[-1]), main1[0], main1[2]],
            "it is, and all up to the next fork's main lane": [*range(side[-1]), *main, main1[0]],
            "the last kernel in front of a fork is, and all of its side lane": [*range(side1[0] - 1), *main1[:2]],
            "the end of the step before the last is": [*range(560), *range(569, 1138)],
            "the end of both is": [*range(560), *range(569, 569 + 560)],
        }.items():
            with self.subTest(name):
                self.path.unlink(missing_ok=True)
                status, out = self.check([kernels[i] for i in ran])
                self.assertEqual(status, 1, out)
                self.assertIn("NOT AS PLANNED", out)
        self.path.unlink()
        other = [k._replace(name="k_new") if i == 569 + 530 else k for i, k in enumerate(kernels[: 569 + 540])]
        self.assertEqual(self.check(other)[0], 1)

    def test_no_step_but_one_the_trace_cut_off(self):
        cut = self.steps((1, 2, 2))[:530]
        status, out = self.check(cut)
        self.assertEqual(status, 2, out)
        self.assertIn("no whole decode step", out)
        self.path.unlink()  # with other kernels it went wrong, cut or not: there is no other step that has them too
        status, out = self.check([k._replace(name="k_gdp_step<16,9>") if k.name == "k_gdp_step<16,3>" else k for k in cut])
        self.assertEqual(status, 1, out)

    def test_a_step_that_lost_the_boundary(self):
        """It is not cut off if others follow. It was left out, and what was left was as planned."""
        kernels = self.steps((1, 2, 2), (1, 2, 2), (1, 2, 2))
        status, out = self.check([k for k in kernels if not (k.name == "k_head_order" and k.correlation in (1002, 1003))])
        self.assertEqual(status, 1, out)
        self.assertIn("3 steps, 2 as planned", out)
        self.assertRegex(out, r"NOT AS PLANNED: kernel \d+ of 568 is k_rescore")
        self.assertIn("0 in steps cut off by the trace", out)

    def test_prefill_is_held_to_no_more_than_the_steps(self):
        """And then it says so: as planned means to the byte."""
        prefill, steps = fake_export.eager(Prefill(100)), self.steps((1, 2, 2))
        other = [k._replace(threads=256) if k.name == "k_dsa_select" else k for k in prefill]
        for kernels, says in (
            (prefill + steps, "prefill as planned, rows"),
            (other + steps, None),
            (other + [k._replace(threads=256) if k.name == "k_dsa_select_step" else k for k in steps], "prefill as planned by the kernels' names, rows"),
        ):
            self.path.unlink(missing_ok=True)
            status, out = self.check(kernels)
            self.assertEqual(status, 0, out)
            self.assertIn(says or "others, not compared", out)
            self.assertEqual("prefill as planned" in out, says is not None)

    def test_prefill_of_any_length_from_any_position(self):
        """A pass of no more rows than a step has was among `others, not compared`, and so was one that starts so far below
        the indexer's 2,048 positions that only its first groups of rows do without a scan."""
        for start in 0, 1, 1536, 1750, 1792, 2047, 2048, 5000:
            for rows in 1, 5, 20, 32, 33, 256, 300, 1024, 2100:
                with self.subTest(start=start, rows=rows):
                    kernels = fake_export.eager(Prefill(rows, rows % 2 == 0, start))
                    self.assertEqual(plan.prefill_passes(kernels), ([(rows, rows % 2 == 0, len(kernels))], Counter()))
        self.assertEqual(plan.prefill_passes(fake_export.eager(Prefill(4961, start=-256)))[0], [])  # and none before the text
        two = fake_export.eager(Prefill(1024)) + fake_export.eager(Prefill(1024, start=1536), at=10**5, correlation=10**4)
        self.assertEqual(plan.prefill_passes(two[:609] + two[610:])[0], [(1024, True, 609)])  # the second lacks a kernel

    def test_prefill_selector_boundaries(self):
        # A full group followed by a single row. Only the latter crosses 4,608 at start 4,352.
        for start, names in (
            (4351, ["k_dsa_select", "k_dsa_select"]),
            (4352, ["k_dsa_select", "k_dsa_select_prefill"]),
            (4353, ["k_dsa_select_prefill", "k_dsa_select_prefill"]),
        ):
            for mtp in True, False:
                kernels = fake_export.eager(Prefill(257, mtp, start))
                selects = [k.name for k in kernels if k.name.startswith("k_dsa_select")]
                self.assertEqual(selects[:2], names)
                self.assertEqual(plan.prefill_passes(kernels), ([(257, mtp, len(kernels))], Counter()))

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

    def test_an_export_that_cannot_be_read_keeps_no_other_back(self):
        """It ended the run. The ones after it were not compared, and nothing said so."""
        steps = self.steps((1, 2, 2))
        good, odd, cut, none = (self.path.with_name(f"{name}.sqlite") for name in ("good", "odd", "cut", "none"))
        fake_export.write(good, steps)
        fake_export.write(odd, [k for k in steps if k.name != "k_expert_reduce"])
        cut.write_bytes(good.read_bytes()[:5000])
        status, out = run("--check", cut, odd, none, good)
        self.assertEqual(status, 2, out)
        for says in f"plan: {cut}: ", f"{odd}: 1 steps, 0 as planned", f"plan: {none}: no such file", f"{good}: 1 steps, 1 as planned":
            self.assertIn(says, out)
        self.assertEqual([run("--check", *paths)[0] for paths in ((odd, good), (good, odd), (good, good), (good, cut))], [1, 1, 0, 2])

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
        status, out = run("--streams", "1,8", "--k", "2,4,8")
        self.assertEqual(status, 0)
        self.assertIn("streams 8, K 4: 8 x 5 rows: a step has at most 32 rows", out)
        self.assertIn("streams 1, K 8: K09: 9 rows per entry; a window has at most 8", out)
        self.assertEqual(run("--streams", 1, "--k", 8)[0], 2)

    def test_a_table_without_a_line(self):
        """Nothing was planned, so the exit status is not 0; every reason is there."""
        status, out = run("--streams", "17,18", "--k", "3")
        self.assertEqual(status, 2)
        self.assertEqual([line.partition(": ")[0] for line in out.removeprefix("plan: ").splitlines()], ["streams 17, K 3", "streams 18, K 3"])
        for args in ("--streams", "0"), ("--streams=-1",), ("--context=-5",), ("--k=-2",), ("--streams=-1", "--k", "2"), ("--streams", "1", "--k=-2"):
            with self.subTest(args):
                status, out = run(*args)
                self.assertEqual((status, "no such step" in out, "launches" in out), (2, True, False), out)

    def test_drafts_that_the_next_step_has_no_room_for(self):
        """32 rows: eight streams make three drafts each at most, whatever window this step has."""
        for streams, drafts, status in ((8, 3, 0), (8, 4, 2), (1, 7, 0), (5, 5, 0), (5, 6, 2), (16, 1, 0), (16, 2, 2), (16, -1, 0)):
            with self.subTest(streams=streams, drafts=drafts):
                got, out = run("--streams", streams, "--k", 1, "--drafts", drafts)
                self.assertEqual(got, status, out)
                self.assertEqual("the next step has room for" in out, status == 2)
        self.assertEqual(run("--streams", 17, "--k", 1, "--drafts", 7), (2, "plan: 17 x 2 rows: a step has at most 32 rows and 16 streams\n"))


class Recorded(unittest.TestCase):
    def test_every_step_of_every_export(self):
        for name, build in [("h2a-c1", NO_FACTORS), ("g4b-c1", OLD_K09), ("dsa3", OLD_K09), ("k2-base", replace(OLD_K09, k06="batch", k05="in flight", heads="once", k11=A_ROW_ALONE.k11)), ("one4", ONE_LANE), ("g4b-c8", K11_BY_ENTRY), ("g4a-c8", HEADS_BY_ENTRY), ("g3a-c8d", K03_BY_WINDOW), ("c8line", BY_ROUTE), ("c1-r7", replace(WIDE_SCREEN, k03="once")), ("x-z8-z2a", NO_ROOM), ("x-u4-twoal-c", COPIES), ("f1a", A_ROW_ALONE), ("x-f4-b", A_ROW_ALONE), ("x-f8-b", A_ROW_ALONE)]:
            with self.subTest(name):
                if not (path := export(name)):
                    self.skipTest(f"no {name}.sqlite")
                status, out = run("--check", path)
                self.assertEqual(status, 0, out)
                self.assertIn(f"build: {build}\n", out)
                # k2-base is older than the blocks of K03, K05 and K06: only its kernels are compared, and it counts as
                # the nearest build that has them. The others match to the byte.
                self.assertEqual("not all their grids and blocks" in out, name == "k2-base", out)

    def test_exports_are_opened_read_only(self):
        if not (path := export("h2a-c1")):
            self.skipTest("no h2a-c1.sqlite")
        before = path.stat()
        self.assertEqual(len(Export(path).steps()), 242)
        self.assertEqual((before.st_mtime_ns, before.st_size), (path.stat().st_mtime_ns, path.stat().st_size))
        self.assertFalse(list(path.parent.glob("h2a-c1.sqlite-*")))
        with self.assertRaises(BadExport):
            Export(path).steps("k_no_such_kernel")


if __name__ == "__main__":
    unittest.main()
