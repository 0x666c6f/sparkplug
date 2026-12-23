#!/usr/bin/env python3
"""Tests of step_sim.py. The last class reads nsys exports in lab.EXPORTS, and skips those not there."""
import contextlib
import functools
import io
import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step_sim  # noqa: E402  (it puts the kernel lab on the path)
import fake_export  # noqa: E402
from lab import export  # noqa: E402
from limits import launch  # noqa: E402
from plan import Build, Call, Shape, Step  # noqa: E402
from step_sim import BUILDS, GB_S, LAUNCH_US, PARTS, Timed, cost, costs, shapes, step_ms  # noqa: E402

TABLE = Path(step_sim.__file__).with_name("step_costs.json")
costs_of = functools.lru_cache(costs)  # by commit
WHOLE = [commit for commit, build in BUILDS.items() if shapes(build) == shapes()]  # those with every step of the table


def run(*args):
    """(exit status, standard output, standard error)"""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            status = step_sim.main([str(a) for a in args])
        except SystemExit as e:  # argparse
            status = e.code
    return status, out.getvalue(), err.getvalue()


def between(points, x):
    """The height at `x` of straight lines through `points`, level before the first and behind the last."""
    after = sum(at < x for at, _ in points)
    (x0, y0), (x1, y1) = points[max(after - 1, 0)], points[min(after, len(points) - 1)]
    return y0 if x0 == x1 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def engine_has(table):
    """{(streams, window): [off, track, one draft, …]} as the engine goes by them, which is not as they are in the table:
    a step under `measured` takes what it took, and those around it are off by as much, in proportion (`correct` in
    crates/sparkplug-core/src/engine/costs.rs)."""
    ms, off = {(s["streams"], s["window"]): [s["off"], s["track"], *s["draft"]] for s in table["steps"]}, {}
    for m in table["measured"]:
        model = ms[m["streams"], m["window"]][1 + m["drafts"] if m["drafts"] else 0]
        off.setdefault(m["streams"], []).append((m["window"], m["ms"] / model))
    if not off:
        return ms
    by = lambda n, w: between([(streams, between(sorted(windows), w)) for streams, windows in sorted(off.items())], n)
    return {(n, w): [by(n, w) * x for x in of] for (n, w), of in ms.items()}


class Fork:
    """A step of one fork, whose lanes each run one matrix of so many MB."""

    streams, rows, build = 2, 4, Build()

    def __init__(self, main, side, forked=True, block="b03"):
        one = (launch("k", 1, 64),)
        self.calls = [Call(lane, block, forked, "wqkv_gate", one, mb * 1e6, mb * 1e6) for lane, mb in (("side", side), ("main", main))]


class Measured(unittest.TestCase):
    def test_every_step_but_the_known_one_is_within_five_percent(self):
        for case, ms, error in step_sim.checked():
            if case.within == 0.05:
                with self.subTest(case.what, commit=case.commit, load=case.load):
                    self.assertLessEqual(abs(error), 0.05, f"{ms:.2f} ms for {case.ms}")

    def test_one_step_is_known_to_be_further_off(self):
        """If this fails, the README's list of what is wrong has to change."""
        known = [(c.what, c.commit, error) for c, _, error in step_sim.checked() if c.within != 0.05]
        self.assertEqual([k[:2] for k in known], [("c4, one prompt", "eb5799b")])
        self.assertAlmostEqual(known[0][2], 0.08, delta=0.01)

    def test_the_steps_the_task_names_are_among_them(self):
        c1 = {c.shape: c.ms for c in step_sim.CASES if c.shape[0] == 1 and c.source == step_sim.SWEEP}
        self.assertEqual({w - 1: round(ms, 1) for (_, w, _), ms in c1.items()}, {2: 18.1, 3: 20.9, 4: 23.2, 5: 26.7, 7: 29.9})
        # c4 and c8 of M2_NOTES.md §10, as it stood at 6562d82 and as it is now
        for commit, notes in (("e9a437f", [(4, 25.48), (4, 29.25), (8, 40.02), (8, 45.55)]), ("6562d82", [(4, 20.64), (4, 26.30), (8, 25.98), (8, 38.29)])):
            self.assertLessEqual(set(notes), {(c.shape[0], c.ms) for c in step_sim.CASES if c.commit == commit}, commit)

    def test_the_ledger_has_the_steps(self):
        rows = [x for x in (TABLE.resolve().parents[2] / step_sim.LEDGER).read_text(encoding="utf-8").splitlines() if x.startswith("| 20")]
        cited = [c for c in step_sim.CASES if c.source in (step_sim.LEDGER, step_sim.NOTES)]
        self.assertGreater(len(cited), 40)
        for case in cited:
            with self.subTest(case.what, commit=case.commit):
                self.assertTrue([x for x in rows if f"| {case.commit} |" in x and f"ITL p50 {case.ms:.2f} ms" in x], f"no row of {case.commit} with {case.ms:.2f} ms")

    def test_an_older_build_is_missed_evenly(self):
        ratios = step_sim.older().values()
        self.assertEqual(len(ratios), 13)
        self.assertGreater(min(ratios), 0.98)  # its kernels were no faster
        self.assertLess(max(ratios) / min(ratios), 1.12)

    def test_the_newest_kernels_are_todays(self):
        self.assertEqual(list(BUILDS)[-1], step_sim.KERNELS)
        self.assertEqual(BUILDS[step_sim.KERNELS], Build())
        ages = [b.age for b in BUILDS.values()]
        self.assertEqual(ages, sorted(ages, reverse=True))

    def test_the_jump_to_six_rows_is_not_in_the_model(self):
        """If this fails, the README's list of what is wrong has to change."""
        steps = [step_ms(1, k + 1, k, BUILDS["3a718e6"]) for k in (3, 4, 5)]
        self.assertAlmostEqual(steps[2] - steps[1], steps[1] - steps[0], delta=0.15)
        self.assertGreater(26.66 - 23.21, steps[2] - steps[1] + 1.0)


class Model(unittest.TestCase):
    def test_a_call_alone(self):
        matrix = Call("main", "b00", False, "wqkv_gate", (launch("k", 1, 64),) * 2, 23.3e6, 46.6e6)
        moved, us = cost(matrix, rows=1, streams=1)
        self.assertEqual(moved, 46.6e6)
        self.assertAlmostEqual(us, 2 * LAUNCH_US + 46.6e6 / GB_S / 1e3 + step_sim.ROW_US_PER_MB * 23.3)
        self.assertAlmostEqual(cost(matrix, 4, 1)[1] - us, 3 * step_sim.ROW_US_PER_MB * 23.3)

    def test_only_experts_get_their_re_reads_cheaper(self):
        for what, moved in (("experts", 100e6 + 0.5 * 40e6), ("shared_w1", 140e6)):
            self.assertAlmostEqual(cost(Call("side", "b03", True, what, (), 100e6, 140e6), 4, 2, reread=0.5)[0], moved)

    def test_a_fork_takes_its_longer_lane_or_the_bytes_of_both(self):
        beyond = 4 * step_sim.FORK_US_PER_ROW[0]
        for main, side, bound in ((100, 100, "bytes"), (100, 90, "bytes"), (100, 0, "main"), (0, 100, "side")):
            with self.subTest(main=main, side=side):
                (part,) = Timed(Fork(main, side)).parts
                self.assertEqual(part.bound, bound)
                alone = [cost(c, 4, 2)[1] for c in Fork(main, side).calls]
                self.assertAlmostEqual(part.us, max((main + side) * 1e3 / GB_S + beyond, *alone))
        self.assertAlmostEqual(Timed(Fork(100, 100, block="draft 0")).parts[0].us, 200e3 / GB_S)  # a fork of the drafter

    def test_what_a_fork_takes_beyond_its_bytes(self):
        """More with every row, and above 16 rows more for each. One row has a constant, and so has one older build."""
        for commit, us in (("6562d82", [28, 9, 54, 72, 84, 168]), ("bbb05c4", [28, 9, 54, 160, 84, 168]), ("3a718e6", [28, 9, 54, 72, 76.5, 108])):
            self.assertEqual([step_sim.fork_us(rows, BUILDS[commit]) for rows in (1, 2, 12, 16, 17, 24)], us, commit)

    def test_outside_a_fork_calls_follow_each_other(self):
        (part,) = Timed(Fork(100, 0, forked=False)).parts
        self.assertAlmostEqual(part.us, cost(Fork(100, 0).calls[1], 4, 2)[1])

    def test_the_times_of_the_calls_add_up_to_the_step(self):
        for shape in ((1, 2, 2), (4, 1, 1), (8, 2, 2), (2, 7, 0), (3, 0, -1)):
            t = Timed(Step(Shape(*shape)))
            self.assertAlmostEqual(sum(ms for _, _, ms in t.by_call().values()), t.ms)
            self.assertAlmostEqual(sum(t.by_part().values()), t.ms)

    def test_no_step_beats_its_bytes_on_any_build(self):
        """Nothing is lost between the calls and the step, and neither a step nor a part of it outruns the memory."""
        for (commit, build), n, w in itertools.product(BUILDS.items(), (1, 2, 5, 8, 16), (1, 2, 4, 8)):
            if (n, w) not in shapes(build):
                continue
            for drafts, same_text in ((-1, False), (step_sim.most_k(n) if w > 1 else 0, n > 1)):
                drafts = min(drafts, step_sim.widest(build) - 1)
                with self.subTest(commit, streams=n, window=w, drafts=drafts, same_text=same_text):
                    t = Timed(step_sim.planned(n, w, drafts, build, same_text))
                    for sums in ([ms for _, _, ms in t.by_call().values()], t.by_part().values(), [p.us / 1e3 for p in t.parts]):
                        self.assertAlmostEqual(sum(sums), t.ms)
                    self.assertAlmostEqual(sum(mb for _, mb, _ in t.by_call().values()), t.mb)
                    for p in t.parts:
                        self.assertGreaterEqual(p.us, sum(moved for _, moved, _ in p.shares) / GB_S / 1e3 - 1e-6, (p.block, p.bound))

    def test_a_step_of_one_row_takes_longer_than_its_bytes(self):
        t = Timed(Step(Shape(1, 0, -1)))
        self.assertAlmostEqual(t.by_call()[step_sim.BEYOND, "both"][2], 28 * step_sim.ONE_ROW_FORK_US / 1e3)

    def test_the_norm_in_front_of_a_fork_counts_with_it(self):
        """A recording is taken apart by blocks, and so is the model, or `--against` would compare two things."""
        t = Timed(Step(Shape(1, 2, 2)))
        in_blocks = sum(p.us for p in t.parts if p.block in {q.block for q in t.parts if q.forked and q.block.startswith("b")})
        self.assertAlmostEqual(t.by_part()["trunk, forks"], in_blocks / 1e3)
        self.assertGreater(in_blocks, sum(p.us for p in t.parts if p.forked and p.block.startswith("b")) + 28 * step_sim.NORM_US)

    def test_the_index_scan_of_each_build(self):
        """The drafter's pass at eight streams took 115 µs before 6562d82 and 69 since [MEASURED: nsys]."""
        for commit, us in (("5fcf539", 115), ("6562d82", 69)):
            step = Step(Shape(8, 1, 1), BUILDS[commit])
            call = next(c for c in step.calls if (c.what, c.block) == ("dsa top-k", "mtp rows"))
            self.assertAlmostEqual(cost(call, 16, 8, build=step.build)[1], us, delta=4)

    def test_streams_with_one_text_need_fewer_experts(self):
        for n in (4, 8):
            self.assertLess(step_ms(n, 2, 1, same_text=True), step_ms(n, 2, 1) - 1)
        self.assertEqual(step_ms(1, 2, 1, same_text=True), step_ms(1, 2, 1))

    def test_a_step_without_a_side_lane(self):
        t = Timed(Step(Shape(1, 2, 2), Build(dual=False)))
        self.assertEqual({p.forked for p in t.parts}, {False})
        self.assertGreater(t.ms, step_ms(1, 3, 2))


class WhatIf(unittest.TestCase):
    step = Step(Shape(8, 1, 1), BUILDS["3a718e6"])

    def test_experts_read_once(self):
        now, then = Timed(self.step), Timed(self.step, {"experts": "once"})
        again = sum(c.read - c.once for c in self.step.calls if c.what == "experts")
        self.assertAlmostEqual(now.mb - then.mb, step_sim.REREAD * again / 1e6)
        self.assertAlmostEqual(now.ms - then.ms, step_sim.REREAD * again / GB_S / 1e6, delta=0.1)
        today = Timed(Step(Shape(8, 1, 1)))
        self.assertLess(today.ms - Timed(today.step, {"experts": "once"}).ms, 0.15)  # only the drafter reads any twice

    def test_a_factor(self):
        now, half = Timed(self.step), Timed(self.step, {"head screen": 0.5})
        self.assertAlmostEqual(now.ms - half.ms, now.by_call()["head screen", "main"][2] / 2)
        self.assertEqual(Timed(self.step, {"experts": 1.0}).ms, now.ms)
        self.assertGreater(Timed(self.step, {"experts": 2.0}).ms, now.ms + 10)
        self.assertEqual(Timed(self.step, {"experts": 2}).ms, Timed(self.step, {"experts": 2.0}).ms)

    def test_a_call_that_is_not_there(self):
        with self.assertRaisesRegex(ValueError, "no call expert in this step; it has embed, mixer norm"):
            Timed(self.step, {"expert": "once"})


class Costs(unittest.TestCase):
    table = costs()

    def test_the_file_is_what_the_model_gives(self):
        self.assertEqual(TABLE.read_text(encoding="utf-8"), step_sim.written(self.table), "run: python3 -IB tools/step_sim/step_sim.py --json tools/step_sim/step_costs.json")

    def test_it_is_json_with_one_step_a_line(self):
        text = step_sim.written(self.table)
        self.assertEqual(json.loads(text), self.table)
        self.assertEqual(sum(line.startswith('    {"streams": ') and '"off"' in line for line in text.splitlines()), len(shapes()))

    def test_every_step_a_program_has_room_for(self):
        got = {(s["streams"], s["window"]): s for s in self.table["steps"]}
        self.assertEqual(set(got), {(n, w) for n in range(1, 17) for w in range(1, 9) if n * w <= 32})
        self.assertEqual(self.table["format"], "sparkplug-step-costs/1")
        for (n, w), s in got.items():
            self.assertEqual(s["rows"], n * w)
            self.assertEqual(len(s["draft"]), min(32 // n, 8) - 1)
        self.assertEqual(got[1, 3]["draft"][1], round(step_ms(1, 3, 2), 2))

    def test_more_work_never_costs_less(self):
        got = {(s["streams"], s["window"]): s for s in self.table["steps"]}
        for (n, w), s in got.items():
            line = [s["off"], s["track"], *s["draft"]]
            self.assertEqual(line, sorted(line))
            self.assertGreater(line[0], 10)
            for more in ((n, w + 1), (n + 1, w)):
                if more in got:
                    self.assertGreater(got[more]["off"], s["off"], more)
                    self.assertTrue(all(b > a for a, b in zip(s["draft"], got[more]["draft"])), more)

    def test_the_measured_steps_are_quiet_ones_and_in_the_table(self):
        got = {(s["streams"], s["window"]): s for s in self.table["steps"]}
        self.assertEqual([(m["streams"], m["window"], m["drafts"]) for m in self.table["measured"]], [(1, 1, 0), (1, 3, 2), (1, 5, 4), (1, 8, 7), (4, 2, 1), (8, 2, 1), (8, 3, 2)])
        for m in self.table["measured"]:
            step = got[m["streams"], m["window"]]
            ms = step["draft"][m["drafts"] - 1] if m["drafts"] else step["off"]
            self.assertLessEqual(abs(ms / m["ms"] - 1), 0.05)


class Builds(unittest.TestCase):
    """The kernels a table is of decide the K that the engine picks by it."""

    def test_the_costs_are_of_the_build_they_are_asked_for(self):
        self.assertEqual([commit for commit in BUILDS if commit not in WHOLE], ["e9a437f", "eb5799b"])
        self.assertEqual(costs(), costs_of(step_sim.KERNELS))
        for commit in WHOLE:
            got = {(s["streams"], s["window"]): s for s in costs_of(commit)["steps"]}
            with self.subTest(commit):
                self.assertEqual(costs_of(commit)["kernels"], commit)
                self.assertEqual(list(got), shapes())
                for n, w in ((1, 1), (1, 8), (4, 2), (8, 3), (16, 2)):
                    of = got[n, w]
                    self.assertEqual([of["off"], of["track"], of["draft"][0]], [round(step_ms(n, w, drafts, BUILDS[commit]), 2) for drafts in (-1, 0, 1)])
        # Since 3a718e6 a step of 24 rows has lost 7.6 ms, and one of three rows 0.1.
        old, now = ({(s["streams"], s["window"]): s["track"] for s in costs_of(commit)["steps"]} for commit in ("3a718e6", "6562d82"))
        self.assertGreater(old[8, 3] - now[8, 3], 7)
        self.assertLess(old[1, 3] - now[1, 3], 0.2)

    def test_measured_are_steps_of_that_build_on_a_calm_host(self):
        got = {commit: [(m["streams"], m["window"], m["drafts"], m["ms"]) for m in costs_of(commit)["measured"]] for commit in WHOLE}
        self.assertEqual(got["3a718e6"], [(1, 3, 2, 18.15), (1, 4, 3, 20.89), (1, 5, 4, 23.21), (1, 6, 5, 26.66), (1, 8, 7, 29.87), (4, 2, 1, 27.36), (8, 2, 1, 41.27)])
        self.assertEqual(got["816f28d"][-1], (8, 3, 2, 48.62))
        for commit, steps in got.items():
            with self.subTest(commit):
                its_own = {(c.shape[0], c.shape[1], max(c.shape[2], 0), c.ms): c for c in step_sim.CASES if c.commit == commit and not c.same_text}
                for n, w, drafts, ms in steps:
                    self.assertLessEqual(float(its_own[n, w, drafts, ms].load.rpartition("–")[2]), 6)
                    self.assertLessEqual(abs(step_ms(n, w, drafts or -1, BUILDS[commit]) / ms - 1), 0.05)
                self.assertEqual("within 5% of the steps under `measured`" in costs_of(commit)["kind"], bool(steps))
        # These two were timed on hosts with a load of up to 22 and 16 only.
        self.assertEqual(got["bbb05c4"] + got["5b6fe71"], [])

    def test_what_the_engine_makes_of_the_costs_holds_together(self):
        """A step that was timed takes what it took, and none takes less than one with fewer streams, rows or drafts."""
        for commit in WHOLE:
            has = engine_has(costs_of(commit))
            with self.subTest(commit):
                for m in costs_of(commit)["measured"]:
                    self.assertAlmostEqual(has[m["streams"], m["window"]][1 + m["drafts"] if m["drafts"] else 0], m["ms"])
                for (n, w), of in has.items():
                    self.assertEqual(of, sorted(of), (n, w))
                    for more in ((n + 1, w), (n, w + 1)):
                        if more in has:
                            self.assertTrue(all(a < b for a, b in zip(of, has[more])), f"{n} x {w} and {more}")

    def test_the_steps_there_are(self):
        for commit, build in BUILDS.items():
            deepest = 4 if commit in ("e9a437f", "eb5799b") else 8
            with self.subTest(commit):
                self.assertEqual(step_sim.widest(build), deepest)
                self.assertEqual(set(shapes(build)), {(n, w) for n in range(1, 17) for w in range(1, deepest + 1) if n * w <= 32})
        for (streams, window, drafts), limit in {
            (16, 2, 1): None,
            (17, 1, -1): "16 streams",
            (1, 9, 0): "8 rows a window",
            (11, 3, -1): "32 rows",
            (8, 2, 3): None,
            (8, 2, 4): "3 drafts a stream, as many as the next window has room for",
        }.items():
            self.assertEqual(step_sim.exceeded(streams, window, drafts, Build()), limit)
        for streams, window in ((0, 1), (-1, 2), (1, 0)):
            with self.assertRaisesRegex(ValueError, "a step has at least one stream"):
                step_ms(streams, window, -1)

    def test_a_build_with_narrower_windows(self):
        """Its table has the steps that it has, and there are no costs of all."""
        status, out, _ = run("--build", "e9a437f")
        self.assertEqual(status, 0)
        self.assertEqual(out.count("\n      "), 6 * 4)  # and 24 of the 48 asked for are left out
        self.assertIn("\n17 steps left out: more than 4 rows a window on these kernels\n7 steps left out: more than 32 rows\n", out)
        self.assertIn("by the kernels of e9a437f", out)
        for args, said in ((("--k", 4), "at most 4 rows a window on these kernels"), (("--k", 2, "--drafts", 4), "at most 3 drafts a stream")):
            status, _, err = run("--build", "eb5799b", "--streams", 1, *args)
            self.assertEqual(status, 2)
            self.assertIn(said, err)


class CommandLine(unittest.TestCase):
    def test_check(self):
        status, out, _ = run("--check")
        self.assertEqual(status, 0)
        self.assertNotIn("TOO FAR", out)
        self.assertRegex(out, r"\+8\.0% +known +docs/PERF_LEDGER\.md\n")
        self.assertIn("\n49 steps on 9 builds, 48 of them within 5%; 1 known to be further off: README.md, ", out)
        cases = step_sim.CASES
        try:
            step_sim.CASES = [cases[0]._replace(ms=17.0)]
            status, out, _ = run("--check")
        finally:
            step_sim.CASES = cases
        self.assertEqual((status, out.count("TOO FAR")), (1, 1))

    def test_the_table(self):
        status, out, _ = run("--streams", "1,8", "--k", "0,2,7")
        self.assertEqual(status, 0)
        self.assertIn("streams 8, K 7: a step has at most 32 rows", out)
        self.assertRegex(out, r"\n +1 +2 +3 +1[67]\.\d +17\.\d +18\.\d\n")
        self.assertIn("7 steps left out: more than 32 rows", run()[1])

    def test_one_step(self):
        status, out, _ = run("--streams", 8, "--k", 1, "--if", "experts=once", "--if", "head screen=0.5")
        self.assertEqual(status, 0)
        self.assertRegex(out, r"^8 x 2 rows, 1 draft: 36\.\d\d ms, [\d,]+ MB; 37\.\d\d ms as it is, -\d\.\d\d\n")
        self.assertRegex(out, r"29 forks: 28 take as long as the bytes of both lanes, 0 as the main lane, 1 as the side lane")
        self.assertIn("1 x 8 rows, no drafts: ", run("--streams", 1, "--k", 7, "--drafts", 0)[1])

    def test_an_older_build(self):
        now, then = (float(run("--streams", 8, "--k", 1, *args)[1].split(": ")[1].split()[0]) for args in ((), ("--build", "3a718e6")))
        self.assertGreater(then, now + 3)
        self.assertIn("by the kernels of 3a718e6", run("--streams", "1,8", "--build", "3a718e6")[1])

    def test_what_it_refuses(self):
        for args, said in (
            (("--streams", 5, "--k", 7), "at most 32 rows"),
            (("--streams", 8, "--k", 1, "--if", "expert=once"), "no call expert"),
            (("--streams", 8, "--k", 1, "--if", "experts=twice"), "invalid change value"),
            (("--streams", 8, "--k", 1, "--if", "experts=-1"), "invalid change value"),
            (("--if", "experts=once"), "take one --streams and one --k"),
            (("--build", "abcdef0"), "invalid choice"),
            (("--against", "/nowhere.sqlite"), "no such file"),
            (("--json", "/nowhere/costs.json"), "No such file"),
            # Steps that no program takes. Minus one stream used to get a time, and minus two an IndexError.
            (("--streams", -1, "--k", 1), "at least one stream"),
            (("--streams=-2,1", "--k", "1,2"), "at least one stream"),
            (("--streams", 1, "--k", -1), "K is at least 0"),
            (("--streams", 8, "--k", 1, "--drafts", 4), "at most 3 drafts a stream"),
            (("--streams", "17,18", "--k", 0), "streams 18, K 0: a step has at most 16 streams"),
            # Options that used to be dropped without a word.
            (("--check", "--json", "/nowhere/costs.json"), "--json: not allowed with argument --check"),
            (("--check", "--build", "3a718e6"), "--check takes no --build"),
            (("--against", "/nowhere.sqlite", "--k", 0, "--drafts", 0), "--against takes no --k or --drafts"),
            (("--json", "/nowhere/costs.json", "--streams", 8, "--same-text", "--if", "experts=once"), "--json takes no --streams or --same-text or --if"),
            (("--streams", 8, "--k", 1, "--if", "experts=once", "--if", "experts=0.5"), "--if names a call twice"),
        ):
            with self.subTest(args):
                status, _, err = run(*args)
                self.assertEqual(status, 2)
                self.assertIn(said, err)

    def test_json(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "costs.json"
            self.assertEqual(run("--json", path)[:2], (0, f"{path}: 69 shapes\n"))
            self.assertEqual(path.read_text(encoding="utf-8"), TABLE.read_text(encoding="utf-8"))
            older = Path(d) / "older.json"
            self.assertEqual(run("--json", older, "--build", "3a718e6")[:2], (0, f"{older}: 69 shapes by the kernels of 3a718e6\n"))
            self.assertEqual(json.loads(older.read_text(encoding="utf-8")), costs_of("3a718e6"))
            # One without costs of all steps leaves the file that is there alone.
            status, out, err = run("--json", older, "--build", "eb5799b")
            self.assertEqual((status, out), (2, ""))
            self.assertIn("they take windows of at most 4 rows, which leaves out 19 of 69 shapes", err)
            self.assertEqual(json.loads(older.read_text(encoding="utf-8")), costs_of("3a718e6"))


class Exports(unittest.TestCase):
    def test_an_invented_export(self):
        """Every kernel takes 10 µs and the next one starts 1 µs later, so a block's time is its longer lane's count."""
        step = Step(Shape(1, 2, 2))
        with tempfile.TemporaryDirectory() as d:
            path = fake_export.write(Path(d) / "x.sqlite", [k for i in range(3) for k in fake_export.play(step, at=20_000 * i, correlation=1 + 2 * i)])
            status, out, _ = run("--against", path)
            (kind,) = step_sim.anatomy.kinds(step_sim.anatomy.play(step_sim.Export(path))[0])
        self.assertEqual(status, 0)
        self.assertRegex(out, r"1 x 3 rows, 2 drafts +3 ")
        traced = step_sim.traced_parts(kind)
        self.assertAlmostEqual(sum(traced.values()), kind.mean, places=6)
        want = dict.fromkeys(PARTS, 0.0)
        for (block, _), calls in itertools.groupby(step.calls, key=lambda c: (c.block, c.forked)):
            calls = list(calls)
            lanes = [sum(len(c.launches) for c in calls if c.lane == lane) for lane in ("main", "side")]
            forked = any(c.forked for c in step.calls if c.block == block)
            want[step_sim.part_of(block, forked)] += max(lanes) * 11 / 1e3
        for part in PARTS:
            self.assertAlmostEqual(traced[part], want[part], delta=0.0011)  # the last gap is no part of a step

    def test_an_export_without_a_known_step(self):
        step = Step(Shape(1, 2, 2))
        kernels = [k._replace(name="k_new") if i == 5 else k for i, k in enumerate(fake_export.play(step))]
        with tempfile.TemporaryDirectory() as d:
            status, out, err = run("--against", fake_export.write(Path(d) / "x.sqlite", kernels))
        self.assertEqual(status, 2)
        self.assertIn("nothing to compare", err)

    def test_the_recorded_steps(self):
        """By steps that ran often. nsys makes a step up to 4 % longer, so the model has rather less."""
        for name, kind, least, most in (("h2a-c1", "1 x 3 rows, 2 drafts", -0.02, 0.03), ("c8line", "8 x 2 rows, 1 draft", -0.04, 0.02), ("x-q8-r7", "8 x 2 rows, 1 draft", -0.02, 0.04)):
            with self.subTest(name):
                path = export(name)
                if not path:
                    self.skipTest(f"no {name}.sqlite")
                found = next(k for k in step_sim.anatomy.kinds(step_sim.anatomy.play(step_sim.Export(path))[0]) if k.name == kind)
                error = Timed(found.step).ms / found.mean - 1
                self.assertTrue(least <= error <= most, f"{error:+.1%}")


if __name__ == "__main__":
    unittest.main()
