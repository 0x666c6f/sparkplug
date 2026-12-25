#!/usr/bin/env python3
"""Tests of step_sim.py. The last class reads nsys exports in lab.EXPORTS, and skips those not there."""
import contextlib
import functools
import io
import itertools
import json
import math
import os
import re
import sqlite3
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step_sim  # noqa: E402  (it puts the kernel lab on the path)
import fake_export  # noqa: E402
import limits  # noqa: E402
from exports import KERNELS as KERNEL_TABLE  # noqa: E402
from lab import export  # noqa: E402
from limits import launch  # noqa: E402
from plan import HISTORY, Build, Call, Shape, Step, most_k  # noqa: E402
from step_sim import BEYOND, BUILDS, GB_S, LAUNCH_US, MOST_TIMES, PARTS, Timed, cost, costs, shapes, step_ms  # noqa: E402

TABLE = Path(step_sim.__file__).with_name("step_costs.json")
ROOT = TABLE.resolve().parents[2]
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


def processes(*of, python="-IB", **how):
    """What `run` gives, from processes that all run at the same time. `of`: for each, a line of shell in which "$@" is the
    tool, and the tool's arguments."""
    how = {"stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "encoding": "utf-8"} | how
    started = [subprocess.Popen(["sh", "-c", line, "sh", sys.executable, python, step_sim.__file__, *map(str, args)], **how) for line, *args in of]
    said = [p.communicate(timeout=60) for p in started]
    return [(p.returncode, *texts) for p, texts in zip(started, said)]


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
        found = step_sim.checked()
        for case, ms, error in found:
            if case.within == 0.05:
                with self.subTest(case.what, commit=case.commit, load=case.load):
                    self.assertLessEqual(abs(error), 0.05, f"{ms:.2f} ms for {case.ms}")

        # The README names the one exception.
        known = [(c.what, c.commit, error) for c, _, error in found if c.within != 0.05]
        self.assertEqual([k[:2] for k in known], [("c4, one prompt", "eb5799b")])
        self.assertAlmostEqual(known[0][2], 0.08, delta=0.01)

    def test_the_steps_the_task_names_are_among_them(self):
        c1 = {c.shape: c.ms for c in step_sim.CASES if c.shape[0] == 1 and c.source == step_sim.SWEEP}
        self.assertEqual({w - 1: round(ms, 1) for (_, w, _), ms in c1.items()}, {2: 18.1, 3: 20.9, 4: 23.2, 5: 26.7, 7: 29.9})
        # c4 and c8 of M2_NOTES.md §10, as it stood at 6562d82 and as it is now
        for commit, notes in (("e9a437f", [(4, 25.48), (4, 29.25), (8, 40.02), (8, 45.55)]), ("6562d82", [(4, 20.64), (4, 26.30), (8, 25.98), (8, 38.29)])):
            self.assertLessEqual(set(notes), {(c.shape[0], c.ms) for c in step_sim.CASES if c.commit == commit}, commit)

    def test_the_ledger_has_the_steps(self):
        rows = [x for x in (ROOT / step_sim.LEDGER).read_text(encoding="utf-8").splitlines() if x.startswith("| 20")]
        cited = [c for c in step_sim.CASES if c.source in (step_sim.LEDGER, step_sim.NOTES)]
        self.assertGreater(len(cited), 40)
        for case in cited:
            with self.subTest(case.what, commit=case.commit):
                its_own = [x for x in rows if f"| {case.commit} |" in x and f"ITL p50 {case.ms:.2f} ms" in x]
                self.assertTrue(its_own, f"no row of {case.commit} with {case.ms:.2f} ms")
                # By their loads `costs` tells the calm hosts, whose steps the engine takes in place of the model's.
                loads = [sorted(float(at) for at in re.split(" → |–", x.split("|")[3])) for x in its_own]
                low, high = (float(case.load.split("–")[i]) for i in (0, -1))
                self.assertTrue([x for x in loads if abs(x[0] - low) < 1 and abs(x[-1] - high) < 1], f"a load of {case.load}, and the ledger has {loads}")

    def test_the_older_steps_are_those_of_the_adr(self):
        text = (ROOT / "docs/ADRs/ADR-003-strict-c1-v1-fifo.md").read_text(encoding="utf-8")
        rows = re.findall(r"^\| (\d) \| [^|]+ \| [^|]+ \| [\d.]+ \| ([\d.]+) / ([\d.]+) ms \|$", text, re.M)
        self.assertEqual({at: ms for at, ms in step_sim.OLDER.items() if at[1]}, {(int(n), k): float(ms) for n, *both in rows for k, ms in enumerate(both, 1)})
        self.assertIn("steps of 28.0 to 28.5 ms", text)
        self.assertEqual(step_sim.OLDER[8, 0], (28.0 + 28.5) / 2)

    def test_the_readme_has_the_errors_of_the_model(self):
        """Its table, and what it says of the steps that the table leaves out. A constant that changes moves them all."""
        text = TABLE.with_name("README.md").read_text(encoding="utf-8")
        percent = lambda error: f"{error * 100:+.1f}".replace("-", "−")
        found = step_sim.checked()
        rows = {line for line in text.splitlines() if line.startswith("| c")}
        self.assertGreater(len(rows), 20)
        self.assertEqual(rows - {f"| {c.what} | {c.commit} | {c.shape[0]} × {c.shape[1]} | {c.load} | {c.ms:.2f} ms | {ms:.2f} ms | {percent(e)} % |" for c, ms, e in found}, set())
        near = [e for _, _, e in found if abs(e) <= step_sim.TOLERANCE]
        said = re.search(r"compares it with (\d+) steps timed without nsys, on nine builds\. (\d+) of the errors lie between (\S+) and (\S+) %", text)
        self.assertEqual(said.groups(), (str(len(found)), str(len(near)), percent(min(near)), percent(max(near))))

    def test_an_older_build_is_missed_evenly(self):
        ratios = step_sim.older().values()
        self.assertEqual(len(ratios), 13)
        self.assertGreater(min(ratios), 0.98)  # its kernels were no faster
        self.assertLess(max(ratios) / min(ratios), 1.12)

    def test_the_newest_kernels_are_todays(self):
        self.assertEqual(list(BUILDS)[-1], step_sim.KERNELS)
        self.assertEqual(BUILDS[step_sim.KERNELS], Build(k08="by route", k11="one to four rows a copy"))  # what plan.py knows of later kernels, which no step here was timed with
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
        # Several commits can have the same kernels. Only the build enters this calculation.
        builds = {build: commit for commit, build in BUILDS.items()}
        cases = ((b, n, w) for b in builds for n, w in shapes(b))
        for build, n, w in cases:
            if n not in (1, 2, 5, 8, 16) or w not in (1, 2, 4, 8):
                continue
            for drafts, same_text in ((-1, False), (step_sim.most_k(n) if w > 1 else 0, n > 1)):
                drafts = min(drafts, step_sim.widest(build) - 1)
                with self.subTest(builds[build], streams=n, window=w, drafts=drafts, same_text=same_text):
                    t = Timed(step_sim.planned(n, w, drafts, build, same_text))
                    for sums in ([ms for _, _, ms in t.by_call().values()], t.by_part().values(), [p.us / 1e3 for p in t.parts]):
                        self.assertAlmostEqual(sum(sums), t.ms)
                    self.assertAlmostEqual(sum(mb for _, mb, _ in t.by_call().values()), t.mb)
                    for p in t.parts:
                        self.assertGreaterEqual(p.us, sum(moved for _, moved, _ in p.shares) / GB_S / 1e3 - 1e-6, (p.block, p.bound))

    def test_a_step_of_one_row_takes_longer_than_its_bytes(self):
        t = Timed(Step(Shape(1, 0, -1)))
        self.assertAlmostEqual(t.by_call()[step_sim.BEYOND, "both"][2], 28 * step_sim.ONE_ROW_FORK_US / 1e3)

    def test_only_forks_that_take_more_than_their_bytes_are_counted(self):
        """Those of the drafter take nothing more. They were counted with the others wherever the bytes bound them."""
        for shape, drafters in (((1, 0, -1), 0), ((1, 2, 2), 1), ((4, 1, 3), 2), ((8, 1, 1), 0)):
            with self.subTest(shape):
                t = Timed(Step(Shape(*shape)))
                bound = [p.block for p in t.parts if p.forked and p.bound == "bytes"]
                self.assertEqual(sum(block.startswith("draft") for block in bound), drafters)
                self.assertEqual(t.by_call()[BEYOND, "both"][0], len(bound) - drafters)

    def test_more_rows_than_a_kernel_was_timed_with(self):
        """The screens have a time for each launch: the head's last kernel is wider than any timed, the draft head has two."""
        head, draft = (next(c for c in Step(Shape(16, 1, 1)).calls if c.what == what) for what in ("head screen", "draft head"))
        us = lambda call, rows: cost(call, rows, 16)[1] - cost(call._replace(read=0, once=0, launches=()), 1, 16)[1]
        for rows in (25, 28, 32):
            self.assertAlmostEqual(us(head, rows) - us(head, 24), 1740 / 3)
        for rows, computes in ((4, 150), (8, 180), (9, 180 + 50), (12, 180 + 150), (16, 180 + 180)):
            self.assertAlmostEqual(us(draft, rows) - us(draft, 1), computes - 50)
            self.assertEqual(len(limits.split_rows(rows, 8)), sum(x.kernel.startswith("k_q2_screen") for c in Step(Shape(rows, 0, 1)).calls if c.what == "draft head" for x in c.launches))

    def test_every_way_the_kernels_were_launched_has_a_time(self):
        """`--against` finds builds that `BUILDS` does not have."""
        for name, way in ((name, way) for name, ways in HISTORY.items() for way in ways):
            with self.subTest(name, way=way):
                t = Timed(Step(Shape(4, 1, 1), Build(**{name: way})))
                self.assertTrue(20 < t.ms < 50, t.ms)
                self.assertAlmostEqual(sum(ms for _, _, ms in t.by_call().values()), t.ms)

    def test_more_work_with_one_text_takes_longer(self):
        for n in (1, 2, 4, 8, 16):
            of = [[step_ms(n, w, drafts, same_text=True) for drafts in range(-1, most_k(n) + 1)] for m, w in shapes() if m == n]
            for line in of:
                self.assertTrue(all(a < b for a, b in zip(line, line[1:])), n)
            for line, wider in zip(of, of[1:]):
                self.assertTrue(all(a < b for a, b in zip(line, wider)), n)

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

    def test_the_time_follows_the_factor(self):
        """Whatever the call: never less for a larger factor, always a number, and never lost between the calls."""
        now = Timed(self.step).ms
        for call in dict.fromkeys(c.what for c in self.step.calls):
            with self.subTest(call):
                steps = [Timed(self.step, {call: factor}) for factor in (0, 1e-9, 0.5, 1, 1.5, MOST_TIMES)]
                times = [t.ms for t in steps]
                self.assertEqual(times, sorted(times))
                self.assertTrue(times[0] < now == times[3] < times[5] < math.inf)
                self.assertLessEqual(Timed(self.step, {call: "once"}).ms, now)
                for t in steps:
                    self.assertAlmostEqual(sum(ms for _, _, ms in t.by_call().values()) / t.ms, 1)
                    self.assertGreaterEqual(min(ms for _, _, ms in t.by_call().values()), 0)

    def test_a_step_whose_calls_take_nothing(self):
        """What is left is what its forks take beyond their bytes, and no share of it is nothing by nothing."""
        t = Timed(self.step, {c.what: 0 for c in self.step.calls})
        self.assertAlmostEqual(t.ms, 28 * step_sim.fork_us(16, self.step.build) / 1e3)
        self.assertEqual(t.mb, 0)
        self.assertRegex(step_sim.one_step(t), r"\nforks, beyond their bytes +both +28 +- +2\.02 +100\.0%\n")

    def test_what_is_no_change(self):
        """A step has no time that is a number if a call takes 1e300 times as long, and one below 0 if it takes -1 times."""
        for how in (math.nan, math.inf, -math.inf, 1e300, MOST_TIMES + 1, -1, -1e-9, "twice", "", None):
            with self.subTest(how=how), self.assertRaisesRegex(ValueError, "^experts=.*: a call reads every byte once, or takes 0 to 1000 times as long$"):
                Timed(self.step, {"embed": 0.5, "experts": how})

    def test_a_call_that_is_not_there(self):
        with self.assertRaisesRegex(ValueError, "no call expert in this step; it has embed, mixer norm"):
            Timed(self.step, {"expert": "once"})


class Costs(unittest.TestCase):
    table = costs()

    def test_the_file_is_what_the_model_gives(self):
        text = step_sim.written(self.table)
        self.assertEqual(TABLE.read_text(encoding="utf-8"), text, "run: python3 -IB tools/step_sim/step_sim.py --json tools/step_sim/step_costs.json")
        self.assertEqual(json.loads(text), self.table)
        self.assertEqual(sum(line.startswith('    {"streams": ') and '"off"' in line for line in text.splitlines()), len(shapes()))

    def test_a_time_that_is_no_number_is_not_written(self):
        """Left to itself json writes NaN and Infinity, which are no JSON: the engine would refuse the file, and not this."""
        for ms, of in itertools.product((math.nan, math.inf, -math.inf), (lambda x: {"steps": [{"off": 1.0}, {"off": x}]}, lambda x: {"about": {"off": [x]}}, lambda x: {"off": x})):
            with self.subTest(of(ms)), self.assertRaises(ValueError):
                step_sim.written(of(ms))

    def test_the_bytes_do_not_depend_on_how_python_adds(self):
        """sum() carries what it rounds off since Python 3.12. No time is so near to a tie that its last digit shows it."""
        with mock.patch.object(step_sim, "sum", lambda numbers, start=0: functools.reduce(lambda a, b: a + b, numbers, start), create=True):
            self.assertEqual(step_sim.written(costs()), step_sim.written(self.table))

    def test_every_step_a_program_has_room_for(self):
        got = {(s["streams"], s["window"]): s for s in self.table["steps"]}
        self.assertEqual(set(got), {(n, w) for n in range(1, 17) for w in range(1, 9) if n * w <= 32})
        self.assertEqual(self.table["format"], "sparkplug-step-costs/1")
        for (n, w), s in got.items():
            self.assertEqual(s["rows"], n * w)
            self.assertEqual(len(s["draft"]), min(32 // n, 8) - 1)
        self.assertEqual(got[1, 3]["draft"][1], round(step_ms(1, 3, 2, BUILDS[step_sim.KERNELS]), 2))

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
        self.assertEqual(Costs.table, costs_of(step_sim.KERNELS))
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

    def test_the_engine_takes_every_table(self):
        """What `StepCosts::of` in crates/sparkplug-core/src/engine/costs.rs asks of one, and `step_costs` in
        crates/sparkplug-spec/src/engine.rs before it."""
        for commit in WHOLE:
            table = json.loads(step_sim.written(costs_of(commit)))
            with self.subTest(commit):
                self.assertEqual((table["format"], table["unit"]), ("sparkplug-step-costs/1", "ms"))
                ms = {(s["streams"], s["window"]): [s["off"], s["track"], *s["draft"]] for s in table["steps"]}
                self.assertEqual(len(ms), len(table["steps"]))  # none is there twice
                for (n, w), of in ms.items():
                    self.assertTrue(1 <= n <= 16 and 1 <= w <= 8 and len(of) >= (3 if n > 10 else 4), (n, w))
                    self.assertTrue(all(0 < x < math.inf for x in of), (n, w))
                for m in table["measured"]:
                    self.assertTrue(m["ms"] > 0 and 1 + m["drafts"] < len(ms[m["streams"], m["window"]]), m)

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
        with self.assertRaisesRegex(ValueError, "^drafts -2: at least 0, or -1 for a step without a drafter$"):
            step_ms(1, 1, -2)  # was one without a drafter, by the name of "-2 drafts"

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
            (("--streams", 8, "--k", 1, "--if", "experts=once", "--if", " experts = 0.5"), "--if names a call twice"),
            # The first got a step of inf ms, whose calls had shares of nan%, and the last three another number than they say.
            (("--streams", 8, "--k", 1, "--if", "experts=1e300"), "invalid change value"),
            (("--if", "gdp=1e300"), "invalid change value"),
            (("--if", "gdp"), "invalid change value"),
            (("--streams", 8, "--k", 1, "--if", "experts=1000.1"), "invalid change value"),
            (("--streams", 8, "--k", 1, "--if", "experts=nan"), "invalid change value"),
            (("--streams", 8, "--k", 1, "--if", "=once"), "invalid change value"),
            (("--streams", 8, "--k", 1, "--if", "experts=0_5"), "invalid change value"),
            (("--streams", "1_6", "--k", 0), "invalid numbers value"),
            (("--streams", 1, "--k", 0, "--drafts", "0_1"), "invalid number value"),
        ):
            with self.subTest(args):
                status, out, err = run(*args)
                self.assertEqual((status, out), (2, ""))
                self.assertIn(said, err)

    def test_an_option_given_twice(self):
        """argparse goes by the last one: `--streams 1 --streams 8` was a step of eight streams, without a word."""
        for option, first, then in (("--streams", 1, 8), ("--k", 0, 0), ("--drafts", 0, 1), ("--build", "3a718e6", "816f28d"), ("--json", "/nowhere/a", "/nowhere/b")):
            with self.subTest(option):
                status, out, err = run(option, first, option, then)
                self.assertEqual((status, out), (2, ""))
                self.assertIn(f"argument {option}: given twice\n", err)

    def test_spaces_around_a_change(self):
        """There may be some around a factor, and so there may around `once`."""
        step = "--streams", 8, "--k", 1, "--if"
        said = run(*step, "experts=once", "--if", "head screen=0.5")
        self.assertEqual(said[0], 0)
        self.assertEqual(run(*step, " experts = once ", "--if", "head screen = 0.5"), said)

    def test_any_command_line_has_an_answer_or_a_reason(self):
        """Status 0 and an answer in numbers, or 2 and a line that says why. Never 1, by which --check finds an error."""
        # Malformed changes fail during parsing, before any step is chosen (test_what_it_refuses).
        changes = None, "experts=once", "experts=0", "router=1000", "draft head=2"
        ran = set()
        for streams, k, drafts, change in itertools.product(("1", "8", "17", "1,16"), ("0", "1", "-1"), (None, -1, 0, 7), changes):
            args = "--streams", streams, "--k", k, *(() if drafts is None else ("--drafts", drafts)), *(("--if", change) if change else ())
            with self.subTest(args):
                status, out, err = run(*args)
                self.assertIn(status, (0, 2))
                self.assertEqual((bool(out), bool(err)), (status == 0, status == 2))
                self.assertNotRegex(out, r"(?i)\b(nan|inf)\b")
                ran.add(status)
        self.assertEqual(ran, {0, 2})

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


class Output(unittest.TestCase):
    """Where there is no room for what the tool says, nobody who reads it, or something else than a plain file."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.file = self.folder / "costs.json"
        self.table = TABLE.read_text(encoding="utf-8")
        known = mock.patch.object(step_sim, "costs", costs_of)  # for `run`: how a table is written does not depend on what it says
        known.start()
        self.addCleanup(known.stop)

    @unittest.skipUnless(Path("/dev/full").exists(), "no /dev/full")
    def test_a_full_disk_under_the_standard_output(self):
        """Python writes what a script left once behind it, and forgets the error. So --check ended with 0 and an empty file."""
        of = ("--check",), ("--streams", 8, "--k", 1), ("--json", self.file), ("--json", "/dev/stdout")
        for args, said in zip(of, processes(*(('exec "$@" > /dev/full', *args) for args in of))):
            with self.subTest(args):
                self.assertEqual(said, (2, "", "step_sim: [Errno 28] No space left on device\n"))

    def test_a_reader_that_has_gone(self):
        read, write = os.pipe()
        os.close(read)
        with open(write, "w") as pipe:
            self.assertEqual(processes(('exec "$@"', "--check"), stdout=pipe), [(2, None, "step_sim: [Errno 32] Broken pipe\n")])

    def test_no_standard_output_at_all(self):
        self.assertEqual(processes(('exec "$@" >&-', "--json", self.file)), [(0, "", "")])
        self.assertEqual(self.file.read_text(encoding="utf-8"), self.table)

    def test_a_table_without_room_leaves_the_one_that_was_there(self):
        """The file was cut to nothing first, and a server does not start with half a table."""
        self.file.write_text("the old table")
        paths = self.file, self.folder / "new.json"
        no_room = 'ulimit -f 8; exec "$@"'  # eight blocks of 512 or 1,024 bytes, by the shell; the table has 9,770
        for path, said in zip(paths, processes(*((no_room, "--json", path) for path in paths))):
            with self.subTest(path.name):
                self.assertEqual(said, (2, "", f"step_sim: [Errno 27] File too large: '{path}'\n"))
        self.assertEqual({x.name: x.read_text() for x in self.folder.iterdir()}, {"costs.json": "the old table"})

    def test_a_table_on_the_standard_output_stands_alone(self):
        """The line about it came behind the table in a pipe, and in a file over its first bytes."""
        said = 0, self.table, "/dev/stdout: 69 shapes\n"
        to_file = '{ echo a line before it; "$@"; } > costs.json; code=$?; cat costs.json; exit $code'
        self.assertEqual(processes(('exec "$@"', "--json", "/dev/stdout"), (to_file, "--json", "/dev/stdout"), cwd=self.folder), [said, (0, "a line before it\n" + self.table, said[2])])

    def test_every_process_writes_the_same_bytes(self):
        """Whatever order its sets have."""
        paths = [self.folder / seed for seed in ("1", "2")]
        processes(*((f'PYTHONHASHSEED={path.name}; export PYTHONHASHSEED; exec "$@"', "--json", path) for path in paths), python="-B")  # -I would ignore it
        self.assertEqual([path.read_text(encoding="utf-8") for path in paths], [self.table] * 2)

    def test_a_link_and_the_rights_of_a_file_stay(self):
        link = self.folder / "link.json"
        link.symlink_to(self.file)
        umask = os.umask(0o027)
        try:
            for before, after in ((None, 0o640), (0o604, 0o604)):  # a new file has the rights that new files have
                if before:
                    self.file.write_text("the old table")
                    self.file.chmod(before)
                self.assertEqual(run("--json", link)[:2], (0, f"{link}: 69 shapes\n"))
                self.assertEqual((self.file.read_text(encoding="utf-8"), stat.S_IMODE(self.file.stat().st_mode)), (self.table, after))
        finally:
            os.umask(umask)
        self.assertTrue(link.is_symlink())
        self.assertEqual(sorted(x.name for x in self.folder.iterdir()), ["costs.json", "link.json"])

    def test_a_file_stays_with_its_owner(self):
        """The one that takes its place would belong to whoever runs the tool, and /tmp does not even allow it."""
        self.file.write_text("the old table")
        before = self.file.stat().st_ino
        with mock.patch.object(os, "geteuid", lambda: self.file.stat().st_uid + 1):
            self.assertEqual(run("--json", self.file)[0], 0)
        self.assertEqual((self.file.read_text(encoding="utf-8"), self.file.stat().st_ino), (self.table, before))

    def test_a_pipe_stays_one(self):
        """As would /dev/null, for whoever may write to /dev."""
        pipe = self.folder / "pipe"
        os.mkfifo(pipe)
        read = os.open(pipe, os.O_RDONLY | os.O_NONBLOCK)
        self.addCleanup(os.close, read)
        self.assertEqual(run("--json", pipe)[0], 0)
        self.assertEqual(os.read(read, 1 << 16).decode("utf-8"), self.table)
        self.assertTrue(pipe.is_fifo())

    @unittest.skipIf(os.geteuid() == 0, "root may write everywhere")
    def test_a_protected_file_and_a_protected_folder(self):
        self.file.write_text("the old table")
        self.file.chmod(0o444)
        self.assertEqual(run("--json", self.file), (2, "", f"step_sim: [Errno 13] Permission denied: '{self.file}'\n"))
        self.assertEqual(self.file.read_text(), "the old table")
        self.file.chmod(0o644)
        self.addCleanup(self.folder.chmod, 0o755)
        self.folder.chmod(0o555)  # takes no second file, and the first can be written to all the same
        self.assertEqual(run("--json", self.file)[0], 0)
        self.assertEqual(self.file.read_text(encoding="utf-8"), self.table)

    def test_a_long_name(self):
        """A file may have a name of 255 bytes, and what is written first needs one too."""
        path = self.folder / ("x" * 250 + ".json")
        self.assertEqual(run("--json", path)[0], 0)
        self.assertEqual([x.name for x in self.folder.iterdir()], [path.name])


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

    def test_an_export_that_cannot_be_read_keeps_no_other_back(self):
        """It ended the run, and one that may not be opened with a traceback and status 1, by which --check finds an error."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            good = fake_export.write(d / "good.sqlite", fake_export.play(Step(Shape(1, 2, 2))))
            (d / "text.sqlite").write_text("no database")
            (d / "empty.sqlite").touch()
            (d / "closed.sqlite").touch(0o000)
            whys = {"text": "file is not a database", "empty": "no CUPTI_ACTIVITY_KIND_KERNEL table", "nowhere": "no such file", "closed": "unable to open database file"}
            if os.geteuid() == 0:  # which may open any file
                del whys["closed"]
            for name, why in whys.items():
                with self.subTest(name):
                    path = d / f"{name}.sqlite"
                    status, out, err = run("--against", path, "--against", good)
                    self.assertEqual(status, 2)
                    self.assertRegex(err, f"^step_sim: {re.escape(str(path))}: {why}")
                    self.assertRegex(out, r"\n1 x 3 rows, 2 drafts +1 ")
            self.assertEqual(run("--against", good, "--against", good)[1], 2 * run("--against", good)[1])

    def test_a_damaged_export(self):
        """exports.py says which kernels have no name or no time, and anatomy.py which step took none. The whole line is
        held against it: a start of it would also be the start of a traceback's last line, or of another message."""
        for damage, why in (
            ("delete from StringIds where id = 3", "a kernel without a name (StringIds has none for 3)"),
            ("update StringIds set value = null where id = 3", "a kernel without a name (StringIds has none for 3)"),
            (f"update {KERNEL_TABLE} set end = null where rowid = 7", "no end in 1 of its kernels"),
            (f"update {KERNEL_TABLE} set end = 9e999 where rowid = 7", "no end in 1 of its kernels"),  # inf: the step took inf ms, and its parts nan
            (f"update {KERNEL_TABLE} set start = 'soon' where rowid = 7", "no start in 1 of its kernels"),
            (f"update {KERNEL_TABLE} set end = start", "no times (0 is what CUPTI writes then) in 1 of its kernels"),  # the first starts at 0
            (f"update {KERNEL_TABLE} set start = start + 1, end = start + 1", r"a step whose \d+ kernels all took no time"),
        ):
            with self.subTest(damage), tempfile.TemporaryDirectory() as d:
                path = fake_export.write(Path(d) / "x.sqlite", fake_export.play(Step(Shape(1, 2, 2))))
                db = sqlite3.connect(path)
                db.execute(damage)
                db.commit()
                db.close()
                status, out, err = run("--against", path)
                self.assertEqual((status, out), (2, ""))
                said = why if why.startswith("a step whose") else re.escape(why)
                self.assertRegex(err, rf"\Astep_sim: {re.escape(str(path))}: {said}\n\Z")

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
