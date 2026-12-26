#!/usr/bin/env python3
"""Tests of certified_select.py. Every selection is held to a full sort of the same score bits.

`Broken` has a model for each step done wrong, and each has to be caught: a check that lets one pass proves nothing.
`Source` runs the real k_dsa_scan_rows, k_dsa_select and k_dsa_select_step on the CPU, compiled with g++ through the emulation in
crates/sparkplug-cuda/prototypes/hosttest. Without g++ it is skipped. LONG_RUN=1 adds rows of 262,144 positions and a
group of 256 rows, which take 20 seconds each.
"""
import ctypes
import itertools
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from array import array
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import certified_select as cs  # noqa: E402
from certified_select import CAPACITY, LONG, MINUS_INFINITY, SPAN, TILE_ROWS, TOPK, UNMAPPED, Scores, Selector, okey  # noqa: E402

CRATE = Path(__file__).resolve().parents[2] / "crates" / "sparkplug-cuda"
SEED = 0xB1
INFINITY, NAN, NEGATIVE_NAN, MINUS_ZERO = 0x7F800000, 0x7FC00000, 0xFFC00001, 0x80000000
ONE = 0x3F800000


# ---- what is right ---------------------------------------------------------------------------------------------------


def definition(bits, topk):
    """reference/k11.rs: sort all by score, NaN last, of equal ones the higher position first; the topk, in rising order.
    It compares floats and knows nothing of `okey`."""
    v = array("f", array("I", bits).tobytes())
    falling = range(len(v) - 1, -1, -1)
    ranked = sorted((p for p in falling if v[p] == v[p]), key=v.__getitem__, reverse=True)  # stable, so ties keep the higher first
    return sorted((ranked + [p for p in falling if v[p] != v[p]])[:topk])


def seen(scores, r):
    """The bits of all positions a row sees, without the model's own reader."""
    n = scores.first + r + 1
    if scores.table is None:
        return scores.records[r][:n]
    out = array("I")
    for i in range(0, n, 256):
        page = scores.table[i // 256]
        out.extend([0xFF800000] * 256 if page == 0xFFFFFFFF else scores.records[r][page * 256 : page * 256 + 256])
    return out[:n]


def problems(s):
    """Runs a selector and says what is wrong with what it leaves behind."""
    rows = s.run()
    bad = []
    for r, row in enumerate(rows):
        got, want = s.sel.slice(r * s.topk, s.topk), array("i", definition(seen(s.scores, r), s.topk))
        if got.tobytes() != want.tobytes():
            bad.append(f"row {r} ({row.why or 'certified'}): {sum(a != b for a, b in zip(got, want))} of {s.topk} positions")
    for name in ("arena", "sel", "kept", "offered"):
        if not getattr(s, name).guarded():
            bad.append(f"{name}: written past an end")
    if s.repaired != [r for r, row in enumerate(rows) if row.why]:
        bad.append(f"repaired {s.repaired}")
    s.result = rows
    return bad


# ---- scores ----------------------------------------------------------------------------------------------------------


def words(values):
    return array("I", array("f", values).tobytes())


def above_one(steps):
    return ONE + steps


def shuffled(rng, parts):
    """`parts` is (count, bits or a function of an index) ...; the positions they come to are random."""
    out = array("I", (b(i) if callable(b) else b for n, b in parts for i in range(n)))
    rng.shuffle(out)
    return out


PILOT_AT = {}


def sampled(n, first):
    """Where the pilot of a group whose first row is at `first` looks."""
    if first not in PILOT_AT:
        PILOT_AT[first] = set(cs.scattered(first + 1, cs.samples_for(first + 1)))
    return PILOT_AT[first]


def families(first):
    """Name -> function of (rng, positions). `first` is for the ones that know the pilot."""
    stride = (first + 1) // cs.samples_for(first + 1)

    def periodic(high_at_zero):
        # What a pilot that takes every stride-th position sees is only high, or only low.
        return lambda g, n: array("I", (above_one(g.getrandbits(20)) + (0x800000 if (p % stride == 0) == high_at_zero else 0) for p in range(n)))

    def hidden(high_where_sampled):
        return lambda g, n: array("I", (above_one(g.getrandbits(20)) + (0x800000 if (p in sampled(n, first)) == high_where_sampled else 0) for p in range(n)))

    return {
        "every pattern of bits": lambda g, n: array("I", g.randbytes(4 * n)),
        "four heads": lambda g, n: words(sum(max(0.0, g.gauss(0, 1)) for _ in range(4)) for _ in range(n)),
        "mostly zero": lambda g, n: words(g.random() if g.random() < 0.01 else 0.0 for _ in range(n)),
        "one value": lambda g, n: array("I", [ONE]) * n,
        "zeros of both signs": lambda g, n: array("I", (g.getrandbits(1) << 31 for _ in range(n))),
        "2,047 above a tie": lambda g, n: shuffled(g, [(2047, lambda i: above_one(1 + i)), (n - 2047, ONE)]),
        "2,048 above a tie": lambda g, n: shuffled(g, [(2048, lambda i: above_one(1 + i)), (n - 2048, ONE)]),
        "a tie up to 8,192": lambda g, n: shuffled(g, [(2047, lambda i: above_one(1 + i)), (6145, ONE), (n - 8192, lambda i: 1 + i)]),
        "a tie up to 8,193": lambda g, n: shuffled(g, [(2047, lambda i: above_one(1 + i)), (6146, ONE), (n - 8193, lambda i: 1 + i)]),
        "rising": lambda g, n: words(range(n)),
        "falling": lambda g, n: words(-p for p in range(n)),
        "64 values": lambda g, n: array("I", (above_one(g.getrandbits(6)) for _ in range(n))),
        "negative": lambda g, n: words(-1.0 - g.random() for _ in range(n)),
        "a third NaN": lambda g, n: array("I", (g.choice((NAN, NEGATIVE_NAN)) if g.random() < 0.33 else above_one(g.getrandbits(22)) for _ in range(n))),
        "1,500 that are not NaN": lambda g, n: shuffled(g, [(1500, lambda i: above_one(i)), (n - 1500, lambda i: NAN | (i & 1) << 31)]),
        "NaN": lambda g, n: array("I", (g.choice((NAN, NEGATIVE_NAN, 0x7F800001, 0xFFFFFFFF)) for _ in range(n))),
        "infinities": lambda g, n: array("I", (g.choice((INFINITY, MINUS_INFINITY, 0)) for _ in range(n))),
        "3,000 of +infinity": lambda g, n: shuffled(g, [(3000, INFINITY), (n - 3000, MINUS_INFINITY)]),
        "1,000 of +infinity, NaN": lambda g, n: shuffled(g, [(1000, INFINITY), (4000, MINUS_INFINITY), (n - 5000, NAN)]),
        "2,048 that are not -infinity": lambda g, n: shuffled(g, [(2048, lambda i: above_one(i)), (n - 2048, MINUS_INFINITY)]),
        "zeros among others": lambda g, n: shuffled(g, [(2000, lambda i: above_one(i)), (300, 0), (300, MINUS_ZERO), (n - 2600, lambda i: 0x80000001 + i)]),
        "periodic, high where a stride looks": periodic(True),
        "periodic, low where a stride looks": periodic(False),
        "runs of 1,024": lambda g, n: words(itertools.islice((m + 0.05 * g.random() for m in iter(g.random, None) for _ in range(1024)), n)),
        "high at the end": lambda g, n: words((p > n - 3000) + g.random() for p in range(n)),
        "a slow wave": lambda g, n: words(math.sin(p / 9000) + 0.01 * g.random() for p in range(n)),
        "high only where the pilot looks": hidden(True),
        "low only where the pilot looks": hidden(False),
    }


def group(first, names=None, rows=TILE_ROWS, seed=SEED):
    """A group of rows at `first`, a family each, and the names."""
    every = families(first)
    names = [name for name, _ in zip(itertools.cycle(names or every), range(rows))]
    return Scores(first, [every[name](random.Random(f"{seed} {r} {name}"), first + r + 1) for r, name in enumerate(names)]), names


def paged(scores, missing, seed=SEED):
    """The same rows in pages of a pool in another order, some of them not mapped. Records nobody may read are +infinity."""
    rng = random.Random(seed)
    pages = -(-(scores.first + len(scores.records)) // SPAN)
    table = rng.sample(range(2 * pages), pages)
    for i in rng.sample(range(pages), missing):
        table[i] = UNMAPPED
    records = []
    for bits in scores.records:
        pool = array("I", [INFINITY]) * (2 * pages * SPAN)
        for i, page in enumerate(table):
            if page != UNMAPPED:
                part = bits[i * SPAN : i * SPAN + SPAN]
                pool[page * SPAN : page * SPAN + len(part)] = part
        records.append(pool)
    return Scores(scores.first, records, table)


def distinct(rng, n):
    """Different scores, no two the same."""
    return array("I", rng.sample(range(0x3F000000, 0x40000000), n))


def keeping(bits, count):
    """The threshold that keeps `count` of different scores."""
    return sorted(map(okey, bits), reverse=True)[count - 1] if count else 0xFFFFFFFF, 0


# ---- the tests -------------------------------------------------------------------------------------------------------


class Order(unittest.TestCase):
    def test_keys_are_in_the_order_of_the_scores(self):
        places = [[INFINITY], [0x7F7FFFFF], [ONE], [1], [0, MINUS_ZERO], [0x80000001], [0xBF800000], [0xFF7FFFFF], [MINUS_INFINITY], [NAN, NEGATIVE_NAN, 0x7F800001, 0xFFFFFFFF]]
        keys = [{okey(b) for b in same} for same in places]
        self.assertTrue(all(len(k) == 1 for k in keys))
        flat = [k for same in keys for k in same]
        self.assertEqual(flat, sorted(set(flat), reverse=True))
        self.assertEqual((flat[4], flat[8], flat[9]), (0x80000000, 0x007FFFFF, 0))

    def test_and_so_are_those_of_any_two(self):
        g = random.Random(SEED)
        v = array("I", g.randbytes(80000))
        for a, b in zip(v[::2], v[1::2]):
            x, y = cs.f32(a), cs.f32(b)
            self.assertEqual((okey(a) > okey(b)) - (okey(a) < okey(b)), ((x > y) - (x < y)) if x == x and y == y else (x == x) - (y == y))


class Eligible(unittest.TestCase):
    def test_a_cold_prompt_has_one_row_less_than_tokens(self):
        for prompt, rows in ((8192, 0), (32768, 0), (65536, 0), (65537, 0), (65568, 0), (65569, 32), (131072, 65535), (262144, 196607)):
            self.assertEqual(cs.eligible_rows(prompt), rows, prompt)

    def test_a_tail_of_31_rows_is_left_out(self):
        self.assertEqual(list(cs.groups(0, 65568 - 1))[-1], (65536, 31))
        self.assertEqual(list(cs.groups(0, 65569 - 1))[-1], (65536, 32))
        self.assertEqual(cs.eligible_rows(65536 + 256 + 32), 256)
        self.assertEqual(cs.eligible_rows(65536 + 256 + 33), 256 + 32)

    def test_a_group_goes_by_its_first_row(self):
        """After a restored prefix the groups do not lie at multiples of 256."""
        self.assertFalse(cs.eligible(65535, 256))
        self.assertTrue(cs.eligible(65536, 32))
        self.assertFalse(cs.eligible(65536, 256, 64))
        # 65,500 is too early, though most of its rows are not; the tail is one of 11.
        self.assertEqual(list(cs.groups(65500, 65536 + 999)), [(65500, 256), (65756, 256), (66012, 256), (66268, 256), (66524, 11)])
        self.assertEqual(cs.eligible_rows(65536 + 1000, start=65500), 3 * 256)


class Arithmetic(unittest.TestCase):
    def test_a_fused_multiply_add_rounds_once(self):
        g = random.Random(SEED)

        def nearest(x):
            """The FP32 next to a fraction, worked out in integers."""
            if x == 0:
                return Fraction(0)
            e = max(-126, math.frexp(float(abs(x)))[1] - 1)
            while abs(x) >= Fraction(2) ** (e + 1):
                e += 1
            while e > -126 and abs(x) < Fraction(2) ** e:
                e -= 1
            step = Fraction(2) ** (e - 23)
            return round(x / step) * step  # ties to even

        for i in range(20000):
            a, b, c = (cs.f32(g.getrandbits(1) << 31 | g.randrange(127 - w, 127 + w) << 23 | g.getrandbits(23)) for w in (12, 12, 40))
            if i % 4 == 0:  # near a tie
                c = cs.nearest(-a * b) if i % 8 else cs.nearest(a * b * 2.0**24)
            exact = Fraction(a) * Fraction(b) + Fraction(c)
            self.assertEqual(Fraction(cs.fma32(a, b, c)), nearest(exact), (a, b, c))

    def test_codes(self):
        self.assertEqual([cs.e4m3(c) for c in (0, 1, 0x38, 0x7E, 0xB8)], [0.0, 2.0**-9, 1.0, 448.0, -1.0])
        self.assertTrue(math.isnan(cs.e4m3(0x7F)) and math.isnan(cs.e4m3(0xFF)))
        self.assertEqual(cs.bf16(0xC040), -3.0)

    def test_a_score_by_hand(self):
        q = [[1.0, 2.0], [1.0, -4.0], [0.0, 1.0], [math.inf, 0.0]]
        self.assertEqual(cs.score(q[:3], [1.0, 9.0, 0.5], [3.0, 1.0], 0.5), cs.bits_of(2.5 + 0.0 + 0.25))
        self.assertEqual(cs.score(q[3:], [1.0], [0.0, 1.0], 1.0), 0)  # inf * 0 is NaN, and the larger of that and 0 is 0
        self.assertEqual(okey(cs.score(q[1:2], [math.inf], [3.0, 1.0], 1.0)), 0)  # 0 times an infinite weight


class SmallScope(unittest.TestCase):
    """All there is of a size where everything can be tried: 2 of 5 or 6 positions, room for 4."""

    def rows(self, n, alphabet):
        return [array("I", bits) for bits in itertools.product(alphabet, repeat=n)]

    def test_no_threshold_makes_a_wrong_row_pass(self):
        good = repaired = 0
        for n, alphabet in ((5, (NAN, MINUS_INFINITY, MINUS_ZERO, 0, ONE)), (6, (NEGATIVE_NAN, MINUS_ZERO, 0, ONE))):
            for bits in self.rows(n, alphabet):
                want = definition(bits, 2)
                keys = sorted({okey(b) for b in bits})
                passes = 0
                for threshold in [(k, 0) for k in keys] + [(0xFFFFFFFF, 0)]:
                    s = Selector(Scores(n - 1, [bits]), 2, 4, thresholds=[threshold])
                    row, = s.run()
                    self.assertEqual(list(s.sel.slice(0, 2)), want, (list(bits), threshold))
                    kept = sum(okey(b) >= threshold[0] for b in bits)
                    self.assertEqual((row.kept, row.why is None), (kept, 2 <= kept <= 4))
                    passes += row.why is None
                    good, repaired = good + (row.why is None), repaired + (row.why is not None)
                    if row.why:
                        beyond = row.unavoidable
                # `unavoidable` is what it says: no score alone would have done as a threshold.
                if passes < len(keys) + 1:
                    self.assertEqual(beyond, passes == 0, list(bits))
        self.assertGreater(good, 8000)
        self.assertGreater(repaired, 8000)

    def test_a_threshold_with_a_position_can_always_be_met(self):
        for bits in self.rows(6, (NAN, MINUS_ZERO, 0, ONE)):
            order = sorted(((okey(b), p) for p, b in enumerate(bits)), reverse=True)
            for kept, threshold in enumerate(order, 1):
                s = Selector(Scores(5, [bits]), 2, 4, thresholds=[threshold])
                row, = s.run()
                self.assertEqual((row.kept, row.why is None), (kept, 2 <= kept <= 4))
                self.assertEqual(list(s.sel.slice(0, 2)), definition(bits, 2))

    def test_every_order_of_three_writers(self):
        """1,680 of them, for a row that has to pass, one short by one and one with one too many. On fresh poisoned
        buffers `range` catches an unwritten slot; on reused scratch buffers from a previous group an early question can
        still get a wrong answer, so `certify` must wait until all writers finish."""
        early_fresh, early_reused = set(), set()

        class Scheduled(Selector):
            def __init__(self, *args, early_log, **kw):
                super().__init__(*args, **kw)
                self.early_log = early_log

            def scan(self, thresholds):
                going = [self.writer(item, thresholds) for item in self.items()]
                for step, w in enumerate(order):
                    next(going[w], None)
                    if step < len(order) - 1 and self.certify(0) is None and sorted(self.highest(*self.entries(0))) != want:
                        self.early_log.add(order)

        prior = array("I", [ONE]) * 600
        for i, p in enumerate((1, 2, 4, 5)):
            prior[p] = above_one(10 + i)
        for kept, why in ((4, None), (1, "short"), (5, "overflow")):
            bits = array("I", [ONE]) * 600
            for i, p in enumerate((3, 300, 590, 7, 310)[:kept]):
                bits[p] = above_one(10 + i)
            want, arrivals = definition(bits, 2), set()
            orders = set(itertools.permutations([0] * 3 + [1] * 3 + [2] * 3)) if kept == 4 else {tuple(random.Random(i).sample([0, 1, 2] * 3, 9)) for i in range(60)}
            for order in orders:
                s = Scheduled(Scores(599, [bits]), 2, 4, thresholds=[(okey(above_one(10)), 0)], early_log=early_fresh)
                row, = s.run()
                self.assertEqual((row.kept, row.why), (kept, why))
                self.assertEqual(list(s.sel.slice(0, 2)), want)
                arrivals.add(tuple(s.entries(0)[1]))
                if kept == 4:
                    reused = Selector.buffers(1, 2, 4)
                    Selector(Scores(599, [prior]), 2, 4, thresholds=[(okey(above_one(10)), 0)], buffers=reused).run()
                    sr = Scheduled(Scores(599, [bits]), 2, 4, thresholds=[(okey(above_one(10)), 0)], buffers=reused, early_log=early_reused)
                    row_r, = sr.run()
                    self.assertEqual((row_r.kept, row_r.why, list(sr.sel.slice(0, 2))), (kept, why, want))
            if kept == 4:
                self.assertEqual(len(orders), 1680)
                self.assertGreater(len(arrivals), 5)
        self.assertEqual(early_fresh, set())
        self.assertGreater(len(early_reused), 100)


class FullSize(unittest.TestCase):
    """2,048 of 65,537 and more positions, room for 8,192, groups as the launcher would send."""

    def right(self, s, **what):
        self.assertEqual(problems(s), [], what)
        return s.result

    def test_both_limits_and_their_neighbours(self):
        counts = [2047, 2048, 8192, 8193, 0, 1, 4096, 8191, 2049, 8200, 16384, 65537]
        g = random.Random(SEED)
        records = [distinct(g, LONG + r + 1) for r in range(TILE_ROWS)]
        wanted = [counts[r % len(counts)] for r in range(TILE_ROWS)]
        s = Selector(Scores(LONG, records), thresholds=[keeping(bits, n) for bits, n in zip(records, wanted)], seed=1)
        rows = self.right(s)
        self.assertEqual([row.kept for row in rows], wanted)
        self.assertEqual([row.why for row in rows], ["short" if n < 2048 else "overflow" if n > 8192 else None for n in wanted])
        self.assertFalse(any(row.unavoidable for row in rows))
        self.assertEqual(s.repaired, [r for r, n in enumerate(wanted) if not 2048 <= n <= 8192])
        # Only they are scored a second time.
        self.assertEqual(s.scores.scored, [(1 + (r in s.repaired)) * (LONG + r + 1) for r in range(TILE_ROWS)])
        # Past what it kept, a row's part of the arena is as it was.
        for r, n in enumerate(wanted):
            n = min(n, CAPACITY)
            self.assertEqual(set(s.arena.slice(2 * (r * CAPACITY + n), 2 * (CAPACITY - n))) - {cs.POISON}, set(), r)

    def test_any_scores_any_pilot(self):
        beyond = {"mostly zero", "one value", "zeros of both signs", "2,047 above a tie", "a tie up to 8,193", "1,500 that are not NaN", "NaN", "infinities"}
        scores, names = group(LONG)
        self.assertEqual(len(set(names)), len(families(LONG)))
        outputs = set()
        for pilot, one_in, tie_aware in ((cs.scattered, 80, False), (cs.strided, 80, False), (cs.scattered, 80, True)):
            s = Selector(scores, pilot=pilot, one_in=one_in, tie_aware=tie_aware, seed=one_in)
            rows = self.right(s, pilot=pilot.__name__, tie_aware=tie_aware)
            outputs.add(s.sel.at.tobytes())
            why = {name: row.why for name, row in zip(names, rows)}
            self.assertEqual({name for name, row in zip(names, rows) if row.unavoidable}, beyond if not tie_aware else set())
            if tie_aware:
                # The position in the threshold leaves only the rows that were made for this pilot to fail on.
                self.assertEqual({name for name in why if why[name]}, {"high only where the pilot looks", "low only where the pilot looks"})
            if pilot is cs.strided:
                self.assertEqual((why["periodic, high where a stride looks"], why["periodic, low where a stride looks"]), ("short", "overflow"))
            else:
                self.assertEqual((why["periodic, high where a stride looks"], why["periodic, low where a stride looks"]), (None, None))
        self.assertEqual(len(outputs), 1, "the result does not depend on the pilot")

    def test_missing_pages(self):
        plain, _ = group(LONG, rows=TILE_ROWS)
        pages = -(-(LONG + TILE_ROWS) // SPAN)
        for missing in (1, pages // 2, pages - 9, pages - 7, pages):
            s = Selector(paged(plain, missing), seed=missing)
            rows = self.right(s, missing=missing)
            if missing >= pages - 7:  # fewer than 2,048 positions are mapped: the rest are ties at -infinity
                self.assertTrue(all(row.unavoidable for row in rows))

    def test_rows_that_are_alike_fail_together(self):
        """The rows of a group share the pilot's positions, so the rate of one row says little of a group's."""
        for name, count in (("high only where the pilot looks", TILE_ROWS), ("four heads", 0)):
            bits = families(LONG)[name](random.Random(SEED), LONG + TILE_ROWS)
            s = Selector(Scores(LONG, [bits] * TILE_ROWS), seed=2)
            self.right(s, name=name)
            self.assertEqual(len(s.repaired), count, name)

    def test_the_same_again_whatever_the_order_of_the_writers(self):
        scores, _ = group(LONG, seed=SEED + 1, rows=8)
        outputs, arrivals = set(), set()
        for seed in range(6):
            s = Selector(scores, seed=seed, live=1 if seed == 0 else 200)
            self.assertEqual(problems(s), [])
            outputs.add(s.sel.at.tobytes())
            arrivals.add(s.entries(1)[1].tobytes())
        self.assertEqual((len(outputs), len(arrivals)), (1, 6))

    def test_what_the_group_before_left_does_no_harm(self):
        """The buffers of one group are the next one's, without a wipe. Rows after the group keep what they had."""
        buffers = Selector.buffers(TILE_ROWS + 1)
        for turn in range(3):
            scores, _ = group(LONG + turn * cs.GROUP, seed=SEED + turn, rows=TILE_ROWS - turn)
            before = buffers[1].slice((TILE_ROWS - turn) * TOPK, (1 + turn) * TOPK)
            s = Selector(scores, seed=turn, buffers=buffers)
            self.assertEqual(problems(s), [], turn)
            self.assertEqual(buffers[1].slice((TILE_ROWS - turn) * TOPK, (1 + turn) * TOPK), before)

    def test_a_call_that_is_not_for_it(self):
        with self.assertRaises(ValueError):
            Selector(Scores(TOPK - 1, [array("I", [ONE]) * TOPK])).run()
        with self.assertRaises(ValueError):
            Selector(Scores(LONG, [array("I", [ONE]) * (LONG + 1)]), most=LONG).run()

    @unittest.skipUnless(os.environ.get("LONG_RUN"), "LONG_RUN=1 has it")
    def test_a_long_context(self):
        first = 262144 - 1 - TILE_ROWS
        scores, _ = group(first)
        for tie_aware in (False, True):
            self.right(Selector(scores, tie_aware=tie_aware, seed=3))
        self.right(Selector(paged(scores, 300), seed=4))

    @unittest.skipUnless(os.environ.get("LONG_RUN"), "LONG_RUN=1 has it")
    def test_a_whole_group(self):
        scores, _ = group(LONG, rows=cs.GROUP)
        s = Selector(scores, seed=5)
        self.right(s)


class Broken(unittest.TestCase):
    """Each class does one thing wrong, and `problems` has to find it. The same call to the model as it is finds none."""

    def caught(self, broken, scores, topk=TOPK, capacity=CAPACITY, **how):
        fine = Selector(scores, topk, capacity, **how)
        self.assertEqual(problems(fine), [], "the model itself")
        s = broken(scores, topk, capacity, **how)
        found = problems(s)
        self.assertTrue(found, broken.__name__)
        return s, found

    def ramp(self, n=LONG + 1, rows=1):
        """Different scores for rows from n positions on."""
        g = random.Random(SEED)
        return Scores(n - 1, [distinct(g, n + r) for r in range(rows)])

    def rising(self, n):
        return array("I", range(ONE, ONE + n))

    def falling(self, n):
        return self.rising(n)[::-1]

    def after_another(self, kept):
        """The buffers of a row that had its `kept` highest at the first positions."""
        buffers = Selector.buffers(1)
        before = Scores(LONG, [self.falling(LONG + 1)])
        self.assertEqual(problems(Selector(before, buffers=buffers, **self.forced(before, kept))), [])
        return buffers

    def forced(self, scores, *counts):
        return {"thresholds": [keeping(bits, n) for bits, n in zip(scores.records, counts)]}

    def test_a_count_that_stops_at_the_capacity(self):
        class Saturates(Selector):
            def reserve(self, r, n):
                at = self.kept[r]
                self.kept[r] = min(at + n, self.capacity)
                return at

        scores = self.ramp()
        s, _ = self.caught(Saturates, scores, **self.forced(scores, 12000))
        self.assertIsNone(s.result[0].why)  # it passed, and was wrong

    def test_limits_that_are_off_by_one(self):
        class Lower(Selector):
            def certify(self, r):
                why = super().certify(r)
                return None if why == "short" and self.kept[r] == self.topk - 1 else why

            def highest(self, keys, places):
                return sorted(places)

        class Upper(Selector):
            def certify(self, r):
                return None if self.kept[r] == self.capacity + 1 else super().certify(r)

        scores = self.ramp()
        self.caught(Lower, scores, **self.forced(scores, 2047))
        # The one that found no room was among the highest only for some orders of the writers. Here all are.
        tied = Scores(8192, [array("I", [ONE]) * 8193])
        self.assertTrue(any(problems(Upper(tied, thresholds=[(okey(ONE), 0)], seed=seed)) for seed in range(12)))
        self.assertEqual(problems(Selector(tied, thresholds=[(okey(ONE), 0)])), [])

    def test_a_store_past_the_capacity(self):
        class Through(Selector):
            def store(self, r, i, key, p):
                self.arena[2 * (r * self.capacity + i)] = key
                self.arena[2 * (r * self.capacity + i) + 1] = p

        # With random rows the neighbour gets a position it has already, and that is a repair too many. With the highest of
        # one row where the other has its lowest it does not, and the neighbour passes and is wrong.
        scores = self.ramp(rows=2)
        s = Through(scores, **self.forced(scores, 9000, 8192))
        self.assertEqual((problems(s), [row.why for row in s.result]), ([], ["overflow", "duplicate"]))
        scores = Scores(LONG, [self.falling(LONG + 1), self.rising(LONG + 2)])
        s, found = self.caught(Through, scores, **self.forced(scores, 9000, 8192))
        self.assertTrue(any(f.startswith("row 1 (certified)") for f in found), found)
        last = self.ramp()
        _, found = self.caught(Through, last, **self.forced(last, 8193))
        self.assertIn("arena: written past an end", found)

    def test_a_question_before_the_writers_are_done(self):
        """All have counted and one has not stored. In its places is what the group before left, which looks as good."""

        class Early(Selector):
            def scan(self, thresholds):
                late = self.scores.visible(0) // SPAN - 1
                going = [self.writer(item, thresholds) for item in self.items()]
                for w in going:
                    next(w)
                for i, w in enumerate(going):
                    if i != late:
                        for _ in w:
                            pass
                self.early = self.certify(0), self.highest(*self.entries(0))
                for _ in going[late]:
                    pass

            def highest(self, keys, places):
                return self.early[1] if hasattr(self, "early") else super().highest(keys, places)

        scores = Scores(LONG, [self.rising(LONG + 1)])
        for broken, right in ((Selector, True), (Early, False)):
            s = broken(scores, buffers=self.after_another(4096), **self.forced(scores, 4096))
            self.assertEqual(problems(s) == [], right)
        self.assertIsNone(s.early[0])

    def test_an_item_done_twice(self):
        class Twice(Selector):
            def items(self):
                return super().items() * 2 if self.scores.visible(0) < 3000 else super().items() + super().items()[:40]

        class TwiceByTheCount(Twice):
            def certify(self, r):
                return None if self.topk <= self.kept[r] <= self.capacity else super().certify(r)

        scores = self.ramp()
        how = self.forced(scores, 2000)
        s = Twice(scores, **how)
        self.assertEqual(problems(s), [])
        self.assertEqual(s.result[0].why, "coverage")
        s, _ = self.caught(TwiceByTheCount, scores, **how)
        self.assertGreaterEqual(s.kept[0], TOPK)

    def test_an_item_left_out(self):
        class Dropped(Selector):
            def items(self):
                return super().items()[:-1]

        class DroppedUnseen(Dropped):
            def certify(self, r):
                self.offered[r] = self.scores.visible(r)
                return super().certify(r)

        class Swapped(Selector):
            """One item twice in the place of another: as many positions as there should be."""

            def items(self):
                every = super().items()
                return every[:1] + every[:1] + every[2:]

        scores = Scores(LONG + 255, [words(range(LONG + 256))])  # the highest are at the end
        how = self.forced(scores, 4096)
        s = Dropped(scores, **how)
        self.assertEqual((problems(s), s.result[0].why), ([], "coverage"))
        s, _ = self.caught(DroppedUnseen, scores, **how)
        self.assertIsNone(s.result[0].why)  # a count in range does not show it
        falling = Scores(LONG + 255, [words(-p for p in range(LONG + 256))])
        s = Swapped(falling, **self.forced(falling, 4096))
        self.assertEqual((problems(s), s.result[0].why), ([], "duplicate"))

    def test_ties(self):
        class LowestWins(Selector):
            def highest(self, keys, places):
                key, need, _ = cs.nth_highest(keys, self.topk)
                return sorted([p for k, p in zip(keys, places) if k > key] + sorted(p for k, p in zip(keys, places) if k == key)[:need])

        class FirstToArriveWins(Selector):
            def highest(self, keys, places):
                key, need, _ = cs.nth_highest(keys, self.topk)
                return sorted([p for k, p in zip(keys, places) if k > key] + [p for k, p in zip(keys, places) if k == key][:need])

        class AsTheyCame(Selector):
            def highest(self, keys, places):
                kept = set(super().highest(keys, places))
                return [p for p in places if p in kept]

        scores, _ = group(LONG, ["a tie up to 8,192"], rows=1)
        for broken in (LowestWins, FirstToArriveWins, AsTheyCame):
            self.caught(broken, scores, thresholds=[(okey(ONE), 0)])

    def test_orders_that_are_nearly_right(self):
        class ByTheBits(Selector):
            def order(self, bits):
                return bits

        class TwoZeros(Selector):
            def order(self, bits):
                return bits ^ 0xFFFFFFFF if bits & 0x80000000 and okey(bits) else okey(bits)

        class NanOnTop(Selector):
            def order(self, bits):
                return okey(bits) or 0xFFFFFFFF

        class NanAsMinusInfinity(Selector):
            def order(self, bits):
                return max(okey(bits), okey(MINUS_INFINITY))

        n = LONG + 1
        g = random.Random(SEED)
        cases = {
            ByTheBits: shuffled(g, [(3000, lambda i: above_one(i)), (3000, lambda i: 0xBF800000 + i), (n - 6000, 1)]),
            TwoZeros: shuffled(g, [(1000, ONE), (3000, 0), (3000, MINUS_ZERO), (n - 7000, 0xBF800000)]),
            NanOnTop: shuffled(g, [(3000, NAN), (3000, lambda i: above_one(i)), (n - 6000, 0)]),
            NanAsMinusInfinity: shuffled(g, [(1000, ONE), (1500, MINUS_INFINITY), (n - 2500, NAN)]),
        }
        for broken, bits in cases.items():
            s = broken(Scores(LONG, [bits]))
            place = sorted(((s.order(b), p) for p, b in enumerate(bits)), reverse=True)[4095]
            s.forced = [place]
            self.assertTrue(problems(s), broken.__name__)
            self.assertIsNone(s.result[0].why, broken.__name__)
            self.assertEqual(problems(Selector(Scores(LONG, [bits]))), [])

    def test_a_count_from_the_group_before(self):
        class NotCleared(Selector):
            def clear(self):
                self.offered[0] = 0

        class NeitherCleared(Selector):
            def clear(self):
                pass

        scores = Scores(LONG, [self.rising(LONG + 1)])
        # A count of its own left as it was passes. With both left it is the positions offered that are too many: the two
        # belong in one word, cleared by one store.
        for broken, right, why in ((Selector, True, None), (NotCleared, False, None), (NeitherCleared, True, "coverage")):
            s = broken(scores, buffers=self.after_another(3000), **self.forced(scores, 2500))
            self.assertEqual((problems(s) == [], s.result[0].why), (right, why), broken.__name__)

    def test_repairs(self):
        class None_(Selector):
            def repair(self, r):
                self.repaired.append(r)
                return False

        class All(Selector):
            def certify(self, r):
                why = super().certify(r)
                if r == self.rows - 1:
                    for x in range(self.rows):
                        self.repair(x)
                    self.repaired.clear()
                    self.repaired.extend(range(self.rows))
                return why

        class Neighbour(Selector):
            def repair(self, r):
                beyond = super().repair(r)
                self.sel[(r + 1) * self.topk] = 0 if self.sel[(r + 1) * self.topk] else 1
                return beyond

        scores = self.ramp(rows=2)
        how = self.forced(scores, 2047, 4096)
        for broken in (None_, All, Neighbour):
            self.caught(broken, scores, **how)
        last = self.ramp()
        _, found = self.caught(Neighbour, last, **self.forced(last, 2047))
        self.assertIn("sel: written past an end", found)

    def test_a_page_that_is_not_there(self):
        class Reads(Scores):
            """Takes what lies in the last page of the pool for it."""

            def bits(self, r, p, n=1):
                if self.table[p // SPAN] == UNMAPPED:
                    return [INFINITY] * n
                return super().bits(r, p, n)

        plain, _ = group(LONG, ["four heads"], rows=1)
        fine = paged(plain, 9)
        self.assertEqual(problems(Selector(fine)), [])
        self.assertTrue(problems(Selector(Reads(fine.first, fine.records, fine.table))))

    def test_a_position_out_of_range(self):
        """A stored position at or past `visible` (for example a causal neighbour's position or a sentinel word)
        is distinct, yet invalid: `certify` must reject it as `range` and repair the row."""
        scores = Scores(LONG, [self.rising(LONG + 1)])
        how = self.forced(scores, 2048)
        for bad_pos in (LONG + 1, 0x7FFFFFFF):

            class CausalLeak(Selector):
                def scan(self, thresholds):
                    super().scan(thresholds)
                    self.arena[0] = okey(INFINITY)
                    self.arena[1] = bad_pos

            class CausalLeakUnchecked(CausalLeak):
                def certify(self, r):
                    why = super().certify(r)
                    return None if why == "range" and len(set(self.entries(r)[1])) == self.kept[r] else why

            s = CausalLeak(scores, **how)
            self.assertEqual((problems(s), s.result[0].why), ([], "range"), bad_pos)
            u, found = self.caught(CausalLeakUnchecked, scores, **how)
            self.assertIsNone(u.result[0].why, (bad_pos, found))


class ThresholdBoundaries(unittest.TestCase):
    """Falsifiers for multi-pass bucket cutoffs (`kSelCand = 4096`), IEEE-754 special/unreachable keys, and score precision."""

    def test_bucket_refinement_boundaries_4096_and_4097(self):
        """`eq == 4096` stays in one 13-bit pass + 8-bit candidate refinement; `eq == 4097` forces Pass 2 (`shift = 6`)
        or Pass 3 (`shift = 0`), and `eq > 4096` at `shift == 0` takes the direct highest-position tie suffix."""
        g = random.Random(SEED + 4096)
        positions = g.sample([*range(65530, 65545), *range(0, 65530), *range(65545, 90000)], CAPACITY)
        # 1) Crowded 13-bit bucket (`k >> 19 == 0x1801`) across eq in (4095, 4096, 4097) with mixed >prefix and ==prefix.
        for eq in (4095, 4096, 4097):
            raw = (
                [(0xC0100000 | i, positions[i]) for i in range(1000)]
                + [(0xC0080000 | (i % 700), positions[1000 + i]) for i in range(eq)]
                + [(0xC0000000 | i, positions[1000 + eq + i]) for i in range(CAPACITY - 1000 - eq)]
            )
            g.shuffle(raw)
            keys, places = [k for k, _ in raw], [p for _, p in raw]
            want = sorted(p for _, p in sorted(raw, key=cs.ranked_key)[:TOPK])
            self.assertEqual(cs.bucket_select(keys, places, TOPK), want, eq)
        # 2) Crowded 26-bit prefix (`k >> 6` identical across 4,097 entries, differing only in bits [5:0] -> Pass 3).
        raw_p3 = (
            [(0xC0100000 | i, positions[i]) for i in range(500)]
            + [(0xC0080040 | (i & 63), positions[500 + i]) for i in range(4097)]
            + [(0xC0000000 | i, positions[4597 + i]) for i in range(CAPACITY - 4597)]
        )
        g.shuffle(raw_p3)
        want_p3 = sorted(p for _, p in sorted(raw_p3, key=cs.ranked_key)[:TOPK])
        self.assertEqual(cs.bucket_select([k for k, _ in raw_p3], [p for _, p in raw_p3], TOPK), want_p3)
        # 3) Single exact 32-bit key with `eq = 6,145 > 4,096` (`shift == 0` direct highest-position tie suffix).
        raw_tie = (
            [(0xC0100000 | i, positions[i]) for i in range(1500)]
            + [(okey(ONE), positions[1500 + i]) for i in range(6145)]
            + [(0x80000001 + i, positions[7645 + i]) for i in range(CAPACITY - 7645)]
        )
        g.shuffle(raw_tie)
        want_tie = sorted(p for _, p in sorted(raw_tie, key=cs.ranked_key)[:TOPK])
        self.assertEqual(cs.bucket_select([k for k, _ in raw_tie], [p for _, p in raw_tie], TOPK), want_tie)

    def test_ieee754_and_unreachable_threshold_boundaries(self):
        """Every IEEE-754 boundary (`NaN` payloads, `UNMAPPED -> -Inf`, `-FLT_MAX`, subnormal/normal seams, `±0.0`,
        `+FLT_MAX`, `+Inf`) and unreachable `okey` hole produces exact selection or fail-closed repair."""
        g = random.Random(SEED + 754)
        parts = [
            (200, INFINITY),
            (200, 0x7F7FFFFF),
            (400, ONE),
            (200, 0x00800000),
            (200, 0x007FFFFF),
            (200, 0x00000001),
            (350, 0),
            (350, MINUS_ZERO),
            (200, 0x80000001),
            (200, 0x807FFFFF),
            (200, 0x80800000),
            (200, 0xFF7FFFFF),
            (400, MINUS_INFINITY),
            (LONG + 1 - 3300, lambda i: (0x7F800001, NAN, NEGATIVE_NAN, 0xFFFFFFFF)[i & 3]),
        ]
        plain = Scores(LONG, [shuffled(g, parts)])
        scores = paged(plain, missing=4, seed=SEED + 755)
        thresholds = (
            0, 1, 0x007FFFFE, okey(MINUS_INFINITY), okey(0xFF7FFFFF), okey(0x80800000), okey(0x807FFFFF),
            okey(0x80000001), 0x7FFFFFFF, okey(0), okey(0x00000001), okey(0x007FFFFF), okey(0x00800000),
            okey(0x7F7FFFFF), okey(INFINITY), 0xFF800001, 0xFFFFFFFF,
        )
        for tau in thresholds:
            s = Selector(scores, thresholds=[(tau, 0)], seed=tau & 0xFF)
            self.assertEqual(problems(s), [], hex(tau))

    def test_precision_and_ftz_falsifiers(self):
        """Sparkles-style BF16 score rounding and FTZ subnormal flushing silently change certified top-k membership."""

        class Bf16RoundedScores(Selector):
            def order(self, bits):
                if (bits & 0x7FFFFFFF) > INFINITY:
                    return 0
                if (bits & 0x7FFFFFFF) == INFINITY:
                    return okey(bits)
                bf = (bits + 0x7FFF + (bits >> 16 & 1)) & 0xFFFF0000
                return okey(bf)

        class SubnormalFlushed(Selector):
            def order(self, bits):
                if (bits & 0x7F800000) == 0:
                    bits &= 0x80000000
                return okey(bits)

        # Position 0 has `1.0 + 2^-23` (rounds to `1.0` in BF16); positions 1..2048 have `1.0`, so `0` + `2..2048` win.
        bf_bits = array("I", [ONE + 1, *([ONE] * TOPK), *([0] * (LONG - TOPK))])
        bf_scores = Scores(LONG, [bf_bits])
        exact = Selector(bf_scores, thresholds=[(okey(ONE), 0)])
        self.assertEqual(problems(exact), [])
        self.assertEqual(list(exact.sel.slice(0, TOPK)), [0, *range(2, TOPK + 1)])
        wrong_bf = Bf16RoundedScores(bf_scores, thresholds=[(okey(ONE), 0)])
        self.assertTrue(problems(wrong_bf))
        self.assertIsNone(wrong_bf.result[0].why)
        self.assertEqual(list(wrong_bf.sel.slice(0, TOPK)), list(range(1, TOPK + 1)))

        # Positions 0..999 have `+2^-149`; positions 1000..3047 (`2,048` positions) have `-0.0`.
        ftz_bits = array("I", [*([1] * 1000), *([MINUS_ZERO] * TOPK), *([0xBF800000] * (LONG + 1 - 1000 - TOPK))])
        ftz_scores = Scores(LONG, [ftz_bits])
        self.assertEqual(problems(Selector(ftz_scores, thresholds=[(okey(0), 0)])), [])
        wrong_ftz = SubnormalFlushed(ftz_scores, thresholds=[(okey(0), 0)])
        self.assertTrue(problems(wrong_ftz))
        self.assertIsNone(wrong_ftz.result[0].why)


class TieOrdering(unittest.TestCase):
    """Falsifiers for tie-breaking priority (`higher position wins`), `±0.0`/`NaN`/`-Inf` ties, and arrival invariance."""

    def test_2049_equal_scores_and_dropped_late_equalities(self):
        """With 2,049 equal scores at `0..2048` and `K = 2,048`, exact winners are `1..2048`. Opposite tie priority or
        scanning `0..2047` first and dropping the 2,049th equality yields `0..2047` while appearing certified."""

        class SparklesLowestTie(Selector):
            def highest(self, keys, places):
                key, need, _ = cs.nth_highest(keys, self.topk)
                ties = sorted(p for k, p in zip(keys, places) if k == key)[:need]
                return sorted([p for k, p in zip(keys, places) if k > key] + ties)

        class DropLateEqualities(Selector):
            """Stops keeping `k == threshold` once `kept == topk`, while still counting `offered` across the row."""

            def items(self):
                end = self.scores.visible(self.rows - 1)
                return [(r, p) for r in range(0, self.rows, cs.WARP_ROWS) for p in range(0, end, SPAN)]

            def scan(self, thresholds):
                for item in self.items():
                    for _ in self.writer(item, thresholds):
                        pass

            def keep(self, key, p, threshold):
                if key > threshold[0]:
                    return True
                return key == threshold[0] and self.kept[0] < self.topk

            def writer(self, item, thresholds):
                r0, p0 = item
                for r in range(r0, min(r0 + cs.WARP_ROWS, self.rows)):
                    n = min(SPAN, self.scores.visible(r) - p0)
                    if n <= 0:
                        continue
                    keys = [self.order(b) for b in self.scores.bits(r, p0, n)]
                    self.offered[r] += n
                    for i, k in enumerate(keys):
                        if self.keep(k, p0 + i, thresholds[r]):
                            at = self.reserve(r, 1)
                            self.store(r, at, k, p0 + i)
                    yield

        bits = array("I", [*([ONE] * (TOPK + 1)), *([0] * (LONG - TOPK))])
        scores = Scores(LONG, [bits])
        how = {"thresholds": [(okey(ONE), 0)]}
        s = Selector(scores, **how)
        self.assertEqual((problems(s), s.result[0].kept, s.result[0].why), ([], TOPK + 1, None))
        self.assertEqual(list(s.sel.slice(0, TOPK)), list(range(1, TOPK + 1)))
        for mutant in (SparklesLowestTie, DropLateEqualities):
            bad = mutant(scores, **how)
            self.assertTrue(problems(bad), mutant.__name__)
            self.assertIsNone(bad.result[0].why, mutant.__name__)
            self.assertEqual(list(bad.sel.slice(0, TOPK)), list(range(0, TOPK)), mutant.__name__)

    def test_signed_zero_nan_payload_and_unmapped_ties(self):
        """`+0.0` and `-0.0` tie equally, mapped `-Inf` and `UNMAPPED` pages tie equally, and all `NaN` payloads tie at 0."""
        g = random.Random(SEED + 2049)
        zeros = array("I", [0] * (LONG + 1))
        zero_places = sorted(g.sample(range(LONG + 1), 3000))
        top_places = sorted(g.sample(list(set(range(LONG + 1)) - set(zero_places)), 1000))
        for p in range(LONG + 1):
            zeros[p] = 0xBF800000
        for p in top_places:
            zeros[p] = ONE
        for i, p in enumerate(zero_places):
            zeros[p] = MINUS_ZERO if i & 1 else 0
        sz = Selector(Scores(LONG, [zeros]), thresholds=[(okey(0), 0)])
        self.assertEqual((problems(sz), sz.result[0].why), ([], None))
        self.assertEqual(list(sz.sel.slice(0, TOPK)), sorted(top_places + zero_places[-(TOPK - 1000) :]))

        # Mapped `-Inf` + 8 unmapped pages (2,048 unmapped positions) + 1,200 finite winners + NaN everywhere else.
        inf_bits = array("I", [NAN] * (LONG + 1))
        for p in g.sample(range(LONG + 1), 1200):
            inf_bits[p] = ONE
        for p in g.sample([i for i in range(LONG + 1) if inf_bits[i] == NAN], 1500):
            inf_bits[p] = MINUS_INFINITY
        unmapped_scores = paged(Scores(LONG, [inf_bits]), missing=8, seed=SEED + 2050)
        su = Selector(unmapped_scores, thresholds=[(okey(MINUS_INFINITY), 0)])
        self.assertEqual((problems(su), su.result[0].why), ([], None))

        # Mixed signaling/quiet NaN payloads in `bucket_select` and `ranked_tile_merge_select`.
        nan_bits = shuffled(g, [(1500, lambda i: above_one(i)), (2500, lambda i: (0x7F800001, NAN, NEGATIVE_NAN, 0xFFFFFFFF)[i & 3])])
        pairs = [(okey(b), p) for p, b in enumerate(nan_bits)]
        g.shuffle(pairs)
        want_nan = definition(nan_bits, TOPK)
        self.assertEqual(cs.bucket_select([k for k, _ in pairs], [p for _, p in pairs], TOPK), want_nan)
        tiles = [pairs[i : i + 512] for i in range(0, len(pairs), 512)]
        self.assertEqual(cs.ranked_tile_merge_select(tiles, TOPK), want_nan)

    def test_writer_schedule_invariance_vs_unsorted_arena_mutant(self):
        """Out-of-order streaming arrival never changes `bucket_select` or `ranked_tile_merge_select`, whereas applying
        `k_dsa_select_step`'s candidate suffix without position ordering corrupts both tie choice and merge order."""
        g = random.Random(SEED + 2051)
        pos = g.sample(range(131072), 5000)
        base = (
            [(0xC0100000 | i, pos[i]) for i in range(900)]
            + [(0xC0080000 | (i % 400), pos[900 + i]) for i in range(1800)]
            + [(okey(ONE), pos[2700 + i]) for i in range(1500)]
            + [(0x80000001 + i, pos[4200 + i]) for i in range(800)]
        )
        want = sorted(p for _, p in sorted(base, key=cs.ranked_key)[:TOPK])
        for seed in range(12):
            perm = list(base)
            random.Random(seed).shuffle(perm)
            keys, places = [k for k, _ in perm], [p for _, p in perm]
            self.assertEqual(cs.bucket_select(keys, places, TOPK), want, seed)
            self.assertEqual(cs.ranked_tile_merge_select([perm[i : i + 600] for i in range(0, len(perm), 600)], TOPK), want, seed)

        # Mutant: skip `radix_by_position` and feed arrival-ordered `(gt, second)` straight into `sel_below_merge`.
        perm = list(base)
        g.shuffle(perm)
        key_cut, need, eq = cs.nth_highest([k for k, _ in perm], TOPK)
        skip = eq - need
        gt_bad, second_bad, eb = [], [], 0
        for k, p in perm:
            if k > key_cut:
                gt_bad.append(p)
            elif k == key_cut:
                if eb >= skip:
                    second_bad.append(p)
                eb += 1
        self.assertNotEqual(cs.sel_below_merge(gt_bad, second_bad), want)


class MergePath(unittest.TestCase):
    """Falsifiers for Merge-Path diagonal cuts, empty tails, sentinel padding, position `65535`/`65536`, and masked rows."""

    @staticmethod
    def serial_merge(a, b, key=None):
        """Reference sequential stable merge (`a` precedes `b` on equal keys)."""
        out = []
        i = j = 0
        while i < len(a) and j < len(b):
            ai = a[i] if key is None else key(a[i])
            bj = b[j] if key is None else key(b[j])
            if ai <= bj:
                out.append(a[i])
                i += 1
            else:
                out.append(b[j])
                j += 1
        out.extend(a[i:])
        out.extend(b[j:])
        return out

    def check_all_cuts(self, a, b, *, key=None, name=""):
        want = self.serial_merge(a, b, key=key)
        total = len(want)
        prev = (0, 0)
        for d in range(total + 1):
            a_idx, b_idx = cs.merge_path_cut(a, b, d, key=key)
            self.assertEqual(a_idx + b_idx, d, (name, d))
            self.assertTrue(prev[0] <= a_idx <= len(a) and prev[1] <= b_idx <= len(b), (name, d, prev, (a_idx, b_idx)))
            self.assertEqual(self.serial_merge(a[:a_idx], b[:b_idx], key=key), want[:d], (name, d))
            prev = (a_idx, b_idx)
        for parts in (1, 2, 3, 7, 16, 32, 64):
            self.assertEqual(cs.merge_path_lists(a, b, parts=parts, key=key), want, (name, parts))

    def test_every_diagonal_cut_across_topologies(self):
        """Identical (duplicate keys crossing cuts), disjoint, alternating, skewed, empty-tail, and `65535` cases."""
        # Identical keys with tagged payloads prove single ownership (`a` strictly before `b`) across every cut.
        a_dup = [(10, "a", i) for i in range(33)]
        b_dup = [(10, "b", j) for j in range(39)]
        self.check_all_cuts(a_dup, b_dup, key=lambda x: x[0], name="identical_keys")
        # Mixed multi-run duplicates crossing cuts.
        a_runs = [(v, "a", i) for v in (1, 4, 4, 7, 9, 9) for i in range(5)]
        b_runs = [(v, "b", j) for v in (0, 4, 6, 7, 7, 9) for j in range(6)]
        self.check_all_cuts(a_runs, b_runs, key=lambda x: x[0], name="duplicate_runs")
        # Disjoint, alternating, skewed, empty tails, and `65535` / `65536` / `262144` / `1048575` edges.
        cases = {
            "empty_both": ([], []),
            "empty_left": ([], [0, 65535, 65536]),
            "empty_right": ([0, 65535, 65536], []),
            "disjoint_a_first": (list(range(0, 64)), list(range(65530, 65594))),
            "disjoint_b_first": (list(range(65530, 65594)), list(range(0, 64))),
            "alternating": (list(range(0, 160, 2)), list(range(1, 160, 2))),
            "skewed_1_127": ([65535], [p for p in range(65470, 65598) if p != 65535]),
            "skewed_127_1": ([p for p in range(65470, 65598) if p != 65535], [65535]),
            "seam_65535": ([0, 255, 65534, 65535, 262143, 1048575], [1, 256, 65536, 65537, 262144, 1048576]),
            "seam_65535_swapped": ([1, 256, 65536, 65537, 262144, 1048576], [0, 255, 65534, 65535, 262143, 1048575]),
        }
        for name, (a, b) in cases.items():
            self.check_all_cuts(a, b, name=name)
            if set(a).isdisjoint(b):
                self.assertEqual(cs.sel_below_merge(a, b), self.serial_merge(a, b), name)
        # Full `TOPK = 2,048` extreme skews `(0, 2048)`, `(1, 2047)`, `(1024, 1024)`, `(2047, 1)`, `(2048, 0)`.
        for ngt in (0, 1, 1024, 2047, 2048):
            need = TOPK - ngt
            a = [2 * i + (65500 if i >= ngt // 2 else 0) for i in range(ngt)]
            b = [2 * j + 1 + (65500 if j >= need // 2 else 0) for j in range(need)]
            want = sorted(a + b)
            self.assertEqual(cs.merge_path_lists(a, b, parts=16), want, ngt)
            self.assertEqual(cs.sel_below_merge(a, b), want, ngt)

    def test_masked_rows_and_ranked_tile_merge_path(self):
        """Masked/short/over-capacity rows match `reference/k11.rs` + `k11_dsa.cu`, and tiled ranked Merge-Path matches
        `definition` across all score families and the `65,535`/`65,536` seam."""
        g = random.Random(SEED + 65535)
        # Short row (`visible <= topk`) and over-stride/over-capacity row (`-1` fill).
        short_bits = distinct(g, 100)
        self.assertEqual(cs.masked_row_select(short_bits), list(range(100)) + [-1] * (TOPK - 100))
        self.assertEqual(cs.masked_row_select(distinct(g, 3000), stride=2500), [-1] * TOPK)
        self.assertEqual(cs.masked_row_select(distinct(g, 3000), capacity_tokens=2999), [-1] * TOPK)

        # Long row spanning `65,535` and `65,536` with an attention mask (`reference/k11.rs:139-158`).
        long_bits = shuffled(g, [(1800, lambda i: above_one(10 + i)), (1200, ONE), (65600 - 3000, 0)])
        long_bits[65535] = long_bits[65536] = INFINITY
        allowed = {p for p in range(len(long_bits)) if p % 3 != 1 or p in (65535, 65536)}
        vis_sorted = sorted(allowed)
        want_masked = [vis_sorted[i] for i in definition(array("I", (long_bits[p] for p in vis_sorted)), TOPK)]
        got_masked = cs.masked_row_select(long_bits, attend=allowed.__contains__, merge_parts=16)
        self.assertEqual(got_masked, want_masked)
        self.assertTrue(65535 in got_masked and 65536 in got_masked)

        # Mask leaving <= `TOPK` visible positions emits rising visible positions padded with `-1`.
        sparse_allowed = sorted({0, 7, 255, 256, 65535, 65536, *g.sample(range(65600), 400)})
        self.assertEqual(
            cs.masked_row_select(long_bits, attend=set(sparse_allowed).__contains__),
            sparse_allowed + [-1] * (TOPK - len(sparse_allowed)),
        )

        # Ranked tile Merge-Path across all 27 score families at `LONG = 65,536` (`visible >= 65,537`, crosses `65,535`).
        scores, names = group(LONG)
        for r, name in enumerate(names):
            row_bits = seen(scores, r)
            want = definition(row_bits, TOPK)
            tiles = [[(okey(row_bits[p]), p) for p in range(t0, min(len(row_bits), t0 + 1024))] for t0 in range(0, len(row_bits), 1024)]
            self.assertEqual(cs.ranked_tile_merge_select(tiles, TOPK, parts=16), want, name)

    def test_merge_path_falsifiers_caught(self):
        """Concrete witnesses for all seven Merge-Path / two-list failure modes."""
        # 1) Unmerged two-list concatenation (`gt_ascending + eq_ascending`, upstream v10.5 order): same set, wrong K12 order.
        gt, eq_kept = [10, 65536], [5, 65535]
        want_pos = [5, 10, 65535, 65536]
        self.assertEqual(cs.merge_path_lists(gt, eq_kept, parts=4), want_pos)
        self.assertEqual(set(gt + eq_kept), set(want_pos))
        self.assertNotEqual(gt + eq_kept, want_pos)

        # 2) Mismatched tie-break between diagonal cut (`ai < bj`) and intra-slice merge (`ai <= bj`) duplicates/drops at cuts.
        a_dup, b_dup = [(5, "a0"), (5, "a1")], [(5, "b0"), (5, "b1")]

        def broken_cut_merge(a, b, parts):
            total = len(a) + len(b)
            step = -(-total // parts)
            diags = [min(total, w * step) for w in range(parts + 1)]
            cuts = []
            for d in diags:
                lo, hi = max(0, d - len(b)), min(d, len(a))
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if a[mid][0] < b[d - 1 - mid][0]:  # strict `<` disagrees with `<=` below
                        lo = mid + 1
                    else:
                        hi = mid
                cuts.append((lo, d - lo))
            out = []
            for w in range(parts):
                (a0, b0), (a1, b1) = cuts[w], cuts[w + 1]
                out.extend(self.serial_merge(a[a0:a1], b[b0:b1], key=lambda x: x[0]))
            return out

        self.assertEqual(cs.merge_path_lists(a_dup, b_dup, parts=2, key=lambda x: x[0]), [*a_dup, *b_dup])
        self.assertNotEqual(broken_cut_merge(a_dup, b_dup, parts=2), [*a_dup, *b_dup])

        # 3) Score-only ranked Merge-Path cut (`-okey` without `-pos`) drops higher-position tie `1024` for `0`.
        tile0 = [(okey(ONE), p) for p in range(1023, -1, -1)]
        tile1 = [(okey(ONE), p) for p in range(2048, 1023, -1)]
        exact_top = sorted(p for _, p in cs.merge_path_lists(tile0, tile1, parts=8, limit=TOPK, key=cs.ranked_key))
        key_only_top = sorted(p for _, p in cs.merge_path_lists(tile0, tile1, parts=8, limit=TOPK, key=lambda e: -e[0]))
        self.assertEqual(exact_top, list(range(1, TOPK + 1)))
        self.assertEqual(key_only_top, [*range(0, 1024), *range(1025, TOPK + 1)])

        # 4) `uint16_t` truncation (`p & 0xFFFF`) or `0xFFFF` (`65535`) empty-slot sentinel corrupts `65535` / `65536`.
        self.assertEqual(cs.merge_path_lists([65535], [65536], parts=2), [65535, 65536])
        self.assertEqual(sorted(p & 0xFFFF for p in (65535, 65536)), [0, 65535])  # `65536` wraps before `65535`
        self.assertEqual([p for p in cs.merge_path_lists([65535], [65536], parts=2) if p != 0xFFFF], [65536])  # drops `65535`

        # 5) Signed `-1` sentinel padding in fixed-width `int32` tiles either pulls `-1` into `sel` or breaks cut monotonicity.
        padded_b = [20, 40, -1, -1]
        self.assertEqual(cs.merge_path_lists([10, 30], padded_b[:2], parts=2), [10, 20, 30, 40])
        self.assertEqual(cs.merge_path_lists([10, 30], [-1, -1, 20, 40], parts=2)[:4], [-1, -1, 10, 20])
        self.assertEqual(cs.merge_path_lists([10, 30], [20, -1, -1, -1], parts=2)[:4], [20, -1, -1, -1])
        with self.assertRaises(AssertionError):
            cs.merge_path_lists([10, 30], padded_b, parts=3)

        # 6) `0xFFFFFFFF` key padding in descending `(okey, pos)` ranked merge outranks `+Inf` (`0xFF800000`).
        real_inf = [(okey(INFINITY), 7)]
        bad_pad = [(0xFFFFFFFF, 0)]
        self.assertEqual(cs.merge_path_lists(real_inf, [], parts=2, limit=1, key=cs.ranked_key), real_inf)
        self.assertEqual(cs.merge_path_lists(real_inf, bad_pad, parts=2, limit=1, key=cs.ranked_key), bad_pad)

        # 7) Non-strict `sel_below` (`<=`) or duplicate cross-list entry (`k >= prefix` bug) leaves `-1` hole in `sel`.
        self.assertEqual(cs.sel_below_merge([10, 30], [20, 40]), [10, 20, 30, 40])
        self.assertIn(-1, cs.sel_below_merge([10, 20], [20, 40]))
        non_strict = [-1] * 4
        for i, x in enumerate([10, 20]):
            non_strict[i + sum(v <= x for v in [20, 40])] = x
        for j, x in enumerate([20, 40]):
            non_strict[j + sum(v <= x for v in [10, 20])] = x
        self.assertIn(-1, non_strict)


ADAPTER = r"""
#include "k11_emu.cpp"
extern "C" {
const char* emu_last_error(const SpkRt* rt);
/* One of the selections over given scores, for rows from position `first` on. */
void lab_select(int step, const float* scores, uint32_t stride, uint32_t rows, uint64_t first, uint32_t topk, int32_t* sel) {
  emu::shared_region(keysm, sizeof keysm);
  SpkSlotView slot = {};
  slot.capacity_tokens = stride;
  DsaP p = {};
  p.scores = (float*)scores;
  p.sel = sel;
  p.slot = &slot;
  p.slot_stride = sizeof slot;
  p.start_position = first;
  p.per = kOneEntry;
  p.rows = p.group = rows;
  p.stride = stride;
  p.topk = topk;
  if (step) emu::launch(nullptr, k_dsa_select_step, rows, kSelWarps * 32u, sel_step_smem(topk), p);
  else emu::launch(nullptr, k_dsa_select, rows, kSelWarps * 32u, 0, p);
}
/* The top-k of a prefill pass through the launcher: its scores and its selection. */
int lab_prefill(const uint16_t* q, const float* hw, const uint8_t* keys, const uint32_t* table, uint64_t capacity, uint64_t first, uint32_t rows, uint32_t topk, float* scores, int32_t* sel) {
  emu::shared_region(keysm, sizeof keysm);
  SpkSlotView slot = {};
  slot.capacity_tokens = capacity;
  slot.kv_layers = 1;
  slot.index_keys[0] = (void*)keys;
  slot.page_table = table;
  SpkDsaIndexArgs a = {};
  a.q_idx = q;
  a.head_w = (void*)hw;
  a.sel = sel;
  a.slot = &slot;
  a.start_position = first;
  a.ops = SPK_DSA_TOPK;
  a.rows = rows;
  a.topk = topk;
  a.row_sel = SPK_ROWS_ALL;
  a.q_heads = 16;
  a.head_dim = 128;
  a.idx_heads = kTileHeads;
  a.idx_dim = kTileDim;
  a.scores = scores;
  a.scores_stride = (uint32_t)capacity;
  a.scores_rows = rows;
  static SpkRt* rt = emu::runtime(6);
  const SpkStatus st = spk_k_dsa_index(rt, &a);
  if (st != SPK_OK) fprintf(stderr, "%s\n", emu_last_error(rt));
  return (int)st;
}
}
"""


@unittest.skipUnless(shutil.which("g++"), "no g++")
class Source(unittest.TestCase):
    """The model against the kernels' own text."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        emulation = CRATE / "prototypes" / "hosttest" / "emu"
        source, library = Path(cls.dir.name, "adapter.cpp"), Path(cls.dir.name, "adapter.so")
        source.write_text(ADAPTER)
        flags = ["-std=c++17", "-O2", "-shared", "-fPIC", "-w", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off"]  # as its build.rs has them
        includes = [f"-I{d}" for d in (emulation, emulation / "include", CRATE / "kernels", CRATE / "shim", CRATE / "include")]
        made = subprocess.run(["g++", *flags, *includes, "-o", library, source, emulation / "cuda_emu.cpp"], capture_output=True, text=True)
        if made.returncode:
            raise AssertionError(f"g++ on k11_dsa.cu:\n{made.stderr[:4000]}")
        cls.lib = ctypes.CDLL(str(library))
        cls.lib.lab_select.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_void_p]
        cls.lib.lab_prefill.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint64] * 2 + [ctypes.c_uint32] * 2 + [ctypes.c_void_p] * 2

    def kernel(self, step, scores, stride):
        """The selections of a kernel from the bits `scores` stands for."""
        rows = len(scores.records)
        flat = array("I")
        for r in range(rows):
            flat.extend(seen(scores, r))
            flat.extend([NAN] * (stride - scores.first - r - 1))
        sel = array("i", [-7]) * (rows * TOPK)
        self.lib.lab_select(step, flat.buffer_info()[0], stride, rows, scores.first, TOPK, sel.buffer_info()[0])
        return sel

    def test_the_selections_of_today_give_the_same(self):
        """k_dsa_select_step is what branch 369 gives a long prefill, k_dsa_select what main does."""
        plain, _ = group(LONG)
        for scores in (plain, paged(plain, 130)):
            s = Selector(scores)
            self.assertEqual(problems(s), [])
            for step in (1, 0):
                self.assertEqual(self.kernel(step, scores, LONG + 256).tobytes(), s.sel.slice(0, TILE_ROWS * TOPK).tobytes(), step)

    def test_from_keys_and_queries_on(self):
        """The scores k_dsa_scan_rows gives, with a pool's pages in any order and some missing, are those of `score`;
        and what the launcher selects from them is what the model does."""
        g = random.Random(SEED)
        first, rows, pages = 2500, 32, 10
        capacity = pages * SPAN
        q = array("H", (cs.bits_of(g.gauss(0, 1)) >> 16 for _ in range(rows * 4 * 128)))
        hw = array("f", (g.gauss(0.3, 0.2) for _ in range(rows * 4)))
        hw[4 * 3], hw[4 * 5 + 1], hw[4 * 7 + 2] = math.inf, -math.inf, math.nan
        pool = bytearray(g.randbytes(2 * capacity * 132))
        for at in range(0, len(pool), 132):
            for i in range(128):
                if pool[at + i] & 127 == 127 and g.random() < 0.99:
                    pool[at + i] ^= 64
            pool[at + 128 : at + 132] = array("f", [g.random() * 0.02]).tobytes()
        table = array("I", g.sample(range(2 * pages), pages))
        table[2] = table[6] = UNMAPPED
        keys = (ctypes.c_uint8 * len(pool)).from_buffer(pool)
        scores, sel = array("I", [cs.POISON]) * (rows * capacity), array("i", [-7]) * (rows * TOPK)
        at = lambda a: a.buffer_info()[0]  # noqa: E731
        self.assertEqual(self.lib.lab_prefill(at(q), at(hw), ctypes.addressof(keys), at(table), capacity, first, rows, TOPK, at(scores), at(sel)), 0)
        kinds = set()
        for r in list(range(rows)) * 12:
            p = g.randrange(first + r + 1)
            got = scores[r * capacity + p]
            page = table[p // SPAN]
            want = MINUS_INFINITY
            if page != UNMAPPED:
                record = pool[(page * SPAN + p % SPAN) * 132 :][:132]
                query = [[cs.bf16(v) for v in q[(r * 4 + h) * 128 :][:128]] for h in range(4)]
                want = cs.score(query, hw[r * 4 :][:4], [cs.e4m3(c) for c in record[:128]], array("f", bytes(record[128:]))[0])
            same = got == want or okey(got) == okey(want) == 0
            self.assertTrue(same, f"row {r}, position {p}: {got:08x}, not {want:08x}")
            kinds.add("nan" if okey(got) == 0 else "inf" if got & 0x7FFFFFFF == INFINITY else "number")
        self.assertEqual(kinds, {"nan", "inf", "number"})
        model = Scores(first, [scores[r * capacity :][:capacity] for r in range(rows)])
        s = Selector(model)
        self.assertEqual(problems(s), [])
        self.assertEqual(sel.tobytes(), s.sel.slice(0, rows * TOPK).tobytes())

    def test_long_prefill_launcher_at_65536(self):
        """At `start_position = 65,536` (`eligible(65536, 32) == True`, the boundary where 369 and B1 activate),
        `spk_k_dsa_index` through `k_dsa_scan_rows` over shuffled and unmapped pages matches `score` and `Selector`."""
        g = random.Random(SEED + 65536)
        first, rows = LONG, TILE_ROWS
        pages = -(-(first + rows) // SPAN)  # 257 pages (65,792 positions)
        capacity = pages * SPAN
        mapped_spans = [0, 1, 2, 7, 64, 127, 128, 192, 253, 254, 255, 256]
        pool_pages = 24
        q = array("H", (cs.bits_of(g.gauss(0, 1)) >> 16 for _ in range(rows * 4 * 128)))
        hw = array("f", (g.gauss(0.3, 0.2) for _ in range(rows * 4)))
        hw[4 * 2], hw[4 * 9 + 1], hw[4 * 17 + 3] = math.inf, -math.inf, math.nan
        pool = bytearray(g.randbytes(pool_pages * SPAN * 132))
        for at in range(0, len(pool), 132):
            for i in range(128):
                if pool[at + i] & 127 == 127 and g.random() < 0.99:
                    pool[at + i] ^= 64
            pool[at + 128 : at + 132] = array("f", [g.random() * 0.02]).tobytes()
        table = array("I", [UNMAPPED]) * pages
        for span, phys in zip(mapped_spans, g.sample(range(pool_pages), len(mapped_spans))):
            table[span] = phys
        keys = (ctypes.c_uint8 * len(pool)).from_buffer(pool)
        scores, sel = array("I", [cs.POISON]) * (rows * capacity), array("i", [-7]) * (rows * TOPK)
        at = lambda a: a.buffer_info()[0]  # noqa: E731
        self.assertEqual(self.lib.lab_prefill(at(q), at(hw), ctypes.addressof(keys), at(table), capacity, first, rows, TOPK, at(scores), at(sel)), 0)
        sample_positions = [0, 255, 256, 768, 32768, 65279, 65280, 65535, 65536]
        for r in range(rows):
            vis = first + r + 1
            for p in (*sample_positions, vis - 1):
                got = scores[r * capacity + p]
                page = table[p // SPAN]
                want = MINUS_INFINITY
                if page != UNMAPPED:
                    record = pool[(page * SPAN + p % SPAN) * 132 :][:132]
                    query = [[cs.bf16(v) for v in q[(r * 4 + h) * 128 :][:128]] for h in range(4)]
                    want = cs.score(query, hw[r * 4 :][:4], [cs.e4m3(c) for c in record[:128]], array("f", bytes(record[128:]))[0])
                self.assertTrue(got == want or okey(got) == okey(want) == 0, f"row {r}, pos {p}: {got:08x} != {want:08x}")
            self.assertEqual(scores[r * capacity + vis], cs.POISON, r)
        model = Scores(first, [scores[r * capacity :][:capacity] for r in range(rows)])
        s = Selector(model)
        self.assertEqual(problems(s), [])
        self.assertEqual(sel.tobytes(), s.sel.slice(0, rows * TOPK).tobytes())


if __name__ == "__main__":
    unittest.main()
