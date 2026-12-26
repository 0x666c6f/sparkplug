#!/usr/bin/env python3
"""Tests of scan_order.py: that each change to the scan of a long prefill keeps every bit, and that a wrong one is caught.

`Source` compiles k11_dsa.cu for the CPU twice with g++, as it is and with the order of `by_keys`, and compares every
word both leave in the scores. `Filter` tries all 2^32 scores. Without g++ these are skipped. LONG_RUN=1 adds rows of a
million positions and all scores for each of `THRESHOLDS`, half a minute more.
"""
import ctypes
import itertools
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from array import array
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import certified_select as cs  # noqa: E402
import scan_order as so  # noqa: E402
import test_certified_select as known  # noqa: E402  its full sort, its scores and its pages
from certified_select import CAPACITY, LONG, MINUS_INFINITY, SPAN, TILE_ROWS, TOPK, UNMAPPED, Scores, okey  # noqa: E402
from scan_order import Launch, Streaming, by_groups, by_keys, by_tiles, filter_for  # noqa: E402

CRATE = known.CRATE
SEED = 0xB2
EDGES = (65536, 262144, 1048576)  # where a position gets another upper half
ORDERS = {"by groups": by_groups, "by keys": by_keys, **{f"{t} spans at a time": by_tiles(t) for t in (1, 2, 16, 32, 256)}}
compiler = unittest.skipUnless(shutil.which("g++"), "g++ is not installed")


def scored(launch, order):
    """How often each row got each position, as {row: {span: times}}. A row scores all it sees of an item."""
    rows = [Counter() for _ in range(launch.rows)]
    for b in range(launch.grid):
        for g, span in so.work(launch, order, b):
            for r in range(g * TILE_ROWS, min((g + 1) * TILE_ROWS, launch.rows)):
                if span * SPAN < launch.cells(r):
                    rows[r][span] += 1
    return rows


def once(launch, order):
    """Each row that scores got each position it sees once, and the others nothing."""
    return all(seen == Counter(range(-(-launch.cells(r) // SPAN))) for r, seen in enumerate(scored(launch, order)))


class Order(unittest.TestCase):
    def test_every_item_once(self):
        """For any number of blocks, row groups and spans, also if one does not divide the other."""
        for grid, groups, spans in itertools.product((1, 5, 6, 8, 14, 24, 47, 48, 96), range(1, 9), (1, 2, 7, 33, 257)):
            launch = Launch(spans * SPAN - groups * TILE_ROWS, groups * TILE_ROWS, grid) if spans * SPAN >= groups * TILE_ROWS else Launch(0, spans * SPAN, grid)
            want = Counter(itertools.product(range(launch.groups), range(launch.spans)))
            for name, order in ORDERS.items():
                self.assertEqual(Counter(i for b in range(grid) for i in order(launch, b)), want, (launch, name))

    def test_every_position_a_row_sees_once(self):
        for launch in (
            Launch(65536, 256), Launch(65536, 32), Launch(65537, 255), Launch(65500, 69), Launch(262144 - 100, 256), Launch(1048576 - 256, 256), Launch(1048576 - 7, 40),
            Launch(65536, 160), Launch(65536, 224), Launch(65536, 225, 14),
            Launch(2048 - 100, 256), Launch(2047, 33), Launch(0, 256), Launch(3000, 256, most=3100), Launch(3000, 64, most=3000), Launch(3000, 64, most=2999),
        ):
            for name, order in ORDERS.items():
                self.assertTrue(once(launch, order), (launch, name))
        # Rows up to topk, and past what the slot holds, score nothing.
        self.assertEqual([bool(s) for s in scored(Launch(2047 - 40, 64), by_keys)], [False] * 41 + [True] * 23)
        self.assertEqual([bool(s) for s in scored(Launch(3000, 64, most=3010), by_keys)], [True] * 10 + [False] * 54)

    def test_wrong_orders(self):
        def remainder(launch, block):  # by keys, but a block's group is fixed where the groups do not divide the grid
            for span in range(block // launch.groups, launch.spans, launch.grid // launch.groups):
                yield block % launch.groups, span

        def swapped(launch, block):
            for item in range(block, launch.groups * launch.spans, launch.grid):
                yield item % launch.groups, item % launch.spans

        def whole_tiles(launch, block):
            for g, span in by_tiles(16)(launch, block):
                if span < launch.spans // 16 * 16:
                    yield g, span

        def past(launch, block):
            for item in range(block, launch.groups * launch.spans, launch.grid + 1):
                yield item % launch.groups, item // launch.groups

        self.assertTrue(once(Launch(65536, 256), remainder))
        self.assertFalse(once(Launch(65536, 224), remainder))
        # 8 groups by 256 spans for `swapped`: by 257 its pairs are each there once, for want of a common factor.
        for wrong, base in ((swapped, 65280), (whole_tiles, 65536), (past, 65536)):
            self.assertFalse(once(Launch(base, 256), wrong), wrong.__name__)

    def test_what_a_block_stages(self):
        """48 blocks: 1, 2, 3, 4, 6 or 8 groups divide them. For 5 and 7, which only a prompt's last rows can be, the order is today's."""
        for groups in range(1, 9):
            launch = Launch(262144, groups * TILE_ROWS)
            now, then = so.stagings(launch, by_groups), so.stagings(launch, by_keys)
            self.assertEqual((now, then), (48 * groups, 48 if 48 % groups == 0 else now), groups)
            self.assertEqual(so.longest(launch, by_keys), so.longest(launch, by_groups))
            naive = so.stagings(launch, by_tiles(1))
            self.assertEqual(naive > now, 48 % groups != 0, groups)

    def test_longer_runs_leave_blocks_idle(self):
        launch = Launch(65536, 256)
        self.assertEqual([so.longest(launch, by_tiles(t)) for t in (1, 4, 16, 32)], [43, 44, 48, 64])
        self.assertEqual(so.longest(launch, by_groups), 43)

    def test_keys_from_memory(self):
        """An ideal cache has them for the seven later groups in today's order too, up to some 96,000 positions."""
        for base, times in ((32768, 1), (65536, 1), (131072, 8), (262144, 8)):
            launch = Launch(base, 256)
            all_keys = launch.spans * so.KEYS
            self.assertAlmostEqual(so.key_bytes(launch, by_groups) / all_keys, times, delta=0.02 * times, msg=base)
            self.assertEqual(so.key_bytes(launch, by_keys), all_keys, base)
        # Blocks that are up to ten items apart still find them; the cache has to hold what lies between.
        g = random.Random(SEED)
        late = [g.randrange(11) for _ in range(48)]
        self.assertEqual(so.key_bytes(launch, by_keys, late=late.__getitem__), all_keys)
        self.assertGreater(so.key_bytes(launch, by_keys, cache=2 << 20, late=late.__getitem__), 2 * all_keys)


class Offset(unittest.TestCase):
    def test_there_and_back(self):
        for edge in EDGES:
            for p in range(edge - 600, edge + 600):
                self.assertEqual(so.from_lane(so.by_lane(p), p % 32), p)
                for tile in (1, 16, 256):
                    base = p // (tile * SPAN) * tile * SPAN
                    code = so.near(p, base)
                    self.assertTrue(0 <= code < 1 << 16)
                    self.assertEqual(base + code, p)

    def test_the_last_that_fits(self):
        self.assertEqual(so.near(65535, 0), 65535)
        self.assertEqual(so.near(1048576 + 65535, 1048576), 65535)
        self.assertEqual(so.from_lane(so.by_lane(2097151), 31), 2097151)
        for f, at in ((so.near, (65536, 0)), (so.near, (1048576 + 65536, 1048576)), (so.near, (255, 256)), (so.by_lane, (2097152,))):
            with self.assertRaises(OverflowError):
                f(*at)

    def test_the_certificate_does_not_see_a_wrapped_offset(self):
        """A run of 257 spans, cut to 16 bits: position 65,536 + x is taken for x. If x is not kept itself, all is distinct
        and in range, and the row passes with a wrong position. The limit has to hold by construction."""

        class Wrapped(Streaming):
            def pack(self, p, base):
                return p - base & 0xFFFF

        bits = array("I", [known.ONE]) * (65536 + 200)
        for p in range(4000, 6200):
            bits[p] = known.above_one(1 + p)
        bits[65536 + 100] = known.INFINITY
        threshold = [(okey(known.above_one(1)), 0)]
        good, bad = (kind(Scores(len(bits) - 1, [bits]), thresholds=threshold, tile=257 if kind is Wrapped else 256) for kind in (Streaming, Wrapped))
        self.assertEqual(known.problems(good), [])
        self.assertIn("(certified)", " ".join(known.problems(bad)))
        with self.assertRaises(OverflowError):
            Streaming(Scores(len(bits) - 1, [bits]), thresholds=threshold, tile=257).run()


SPECIAL = {
    "NaN": known.NAN, "-NaN": known.NEGATIVE_NAN, "signalling NaN": 0x7F800001, "NaN of all ones": 0xFFFFFFFF, "+inf": known.INFINITY, "-inf": MINUS_INFINITY,
    "largest": 0x7F7FFFFF, "-largest": 0xFF7FFFFF, "one": known.ONE, "above one": known.ONE + 1, "-one": 0xBF800000, "smallest normal": 0x00800000, "largest subnormal": 0x007FFFFF,
    "smallest": 1, "-smallest": 0x80000001, "-largest subnormal": 0x807FFFFF, "+0": 0, "-0": known.MINUS_ZERO,
}  # fmt: skip
# Keys no score has, too: between NaN and -infinity, the one -0 would have, above +infinity.
THRESHOLDS = sorted({okey(b) for b in SPECIAL.values()} | {1, 0x007FFFFE, 0x7FFFFFFF, 0x7FFFFFFE, 0x80000001, 0xFF800001, 0xFFFFFFFF})

FILTER = r"""
#include <cstdint>
#include <cstring>
static inline float f32(uint32_t b) { float f; memcpy(&f, &b, 4); return f; }
static inline uint32_t okey(uint32_t b) {
  if ((b & 0x7FFFFFFFu) == 0u) return 0x80000000u;
  if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
static inline uint32_t filter_for(uint32_t key) {
  if (key < 0x007FFFFFu) key = 0x007FFFFFu;
  return (key & 0x80000000u) ? key ^ 0x80000000u : ~key;
}
extern "C" {
uint32_t lab_filter_for(uint32_t key) { return filter_for(key); }
/* Scores for which the filter and the keys disagree about one threshold. */
uint64_t lab_differ(uint32_t threshold, uint64_t from, uint64_t to) {
  const float t = f32(filter_for(threshold));
  uint64_t n = 0;
  for (uint64_t b = from; b < to; b++) n += (uint32_t)((f32((uint32_t)b) >= t) != (okey((uint32_t)b) >= threshold));
  return n;
}
/* What makes them agree about every threshold, checked for all scores and all keys; the first that breaks a rule, or 2^32. */
uint64_t lab_rules(uint64_t from, uint64_t to) {
  for (uint64_t v = from; v < to; v++) {
    const uint32_t b = (uint32_t)v, k = okey(b), t = filter_for(b);
    const float s = f32(b), f = f32(t);
    bool good = s != s ? k == 0u : k >= 0x007FFFFFu && k <= 0xFF800000u && f32(filter_for(k)) == s;  /* a score is the filter of its key */
    if (b > 0xFF800000u) good = good && f != f;                                                      /* above +infinity: keeps none */
    else good = good && f == f;
    if (b >= 0x007FFFFFu && b < 0xFF800000u) {                                                       /* filters rise as thresholds do */
      const float next = f32(filter_for(b + 1u));
      good = good && (b == 0x7FFFFFFFu ? f == next : f < next);                                      /* but for the two zeros */
    }
    if (!good) return v;
  }
  return 1ull << 32;
}
}
"""


class Filter(unittest.TestCase):
    def test_special_scores_and_thresholds(self):
        for threshold, (name, bits) in itertools.product(THRESHOLDS, SPECIAL.items()):
            kept = cs.f32(bits) >= cs.f32(filter_for(threshold))
            self.assertEqual(kept, okey(bits) >= max(threshold, 1), (hex(threshold), name))
            if threshold:
                self.assertEqual(kept, okey(bits) >= threshold, (hex(threshold), name))

    def test_filters_that_are_nearly_right(self):
        """Each has a score that it gets wrong."""
        lowest_float = lambda k: 0xFF7FFFFF if k <= so.LOWEST else filter_for(k)  # noqa: E731  drops -infinity with NaN
        wrong = {
            "above, not at": lambda b, k: cs.f32(b) > cs.f32(filter_for(k)),
            "not below": lambda b, k: not cs.f32(b) < cs.f32(filter_for(k)),
            "from the lowest finite number": lambda b, k: cs.f32(b) >= cs.f32(lowest_float(k)),
            "the key's own bits": lambda b, k: cs.f32(b) >= cs.f32(k ^ 0x80000000),
            "subnormals as zero": lambda b, k: (0.0 if abs(cs.f32(b)) < 2.0**-126 else cs.f32(b)) >= cs.f32(filter_for(k)),
        }
        for name, keep in wrong.items():
            missed = {n for k in THRESHOLDS[1:] for n, b in SPECIAL.items() if keep(b, k) != (okey(b) >= k)}
            self.assertTrue(missed, name)
            if name == "from the lowest finite number":
                self.assertEqual(missed, {"-inf"})

    def test_a_row_cut_among_its_nan(self):
        """The one threshold for which the filter keeps less. The row passes if 2,048 are left without the NaN, and those are right."""
        g = random.Random(SEED)
        for numbers, why in ((2047, "short"), (2048, None), (8192, None), (8193, "overflow")):
            bits = known.shuffled(g, [(numbers - 500, lambda i: known.above_one(i)), (500, MINUS_INFINITY), (LONG + 1 - numbers, lambda i: known.NAN | (i & 1) << 31)])
            s = Streaming(Scores(LONG, [bits]), thresholds=[(0, 0)])
            self.assertEqual(known.problems(s), [], numbers)
            self.assertEqual((s.result[0].kept, s.result[0].why), (numbers, why))

    @compiler
    def test_all_scores_and_all_thresholds(self):
        """The rules make both sides agree for every pair: the filter of a key rises with the key, a score equals the filter of
        its own key, and NaN has key 0 and passes no comparison."""
        with tempfile.TemporaryDirectory() as d:
            source, library = Path(d, "filter.cpp"), Path(d, "filter.so")
            source.write_text(FILTER)
            subprocess.run(["g++", "-std=c++17", "-O3", "-shared", "-fPIC", "-ffp-contract=off", "-o", library, source], check=True)
            lib = ctypes.CDLL(str(library))
            for f in (lib.lab_differ, lib.lab_rules):
                f.restype = ctypes.c_uint64
            for k in THRESHOLDS:
                self.assertEqual(lib.lab_filter_for(ctypes.c_uint32(k)) & 0xFFFFFFFF, filter_for(k))
            span = lambda a, b: (ctypes.c_uint64(a), ctypes.c_uint64(b))  # noqa: E731
            self.assertEqual(lib.lab_rules(*span(0, 1 << 32)), 1 << 32)
            nan = 2 * ((1 << 23) - 1)
            for k in THRESHOLDS if os.environ.get("LONG_RUN") else (0, so.LOWEST, 0x80000000):
                self.assertEqual(lib.lab_differ(ctypes.c_uint32(k), *span(0, 1 << 32)), nan if k == 0 else 0, hex(k))


class Selection(unittest.TestCase):
    """All three together, held to the full sort of certified_select's tests."""

    def right(self, s, **what):
        self.assertEqual(known.problems(s), [], what)
        return [row.why for row in s.result]

    def test_any_scores(self):
        scores, names = known.group(LONG)
        plain = cs.Selector(scores)
        self.assertEqual(known.problems(plain), [])
        for how in (dict(tile=16), dict(tile=1, lanes=True)):
            s = Streaming(scores, seed=3, **how)
            self.right(s, **how)
            for name, a, b in zip(names, plain.result, s.result):
                # The same positions kept, but for a row cut among its NaN.
                self.assertEqual((a.kept, a.why) == (b.kept, b.why), a.threshold[0] != 0, name)

    def edge(self, edge, rows=2):
        """Rows that end just past `edge`, their highest scores on both sides of it and of each smaller one, in a pool
        whose pages lie in any order. The pages right before and after some edges are missing."""
        g, first = random.Random(edge), edge + 300
        records = []
        for r in range(rows):
            bits = array("I", (known.above_one(g.getrandbits(20)) for _ in range(first + r + 1)))
            for e in (*(e for e in EDGES if e <= edge), 512):
                for p in range(max(0, e - 700), min(len(bits), e + 700)):
                    bits[p] = known.above_one(0x800000 + g.getrandbits(3))
            records.append(bits)
        plain = Scores(first, records)
        table = g.sample(range(2 * (first // SPAN + 1)), first // SPAN + 1)
        for e in EDGES:
            if e <= edge:
                table[e // SPAN - (e != 262144)] = UNMAPPED
        paged = []
        for bits in records:
            pool = array("I", [known.INFINITY]) * (2 * len(table) * SPAN)  # a record nobody may read would win
            for i, page in enumerate(table):
                if page != UNMAPPED:
                    pool[page * SPAN : page * SPAN + len(bits[i * SPAN : i * SPAN + SPAN])] = bits[i * SPAN : i * SPAN + SPAN]
            paged.append(pool)
        return plain, Scores(first, paged, table)

    def test_at_the_edges(self):
        for edge in EDGES if os.environ.get("LONG_RUN") else EDGES[:2]:
            for name, scores in zip(("all there", "pages missing"), self.edge(edge)):
                for how in (dict(tile=256), dict(tile=4), dict(tile=1, lanes=True)):
                    s = Streaming(scores, seed=edge, **how)
                    self.assertEqual(self.right(s, edge=edge, name=name, **how), [None, None])
                    chosen = s.sel.slice(0, TOPK)
                    self.assertTrue(any(p < edge for p in chosen) and any(p >= edge for p in chosen))

    def test_steps_done_wrong(self):
        """Out-of-range unpacked offsets on the final tile are caught as `range`, and unflushed register survivors are
        caught as `coverage` because `Streaming` counts survivor coverage only on flush. An interior base shift, a lane
        swap, or premature coverage before flush still evades the certificate and must be prevented by construction."""

        class OtherBase(Streaming):  # the base of the run after, as if it was moved on before the last flush
            def unpack(self, code, base, lane):
                return base + self.tile * SPAN + code

        class LeftInRegisters(Streaming):  # no last flush: caught because survivor coverage is added on flush
            def flush(self, r, base, pending):
                if any(len(held) == self.held for held in pending):
                    yield from super().flush(r, base, pending)

        class PrematureCoverageLeftInRegisters(LeftInRegisters):  # counts offered before flush and omits last flush
            def certify(self, r):
                self.offered[r] = self.scores.visible(r)
                return super().certify(r)

        class OtherLane(Streaming):
            def unpack(self, code, base, lane):
                return so.from_lane(code, lane ^ 1)

        class LowestFloat(Streaming):  # -infinity dropped with NaN
            def filter(self, threshold):
                return max(super().filter(threshold), cs.f32(0xFF7FFFFF))

        rows = [array("I", (known.above_one(random.Random(9).getrandbits(1) + i) for i in range(LONG + 1)))]
        # On the final tile, `base + tile * SPAN + code >= visible`: `certify` catches it as `range` and repairs.
        s_end = OtherBase(Scores(LONG, rows))
        self.assertEqual((known.problems(s_end), s_end.result[0].why), ([], "range"))
        # On an interior tile (`4096..8192` shifted into `8192..12288 < visible`), all positions stay distinct and in range.
        interior = array("I", [known.ONE]) * (LONG + 1)
        for p in range(4200, 6400):
            interior[p] = known.above_one(1 + p)
        s_mid = OtherBase(Scores(LONG, [interior]), thresholds=[(okey(known.above_one(1)), 0)])
        self.assertIn("(certified)", " ".join(known.problems(s_mid)))
        # At `p = 65,536`, lane 0 swaps to `65,537 == visible` and is caught as `range`; when only even lanes < `visible - 1`
        # hold high scores, `lane ^ 1` swaps them to unselected odd positions inside `[0, visible)` and evades the certificate.
        s_lane_edge = OtherLane(Scores(LONG, rows), lanes=True, tile=1)
        self.assertEqual((known.problems(s_lane_edge), s_lane_edge.result[0].why), ([], "range"))
        even_lanes = [array("I", (known.above_one(1 + i) if i < 4400 and i % 2 == 0 else known.ONE for i in range(LONG + 1)))]
        s_lane_in = OtherLane(Scores(LONG, even_lanes), thresholds=[(okey(known.above_one(1)), 0)], lanes=True, tile=1)
        self.assertIn("(certified)", " ".join(known.problems(s_lane_in)))
        for numbers in (2048, 3000):
            some = Scores(LONG, [known.shuffled(random.Random(SEED), [(numbers, lambda i: known.above_one(i)), (LONG + 1 - numbers, known.ONE)])])
            s = LeftInRegisters(some, thresholds=[(okey(known.ONE) + 1, 0)])
            self.assertEqual((known.problems(s), s.result[0].why), ([], "coverage"), numbers)
        some3000 = Scores(LONG, [known.shuffled(random.Random(SEED), [(3000, lambda i: known.above_one(i)), (LONG + 1 - 3000, known.ONE)])])
        bad_cov = PrematureCoverageLeftInRegisters(some3000, thresholds=[(okey(known.ONE) + 1, 0)])
        self.assertIn("(certified)", " ".join(known.problems(bad_cov)))
        below = Scores(LONG, [known.shuffled(random.Random(SEED), [(1500, lambda i: known.above_one(i)), (3000, MINUS_INFINITY), (LONG - 4499, known.NAN)])])
        for kind, why in ((Streaming, None), (LowestFloat, "short")):  # a repair that was not needed
            s = kind(below, thresholds=[(so.LOWEST, 0)])
            self.assertEqual((known.problems(s), s.result[0].why), ([], why))


# ---- the kernel ------------------------------------------------------------------------------------------------------

BY_KEYS = (
    ("  uint32_t staged = 0xFFFFFFFFu;\n",
     "  uint32_t staged = 0xFFFFFFFFu;\n"
     "  /* The row groups of a span of keys go next to each other: the first reads the keys from memory, the others can find them\n"
     "   * in L2. A block keeps its group and stages q once. If the groups do not divide the grid it would stage q for\n"
     "   * every item, and the items go group by group. Each item is there once in both orders, and no score depends on it. */\n"
     "  const bool by_keys = gridDim.x % nq == 0u;\n"),
    ("const uint32_t g = (uint32_t)(item / chunks), in", "const uint32_t g = (uint32_t)(by_keys ? item % nq : item / chunks), in"),
    ("const uint64_t c0 = (item % chunks) * kTileSpan;", "const uint64_t c0 = (by_keys ? item / nq : item % chunks) * kTileSpan;"),
)  # fmt: skip
TRACE = (
    ("c0 >= vmax) continue;\n", "c0 >= vmax) continue;\n    if (tid == 0) lab_note(0, blockIdx.x, g, c0);\n"),
    ("      staged = g;\n", "      staged = g;\n      if (tid == 0) lab_note(1, blockIdx.x, g, c0);\n"),
)
KERNEL = re.compile(r"__global__ void __launch_bounds__\(256, 1\) k_dsa_scan_rows\(DsaP p\) \{\n.*?\n\}\n", re.S)


def with_changes(source, changes):
    """k11_dsa.cu with some of k_dsa_scan_rows replaced. Every piece has to be there once."""
    (text,) = KERNEL.findall(source)
    new = text
    for old, put in changes:
        if new.count(old) != 1:
            raise AssertionError(f"k_dsa_scan_rows has {new.count(old)} times: {old}")
        new = new.replace(old, put)
    return source.replace(text, new)


INCLUDE = '#include "../../../kernels/k11_dsa.cu"\n'  # k11_emu.cpp's, which goes past a copy of the kernel next to the adapter
ADAPTER = r"""
#include <cstdint>
#include <vector>
static std::vector<uint64_t> notes[2];
static void lab_note(int what, uint32_t block, uint32_t g, uint64_t c0) { notes[what].insert(notes[what].end(), {block, g, c0 / 256u}); }
#include "k11_emu.cpp"
extern "C" {
uint64_t lab_notes(int what, uint64_t* to) {
  if (to) std::copy(notes[what].begin(), notes[what].end(), to);
  return notes[what].size();
}
void lab_scan(const uint16_t* q, const float* hw, const uint8_t* keys, const uint32_t* table, uint64_t capacity, uint32_t stride, uint64_t start, uint32_t first, uint32_t rows, uint32_t topk, uint32_t grid, float* scores) {
  emu::shared_region(keysm, sizeof keysm);
  notes[0].clear();
  notes[1].clear();
  SpkSlotView slot = {};
  slot.capacity_tokens = capacity;
  slot.kv_layers = 1;
  slot.index_keys[0] = (void*)keys;
  slot.page_table = table;
  DsaP p = {};
  p.q_idx = q;
  p.head_w = (float*)hw;
  p.scores = scores;
  p.slot = &slot;
  p.slot_stride = sizeof slot;
  p.start_position = start;
  p.first = first;
  p.per = kOneEntry;
  p.rows = first + rows;
  p.group = rows;
  p.stride = stride;
  p.topk = topk;
  p.span = kTileSpan;
  emu::launch(nullptr, k_dsa_scan_rows, grid, 256, kScanRowsSmem, p);
}
}
"""


@compiler
class Source(unittest.TestCase):
    """The kernel's own text in both orders, bit for bit."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        text = (CRATE / "kernels" / "k11_dsa.cu").read_text()
        emulation = CRATE / "prototypes" / "hosttest" / "emu"
        harness = (emulation / "k11_emu.cpp").read_text()
        if harness.count(INCLUDE) != 1:
            raise AssertionError("k11_emu.cpp includes the kernel in another way")
        flags = ["-std=c++17", "-O2", "-shared", "-fPIC", "-w", "-fno-strict-aliasing", "-U_FORTIFY_SOURCE", "-fno-extern-tls-init", "-ffp-contract=off"]
        going = {}
        there = BY_KEYS[0][1] in text  # the kernel has the new order already: the old one is what has to be put back
        back, put = (tuple((new, old) for old, new in BY_KEYS), ()) if there else ((), BY_KEYS)
        for name, changes in (("today", back + TRACE), ("by keys", put + TRACE), ("untouched", ())):
            d = Path(cls.dir.name, name.replace(" ", "_"))
            d.mkdir()
            (d / "k11_dsa.cu").write_text(with_changes(text, changes))
            (d / "k11_emu.cpp").write_text(harness.replace(INCLUDE, '#include "k11_dsa.cu"\n'))
            (d / "adapter.cpp").write_text(ADAPTER)
            includes = [f"-I{i}" for i in (d, emulation, emulation / "include", CRATE / "kernels", CRATE / "shim", CRATE / "include")]
            going[name] = d / "adapter.so", subprocess.Popen(["g++", *flags, *includes, "-o", d / "adapter.so", d / "adapter.cpp", emulation / "cuda_emu.cpp"], stderr=subprocess.PIPE, text=True)
        cls.lib = {}
        for name, (library, made) in going.items():
            errors = made.communicate()[1]
            if made.returncode:
                raise AssertionError(f"g++ on k11_dsa.cu, {name}:\n{errors[:4000]}")
            cls.lib[name] = lib = ctypes.CDLL(str(library))
            lib.lab_scan.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64] + [ctypes.c_uint32] * 4 + [ctypes.c_void_p]
            lib.lab_notes.argtypes = [ctypes.c_int, ctypes.c_void_p]
            lib.lab_notes.restype = ctypes.c_uint64
        g = random.Random(SEED)
        cls.q = array("H", (cs.bits_of(g.gauss(0, 1)) >> 16 for _ in range(300 * 4 * 128)))
        cls.hw = array("f", (g.gauss(0.3, 0.2) for _ in range(300 * 4)))
        cls.hw[4 * 13], cls.hw[4 * 45 + 1], cls.hw[4 * 57 + 2] = float("inf"), float("-inf"), float("nan")
        cls.pool = bytearray(g.randbytes(64 * SPAN * so.KEY))
        for at in range(0, len(cls.pool), so.KEY):
            cls.pool[at + 128 : at + so.KEY] = array("f", [2.0 ** -g.randrange(4, 9)]).tobytes()

    def scan(self, name, launch, table, capacity, stride, first=0):
        scores = array("I", [cs.POISON]) * (launch.rows * stride)
        at = lambda a: a.buffer_info()[0]  # noqa: E731
        keys = (ctypes.c_uint8 * len(self.pool)).from_buffer(self.pool)
        lib = self.lib[name]
        lib.lab_scan(at(self.q), at(self.hw), ctypes.addressof(keys), at(table), capacity, stride, launch.base - first, first, launch.rows, launch.topk, launch.grid, at(scores))
        notes = []
        for what in (0, 1):
            n = array("Q", [0]) * max(1, lib.lab_notes(what, None))
            lib.lab_notes(what, at(n))
            notes.append(list(zip(n[0::3], n[1::3], n[2::3])))
        return scores, notes

    def same(self, launch, mapped, capacity=None, stride=None, first=0):
        """Both orders over a table that has pages for the spans of `mapped`."""
        capacity = capacity or launch.spans * SPAN
        stride = stride or launch.spans * SPAN
        launch = launch._replace(most=min(capacity, stride))
        g = random.Random(launch.base)
        spans = [s for s in sorted(mapped) if s < launch.spans]
        table = array("I", [UNMAPPED]) * launch.spans
        for span, page in zip(spans, g.sample(range(64), len(spans))):
            table[span] = page
        results = {name: self.scan(name, launch, table, capacity, stride, first) for name in ("today", "by keys")}
        for name, order in (("today", by_groups), ("by keys", by_keys)):
            scores, (items, staged) = results[name]
            self.assertEqual(items, [(b, *i) for b in range(launch.grid) for i in so.work(launch, order, b)], (launch, name))
            self.assertEqual(len(staged), so.stagings(launch, order), (launch, name))
        now, then = results["today"][0], results["by keys"][0]
        self.assertEqual(now.tobytes(), then.tobytes(), launch)
        for r in range(launch.rows):  # what a row does not see is as it was
            n = launch.cells(r)
            for p in {0, n - 1} - {-1} if n else ():
                self.assertNotEqual(then[r * stride + p], cs.POISON, (launch, r, p))
            self.assertEqual(set(then[r * stride + n : (r + 1) * stride]) - {cs.POISON}, set(), (launch, r))
        return table, now

    def test_the_kernel_without_notes_is_the_same(self):
        launch = Launch(2300, 64)
        table, now = self.same(launch, set(range(10)) - {4})
        self.assertEqual(self.scan("untouched", launch, table, launch.spans * SPAN, launch.spans * SPAN)[0].tobytes(), now.tobytes())

    def test_whole_groups(self):
        table, now = self.same(Launch(2560, 256), set(range(11)) - {5})
        kinds = Counter("nan" if okey(b) == 0 else "-inf" if b == MINUS_INFINITY else "inf" if b == known.INFINITY else "number" for b in now if b != cs.POISON)
        self.assertEqual(set(kinds), {"nan", "-inf", "inf", "number"})

    def test_groups_that_do_not_divide_the_grid(self):
        for rows, grid in ((160, 48), (224, 48), (225, 24), (69, 6), (33, 48), (32, 7)):
            self.same(Launch(2100, rows, grid), {0, 3, 4, 8, 9})

    def test_rows_with_too_few_and_too_many_positions(self):
        self.same(Launch(2048 - 77, 256), {0, 1, 7, 8})
        self.same(Launch(2400, 256), set(range(10)), capacity=2500)
        self.same(Launch(2400, 256), set(range(10)), stride=2600)

    def test_a_group_that_is_not_the_first_of_its_pass(self):
        self.same(Launch(2560 + 44, 256), {0, 2, 10}, first=44)

    def test_at_the_edges(self):
        """Contexts of 64K, 256K and, on a long run, a million positions. Only pages next to the edges are there, and one beside each is not."""
        for edge in EDGES if os.environ.get("LONG_RUN") else EDGES[:2]:
            at = edge // SPAN
            around = {e // SPAN + d for e in EDGES if e <= edge for d in (-2, -1, 1)}
            self.same(Launch(edge - 20, 64), {0, 1, *around, at})
            self.same(Launch(edge - 20, 40), {0, 1, *around} - {at - 1})


if __name__ == "__main__":
    unittest.main()
