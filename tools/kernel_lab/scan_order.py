#!/usr/bin/env python3
"""A model on the CPU of three changes to the scan of a long prefill (K11, k_dsa_scan_rows) that keep every bit. No GPU.

    python3 -IB tools/kernel_lab/scan_order.py     the key bytes each order takes from memory, by an ideal L2 cache

  order    The scan hands out items of 32 rows by a span of 256 positions. Today they go by groups of rows: all spans for
           the first 32 rows, then all again for the next 32. `by_keys` hands out a span to all groups at once, so that
           the first reads its keys from memory and the others can find them in the L2 cache. If the groups divide the
           number of blocks, a block also keeps one group, whose queries it stages once.
  offset   certified_select.py keeps a few thousand positions of a row. While a thread holds some in registers, 16 bits
           will do for each: next to a base (`near`), in a run of at most 65,536 positions, or without one (`by_lane`),
           because a thread only ever has positions of its own lane, up to 2,097,152 of them in all.
  filter   `okey(score) >= threshold` is one comparison of floats, `score >= filter_for(threshold)`, for all scores and
           all thresholds but one: 0, which keeps NaN too. There the filter drops the NaN. They are the lowest of all, so
           a row is still certified only if it is right, and repaired otherwise.

The order needs nothing else to change. The offset and the filter have no use before there is a threshold and an arena.
What the L2 cache saves in bytes is no time saved: the scan spends most of its time on sums.
"""
import argparse
import sys
from array import array
from collections import OrderedDict
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from certified_select import GROUP, SPAN, TILE_ROWS, TOPK, WARP_ROWS, Selector, f32  # noqa: E402

SMS = 48
LAYERS = 8  # that have an index
KEY = 132  # bytes of a position's key and scale
KEYS = SPAN * KEY  # an item's
QUERIES = TILE_ROWS * 4 * 128 * 2
SCORES = TILE_ROWS * SPAN * 4
L2 = 24 << 20
BUS = 233e9  # bytes a second a kernel gets that only reads keys (CUDA_KERNELS.md, K11)
REACH = 1 << 16
LANES = 32
LOWEST = 0x007FFFFF  # okey(-infinity)


# ---- order -----------------------------------------------------------------------------------------------------------


class Launch(NamedTuple):
    """One launch of the scan. Row r is at position base + r and sees base + r + 1 positions."""

    base: int
    rows: int
    grid: int = SMS
    topk: int = TOPK
    most: int = 1 << 62  # positions the slot or the scratch holds

    @property
    def groups(self):
        return -(-self.rows // TILE_ROWS)

    @property
    def spans(self):
        return -(-(self.base + self.rows) // SPAN)

    def wanted(self, g, span):
        """As the kernel decides whether an item has anything to score."""
        first = self.base + g * TILE_ROWS + 1
        last = min(first + min(TILE_ROWS, self.rows - g * TILE_ROWS) - 1, self.most)
        return first <= self.most and last > self.topk and span * SPAN < last

    def cells(self, r):
        """The positions row r gets a score for."""
        visible = self.base + r + 1
        return visible if self.topk < visible <= self.most else 0


def by_groups(launch, block):
    """What k_dsa_scan_rows does today: (group of rows, span) in the order a block takes them."""
    for item in range(block, launch.groups * launch.spans, launch.grid):
        yield item // launch.spans, item % launch.spans


def by_keys(launch, block):
    """All groups of a span next to each other."""
    if launch.grid % launch.groups:
        yield from by_groups(launch, block)
        return
    for item in range(block, launch.groups * launch.spans, launch.grid):
        yield item % launch.groups, item // launch.groups


def by_tiles(tile):
    """`by_keys` with `tile` spans to an item, for a scan that keeps survivors in registers from span to span."""

    def order(launch, block):
        for item in range(block, launch.groups * -(-launch.spans // tile), launch.grid):
            first = item // launch.groups * tile
            for span in range(first, min(first + tile, launch.spans)):
                yield item % launch.groups, span

    return order


def work(launch, order, block):
    return [i for i in order(launch, block) if launch.wanted(*i)]


def stagings(launch, order):
    """How often a block copies the queries of a group."""
    n = 0
    for b in range(launch.grid):
        staged = None
        for g, _ in work(launch, order, b):
            n, staged = n + (g != staged), g
    return n


def longest(launch, order):
    """Items of the block that has most."""
    return max(len(work(launch, order, b)) for b in range(launch.grid))


def key_bytes(launch, order, cache=L2, late=lambda block: 0):
    """Key bytes from memory, if blocks went in step and the L2 cache dropped what was used longest ago. The scores go
    through it too. `late` is how many items a block is behind."""
    turns = sorted((i + late(b), b, g, span) for b in range(launch.grid) for i, (g, span) in enumerate(work(launch, order, b)))
    held, size, read = OrderedDict(), 0, 0
    for _, _, g, span in turns:
        for what, n in ((("keys", span), KEYS), (("scores", g, span), SCORES)):
            if what in held:
                held.move_to_end(what)
                continue
            read += n if what[0] == "keys" else 0
            held[what] = n
            size += n
            while size > cache:
                size -= held.popitem(last=False)[1]
    return read


def prompt_key_bytes(tokens, order, every=16):
    """The same for a cold prompt, all layers: one group in `every`, each for its neighbours."""
    first = range(every // 2 * GROUP, tokens, every * GROUP)
    return LAYERS * every * sum(key_bytes(Launch(base, GROUP), order) for base in first if base + GROUP > TOPK)


# ---- offset ----------------------------------------------------------------------------------------------------------


def near(p, base):
    """Position p in 16 bits, next to the base of a run."""
    if not 0 <= p - base < REACH:
        raise OverflowError(f"position {p} is not within {REACH} of {base}")
    return p - base


def by_lane(p):
    """Position p in 16 bits, for the thread that scored it: position p is always lane p % 32's."""
    if not 0 <= p // LANES < REACH:
        raise OverflowError(f"position {p} is beyond {REACH * LANES}")
    return p // LANES


def from_lane(code, lane):
    return code * LANES + lane


# ---- filter ----------------------------------------------------------------------------------------------------------


def filter_for(threshold):
    """The bits of the FP32 t for which `score >= t`, a comparison no NaN passes, is `okey(score) >= threshold`."""
    key = max(threshold, LOWEST)
    return key ^ 0x80000000 if key & 0x80000000 else key ^ 0xFFFFFFFF


# ---- the selection with all three ------------------------------------------------------------------------------------


class Streaming(Selector):
    """certified_select's selection, with a writer that takes a run of spans, filters floats and holds 16-bit offsets."""

    def __init__(self, *args, tile=16, lanes=False, held=4, **more):
        super().__init__(*args, **more)
        self.tile, self.lanes, self.held = tile, lanes, held

    def items(self):
        launch = Launch(self.scores.first, self.rows, topk=self.topk)
        runs = sorted({(g, span // self.tile) for b in range(launch.grid) for g, span in work(launch, by_tiles(self.tile), b)})
        return [(r, run * self.tile * SPAN) for g, run in runs for r in range(g * TILE_ROWS, min((g + 1) * TILE_ROWS, self.rows), WARP_ROWS)]

    def pack(self, p, base):
        return by_lane(p) if self.lanes else near(p, base)

    def unpack(self, code, base, lane):
        return from_lane(code, lane) if self.lanes else base + code

    def filter(self, threshold):
        return f32(filter_for(threshold[0]))

    def writer(self, item, thresholds):
        r0, base = item
        rows = range(r0, min(r0 + WARP_ROWS, self.rows))
        pending = {r: [[] for _ in range(LANES)] for r in rows}
        t = {r: self.filter(thresholds[r]) for r in rows}
        for p0 in range(base, base + self.tile * SPAN, SPAN):
            for r in rows:
                n = min(SPAN, self.scores.visible(r) - p0)
                if n <= 0:
                    continue
                bits = self.scores.bits(r, p0, n)
                rejected = 0
                for i, v in enumerate(array("f", array("I", bits).tobytes())):
                    if v >= t[r]:
                        mine = pending[r][i % LANES]
                        mine.append((self.order(bits[i]), self.pack(p0 + i, base)))
                        if len(mine) == self.held:
                            yield from self.flush(r, base, pending[r])
                    else:
                        rejected += 1
                self.offered[r] += rejected
        for r in rows:
            yield from self.flush(r, base, pending[r])

    def flush(self, r, base, pending):
        """A warp asks once for room for all its lanes hold of a row, and records their coverage when flushed."""
        own = [(k, self.unpack(code, base, lane)) for lane, held in enumerate(pending) for k, code in held]
        for held in pending:
            held.clear()
        if own:
            at = self.reserve(r, len(own))
            self.offered[r] += len(own)
            yield
            for i, (k, p) in enumerate(own):
                self.store(r, at + i, k, p)


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    print("key bytes from memory for all scans of a cold prompt [ESTIMATE: an ideal L2 cache of 24 MiB, blocks in step]")
    print(f"{'tokens':>9}  {'by groups':>10}  {'by keys':>9}  {'saved at 233 GB/s, if nothing else held the scan up':>10}")
    for tokens in (8192, 32768, 65536, 131072, 262144):
        now, then = (prompt_key_bytes(tokens, order) for order in (by_groups, by_keys))
        print(f"{tokens:>9,}  {now / 1e9:>7.1f} GB  {then / 1e9:>6.1f} GB  {(now - then) / BUS:.2f} s")
    print("\nitems of the busiest of 48 blocks, for 256 rows")
    for base in (8192, 65536, 262144):
        launch = Launch(base, GROUP)
        print(f"{base:>9,}  today {longest(launch, by_groups)}, " + ", ".join(f"{t} spans at a time {longest(launch, by_tiles(t))}" for t in (1, 4, 16, 32)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
