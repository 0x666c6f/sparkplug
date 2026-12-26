#!/usr/bin/env python3
"""A model on the CPU of an exact top-k selection for a long prefill that keeps no full row of scores. No GPU.

    python3 -IB tools/kernel_lab/certified_select.py     which rows it is for, and what its samples cost

Today K11 (crates/sparkplug-cuda/kernels/k11_dsa.cu) writes every score of a group of 256 rows to memory and then reads
each row's scores at least twice to select 2,048 positions. The model does it another way:

  1. pilot      A few positions are scored first. From them comes a threshold for each row.
  2. scan       Every position is scored. One at or above the threshold is counted, and stored if the row's part of the
                arena has room: 8,192 entries of a key and a position. Past that it is counted and not stored.
  3. certify    When all writers are done, a row is good if each position it sees was offered once and the positions
                kept are 2,048 to 8,192 distinct valid ones (0 <= p < visible).
  4. select     A good row's 2,048 highest come out of its entries, ordered by position and merged along diagonals.
  5. repair     Any other row is scored and selected again in full, by the exact selection there is today. Only those.

Why a good row is exact: let every (score, position) have its place in the order K11 has, which no two share. What a
threshold keeps is the upper end of that order. If the end has at least 2,048 members, the 2,048 highest are among them;
if it has at most 8,192 and none came twice, all of them are in the arena. Where the threshold came from does not matter,
so a bad pilot costs time and never a bit of the result.

The order is `okey`'s in k11_dsa.cu: -0 equals +0, NaN lies below -infinity, and of equal scores the higher position
wins. A position of a page that is not mapped scores -infinity, and nothing is read for it. The result is in rising order.

What a count of the kept cannot show is a position that was never offered. So the rows also count what they were offered.
Nor does it show a store past a row's part of the arena, a count the group before left, or a question asked before the last
store: each can leave 2,048 to 8,192 distinct positions that are the wrong ones. Those three the kernels have to rule out,
and `Broken` in the tests has an example of each.

With a threshold that is a score alone, all positions with that score are kept or none. A row with more than 8,192 at or
above its 2,048th score is then beyond any threshold (`Row.unavoidable`), however good the pilot. A threshold that is
a score and a position (`tie_aware`) can part them. It is a variant here, off unless asked for.

This says nothing about time on the device, or how often a real prompt needs a repair.
"""
import argparse
import math
import random
import struct
import sys
from array import array
from typing import NamedTuple, Optional

TOPK, CAPACITY = 2048, 8192
TARGET = 4096  # positions a pilot aims to keep: as far, as a ratio, from the least as from the most
SAMPLE_ONE_IN = 80
GROUP = 256  # rows a launch scores (SCORE_ROWS in hybrid.rs)
TILE_ROWS = 32  # kScanRows: a group of fewer has another scan
WARP_ROWS = 4  # kTileRows
SPAN = 256  # positions of an item of the scan, and of a page
PASS_ROWS = 8192  # DEFAULT_PREFILL_CHUNK_ROWS
LONG = 65536  # where a group has to begin (the launcher's rule of branch perf/prefill-select-twopass)
UNMAPPED = 0xFFFFFFFF
MINUS_INFINITY = 0xFF800000
POISON = 0xA5C3F00D  # what is in memory before anybody writes there
GUARD = 64  # words before and after a buffer


def okey(b):
    """The bits of an FP32 as an unsigned key in the order of the scores."""
    if b & 0x7FFFFFFF == 0:
        return 0x80000000
    if b & 0x7FFFFFFF > 0x7F800000:
        return 0
    return b ^ 0xFFFFFFFF if b & 0x80000000 else b | 0x80000000


# ---- the score, as k_dsa_scan_rows computes it -----------------------------------------------------------------------


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def bits_of(v):
    """The bits of the FP32 next to `v`, ties to even."""
    if v != v:
        return 0x7FFFFFFF
    try:
        return struct.unpack("<I", struct.pack("<f", v))[0]
    except OverflowError:
        return 0x7F800000 if v > 0 else 0xFF800000


def nearest(v):
    return f32(bits_of(v))


def fma32(a, b, c):
    """a * b + c, rounded once. The product of two FP32 is exact in FP64. The sum is rounded to odd there, so that the
    second rounding gives what one of the exact sum would."""
    p = a * b
    s = p + c
    if s - s == 0.0:
        t = s - p
        lost = (p - (s - t)) + (c - t)
        if lost != 0.0:
            u = struct.unpack("<q", struct.pack("<d", s))[0]
            if u & 1 == 0:
                s = struct.unpack("<d", struct.pack("<q", u + (1 if (lost > 0.0) == (s > 0.0) else -1)))[0]
    return nearest(s)


def e4m3(code):
    e, m = code >> 3 & 15, code & 7
    v = math.nan if code & 127 == 127 else math.ldexp(8 + m, e - 10) if e else math.ldexp(m, -9)
    return -v if code & 128 else v


def bf16(code):
    return f32(code << 16)


def score(query, weights, key, scale):
    """The bits of one position's score: `query` is a list of values for each head, `key` the position's."""
    total = 0.0
    for q, w in zip(query, weights):
        acc = 0.0
        for x, y in zip(q, key):
            acc = fma32(x, y, acc)
        v = nearest(acc * scale)
        total = nearest(total + nearest(w * (v if v > 0.0 else 0.0)))  # fmaxf: of a NaN and 0 it is the 0
    return bits_of(total)


# ---- which rows ------------------------------------------------------------------------------------------------------


def groups(start, end, pass_rows=PASS_ROWS, group=GROUP):
    """(position of the first row, rows) of each group that reads the prompt's positions [start, end)."""
    for p in range(start, end, pass_rows):
        stop = min(p + pass_rows, end)
        for first in range(p, stop, group):
            yield first, min(group, stop - first)


def eligible(first, rows, topk=TOPK):
    """Decided for a group as a whole, by where it begins."""
    return first >= LONG and rows >= TILE_ROWS and topk == TOPK


def eligible_rows(prompt, start=0, pass_rows=PASS_ROWS):
    """Of a prompt of `prompt` tokens, all but the last of which prefill reads, `start` of them restored."""
    return sum(rows for first, rows in groups(start, prompt - 1, pass_rows) if eligible(first, rows))


# ---- the pilot -------------------------------------------------------------------------------------------------------


def samples_for(visible, one_in=SAMPLE_ONE_IN):
    return min(visible, max(256, -(-visible // one_in)))


def mix(v):
    """splitmix64's last step."""
    v = (v + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    v = (v ^ v >> 30) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
    v = (v ^ v >> 27) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
    return v ^ v >> 31


def scattered(visible, count, salt=0):
    """A position from each of `count` equal parts, at a place in the part that has no period."""
    edges = [i * visible // count for i in range(count + 1)]
    return [a + mix(salt << 32 | i) % (b - a) for i, (a, b) in enumerate(zip(edges, edges[1:]))]


def strided(visible, count, salt=0):
    """Every n-th position: the plain way, which a prompt with a period can defeat."""
    step = visible // count
    return [i * step for i in range(count)]


def rank_for(visible, count, target=TARGET):
    return min(count, max(1, (target * count + visible // 2) // visible))


def missed(visible, count, topk=TOPK, capacity=CAPACITY, target=TARGET):
    """How often a pilot keeps too few or too many, if each sample were drawn alone and no two scores were equal.
    It is arithmetic about random numbers. Prompts are not random."""
    rank = rank_for(visible, count, target)

    def fewer(than, share):
        """P(Binomial(count, share) < than)"""
        return math.fsum(
            math.exp(math.lgamma(count + 1) - math.lgamma(k + 1) - math.lgamma(count - k + 1) + k * math.log(share) + (count - k) * math.log1p(-share)) for k in range(than)
        )

    return max(0.0, 1.0 - fewer(rank, (topk - 1) / visible)), fewer(rank, capacity / visible)


# ---- the selection ---------------------------------------------------------------------------------------------------


class Scores:
    """The scores of a group's rows: row r is at position first + r and sees itself and all before it.

    `records[r]` has the bits by record, `table` the page of each 256 positions, or None if position p is record p."""

    def __init__(self, first, records, table=None):
        self.first, self.records, self.table = first, records, table
        self.scored = [0] * len(records)

    def visible(self, r):
        return self.first + r + 1

    def bits(self, r, p, n=1):
        """Of `n` positions from `p` on, in one page."""
        self.scored[r] += n
        page = p // SPAN if self.table is None else self.table[p // SPAN]
        if page == UNMAPPED:
            return [MINUS_INFINITY] * n
        at = page * SPAN + p % SPAN
        return self.records[r][at : at + n]

    def row(self, r):
        out = []
        for p in range(0, self.visible(r), SPAN):
            out.extend(self.bits(r, p, min(SPAN, self.visible(r) - p)))
        return out


class Row(NamedTuple):
    threshold: tuple  # (key, lowest position kept of those with that key)
    kept: int  # counted at or above the threshold, stored or not
    why: Optional[str]  # it was repaired: "coverage", "overflow", "range", "duplicate", "short"
    unavoidable: bool  # and no threshold that is a score alone would have done


class Buffer:
    """Words with a guard on both sides."""

    def __init__(self, words, kind="I"):
        self.words, self.fill = words, POISON if kind == "I" else POISON - (1 << 32)
        self.at = array(kind, [self.fill]) * (words + 2 * GUARD)

    def __getitem__(self, i):
        return self.at[GUARD + i]

    def __setitem__(self, i, v):
        self.at[GUARD + i] = v

    def slice(self, i, n):
        return self.at[GUARD + i : GUARD + i + n]

    def guarded(self):
        return all(v == self.fill for v in self.at[:GUARD]) and all(v == self.fill for v in self.at[GUARD + self.words :])


def nth_highest(keys, need):
    """The `need`-th highest key, how many of that key belong to the highest `need`, and how many there are: by counts
    of a byte at a time from the top."""
    prefix, eq = 0, len(keys)
    for shift in (24, 16, 8, 0):
        count = [0] * 256
        for k in keys:
            count[k >> shift & 255] += 1
        b = 255
        while count[b] < need:
            need -= count[b]
            b -= 1
        prefix |= b << shift
        eq = count[b]
        keys = [k for k in keys if k >> shift & 255 == b]
    return prefix, need, eq


def radix_by_position(keys, places):
    """`(key, place)` pairs ordered by rising unsigned 32-bit position, regardless of writer arrival order."""
    order = list(zip(keys, places))
    for _, p in order:
        if not 0 <= p <= 0xFFFFFFFF:
            raise ValueError(f"position {p} outside unsigned 32-bit range")
    for shift in (0, 8, 16, 24):
        buckets = [[] for _ in range(256)]
        for item in order:
            buckets[item[1] >> shift & 255].append(item)
        order = [item for bucket in buckets for item in bucket]
    return order


def sel_below(items, x):
    """Entries of the rising list `items` strictly below `x` (`k11_dsa.cu`, `sel_below`)."""
    lo, hi = 0, len(items)
    while lo < hi:
        mid = (lo + hi) >> 1
        if items[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


def sel_below_merge(gt, second):
    """Two disjoint rising position lists merged by element rank (`k11_dsa.cu`, `k_dsa_select_step`)."""
    out = [-1] * (len(gt) + len(second))
    for i, x in enumerate(gt):
        out[i + sel_below(second, x)] = x
    for j, x in enumerate(second):
        out[j + sel_below(gt, x)] = x
    return out


def merge_path_cut(a, b, diag, *, key=None):
    """`(a_idx, b_idx)` on cross-diagonal `diag` (`a_idx + b_idx == diag`) of rising lists `a` and `b`.

    Ties place `a` strictly before `b` (`key(a[mid]) <= key(b[diag - 1 - mid])`), so duplicates crossing any cut have
    one owner and no out-of-bounds sentinel read is needed."""
    m, n = len(a), len(b)
    if not 0 <= diag <= m + n:
        raise ValueError(f"diagonal {diag} outside [0, {m + n}]")
    lo, hi = max(0, diag - n), min(diag, m)
    while lo < hi:
        mid = (lo + hi) >> 1
        ai = a[mid] if key is None else key(a[mid])
        bj = b[diag - 1 - mid] if key is None else key(b[diag - 1 - mid])
        if ai <= bj:
            lo = mid + 1
        else:
            hi = mid
    return lo, diag - lo


def merge_path_lists(a, b, parts=16, *, limit=None, key=None):
    """Parallel Merge-Path partition of rising lists `a` and `b` across `parts` diagonal slices, up to `limit` items."""
    if parts < 1:
        raise ValueError("parts must be at least 1")
    m, n = len(a), len(b)
    total = m + n if limit is None else min(m + n, limit)
    if total < 0:
        raise ValueError("negative limit")
    step = -(-total // parts)
    diags = [min(total, w * step) for w in range(parts + 1)]
    cuts = [merge_path_cut(a, b, d, key=key) for d in diags]
    out = []
    for w in range(parts):
        (a0, b0), (a1, b1) = cuts[w], cuts[w + 1]
        if not (0 <= a0 <= a1 <= m and 0 <= b0 <= b1 <= n and (a1 - a0) + (b1 - b0) == diags[w + 1] - diags[w]):
            raise AssertionError(f"non-monotonic or non-conserving cut: {cuts[w]} -> {cuts[w + 1]}")
        i, j = a0, b0
        while i < a1 and j < b1:
            ai = a[i] if key is None else key(a[i])
            bj = b[j] if key is None else key(b[j])
            if ai <= bj:
                out.append(a[i])
                i += 1
            else:
                out.append(b[j])
                j += 1
        out.extend(a[i:a1])
        out.extend(b[j:b1])
    return out


def bucket_select(keys, places, topk=TOPK, *, top_bits=13, cand_cap=4096, merge_parts=16):
    """Compact ranked selection over out-of-order survivor `(keys, places)`: position radix, multi-pass `top_bits`
    bucket histogram (`k_dsa_select_step`, `kSelTop = 13`, `kSelCand = 4096`), 8-bit candidate refinement with
    higher-position tie priority, and Merge-Path reconstruction of the two rising position lists."""
    if len(keys) != len(places) or len(keys) < topk:
        raise ValueError(f"need at least {topk} paired survivors, got {len(keys)} and {len(places)}")
    order = radix_by_position(keys, places)
    prefix, need, eq, shift = 0, topk, 0, 32
    while True:
        top = shift
        bits = min(top, top_bits)
        shift = top - bits
        nb = 1 << bits
        mask = nb - 1
        hist = [0] * nb
        for k, _ in order:
            if top == 32 or (k >> top) == (prefix >> top):
                hist[(k >> shift) & mask] += 1
        b = nb - 1
        while hist[b] < need:
            need -= hist[b]
            b -= 1
        prefix |= b << shift
        eq = hist[b]
        if not (shift > 0 and eq > cand_cap):
            break
    t = prefix >> shift
    gt, cand, direct_ties, eq_seen = [], [], [], 0
    for k, p in order:
        ks = k >> shift
        if ks > t:
            gt.append(p)
        elif ks == t:
            if eq <= cand_cap:
                cand.append((k, p))
            else:
                if eq_seen >= eq - need:
                    direct_ties.append(p)
                eq_seen += 1
    if eq <= cand_cap:
        left, ceq, top = need, eq, shift
        while top > 0:
            bits = min(top, 8)
            lo = top - bits
            nb = 1 << bits
            mask = nb - 1
            h = [0] * nb
            for ck, _ in cand:
                if (ck >> top) == (prefix >> top):
                    h[(ck >> lo) & mask] += 1
            b = nb - 1
            while h[b] < left:
                left -= h[b]
                b -= 1
            prefix |= b << lo
            ceq = h[b]
            top = lo
        skip = ceq - left
        second, eb = [], 0
        for ck, cp in cand:
            if ck > prefix:
                second.append(cp)
            elif ck == prefix:
                if eb >= skip:
                    second.append(cp)
                eb += 1
    else:
        second = direct_ties
    return merge_path_lists(gt, second, parts=merge_parts)


def ranked_key(entry):
    """Sort key for Sparkplug DSA rank: higher `okey` first, then higher position `p`."""
    return -entry[0], -entry[1]


def ranked_tile_merge_select(tiles, topk=TOPK, *, parts=16):
    """Bounded Merge-Path tree reduction of tile `(okey, pos)` lists in rank order, emitted in rising position order."""
    runs = [sorted(tile, key=ranked_key)[:topk] for tile in tiles if tile]
    if not runs:
        return []
    while len(runs) > 1:
        runs = [
            merge_path_lists(runs[i], runs[i + 1], parts=parts, limit=topk, key=ranked_key) if i + 1 < len(runs) else runs[i]
            for i in range(0, len(runs), 2)
        ]
    chosen = runs[0][:topk]
    return [p for _, p in radix_by_position([k for k, _ in chosen], [p for _, p in chosen])]


def masked_row_select(bits, *, attend=None, topk=TOPK, stride=None, capacity_tokens=None, merge_parts=16):
    """Row selection with visibility mask, short-row `-1` tail, and capacity bounds (`reference/k11.rs`, `k11_dsa.cu`)."""
    end = len(bits)
    if (stride is not None and end > stride) or (capacity_tokens is not None and end > capacity_tokens):
        return [-1] * topk
    vis = [p for p in range(end) if attend is None or attend(p)]
    if len(vis) <= topk:
        return vis + [-1] * (topk - len(vis))
    return bucket_select([okey(bits[p]) for p in vis], vis, topk, merge_parts=merge_parts)


class Selector:
    """One group of rows. `arena`, `sel` and `state` outlive it: the next group finds in them what this one left.

    Each step is a method of its own, so that a test can break it."""

    def __init__(self, scores, topk=TOPK, capacity=CAPACITY, *, pilot=scattered, one_in=SAMPLE_ONE_IN, target=None, tie_aware=False, thresholds=None, seed=0, live=96, most=None, buffers=None, merge_parts=16):
        self.scores, self.topk, self.capacity = scores, topk, capacity
        self.rows = len(scores.records)
        self.pilot, self.one_in, self.tie_aware, self.forced = pilot, one_in, tie_aware, thresholds
        self.target = target or math.isqrt(topk * capacity)
        self.rng, self.live, self.merge_parts = random.Random(seed), live, merge_parts
        self.most = most  # positions the slot or the scratch holds
        self.arena, self.sel, self.kept, self.offered = buffers or self.buffers(self.rows, topk, capacity)
        self.repaired = []
        self.pilot_scores = 0

    @staticmethod
    def buffers(rows, topk=TOPK, capacity=CAPACITY):
        return Buffer(rows * capacity * 2), Buffer(rows * topk, "i"), Buffer(rows), Buffer(rows)

    # 1. pilot
    def order(self, bits):
        return okey(bits)

    def sample(self):
        """The rows of a group share the positions, those the first row sees."""
        n = self.scores.visible(0)
        return self.pilot(n, samples_for(n, self.one_in))

    def threshold(self, r, places):
        if self.forced is not None:
            return self.forced[r]
        seen = sorted(((self.order(self.scores.bits(r, p)[0]), p) for p in places), reverse=True)
        key, p = seen[rank_for(self.scores.visible(r), len(seen), self.target) - 1]
        return key, p if self.tie_aware else 0

    # 2. scan
    def clear(self):
        for r in range(self.rows):
            self.kept[r] = self.offered[r] = 0

    def items(self):
        """What the writers have to do: WARP_ROWS rows by a span of positions each."""
        end = self.scores.visible(self.rows - 1)
        return [(r, p) for r in range(0, self.rows, WARP_ROWS) for p in range(0, end, SPAN)]

    def keep(self, key, p, threshold):
        return key > threshold[0] or key == threshold[0] and p >= threshold[1]

    def reserve(self, r, n):
        """An atomic addition: the first of `n` places. It counts what there is no place for, too."""
        at = self.kept[r]
        self.kept[r] = at + n
        return at

    def store(self, r, i, key, p):
        if i < self.capacity:
            self.arena[2 * (r * self.capacity + i)] = key
            self.arena[2 * (r * self.capacity + i) + 1] = p

    def writer(self, item, thresholds):
        """A warp at one item. Whenever it yields, any other may go on."""
        r0, p0 = item
        for r in range(r0, min(r0 + WARP_ROWS, self.rows)):
            n = min(SPAN, self.scores.visible(r) - p0)
            if n <= 0:
                continue
            keys = [self.order(b) for b in self.scores.bits(r, p0, n)]
            own = [(k, p0 + i) for i, k in enumerate(keys) if self.keep(k, p0 + i, thresholds[r])]
            self.offered[r] += n
            at = self.reserve(r, len(own))
            yield
            half = len(own) // 2
            for i, (k, p) in enumerate(own):
                if i == half and i:
                    yield
                self.store(r, at + i, k, p)

    def scan(self, thresholds):
        """The writers in any order, `live` of them at once. Returns when all are done."""
        waiting = self.items()
        self.rng.shuffle(waiting)
        going = []
        while waiting or going:
            while waiting and len(going) < self.live:
                going.append(self.writer(waiting.pop(), thresholds))
            i = self.rng.randrange(len(going))
            if next(going[i], self) is self:
                going[i] = going[-1]
                going.pop()

    # 3. certify
    def entries(self, r):
        """What the arena has of a row: keys, positions."""
        e = self.arena.slice(2 * r * self.capacity, 2 * min(self.kept[r], self.capacity))
        return e[0::2], e[1::2]

    def certify(self, r):
        """None, or why the row is not good. To be asked when no writer is left."""
        vis = self.scores.visible(r)
        if self.offered[r] != vis:
            return "coverage"
        if self.kept[r] > self.capacity:
            return "overflow"
        places = self.entries(r)[1]
        if any(not 0 <= p < vis for p in places):
            return "range"
        if len(set(places)) != self.kept[r]:
            return "duplicate"
        return "short" if self.kept[r] < self.topk else None

    # 4. select
    def highest(self, keys, places):
        """The topk highest of a row's entries, which are in the order they came in."""
        return bucket_select(keys, places, self.topk, merge_parts=self.merge_parts)

    def put(self, r, places):
        for i, p in enumerate(places):
            self.sel[r * self.topk + i] = p

    # 5. repair
    def repair(self, r):
        """All of the row's scores again, and the selection of today. True if every threshold would have failed."""
        keys = [okey(b) for b in self.scores.row(r)]
        key, need, eq = nth_highest(keys, self.topk)
        skip, out = eq - need, []
        for p, k in enumerate(keys):
            if k == key:
                skip -= 1
            if k > key or k == key and skip < 0:
                out.append(p)
        self.put(r, out)
        self.repaired.append(r)
        return self.topk - need + eq > self.capacity

    def run(self):
        """Fills `sel`, topk positions a row, and says what became of each row."""
        if self.scores.visible(0) <= self.topk:
            raise ValueError("a row that sees no more than topk positions needs no selection")
        if self.most is not None and self.scores.visible(self.rows - 1) > self.most:
            raise ValueError("a row sees more than the slot or the scratch holds: not a call for this selection")
        places = [] if self.forced is not None else self.sample()
        thresholds = [self.threshold(r, places) for r in range(self.rows)]
        self.pilot_scores = sum(self.scores.scored)
        self.clear()
        self.scan(thresholds)
        why = [self.certify(r) for r in range(self.rows)]
        for r in range(self.rows):
            if why[r] is None:
                self.put(r, self.highest(*self.entries(r)))
        return [Row(thresholds[r], self.kept[r], why[r], why[r] is not None and self.repair(r)) for r in range(self.rows)]


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    print("rows a cold prompt has for it, of all that prefill reads")
    for prompt in (8192, 32768, 65536, 65568, 65569, 131072, 262144):
        print(f"  {prompt:>7,} tokens  {eligible_rows(prompt):>7,} of {prompt - 1:,}")
    print("\npositions scored twice for the pilot, and rows it would miss if scores were independent random numbers [ESTIMATE]")
    for visible in (65536, 131072, 262144):
        for one_in in (2 * SAMPLE_ONE_IN, SAMPLE_ONE_IN):
            n = samples_for(visible, one_in)
            few, many = missed(visible, n)
            print(f"  {visible:>7,} positions, {n:>5,} samples ({n / visible:.2%})  too few {few:.1e}  too many {many:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
