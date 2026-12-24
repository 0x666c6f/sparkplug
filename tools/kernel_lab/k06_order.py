#!/usr/bin/env python3
"""The order in which K06 and K08 add up an output, and what the kernel that reads an expert once may change. No GPU.

    python3 -IB tools/kernel_lab/k06_order.py               every number of rows, then what changes bits
    python3 -IB tools/kernel_lab/k06_order.py --rows 24     one number of rows
    python3 -IB tools/kernel_lab/k06_order.py --samples 256   more sums for the second table

k_expert_line (crates/sparkplug-cuda/kernels/k06_experts.cu) reads W2 once per route and W1 once per three
routes. From five rows on, W25 experts run through k_expert_batch_w1 and _w2 (k06_batch.cu, commit bbb05c4),
called R4 here after the ideation backlog: they read an expert once for up to eight of the routes that picked
it, eight to an MMA. W1 of MXFP4 experts has a kernel of the kind too, k_expert_batch_mxfp4 (k08_batch.cu). A slot's
tokens must not depend on the company it decodes in, so R4 has to give every row and route the bits the line kernel
gives it.

This is a model of both on the CPU. `line_kernel` does what k_expert_line's 32 lanes do: it walks the code
lines in pairs, loads by address, fills the MMA fragments, shuffles. `batch_kernel` is R4. Either yields an
expression for every output row and route: which column sits in which K slot of which MMA, what is multiplied,
what is added to what. Equal expressions are equal bits, given that

  1. an FP32 addition does not depend on the order of its operands, and
  2. an element of an MMA depends on its row of A, its column of B and its old value, not on their place.

NVIDIA does not document (2). It holds on the GB10 [MEASURED: tests/batch.rs for the columns of B; tests/experts.rs
for the rows of A too, 1 to 24 rows bit for bit]. test_k06_order.py runs the sources of both kernels on the CPU.

The second table evaluates the expressions on random weights. How a tensor core rounds inside an MMA is not
documented either, so it does so under four models of it. The sums compared are `rs` in the source: what
follows (the clamped ReLU², the rotation, the route's weight) is one function of their bits.

Exit status: 0 if R4's sums are the line kernel's for every number of rows, 1 if not.
"""
import argparse
import math
import random
import struct
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
from byte_budget import LIKELY_EXPERTS, MEAN_ROUTES  # noqa: E402
from lab import table  # noqa: E402
from limits import NANO, STEP_ROWS  # noqa: E402

BATCH = 8  # routes an MMA serves: the columns of B


class Stage(NamedTuple):
    fmt: str
    which: int  # 1: W1, 2: W2
    rows: int  # n, the outputs
    columns: int  # k

    def __str__(self):
        return f"{self.fmt} W{self.which}"

    @property
    def word(self):
        """Columns in a 32-bit word of codes. Four words are a group: the columns with one scale."""
        return 16 if self.fmt == "W25" else 8

    @property
    def groups(self):
        return self.columns // (4 * self.word)

    @property
    def mmas(self):
        """MMAs in a group: 16 columns each."""
        return self.word // 4

    def pairs(self, u):
        """The two column pairs of a word that MMA u takes."""
        return (u, 4 + u) if self.fmt == "W25" else (2 * u, 2 * u + 1)

    @property
    def warp_rows(self):
        return 16 if self.which == 1 else 4

    @property
    def walked_together(self):
        """RG, the least number of rows that ends on a code line (32 words, eight groups)."""
        return 2 if self.groups % 8 else 1

    def share(self, rows):
        """EP, the routes of one expert an item of k_expert_line serves."""
        return 3 if self.which == 1 and rows > 1 else 1


STAGES = [Stage(fmt, which, n, k) for fmt in ("W25", "MXFP4") for which, n, k in ((1, NANO.expert_hidden, NANO.expert_latent), (2, NANO.expert_latent, NANO.expert_hidden))]
ZERO = 0


class Terms:
    """Expressions as numbers. Equal ones have the same number; an addition's operands have no order."""

    def __init__(self):
        self.nodes, self.numbers = [("zero",)], {("zero",): ZERO}

    def node(self, *n):
        if n not in self.numbers:
            self.numbers[n] = len(self.nodes)
            self.nodes.append(n)
        return self.numbers[n]

    def mma(self, old, columns):
        return self.node("mma", old, columns)

    def mul(self, group, x):
        return self.node("mul", group, x)

    def fma(self, group, x, total):
        return self.node("fma", group, x, total)

    def add(self, a, b):
        # A sum that began at +0 is never -0, and adding 0 to it changes nothing. (0 + -0 = +0 does.)
        for total, other in ((a, b), (b, a)):
            if other == ZERO and self.nodes[total][0] in ("zero", "add", "fma"):
                return total
        return self.node("add", min(a, b), max(a, b))


def element(a, b, i, j):
    """Element (i, j) of an mma.m16n8k16: (the columns that meet in its 16 K slots, (row of A, route of B)).

    a, b: the fragment registers of the 32 lanes, each two neighbouring columns: (row or route, first column).
    Raises if a K slot multiplies a code by the activation of another column."""
    columns, owners = [None] * 16, set()
    for t in range(4):
        for half in (0, 1):
            row, code = a[4 * (i % 8) + t][2 * half + i // 8]
            route, activation = b[4 * j + t][half]
            if code != activation:
                raise ValueError(f"element ({i}, {j}), K slot {8 * half + 2 * t}: the code of column {code} meets the activation of column {activation}")
            owners.add((row, route))
            columns[8 * half + 2 * t : 8 * half + 2 * t + 2] = code, code + 1
    if len(owners) != 1:
        raise ValueError(f"element ({i}, {j}) mixes {sorted(owners)}")
    return tuple(columns), owners.pop()


def warp_sum(t, lanes):
    for o in (16, 8, 4, 2, 1):
        lanes = [t.add(v, lanes[i ^ o]) for i, v in enumerate(lanes)]
    return lanes[0]


def line_kernel(t, s):
    """k_expert_line for one route: rs of the rows of a warp. Names and steps are the source's."""
    G, RG, words = s.groups, s.walked_together, 4 * s.groups  # words: of a row
    nl, lg = s.warp_rows * words // 32, RG * G // 8
    acc = [[[ZERO] * RG, [ZERO] * RG] for _ in range(32)]  # of a lane: [line li or its partner][row0 or the next]
    rs = [None] * s.warp_rows
    li = l = g0 = row0 = 0  # noqa: E741
    while li < nl:
        lines = li, li + lg
        gq = [g0 + (lane >> 2) for lane in range(32)]
        nxt = [int(RG > 1 and g >= G) for g in gq]
        gq = [g - G * n for g, n in zip(gq, nxt)]
        # What a lane loaded: its word of either line, as (row, word of the row), from the address.
        loaded = [[divmod(line * 32 + lane, words) for line in lines] for lane in range(32)]
        c = {}
        for u in range(s.mmas):
            a = [[(row, s.word * w + 2 * p) for p in s.pairs(u) for row, w in loaded[lane]] for lane in range(32)]
            b = [[(0, s.word * (4 * gq[lane] + (lane & 3)) + 2 * p) for p in s.pairs(u)] for lane in range(32)]
            for q in range(8):
                for h in (0, 1):
                    columns, (row, _) = element(a, b, q + 8 * h, q)
                    if row != row0 + nxt[4 * q] + h * RG:
                        raise ValueError(f"line {lines[h]}, quad {q}: codes of row {row}")
                    c[q, h] = t.mma(c.get((q, h), ZERO), columns)
        for lane in range(32):
            q = lane >> 2
            for h in (0, 1):
                v = ZERO
                if (lane & 3) == q >> 1:  # the lane that holds element (q, q), and (q + 8, q)
                    if scale_at(s, lines[h], q) != (row0 + nxt[lane] + h * RG, gq[lane]):
                        raise ValueError(f"line {lines[h]}, quad {q}: the scale of (row, group) {scale_at(s, lines[h], q)}")
                    v = t.mul(gq[lane], c[q, h])
                acc[lane][h][nxt[lane]] = t.add(acc[lane][h][nxt[lane]], v)
        g0 += 8
        if g0 >= G:
            for h in (0, 1):
                rs[row0 + h * RG] = warp_sum(t, [acc[lane][h][0] for lane in range(32)])
                for lane in range(32):
                    acc[lane][h] = acc[lane][h][1:] + [ZERO]
            g0 -= G
            row0 += 1
        li += 1
        l += 1  # noqa: E741
        if l == lg:
            l = 0  # noqa: E741
            li += lg
            row0 += RG
    return rs


def scale_at(s, line, q):
    """(row, group) of the scale quad q shuffles in for a code line, from its place in the warp's scale lines."""
    if s.fmt == "W25":  # a scale line of 64 FP16 for eight code lines
        index = 64 * (line // 8) + 2 * (4 * (line & 7) + (q >> 1)) + (q & 1)
    else:  # 128 bytes for sixteen
        index = 128 * (line // 16) + 4 * (2 * (line & 15) + (q >> 2)) + (q & 3)
    return divmod(index, s.groups)


def close(t, sums):
    """The tree in which `warp_sum` adds the eight sums of a row, whichever lanes hold them."""
    s = sums
    return t.add(t.add(t.add(s[0], s[1]), t.add(s[4], s[5])), t.add(t.add(s[2], s[3]), t.add(s[6], s[7])))


def in_order(t, sums):
    s = sums
    return t.add(t.add(t.add(s[0], s[1]), t.add(s[2], s[3])), t.add(t.add(s[4], s[5]), t.add(s[6], s[7])))


def batch_kernel(t, s, rows=range(16), routes=range(BATCH), consecutive=False, fused=False, sums=lambda g, G: g % 8, tree=close, window=None):
    """R4 for a tile of 16 output rows and a batch of eight routes: {(row, route): expression}.

    A lane holds the codes of rows lane/4 and lane/4 + 8, and the activations of route lane/4. The keywords are
    ways to deviate: 16 consecutive columns to an MMA, a fused multiply-add, sums by something else than the
    group's number mod 8, another tree. window: groups staged at a time, streamed class by class."""
    G = s.groups
    order = [g for start in range(0, G, window) for g in sorted(range(start, min(start + window, G)), key=lambda g: g % 8)] if window else range(G)
    part = {}
    for g in order:
        c = {}
        for u in range(s.mmas):
            at = [[16 * u + 2 * tq, 16 * u + 2 * tq + 8] if consecutive else [s.word * tq + 2 * p for p in s.pairs(u)] for tq in range(4)]
            a = [[(lane // 4 + r, 4 * s.word * g + col) for col in at[lane % 4] for r in (0, 8)] for lane in range(32)]
            b = [[(lane // 4, 4 * s.word * g + col) for col in at[lane % 4]] for lane in range(32)]
            for i in rows:
                for j in routes:
                    columns, owner = element(a, b, i, j)
                    if owner != (i, j):
                        raise ValueError(f"element ({i}, {j}) belongs to {owner}")
                    c[i, j] = t.mma(c.get((i, j), ZERO), columns)
        for (i, j), x in c.items():
            key = i, j, sums(g, G)
            old = part.get(key, ZERO)
            part[key] = t.fma(g, x, old) if fused else t.add(old, t.mul(g, x))
    return {(i, j): tree(t, [part.get((i, j, n), ZERO) for n in range(8)]) for i in rows for j in routes}


# ---- every number of rows ------------------------------------------------------------------------------------


def routing(rows, rng, trunk=True, alike=None):
    """The routes of a step as K05 groups them: [[(row, slot), …] per expert]. alike: True makes all rows pick the
    same experts, False no two the same one; otherwise they pick like the model's."""
    groups = {}
    for row in range(rows):
        n = NANO.top_k if not trunk else math.floor(MEAN_ROUTES) + (rng.random() < MEAN_ROUTES % 1)
        experts = range(n) if alike else range(row * NANO.top_k, row * NANO.top_k + n) if alike is False else rng.sample(range(LIKELY_EXPERTS), n)
        for slot, e in enumerate(experts):
            groups.setdefault(e, []).append((row, slot))
    return [groups[e] for e in sorted(groups)]


def items(groups, share):
    """The routes each work item serves."""
    return [routes[at : at + share] for routes in groups for at in range(0, len(routes), share)]


class Orders:
    """Both kernels' expressions, and what a step's routes get from them."""

    def __init__(self, stages=STAGES):
        self.terms = Terms()
        self.line = {s: line_kernel(self.terms, s) for s in stages}
        self.batch = {s: batch_kernel(self.terms, s) for s in stages}

    def by_line(self, s, groups, rows):
        """{route: the expressions of 16 output rows}, item by item. An item's routes have their own MMAs and sums."""
        sums = tuple(self.line[s][r % s.warp_rows] for r in range(16))
        return self.collect((route, sums) for item in items(groups, s.share(rows)) for route in item)

    def by_batch(self, s, groups):
        return self.collect((route, tuple(self.batch[s][r, j] for r in range(16))) for item in items(groups, BATCH) for j, route in enumerate(item))

    @staticmethod
    def collect(pairs):
        out = {}
        for route, sums in pairs:
            if route in out:
                raise ValueError(f"route {route} is served twice")
            out[route] = sums
        return out

    def equal(self, s, groups, rows):
        line, batch = self.by_line(s, groups, rows), self.by_batch(s, groups)
        return line == batch and set(line) == {route for routes in groups for route in routes}


def rows_table(orders, counts, rng):
    """(text, whether every sum is the line kernel's: not if there was none to compare). The rows of the trunk (K06),
    and of the drafter (K08)."""
    out, good = [], True
    for fmt, trunk, most in (("W25", True, STEP_ROWS), ("MXFP4", False, STEP_ROWS)):
        for rows in counts:
            if rows > most:
                continue
            stages = [s for s in orders.line if s.fmt == fmt]
            groups = routing(rows, rng, trunk)
            patterns = [groups, routing(rows, rng, trunk, alike=True), routing(rows, rng, trunk, alike=False)]
            equal = all(orders.equal(s, p, rows) for s in stages for p in patterns)
            good &= equal
            reads = [len(items(groups, s.share(rows))) / len(groups) for s in stages]
            kernel = "K06" if trunk else "K08"
            out.append([kernel, rows, sum(map(len, groups)), len(groups), *(f"{r:.2f}" for r in reads), max(map(len, groups)), "yes" if equal else "NO"])
    return table(["", "rows", "routes", "experts", "W1 reads", "W2 reads", "most routes", "R4 has the same bits"], out), good and bool(out)


# ---- numbers -------------------------------------------------------------------------------------------------

F32, F16 = struct.Struct("<f"), struct.Struct("<e")
UNIT = 48  # a product of two FP16 values, and any FP32 sum of such, is a multiple of 2^-48


def f32(x):
    """x rounded to FP32. For a sum or product of two FP32 values Python's own rounding before it does no harm."""
    return F32.unpack(F32.pack(x))[0]


def f16(x):
    return F16.unpack(F16.pack(x))[0]


def nearest(n):
    """The FP32 nearest to n · 2^-48, ties to even."""
    cut = abs(n).bit_length() - 24
    if cut > 0:
        low, half = n & ((1 << cut) - 1), 1 << (cut - 1)
        n >>= cut
        n = (n + (low > half or (low == half and n & 1))) << cut
    return math.ldexp(n, -UNIT)


def cut_to(n, bits):
    cut = abs(n).bit_length() - bits
    return n if cut <= 0 else (abs(n) >> cut << cut) * (1 if n > 0 else -1)


def units(x):
    return int(math.ldexp(x, UNIT))


def aligned(old, products):
    terms = [units(old), *map(units, products)]
    cut = max(map(abs, terms)).bit_length() - 28
    return nearest(sum(terms) if cut <= 0 else sum((abs(n) >> cut << cut) * (1 if n > 0 else -1) for n in terms))


def one_by_one(old, products):
    for p in products:
        old = f32(old + p)
    return old


# An MMA's new element from its old one and the 16 exact products, in the order of the K slots.
ROUNDINGS = {
    "exact sum, rounded to nearest": lambda old, products: nearest(units(old) + sum(map(units, products))),
    "exact sum, cut off": lambda old, products: math.ldexp(cut_to(units(old) + sum(map(units, products)), 24), -UNIT),
    "terms cut to 28 bits of the largest": aligned,
    "one addition after the other": one_by_one,
}


def fused(scale, x, total):
    exact = int(math.ldexp(scale * x, 200)) + int(math.ldexp(total, 200))
    cut = abs(exact).bit_length() - 24
    return math.ldexp(nearest(exact), UNIT - 200) if cut > 0 else math.ldexp(exact, -200)


def needed(t, wanted):
    """Every expression these are made of, parts first."""
    todo, seen = list(wanted), {ZERO}
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            n = t.nodes[i]
            todo += {"mma": n[1:2], "mul": n[2:3], "fma": n[2:4], "add": n[1:3]}[n[0]]
    return sorted(seen)


def evaluate(t, order, scales, products, rounding):
    """The FP32 value of each expression in `order` (from `needed`) for one output row and route.
    products: code · activation of each column."""
    v = {ZERO: 0.0}
    for i in order[1:]:
        n = t.nodes[i]
        if n[0] == "mma":
            v[i] = rounding(v[n[1]], [products[c] for c in n[2]])
        elif n[0] == "mul":
            v[i] = f32(scales[n[1]] * v[n[2]])
        elif n[0] == "add":
            v[i] = f32(v[n[1]] + v[n[2]])
        else:
            v[i] = fused(scales[n[1]], v[n[2]], v[n[3]])
    return v


W25_BOOK = [F16.unpack(struct.pack("<H", code))[0] for code in (0xBE0B, 0xB73F, 0x373F, 0x3E0B)]
E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1 += [-m for m in E2M1]


def random_row(s, rng):
    """(codes' values, scales) of an output row: codes at random, scales within a factor of four."""
    if s.fmt == "W25":
        return rng.choices(W25_BOOK, k=s.columns), [f16(0.02 * 2 ** rng.uniform(-1, 1)) for _ in range(s.groups)]
    return rng.choices(E2M1, k=s.columns), [2.0 ** rng.randint(-8, -6) for _ in range(s.groups)]


def random_activations(s, rng):
    return [f16(rng.gauss(0, 1)) for _ in range(s.columns)]


def variants(t, s):
    """{what a kernel may do otherwise: its expression for output row 0 and route 0}."""
    one = {"rows": range(1), "routes": range(1)}
    kernel = lambda **kw: batch_kernel(t, s, **one, **kw)[0, 0]  # noqa: E731
    return {
        "R4 as specified": kernel(),
        "R4, the activations staged 16 groups at a time, class by class": kernel(window=16),
        "sums by eighths of the columns, not by group mod 8": kernel(sums=lambda g, G: 8 * g // G),
        "the eight sums closed as ((0+1)+(2+3)) + ((4+5)+(6+7))": kernel(tree=in_order),
        "one running sum a row": kernel(sums=lambda g, G: 0),
        "a fused multiply-add of scale and group sum": kernel(fused=True),
        "16 consecutive columns to an MMA": kernel(consecutive=True),
        "all of the last three, as k_expert_gemm (prefill) does": kernel(consecutive=True, fused=True, sums=lambda g, G: 0),
    }


def variants_table(stages, samples, rng):
    t = Terms()
    counts, same = {}, {}
    for s in stages:
        reference, found = line_kernel(t, s)[0], variants(t, s)
        order = needed(t, [reference, *found.values()])
        differ = Counter()
        for n in range(samples):
            if n % 16 == 0:
                x = random_activations(s, rng)
            codes, scales = random_row(s, rng)
            products = [c * a for c, a in zip(codes, x)]
            for name, rounding in ROUNDINGS.items():
                v = evaluate(t, order, scales, products, rounding)
                differ.update((what, name) for what, i in found.items() if v[i] != v[reference])
        for what, i in found.items():
            by_model = [differ[what, name] for name in ROUNDINGS]
            same[what, s] = i == reference
            counts[what, s] = "same" if i == reference and not any(by_model) else f"{min(by_model) / samples:.0%} to {max(by_model) / samples:.0%}"
    whats = list(dict.fromkeys(what for what, _ in counts))
    return table(["", *map(str, stages)], [[what, *(counts[what, s] for s in stages)] for what in whats]), same


# ---- W1's epilogue -------------------------------------------------------------------------------------------


def rotate_in_order(v, mask):
    """k_expert_line's rotation: every output adds the 64 values one after the other."""
    out = []
    for o in range(64):
        total = 0.0
        for r, x in enumerate(v):
            total = f32(total + (-x if ((mask >> r) ^ (r & o).bit_count()) & 1 else x))
        out.append(total * 0.125)
    return out


def rotate_by_butterflies(v, mask):
    """The reference's and k_expert_gemm's (numerics::wht64_rotate)."""
    v = [-x if (mask >> i) & 1 else x for i, x in enumerate(v)]
    h = 1
    while h < 64:
        for i in range(0, 64, 2 * h):
            for j in range(i, i + h):
                v[j], v[j + h] = f32(v[j] + v[j + h]), f32(v[j] - v[j + h])
        h *= 2
    return [x / 8 for x in v]


def rotations(blocks, rng):
    """How many of the 64 · blocks outputs of W25's W1 the butterflies change: as FP32, and once rounded to FP16."""
    wide = narrow = 0
    for _ in range(blocks):
        mask = rng.getrandbits(64)
        v = [f32(f32(max(math.tanh(rng.gauss(0, 1) / 16) * 16, 0.0)) ** 2 * 0.25) for _ in range(64)]
        a, b = rotate_in_order(v, mask), rotate_by_butterflies(v, mask)
        wide += sum(x != y for x, y in zip(a, b))
        narrow += sum(f16(x) != f16(y) for x, y in zip(a, b))
    return wide, narrow


SPEC = """\
One output row and route (the names are the source's; a group is the {W25} columns with one scale, {MXFP4} in MXFP4):

  c(g)   four MMAs (MXFP4: two) from 0. MMA u of group g takes, for t = 0 to 3, columns 16t + 2u and the next one
         in K slots 2t and 2t + 1, and columns 16t + 2u + 8 and the next one in slots 2t + 8 and 2t + 9.
         (MXFP4: columns 8t + 4u and 8t + 4u + 2, each with the next one, in the same slots.)
  s(n)   for n = 0 to 7: +0, then + scale(g) · c(g) for the groups g = n, n + 8, n + 16, ... in this order; the
         product and the sum are rounded apart (__fmul_rn, then +: nvcc fuses `s += scale * c`).
  rs     ((s0 + s1) + (s4 + s5)) + ((s2 + s3) + (s6 + s7))
"""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, help=f"one number of rows (1 to {STEP_ROWS}) instead of all")
    ap.add_argument("--samples", type=int, default=64, help="sums per cell of the second table")
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    if a.rows is not None and not 1 <= a.rows <= STEP_ROWS or a.samples < 1:
        ap.error(f"a step has 1 to {STEP_ROWS} rows, and a sample at least one sum")
    rng = random.Random(a.seed)
    print(SPEC.format(W25=4 * STAGES[0].word, MXFP4=4 * STAGES[2].word))
    text, good = rows_table(Orders(), [a.rows] if a.rows else range(1, STEP_ROWS + 1), rng)
    print("Reads: how often k_expert_line reads each expert of a layer; R4 reads it once. Random routing, like the")
    print(f"model's in number; the bits were also compared with all rows on the same experts, and all on others.\n\n{text}\n")
    text, _ = variants_table(STAGES, a.samples, rng)
    print(f"What such a kernel may do otherwise. `same`: the expression is the line kernel's. Else the share of {a.samples} sums")
    print("whose bits differ, least and most over four models of an MMA's rounding [MEASURED: CPU model, random weights]:\n")
    print(text)
    wide, narrow = rotations(128, rng)
    print(f"\nW25's W1 ends with a rotation. k_expert_line adds its 64 terms in order, k_expert_gemm uses butterflies: of")
    print(f"{128 * 64:,} outputs that changes {wide:,} as FP32, and {narrow} once they are FP16 [MEASURED: the same].")
    compared = "every number of rows" if a.rows is None else "one row" if a.rows == 1 else f"{a.rows} rows"
    print(f"\nR4's sums are the line kernel's for {compared}." if good else "\nNOT THE SAME: see the first table.")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
