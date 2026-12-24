#!/usr/bin/env python3
"""Tests of k06_order.py.

`Source` runs the real k_expert_line, k_expert_batch_w1, _w2 and _mxfp4 on the CPU: their text is cut out of the sources and
compiled with g++ behind RUNNER, stand-ins for the CUDA built-ins they use. `MachineCode` compiles the files with nvcc
and looks for fused operations. Without g++ or nvcc the one or the other is skipped.
"""
import array
import contextlib
import io
import math
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k06_order as order  # noqa: E402
from k06_order import BATCH, ROUNDINGS, STAGES, ZERO, Orders, Stage, Terms, batch_kernel, close, element, evaluate, f16, f32, line_kernel, needed, routing  # noqa: E402
from lab import CUDA_CRATE, kernel_name, wait_until_quiet_flag_clears  # noqa: E402
from report import CannotMeasure, Toolchain  # noqa: E402

SHARED, SOURCE, BATCH_SOURCE, K08_SOURCE = (CUDA_CRATE / "kernels" / name for name in ("k06_experts.cuh", "k06_experts.cu", "k06_batch.cu", "k08_batch.cu"))


class Expressions(unittest.TestCase):
    def test_the_line_kernels_order(self):
        """The walk over code lines comes out as the order SPEC gives, for every row of a warp."""
        for s in STAGES:
            t = Terms()
            sums = []
            for n in range(8):
                total = ZERO
                for g in range(n, s.groups, 8):
                    c = ZERO
                    for u in range(s.mmas):
                        first = (2 * u, 2 * u + 8) if s.fmt == "W25" else (4 * u, 4 * u + 2)
                        columns = [0] * 16
                        for tq in range(4):
                            for half in (0, 1):
                                for x in (0, 1):
                                    columns[8 * half + 2 * tq + x] = 4 * s.word * g + s.word * tq + first[half] + x
                        c = t.mma(c, tuple(columns))
                    total = t.add(total, t.mul(g, c))
                sums.append(total)
            self.assertEqual(set(line_kernel(t, s)), {close(t, sums)}, str(s))

    def test_every_column_once(self):
        for s in STAGES:
            t = Terms()
            seen = [c for i in needed(t, [line_kernel(t, s)[0]]) if t.nodes[i][0] == "mma" for c in t.nodes[i][2]]
            self.assertEqual(sorted(seen), list(range(s.columns)), str(s))

    def test_r4_is_the_same_for_every_row_and_route(self):
        for s in STAGES:
            t = Terms()
            line = set(line_kernel(t, s))
            for kw in ({}, {"window": 8}, {"window": 24}):
                self.assertEqual(set(batch_kernel(t, s, **kw).values()), line, (str(s), kw))

    def test_what_is_not_the_same(self):
        t = Terms()
        for s in STAGES:
            line = line_kernel(t, s)[0]
            found = order.variants(t, s)
            self.assertEqual([i == line for i in found.values()], [True] * 2 + [False] * (len(found) - 2), str(s))

    def test_terms(self):
        t = Terms()
        a, b, c = (t.mul(g, t.mma(ZERO, (g,))) for g in range(3))
        self.assertEqual(t.add(a, b), t.add(b, a))
        self.assertNotEqual(t.add(t.add(a, b), c), t.add(a, t.add(b, c)))
        self.assertNotEqual(t.add(ZERO, a), a)  # a may be -0
        self.assertEqual(t.add(t.add(ZERO, a), ZERO), t.add(ZERO, a))
        self.assertEqual(t.add(ZERO, ZERO), ZERO)

    def test_element_refuses_a_code_that_meets_another_column(self):
        a = [[(lane // 4 + r, 2 * (lane % 4) + x) for x in (0, 8) for r in (0, 8)] for lane in range(32)]
        b = [[(lane // 4, 2 * (lane % 4) + x) for x in (0, 8)] for lane in range(32)]
        self.assertEqual(element(a, b, 9, 3), (tuple(range(16)), (9, 3)))
        b[13] = [(3, 4), (3, 10)]
        with self.assertRaisesRegex(ValueError, "K slot 2: the code of column 2 meets the activation of column 4"):
            element(a, b, 9, 3)
        self.assertEqual(element(a, b, 9, 2)[1], (9, 2))


class Launches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders = Orders()

    def test_every_number_of_rows(self):
        text, good = order.rows_table(self.orders, range(1, order.STEP_ROWS + 1), random.Random(3))
        self.assertTrue(good)
        self.assertEqual(text.count("  yes"), 32 + 32)

    def test_nothing_compared_is_not_good(self):
        for counts in ([], [order.STEP_ROWS + 1]):
            text, good = order.rows_table(self.orders, counts, random.Random(3))
            self.assertEqual((good, len(text.splitlines())), (False, 2))

    def test_a_route_out_of_step_is_seen(self):
        """One route of a full batch with a sum of its own: rows that share it lose their bits, others do not."""
        s = STAGES[1]
        broken = Orders([s])
        broken.batch[s][3, 7] = ZERO
        self.assertTrue(broken.equal(s, routing(7, random.Random(1), alike=True), 7))
        self.assertFalse(broken.equal(s, routing(8, random.Random(1), alike=True), 8))

    def test_each_route_is_served_once(self):
        s = STAGES[0]
        groups = routing(24, random.Random(5))
        self.assertEqual(sorted(self.orders.by_batch(s, groups)), sorted(r for g in groups for r in g))
        with self.assertRaisesRegex(ValueError, "twice"):
            self.orders.by_batch(s, groups + groups[:1])

    def test_routing(self):
        groups = routing(24, random.Random(2))
        self.assertEqual(max(slot for g in groups for _, slot in g), 8)
        self.assertEqual([len(g) for g in routing(24, random.Random(2), trunk=False, alike=True)], [24] * 10)
        self.assertEqual({len(g) for g in routing(24, random.Random(2), alike=False)}, {1})


class Numbers(unittest.TestCase):
    def exact(self, x):
        """x, a Fraction, to the nearest FP32, ties to even."""
        if x == 0:
            return 0.0
        e = math.floor(math.log2(abs(x))) - 30
        while abs(x) >= Fraction(2) ** (e + 24):
            e += 1
        return float(Fraction(round(x / Fraction(2) ** e)) * Fraction(2) ** e)  # round() of a Fraction: to even

    def test_nearest(self):
        rng = random.Random(4)
        for _ in range(3000):
            n = rng.getrandbits(rng.randint(1, 80)) * rng.choice((1, -1))
            if rng.random() < 0.3:  # a tie
                n = (2 * rng.getrandbits(24) + 1 | 1 << 24) << rng.randint(1, 30)
            self.assertEqual(order.nearest(n), self.exact(Fraction(n, 2**48)), n)

    def test_fused(self):
        rng = random.Random(5)
        apart = 0
        for _ in range(3000):
            scale, x, total = f16(rng.uniform(0, 0.1)), f32(rng.gauss(0, 1)), f32(rng.gauss(0, 0.1))
            fused = order.fused(scale, x, total)
            self.assertEqual(fused, self.exact(Fraction(scale) * Fraction(x) + Fraction(total)))
            apart += fused != f32(f32(scale * x) + total)
        self.assertGreater(apart, 300)

    def test_roundings(self):
        """All four agree where no rounding is needed, and the first is the exact one."""
        rng = random.Random(6)
        differ = dict.fromkeys(ROUNDINGS, 0)
        for _ in range(400):
            small = [float(rng.randint(-8, 8)) for _ in range(17)]
            self.assertEqual({f(small[0], small[1:]) for f in ROUNDINGS.values()}, {float(sum(small))})
            products = [f16(rng.gauss(0, 1)) * f16(rng.gauss(0, 1)) for _ in range(16)]
            old = f32(rng.gauss(0, 4))
            exact = self.exact(sum(map(Fraction, products)) + Fraction(old))
            for name, f in ROUNDINGS.items():
                self.assertAlmostEqual(f(old, products), exact, delta=1e-5)
                differ[name] += f(old, products) != exact
        self.assertEqual(differ.pop("exact sum, rounded to nearest"), 0)
        self.assertTrue(all(differ.values()), differ)

    def test_r4_has_the_line_kernels_bits(self):
        text, same = order.variants_table(STAGES, 4, random.Random(7))
        self.assertTrue(all(same[what, s] for what, s in same if what.startswith("R4")))
        self.assertEqual(sum("same" in line for line in text.splitlines()), 2)

    def test_rotations(self):
        rng = random.Random(8)
        mask = rng.getrandbits(64)
        v = [float(rng.randint(0, 100)) for _ in range(64)]  # exact in both orders
        out = order.rotate_in_order(v, mask)
        self.assertEqual(out, order.rotate_by_butterflies(v, mask))
        self.assertEqual(out[5], sum((-1) ** ((mask >> r & 1) + (r & 5).bit_count()) * x for r, x in enumerate(v)) / 8)
        wide, narrow = order.rotations(2, rng)
        self.assertGreater(wide, 40)
        self.assertLessEqual(narrow, wide)


# ---- the source on the CPU -----------------------------------------------------------------------------------

RUNNER = r"""
// Runs the expert kernels on the CPU. The threads of a block take turns; one stops where it has to wait for others:
// at a barrier, a shuffle and an MMA. Blocks run one after the other, so the first takes every item of the queue.
#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ucontext.h>
#include <vector>
using std::max;
using std::min;

#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__
#define __launch_bounds__(n)
#define SPK_MAX_ENTRIES 16
#define SPK_L2HINT_K06 0
#define K06_LDW(at) (*(at))

constexpr int kMostThreads = 256;
int threads, running;
struct { struct { operator uint32_t() const { return (uint32_t)running; } } x; } threadIdx;
struct { uint32_t x; } blockIdx, gridDim;
struct uint4 { uint32_t x, y, z, w; };
uint32_t smem[1 << 18];
jmp_buf thread[kMostThreads], scheduler;  // unlike swapcontext, a jump makes no system call
bool finished[kMostThreads];
void wait_a_turn() {
  if (!_setjmp(thread[running])) _longjmp(scheduler, 1);
}

int at_barrier, barriers;
void __syncthreads() {
  const int mine = barriers;
  if (++at_barrier == threads) at_barrier = 0, barriers++;
  while (barriers == mine) wait_a_turn();
}

// A shuffle or an MMA: every lane of the warp leaves its words and goes on when all have.
struct Meeting { uint32_t words[32][6]; int came = 32; } meetings[kMostThreads / 32][4];
int met[kMostThreads];
template <int N> const Meeting& meet(const uint32_t (&mine)[N]) {
  Meeting& m = meetings[running / 32][met[running]++ % 4];
  if (m.came == 32) m.came = 0;
  memcpy(m.words[running % 32], mine, sizeof mine);
  m.came++;
  while (m.came < 32) wait_a_turn();
  return m;
}

template <class To, class From> To bits(From v) { To r; static_assert(sizeof r == sizeof v); memcpy(&r, &v, sizeof r); return r; }
float __uint_as_float(uint32_t v) { return bits<float>(v); }
int __popc(uint32_t v) { return __builtin_popcount(v); }
uint32_t atomicAdd(uint32_t* at, uint32_t v) { *at += v; return *at - v; }
uint32_t __byte_perm(uint32_t x, uint32_t y, uint32_t s) {
  uint32_t r = 0;
  for (int i = 0; i < 4; i++) r |= (uint32_t)(((uint64_t)y << 32 | x) >> (8 * (s >> (4 * i) & 7)) & 255) << (8 * i);
  return r;
}
uint32_t __shfl_sync(uint32_t, uint32_t v, uint32_t lane) { const uint32_t w[1] = {v}; return meet(w).words[lane & 31][0]; }
uint32_t __shfl_xor_sync(uint32_t, uint32_t v, int o) { const uint32_t w[1] = {v}; return meet(w).words[(running % 32) ^ o][0]; }
float __shfl_xor_sync(uint32_t m, float v, int o) { return __uint_as_float(__shfl_xor_sync(m, bits<uint32_t>(v), o)); }
float __fmul_rn(float x, float y) { return x * y; }
void spk_pdl_entry() {}
template <int> uint64_t spk_l2_policy() { return 0; }
float f16_to_f32(uint16_t h) { return bits<_Float16>(h); }

// The epilogue lets the sums through: * 0.25f follows the first, and an FP16 store the second.
int upper;
float clamped_relu2_f32(float x, float) { return 4.0f * x; }
uint16_t f32_to_f16(float v) { return (uint16_t)(bits<uint32_t>(v) >> (upper ? 16 : 0)); }

// k06_order.ROUNDINGS, in its order.
int rounding;
__int128 units(float x) { return (__int128)((double)x * 0x1p48); }
int length(__int128 n) {
  const unsigned __int128 m = n < 0 ? -n : n;
  const uint64_t high = (uint64_t)(m >> 64), low = (uint64_t)m;
  return high ? 128 - __builtin_clzll(high) : low ? 64 - __builtin_clzll(low) : 0;
}
__int128 cut_off(__int128 n, int cut) { return cut <= 0 ? n : n < 0 ? -(-n >> cut << cut) : n >> cut << cut; }
float round_mma(float old, const float products[16]) {
  if (rounding == 3) {
    for (int k = 0; k < 16; k++) old += products[k];
    return old;
  }
  __int128 terms[17] = {units(old)}, sum = 0;
  int longest = length(terms[0]);
  for (int k = 0; k < 16; k++) longest = max(longest, length(terms[k + 1] = units(products[k])));
  for (const __int128 n : terms) sum += rounding == 2 ? cut_off(n, longest - 28) : n;
  if (rounding == 1) sum = cut_off(sum, length(sum) - 24);
  return (float)sum * 0x1p-48f;
}

void mma_m16n8k16(float c[4], const uint32_t a[4], const uint32_t b[2]) {
  const uint32_t w[6] = {a[0], a[1], a[2], a[3], b[0], b[1]};
  const int lane = running % 32;
  const Meeting& m = meet(w);
  for (int e = 0; e < 4; e++) {
    const int row = lane / 4 + 8 * (e / 2), col = 2 * (lane % 4) + e % 2;
    float products[16];
    for (int k = 0; k < 16; k++) {
      const uint32_t wa = m.words[4 * (row % 8) + k % 8 / 2][2 * (k / 8) + row / 8], wb = m.words[4 * col + k % 8 / 2][4 + k / 8];
      products[k] = f16_to_f32((uint16_t)(wa >> (16 * (k % 2)))) * f16_to_f32((uint16_t)(wb >> (16 * (k % 2))));
    }
    c[e] = round_mma(c[e], products);
  }
}

@SOURCE@

ExpP params;
template <void (*KERNEL)(ExpP)> void body() {
  KERNEL(params);
  finished[running] = true;
  _longjmp(scheduler, 1);
}

void launch(void (*kernel)(), uint32_t grid) {
  static std::vector<char> stacks(kMostThreads * 65536);
  gridDim.x = grid;
  for (blockIdx.x = 0; blockIdx.x < grid; blockIdx.x++) {
    std::fill(finished, finished + threads, false);
    static ucontext_t start;
    for (int t = 0; t < threads; t++) {  // to its first wait
      getcontext(&start);
      start.uc_stack.ss_sp = &stacks[t * 65536];
      start.uc_stack.ss_size = 65536;
      makecontext(&start, kernel, 0);
      running = t;
      if (!_setjmp(scheduler)) setcontext(&start);
    }
    while (!std::all_of(finished, finished + threads, [](bool f) { return f; }))
      for (int t = 0; t < threads; t++) {
        running = t;
        if (!finished[t] && !_setjmp(scheduler)) _longjmp(thread[t], 1);
      }
  }
}

template <class T> std::vector<T> take(size_t n) {
  std::vector<T> v(n);
  if (n && fread(v.data(), sizeof(T), n, stdin) != n) exit(3);
  return v;
}

int main() {
  // Any number of launches: a header, then the arrays; answers the output rows of every slot.
  uint32_t h[14];
  while (fread(h, sizeof h, 1, stdin) == 1) {
    const uint32_t fmt = h[0], stage = h[1], ep = h[2], rg = h[3], n = h[4], k = h[5], rows = h[6], top_k = h[7], experts = h[8], size = h[9], grid = h[10], slots = rows * top_k;
    rounding = h[11], upper = h[12];
    const uint32_t k_lat = stage == 2 ? n : 4;
    const auto mask = take<uint64_t>(1);
    const uint64_t codes = (uint64_t)n * k / (fmt == 0 ? 4 : 2), scales = (uint64_t)n * k / (fmt == 0 ? 32 : 32);
    const auto rec = take<uint8_t>((codes + scales) * experts);
    const auto g_size = take<int32_t>(1), g_expert = take<int32_t>(size), g_count = take<int32_t>(size), g_token = take<int32_t>(slots), g_slot = take<int32_t>(slots);
    const auto g_weight = take<float>(slots);
    const auto x = take<uint16_t>((size_t)k * (stage == 1 ? rows : slots));
    std::vector<uint16_t> hidden((size_t)slots * n);
    std::vector<float> y((size_t)slots * k_lat);
    params = ExpP{};
    params.rec = rec.data(), params.stride = codes + scales, params.off_codes = 0, params.off_scales = codes, params.x = x.data();
    params.g_size = g_size.data(), params.g_expert = g_expert.data(), params.g_count = g_count.data(), params.g_token = g_token.data(), params.g_slot = g_slot.data(), params.g_weight = g_weight.data();
    params.h = hidden.data(), params.y = y.data(), params.wht_mask = mask[0], params.clamp = 16.0f, params.n = n, params.k = k, params.k_lat = k_lat;
    params.rows = rows, params.top_k = top_k, params.slots = slots, params.n_experts = experts, params.maxg = size;
    void (*kernel)() = nullptr;
    threads = 128;
#define KERNEL(F, S, E, R) if (fmt == F && stage == S && ep == E && rg == R) kernel = body<k_expert_line<F, S, E, R>>;
    KERNEL(0, 1, 1, 2) KERNEL(0, 1, 3, 2) KERNEL(0, 2, 1, 1) KERNEL(1, 1, 1, 1) KERNEL(1, 1, 3, 1) KERNEL(1, 2, 1, 1)
    if (ep == 0 && fmt == 0) {  // the batch kernels, for [4096, 768] and [768, 4096] alone
      if (n != (stage == 1 ? kMid : kLat) || k != (stage == 1 ? kLat : kMid)) return 6;
      kernel = stage == 1 ? body<k_expert_batch_w1> : body<k_expert_batch_w2>;
      threads = stage == 1 ? 128 : kW2Threads;
    }
    if (ep == 0 && fmt == 1) {  // W1 [4096, 768] alone
      if (stage != 1 || n != kMid || k != kLat) return 6;
      kernel = body<k08::k_expert_batch_mxfp4>;
    }
    if (!kernel) return 4;
    uint32_t queue[2] = {0, 1};  // the stage's, and the other stage's, which block 0 sets back
    params.next = queue, params.other = queue + 1;
    launch(kernel, grid);
    if (queue[1]) return 5;
    if (stage == 1) fwrite(hidden.data(), 2, hidden.size(), stdout);
    else fwrite(y.data(), 4, y.size(), stdout);
  }
  return 0;
}
"""


def between(source, start, end):
    """The part of a source from `start` up to `end`."""
    text = source.read_text()
    if text.count(start) != 1 or end not in text[text.index(start) :]:
        raise AssertionError(f"{source.name} has changed: `{start}` … `{end}` is not there once")
    a = text.index(start)
    return text[a : text.index(end, a)]


class Matrix:
    """Random codes and scales of a few experts, for one stage with fewer output rows than the model's."""

    def __init__(self, s, experts, rng):
        self.s, self.mask = s, rng.getrandbits(64)
        self.rows = [[order.random_row(s, rng) for _ in range(s.rows)] for _ in range(experts)]
        self.record = b"".join(self.packed(rows) for rows in self.rows)

    def packed(self, rows):
        codes, scales = bytearray(), bytearray()
        for values, scale in rows:
            if self.s.fmt == "W25":  # a word: bytes of columns 0 2 4 6, 1 3 5 7, 8 10 12 14, 9 11 13 15
                at = [order.W25_BOOK.index(v) for v in values]
                codes += bytes(sum(at[c + b + 2 * u] << 2 * u for u in range(4)) for c in range(0, len(at), 16) for b in (0, 1, 8, 9))
                scales += struct.pack(f"<{len(scale)}e", *scale)
            else:
                at = [order.E2M1.index(v) for v in values]
                codes += bytes(at[c] | at[c + 1] << 4 for c in range(0, len(at), 2))
                scales += bytes(int(math.log2(v)) + 127 for v in scale)
        return bytes(codes + scales)


class RandomBytes:
    """Whole experts for one stage: any byte is four W25 codes or two of MXFP4, and a scale is an FP16 number from 0.5 to 2,
    or a power of two from 1/8 to 16."""

    def __init__(self, s, experts, rng):
        self.s, self.mask, self.rows = s, rng.getrandbits(64), range(experts)
        made = []
        for _ in self.rows:
            if s.fmt == "MXFP4":
                made += [rng.randbytes(s.rows * s.columns // 2), bytes(124 + (v & 7) for v in rng.randbytes(s.rows * s.groups))]
                continue
            scales = array.array("H", rng.randbytes(2 * s.rows * s.groups))
            made += [rng.randbytes(s.rows * s.columns // 4), array.array("H", [0x3800 | v & 0x07FF for v in scales]).tobytes()]
        self.record = b"".join(made)


@unittest.skipUnless(shutil.which("g++"), "no g++")
class Source(unittest.TestCase):
    """The kernels themselves, against the model's expressions and each other."""

    @classmethod
    def setUpClass(cls):
        kernel = "".join(
            between(*part)
            for part in (
                (SHARED, "enum { X_W25 = 0", "/* The two stages of a call"),
                (SOURCE, "constexpr uint32_t kLineRows", "/* The A fragment of a lane"),
                (SOURCE, "__device__ __forceinline__ float warp_sum", "struct RedP {"),
                (BATCH_SOURCE, "constexpr uint32_t kRoutes", "/* A grid of `per_sm` blocks"),
            )
        )
        kernel += f"namespace k08 {{\nuint32_t smem[1 << 18];\n{between(K08_SOURCE, 'constexpr uint32_t kRoutes', '}  // namespace')}}}\n"  # with names of k06_batch.cu
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        source, cls.program = Path(tmp.name, "run.cpp"), Path(tmp.name, "run")
        source.write_text(RUNNER.replace("@SOURCE@", kernel))
        # Rounded apart, as in the machine code: see MachineCode.
        made = subprocess.run(["g++", "-std=c++17", "-O2", "-ffp-contract=off", "-U_FORTIFY_SOURCE", "-Wno-unknown-pragmas", "-o", cls.program, source], capture_output=True, text=True)
        if made.returncode:
            raise AssertionError(f"g++ on the sources of the expert kernels:\n{made.stderr[:4000]}")

    def run_kernel(self, launches, batch=False):
        """[(matrix, groups, rows, top_k, weights, activations, rounding)] → per launch {route: FP32 values}, by
        k_expert_line or the batch kernels."""
        sent, expect = [], []
        for m, groups, rows, top_k, weights, x, rounding in launches:
            s, routes = m.s, [r for g in groups for r in g]
            slots = rows * top_k
            subs = s.rows // (4 * s.warp_rows)
            grid = min(max(len(routes) * subs, 1), 24)
            pad = [0] * (slots - len(routes))
            for upper in (0, 1) if s.which == 1 else (0,):
                kernel = (0, 0) if batch else (s.share(rows), s.walked_together)
                sent.append(struct.pack("<14I", 0 if s.fmt == "W25" else 1, s.which, *kernel, s.rows, s.columns, rows, top_k, len(m.rows), len(groups), grid, rounding, upper, 0))
                sent.append(struct.pack("<Q", m.mask) + m.record)
                # Expert i serves group i.
                ints = [len(groups), *range(len(groups)), *map(len, groups), *(t for t, _ in routes), *pad, *(slot for _, slot in routes), *pad]
                sent.append(struct.pack(f"<{len(ints)}i{slots}f", *ints, *(weights[r] for r in routes), *pad))
                values = [v for at in (range(rows) if s.which == 1 else ((t, slot) for t in range(rows) for slot in range(top_k))) for v in x.get(at, [0.0] * s.columns)]
                sent.append(struct.pack(f"<{len(values)}e", *values))
                expect.append(slots * s.rows * (2 if s.which == 1 else 4))
        ran = subprocess.run([self.program], input=b"".join(sent), capture_output=True)
        self.assertEqual((ran.returncode, len(ran.stdout)), (0, sum(expect)), ran.stderr[:2000])
        answers = iter([ran.stdout[sum(expect[:i]) : sum(expect[: i + 1])] for i in range(len(expect))])
        out = []
        for m, groups, rows, top_k, *_ in launches:
            n = m.s.rows
            if m.s.which == 1:
                halves = [struct.unpack(f"<{rows * top_k * n}H", next(answers)) for _ in range(2)]
                values = struct.unpack(f"<{rows * top_k * n}f", b"".join(struct.pack("<HH", lo, hi) for lo, hi in zip(*halves)))
            else:
                values = struct.unpack(f"<{rows * top_k * n}f", next(answers))
            out.append({(t, slot): list(values[(t * top_k + slot) * n :][:n]) for g in groups for t, slot in g})
        return out

    def case(self, s, groups, rows, top_k, rng):
        """(matrix, groups, rows, top_k, weights, activations) with an expert per group."""
        routes = [r for g in groups for r in g]
        inputs = range(rows) if s.which == 1 else routes
        return Matrix(s, len(groups), rng), groups, rows, top_k, {r: f32(rng.uniform(0.05, 1)) for r in routes}, {i: order.random_activations(s, rng) for i in inputs}

    def by_model(self, t, sums, case, rounding, routes):
        """The same values from the expressions, with the epilogue the runner leaves in."""
        m, groups, _, _, weights, x = case
        orders = {i: needed(t, [i]) for i in set(sums)}
        out = {}
        for e, group in enumerate(groups):
            for route in group:
                if route not in routes:
                    continue
                activations, rs = x[route[0] if m.s.which == 1 else route], []
                for r, (codes, scales) in enumerate(m.rows[e]):
                    i = sums[r % len(sums)]
                    rs.append(evaluate(t, orders[i], scales, [c * a for c, a in zip(codes, activations)], rounding)[i])
                if m.s.which == 2:
                    rs = [f32(f32(v * weights[route]) * 4) for v in rs]
                elif m.s.fmt == "W25":
                    rs = [v for b in range(0, len(rs), 64) for v in order.rotate_in_order(rs[b : b + 64], m.mask)]
                out[route] = rs
        return out

    def small(self, s):
        return s._replace(rows=64 if s.which == 1 else 16)

    def test_the_model_has_the_sources_bits(self):
        """Three rows of four routes, some shared: every value, under all four roundings."""
        rng = random.Random(9)
        for s in map(self.small, STAGES):
            t = Terms()
            sums = line_kernel(t, s)
            case = self.case(s, [[(0, 0), (1, 0), (2, 0)], [(0, 1), (2, 1)], [(0, 2)], [(0, 3), (1, 1), (2, 2)], [(1, 2)], [(1, 3), (2, 3)]], 3, 4, rng)
            ran = self.run_kernel([(*case, i) for i in range(len(ROUNDINGS))])
            for got, (name, rounding) in zip(ran, ROUNDINGS.items()):
                some = [(0, 0), (1, 1), (2, 1)]
                for route, values in self.by_model(t, sums, case, rounding, some).items():
                    self.assertEqual(got[route], values, (str(s), name, route))
            self.assertNotEqual(ran[0], ran[3], str(s))  # the rounding shows in the bits, so equal bits mean something
            self.assertTrue(all(any(v) for v in ran[0].values()))

    def test_r4_has_the_sources_bits(self):
        """The same from the batch kernel's expressions, for a route in the last column of B."""
        rng = random.Random(10)
        for s in map(self.small, STAGES):
            t = Terms()
            batch = batch_kernel(t, s)
            groups = [[(row, 0) for row in range(BATCH)]]
            case = self.case(s, groups, BATCH, 1, rng)
            got = self.run_kernel([(*case, 0)])[0]
            for j in (0, BATCH - 1):
                sums = [batch[r, j] for r in range(16)]
                self.assertEqual(self.by_model(t, sums, case, ROUNDINGS["exact sum, rounded to nearest"], [(j, 0)])[j, 0], got[j, 0], (str(s), j))

    def test_the_batch_kernels_have_the_line_kernels_bits(self):
        """Whole experts, picked by one, eight and nine routes: a lone route, a full item, and one that spills over."""
        rng = random.Random(12)
        groups = [[(row, 0) for row in range(9)], [(4, 2)], [(row, 1) for row in range(8)]]
        routes = [r for g in groups for r in g]
        for s in STAGES[:3]:
            m = RandomBytes(s, len(groups), rng)
            x = {i: struct.unpack(f"<{s.columns}e", struct.pack(f"<{s.columns}e", *(rng.gauss(0, 1) for _ in range(s.columns)))) for i in (range(9) if s.which == 1 else routes)}
            launch = m, groups, 9, 3, {r: f32(rng.uniform(0.05, 1)) for r in routes}, x, 3
            (line,), (batch,) = self.run_kernel([launch]), self.run_kernel([launch], batch=True)
            self.assertEqual(set(batch), set(routes))
            for route in routes:
                self.assertEqual(batch[route], line[route], (str(s), route))
                self.assertGreater(len(set(line[route])), s.rows * 0.9)  # numbers, and not all the same
            if s.which == 1:  # the rounding is by the order inside an MMA, so it shows if columns swap places
                other, *_ = self.run_kernel([(*launch[:-1], 0)])
                self.assertNotEqual(other[0, 0], line[0, 0])

    def test_a_row_does_not_depend_on_the_others(self):
        """The source, 32 rows at once and each alone: W1 then takes another kernel."""
        rng = random.Random(11)
        for s in map(self.small, STAGES):
            rows, top_k = order.STEP_ROWS, 9 if s.fmt == "W25" else 10
            groups = routing(rows, rng, trunk=s.fmt == "W25")
            case = m, _, _, _, weights, x = self.case(s, groups, rows, top_k, rng)
            alone = []
            for row in range(rows):
                mine = [(e, slot) for e, g in enumerate(groups) for t, slot in g if t == row]
                one = Matrix.__new__(Matrix)
                size = len(m.record) // len(groups)
                one.s, one.mask, one.rows = s, m.mask, [m.rows[e] for e, _ in mine]
                one.record = b"".join(m.record[e * size :][:size] for e, _ in mine)
                inputs = {0: x[row]} if s.which == 1 else {(0, slot): x[row, slot] for _, slot in mine}
                alone.append((one, [[(0, slot)] for _, slot in mine], 1, top_k, {(0, slot): weights[row, slot] for _, slot in mine}, inputs, 3))
            together, *apart = self.run_kernel([(*case, 3), *alone])
            for row, got in enumerate(apart):
                for (_, slot), values in got.items():
                    self.assertEqual(together[row, slot], values, (str(s), row, slot))


class MachineCode(unittest.TestCase):
    def test_what_is_fused(self):
        """k_expert_line and the batch kernels round product and sum apart; `total += scale * c` as k_expert writes it is
        one FFMA."""
        nvcc = Toolchain()
        dump = Path(nvcc.nvcc).with_name("cuobjdump")
        if not Path(nvcc.nvcc).is_file() or not dump.is_file():
            self.skipTest(f"no {nvcc.nvcc} or cuobjdump")
        wait_until_quiet_flag_clears()

        def machine_code(source):
            out = Path(tmp, source.stem + ".cubin")
            nvcc.compile(source, out, "-cubin")
            return subprocess.run([dump, "-sass", out], capture_output=True, text=True, check=True).stdout

        with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as two:
            try:
                text = "".join(two.map(machine_code, (SOURCE, BATCH_SOURCE)))
            except CannotMeasure as e:
                self.fail(str(e))
        parts = re.split(r"Function : (\S+)", text)[1:]
        names = nvcc.demangle(parts[::2])
        fused = {kernel_name(name): len(re.findall(r"\bFFMA\b", code)) for name, code in zip(names, parts[1::2])}
        for fmt in (0, 1):
            self.assertEqual(fused[f"k_expert_line<{fmt},2,1,1>"], 0)
            # W1's are its epilogue's (tanhf): three routes in an item have no more than one.
            pair = 2 if fmt == 0 else 1
            self.assertEqual(fused[f"k_expert_line<{fmt},1,1,{pair}>"], fused[f"k_expert_line<{fmt},1,3,{pair}>"])
            self.assertGreaterEqual(fused[f"k_expert<{fmt},2,1>"], 4)
        self.assertEqual(fused["k_expert_batch_w2"], 0)
        # W1's epilogue fuses here too, but each of the four products of a scale group, of which a row has twelve, is there.
        products = {kernel_name(name): len(re.findall(r"\bFMUL\b", code)) for name, code in zip(names, parts[1::2])}
        self.assertGreaterEqual(products["k_expert_batch_w1"], 4 * 12)


class CommandLine(unittest.TestCase):
    def run_main(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            status = order.main([str(a) for a in args])
        return status, out.getvalue()

    def test_one_number_of_rows(self):
        status, out = self.run_main("--rows", 24, "--samples", 2)
        self.assertEqual(status, 0)
        for kernel in ("K06", "K08"):
            self.assertRegex(out, rf"(?m)^{kernel} +24 +\d+ +\d+ .* yes$")
        self.assertEqual(out.count("  yes"), 2)
        self.assertIn("a group is the 64 columns with one scale, 32 in MXFP4", out)

    def test_what_it_says_of_the_rows(self):
        """After a look at 24 rows it said that the sums are the same `for every number of rows`."""
        for args, says in ((["--rows", 24], "for 24 rows"), (["--rows", 1], "for one row"), ([], "for every number of rows")):
            status, out = self.run_main(*args, "--samples", 1)
            self.assertEqual((status, out.splitlines()[-1]), (0, f"R4's sums are the line kernel's {says}."))

    def test_says_so_if_r4_differs(self):
        real = order.batch_kernel
        self.addCleanup(setattr, order, "batch_kernel", real)
        order.batch_kernel = lambda t, s, **kw: real(t, s, **{"tree": order.in_order, **kw})
        status, out = self.run_main("--rows", 3, "--samples", 1)
        self.assertEqual(status, 1)
        self.assertRegex(out, r"(?m)^K06 +3 .* NO$")

    def test_refuses_rows_no_step_has(self):
        for args in (("--rows", 0), ("--rows", 33), ("--samples", 0)):
            with self.assertRaises(SystemExit):
                self.run_main(*args)


if __name__ == "__main__":
    unittest.main()
