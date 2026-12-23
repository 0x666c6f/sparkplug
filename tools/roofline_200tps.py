#!/usr/bin/env python3
"""GB10 roofline for 200 tok/s at c1: the arithmetic of docs/ADRs/ADR-012 (stdlib only, CPU only).

Usage:
    python3 -I tools/roofline_200tps.py            # every table of ADR-012, as Markdown
    python3 -I tools/roofline_200tps.py --check    # the self-checks only

Reads no file and touches no device. Byte counts are recomputed from tensor shapes with the layout
rules of docs/WEIGHT_FORMAT.md §8 (the rules tools/byte_budget.py applies to the checkpoint headers).
The step model is docs/SPEC.md §4.1. The TP = 2 terms are the split and the link model of
docs/ADRs/ADR-009 as first written (2026-12-21); the trellis records are those of docs/ADRs/ADR-010; the
lever stacks and the dense models are those of docs/V2_IDEAS.md §3.6 and §5.3.

`check()` reproduces the figures those documents publish before anything is printed, so a table can
differ from them only where it goes beyond them. Of ADR-009 these are the figures of its first version,
which ADR-012 and V2_IDEAS.md quote: 12.18 ms and 175.9 tok/s at c1, K = 2. ADR-009 as revised counts a
rank's bytes in whole 128-byte lines and its waits on one time axis, and has 12.31 ms and 174.1 tok/s with
the launch order of TP = 1; `check()` holds that figure against the revised terms too, and no table here
is made from it. Everything printed is a projection: [ROOFLINE] where
only bytes ÷ bandwidth is counted, [ESTIMATE] where launches, exchanges or an acceptance model are
added. The only measurements are the constants M1_* below, quoted from docs/M1_NOTES.md, and the rows
that say so.
"""
import argparse
import math
from dataclasses import dataclass, replace

MB = 1e6
CONSERVATIVE, PRACTICAL, DRAM, PEAK = 200e9, 225e9, 233e9, 273e9  # SPEC.md §3.1; 233: measured, CUDA_KERNELS.md §1.1
LAUNCH_S = 2.5e-6  # CUDA_KERNELS.md §1.3 [ESTIMATE]; as built the fixed part of a K03 launch is 6–11 µs
TARGET = 200.0
L2_BYTES = 25_165_824  # read from the device, CUDA_KERNELS.md §1.1
# M1 as measured on Spark A [MEASURED: M1_NOTES.md §3, §7]: exact decode, K = 0, eager, full head.
M1_TOK_S = 60.9  # warm mean of 256 tokens after a 38-token prompt; the mean step is its inverse, 16.42 ms
M1_HEAD_S = 2.078e-3  # K13 in the kernel profile
M1_K04_MAC_RATE = 3.5e13  # K04 over a prefill pass: "35 T MAC/s of the 61 the tensor core gives"


def same(got, want):
    """What the tool checks, it checks however it is run: `python3 -O` leaves every `assert` out, and --check would pass."""
    if got != want:
        raise AssertionError(f"{got}, the documents have {want}")


def near(got, want, tol):
    if not abs(got - want) <= tol:
        raise AssertionError(f"{got}, the documents have {want}")


def up(x, a):
    return (x + a - 1) // a * a


def int4(n, k):  # INT4G32_T16, 4.625 bpw
    return (n // 16) * up((k // 32) * 296, 128)


def mxfp8(n, k):  # MXFP8_T16, 8.25 bpw
    return (n // 16) * up((k // 32) * 528, 128)


def bf16(n, k):
    return n * k * 2


# ---- NemoChonk-Nano-95B-A7B, recipe w25-int4-mxfp8 (WEIGHT_FORMAT.md §8.4) ----
D, VOCAB, HID, LAT, EXPERTS = 3072, 262144, 4096, 768, 512
GDP = int4(18432, D) + bf16(96, D) + bf16(16896, 4) + int4(D, 1536)  # one GDP mixer
DSA_KV, DSA_WQB, DSA_WK = mxfp8(512, D), mxfp8(512, D), bf16(132, D)  # k and v rows of qkv_proj; indexer
DSA = mxfp8(4608, D) + mxfp8(D, 4096) + DSA_WQB + DSA_WK  # one DSA mixer
GATE, LATENT, SHARED = bf16(EXPERTS, D), mxfp8(LAT, D), int4(HID, D)  # down == up and w1 == w2 in bytes
MLP = 2 * int4(12288, D)
DENSE_TRUNK = 32 * GDP + 8 * DSA + 28 * (GATE + 2 * LATENT + 2 * SHARED) + 4 * MLP
Q2 = (VOCAB // 16) * (D // 64) * (64 * 4 + 16 * 2 * 2)
HEAD_FULL = int4(VOCAB, D)
RESCORE_ROW = 40 * (D // 32) * 296  # [ASSUMPTION: 40 candidate tiles per row], CUDA_KERNELS.md §4.2
W25_EXPERT = 2 * (HID * LAT * 2 // 8 + HID * LAT // 64 * 2)
MXFP4_EXPERT = 2 * (HID * LAT // 2 + HID * LAT // 32)
DRAFT_HEAD = int4(44800, D)
DRAFT_FIXED = int4(D, 2 * D) + DSA + GATE + 2 * LATENT + 2 * SHARED + DRAFT_HEAD
DRAFT_BOTH_RANKS = GATE + LATENT + DSA_KV + DSA_WQB + DSA_WK  # read in full by both ranks under TP = 2
GDP_STATE = 32 * 24 * 64 * 128 * 4  # recurrent state of the 32 GDP mixers, one copy
GDP_FACTORS = 32 * 55392  # lever L3: the factors of one row, CUDA_KERNELS.md K09
KV_ROW = 2048 * 528  # one row's gather in one DSA mixer
INDEX_KEY = 132
CTX = 5633  # the bench prompt
L1_PASS, L2_PASS = 36.5e6, 14.9e6  # SPEC.md §4.5: −73 MB and −29.8 MB for two draft passes
TRELLIS = {h: 393216 * h + 58880 for h in (3, 4, 5, 6, 7, 8)}  # ADR-010 record, h half-bits per weight
HYBRID_175 = (TRELLIS[3] + TRELLIS[4]) // 2  # half the routed-expert traffic at 1.5 bits, half at 2.0
MAC_ROW = 4_875_221_729  # multiply-accumulates per row, CUDA_KERNELS.md §5 [TOOL]
MAC_RATE = 1.60e13  # the baseline's average over a prefill pass, CUDA_KERNELS.md §5 [ESTIMATE]
# ADR-009 as revised, c1 at K = 2 with the launch order of TP = 1: what a rank streams in whole 128-byte lines, and
# how long it waits at the 111 exchanges of the step. Held by check(); the tables use the first version's terms.
ADR009_REVISED_RANK_BYTES, ADR009_REVISED_WAIT_S = 2181.6e6, 1.30e-3

same((DENSE_TRUNK, Q2, HEAD_FULL), (2_204_368_896, 251_658_240, 465_567_744))
same((W25_EXPERT, MXFP4_EXPERT, DRAFT_FIXED, GDP_STATE), (1_769_472, 3_342_336, 143_044_608, L2_BYTES))
same(TRELLIS[4], 1_631_744)

# Tokens per step of the baseline at K = 2 (SPEC.md §3.3): 57.14% acceptance in the step model, 52.71% live.
A2, A2_LIVE = 2.143, 2.054
# Acceptance of the baseline's drafter: (position 0, each later position given the one before).
LIVE = (0.6501, 0.6214)  # [STUDY §3.2]
BENCH = ((A2 - 1) / 1.6208, 0.6208)  # [ESTIMATE: 57.14% split by the live per-position ratio, STUDY §3.3]
DEAD_UNITS = 0.0195  # routed-expert bytes in whole tiles [MEASURED: tools/dead_units.py --per-block 64, 2026-12-21]


def distinct(rows, k_mean=8.46, pool=92.0):
    """Distinct routed experts per latent MoE for a window: the occupancy model of [STUDY §2.3]."""
    return pool * (1 - math.exp(-k_mean * rows / pool))


def mean_a(k, first, later=None):
    """Tokens per step of a chain of k drafts: 1 + first·(1 + later + later² + …)."""
    later = first if later is None else later
    return 1 + sum(first * later**i for i in range(k))


@dataclass(frozen=True)
class Cfg:
    k: int = 2  # draft tokens on the longest path of the window
    rows: int = 0  # rows of the window; 0 = 1 + k (a chain)
    drafter: str = "chain"  # "chain": one MTP pass per draft token; "one-pass": one pass drafts all; "free": no weights
    full_head: bool = False
    l1: bool = False  # Q2 screen for the draft head
    l2: bool = False  # sparse-W2 copy of the drafter's experts
    l3: bool = False  # factor commit of the GDP state ring
    l4: bool = False  # launch fusion
    k_mean: float = 8.46  # mean active k (L6: 7.0)
    expert: int = W25_EXPERT  # bytes of one routed expert
    dead: float = 0.0  # share of routed-expert bytes removed with dead hidden units
    l8: float = 1.0  # bytes of shared experts and dense MLPs relative to INT4-g32
    pinned: int = 0  # bytes served by the L2 cache instead of DRAM
    pool: float = 92.0  # pool of the occupancy model; a huge pool means rows share no routed expert
    draft_scale: float = 1.0  # drafter bytes relative to the model below
    ctx: int = CTX

    @property
    def m(self):
        return self.rows or 1 + self.k

    @property
    def passes(self):
        return {"chain": self.k, "one-pass": min(self.k, 1), "free": 0}[self.drafter]


def parts(c):
    """Streamed bytes of one c1 step, by term."""
    m, passes = c.m, c.passes
    draft_rows = c.k if c.drafter == "one-pass" else 1
    draft_experts = 10 if draft_rows == 1 else 512 * (1 - math.exp(-10 * draft_rows / 512))  # [STUDY §2.3]
    per_pass = DRAFT_FIXED - (L1_PASS if c.l1 else 0) + draft_experts * MXFP4_EXPERT - (L2_PASS * draft_experts / 10 if c.l2 else 0)
    drafter_kv_rows = {"chain": m + c.k - 1 if c.k else 0, "one-pass": m if c.k else 0, "free": 0}[c.drafter]
    return {
        "dense trunk": DENSE_TRUNK - (1 - c.l8) * (28 * 2 * SHARED + 4 * MLP),
        "head": HEAD_FULL if c.full_head else Q2 + m * RESCORE_ROW,
        "routed experts": 28 * distinct(m, c.k_mean, c.pool) * c.expert * (1 - c.dead),
        "drafter": passes * per_pass * c.draft_scale,
        "GDP state": 2 * GDP_STATE + 2 * (m - 1) * GDP_FACTORS if c.l3 else (1 + m) * GDP_STATE,
        "KV gather": (8 * m + drafter_kv_rows) * KV_ROW,
        "indexer scan": (8 + passes) * c.ctx * INDEX_KEY,
        "L2 cache": -float(c.pinned),
    }


def streamed(c):
    return sum(parts(c).values())


def trunk(c):
    """The 40 blocks: the step without its head and its drafter."""
    p = parts(c)
    return streamed(c) - p["head"] - p["drafter"]


def launches(c):
    return (412 if c.l4 else 482) - (1 if c.full_head else 0) + c.passes * (19 if c.l4 else 22)


def step_s(c, bw=PRACTICAL, launch_s=LAUNCH_S):
    return streamed(c) / bw + launches(c) * launch_s


def tp2_rank_bytes(c):
    """What one rank streams: half of what splits, all of what both ranks read (ADR-009 as first written, Context)."""
    p = parts(c)
    both = 28 * GATE + 28 * LATENT + 8 * (DSA_KV + DSA_WQB + DSA_WK) + p["KV gather"] + p["indexer scan"] + c.passes * DRAFT_BOTH_RANKS
    return (streamed(c) - both) / 2 + both


def tp2_link_s(c, base_s=9.7e-6, rail=98e9 / 8):
    """The link model of ADR-009 as first written: 8.7 µs one way plus 1 µs of skew per exchange, payload on one
    98 Gb/s rail. The revised ADR-009 has no allowance for skew and counts the waits of a schedule instead."""
    draft_rows = c.k if c.drafter == "one-pass" else 1
    exchanges = 101 + 5 * c.passes
    payload = 72 * c.m * 12288 + 28 * c.m * 3072 + 1536 + c.passes * draft_rows * 40448
    return exchanges * base_s + payload / rail


def tp2_step_s(c, bw=PRACTICAL, launch_s=LAUNCH_S, base_s=9.7e-6):
    return tp2_rank_bytes(c) / bw + launches(c) * launch_s + tp2_link_s(c, base_s)


# ---- dense models, V2_IDEAS.md §5.3: INT4-g32 blocks, Q2 screen, BF16 KV rows read by every step ----
@dataclass(frozen=True)
class Dense:
    name: str
    dim: int
    blocks: int
    mlp: int
    vocab: int
    kv_heads: int = 8
    head_dim: int = 128

    @property
    def block(self):
        kv = self.kv_heads * self.head_dim
        return 2 * int4(self.dim, self.dim) + 2 * int4(kv, self.dim) + 2 * int4(self.mlp, self.dim) + int4(self.dim, self.mlp)

    @property
    def screen(self):
        return (self.vocab // 16) * (self.dim // 64) * 320

    @property
    def weights(self):
        return self.blocks * self.block + self.screen

    def kv(self, ctx):
        return ctx * self.blocks * self.kv_heads * self.head_dim * 2 * 2

    def draft(self, drafter, k):
        """(bytes, launches) of drafting. [ASSUMPTION]: a drafter block has the target's block shape.
        "chain": one block and one screen of the head per draft token (the shape of EAGLE's drafter);
        "one-pass": five blocks and one screen of the head per step (the shape DFlash publishes)."""
        if drafter == "chain":
            return k * (self.block + self.screen), k * 12
        if drafter == "one-pass":
            return 5 * self.block + self.screen, 52
        return 0.0, 0

    def step_s(self, ctx=CTX, drafter="free", k=0, bw=PRACTICAL, tp=1):
        draft_bytes, draft_launches = self.draft(drafter, k)
        n = 10 * self.blocks + 10 + draft_launches  # 10 launches per block [ASSUMPTION of V2_IDEAS.md §5.2] and 10 around them
        if tp == 1:
            return (self.weights + self.kv(ctx) + draft_bytes) / bw + n * LAUNCH_S
        exchanges = 2 * self.blocks + 1
        link = exchanges * (9.7e-6 + (1 + k) * self.dim * 4 / (98e9 / 8))
        return (self.weights + self.kv(ctx) + draft_bytes) / 2 / bw + n * LAUNCH_S + link


LLAMA_8B = Dense("Llama-3.1-8B", 4096, 32, 14336, 128256)
LLAMA_70B = Dense("Llama-3.3-70B", 8192, 80, 28672, 128256)

# ---- lever stacks ----
AS_SPECIFIED = Cfg()
LOSSLESS = Cfg(l1=True, l2=True, l3=True, l4=True)  # L1–L4: emitted tokens unchanged
V2_STACK = replace(LOSSLESS, k_mean=7.0, expert=TRELLIS[4], l8=3.5749 / 4.625)  # + L6, exl3-2.0, L8 at trellis 3.5
EVERY_LEVER = replace(V2_STACK, expert=HYBRID_175, dead=DEAD_UNITS, pinned=int(0.75 * L2_BYTES))
STACKS = [("as specified", AS_SPECIFIED), ("L1–L4", LOSSLESS), ("+ L6, exl3-2.0, L8 at 3.5 bits", V2_STACK), ("+ hybrid 1.75 bits, dead units, L2 cache pin", EVERY_LEVER)]


def check():
    """The figures SPEC.md §4, CUDA_KERNELS.md §4, ADR-009 (as first written: ADR-012 and V2_IDEAS.md quote those),
    ADR-010 and V2_IDEAS.md §3.6 and §5.3 publish."""
    a2, a2_live = A2, A2_LIVE
    k2, k0 = Cfg(), Cfg(k=0, full_head=True)
    near(streamed(k2) / MB, 4049.7, 0.05)
    same((launches(k2), launches(k0), launches(LOSSLESS)), (526, 481, 450))
    for bw, ms, tps in ((PRACTICAL, 19.31, 111.0), (PEAK, 16.15, 132.7), (CONSERVATIVE, 21.56, 99.4)):
        near(step_s(k2, bw) * 1e3, ms, 0.006)
        near(a2 / step_s(k2, bw), tps, 0.06)
    near(a2_live / step_s(k2), 106.4, 0.06)
    near((parts(k0)["dense trunk"] + parts(k0)["routed experts"] + HEAD_FULL) / MB, 3070.5, 0.15)  # the document adds three rounded terms
    near(step_s(k0) * 1e3, 15.14, 0.006)
    near(step_s(LOSSLESS) * 1e3, 18.48, 0.006)
    near(a2 / step_s(LOSSLESS), 116.0, 0.06)
    near(a2_live / step_s(LOSSLESS), 111.1, 0.1)  # the document divides by the rounded 18.48 ms
    near(tp2_rank_bytes(k2) / MB, 2147.7, 0.06)  # ADR-009 as first written
    near(tp2_step_s(k2) * 1e3, 12.18, 0.006)
    near(a2 / tp2_step_s(k2), 175.9, 0.06)
    near(1 / tp2_step_s(k0), 103.3, 0.06)
    same(101 + 5 * k2.passes, 111)  # ADR-009 as revised: the same step and exchanges, 12.31 ms and 174.1 tok/s
    revised = ADR009_REVISED_RANK_BYTES / PRACTICAL + launches(k2) * LAUNCH_S + ADR009_REVISED_WAIT_S
    near(revised * 1e3, 12.31, 0.006)
    near(a2 / revised, 174.1, 0.06)
    exl3 = replace(k2, expert=TRELLIS[4])
    near(parts(exl3)["routed experts"] / MB, 1013.4, 0.05)  # ADR-010
    near(a2 / step_s(exl3), 113.2, 0.06)
    near(a2 / tp2_step_s(LOSSLESS), 183.7, 0.06)  # V2_IDEAS.md §3.6, the lever stacks
    near(a2 / step_s(V2_STACK), 127.5, 0.15)
    near(a2 / tp2_step_s(V2_STACK), 197.8, 0.25)
    near(LLAMA_8B.weights / MB, 4199.1, 0.05)  # V2_IDEAS.md §5.3
    near(LLAMA_70B.weights / MB, 39901.6, 0.05)
    near(LLAMA_8B.step_s() * 1e3, 22.77, 0.011)
    near(LLAMA_8B.step_s(ctx=32768) * 1e3, 38.58, 0.011)
    near(LLAMA_70B.step_s() * 1e3, 187.57, 0.011)
    near(1 / LLAMA_8B.step_s(tp=2), 80.0, 0.5)  # "≈ 80 tok/s"
    near(mean_a(2, *BENCH), A2, 0.001)
    near(mean_a(2, *LIVE), A2_LIVE, 0.001)


SECTION = [0]


def heading(title):
    SECTION[0] += 1
    print(f"\n### {SECTION[0]}. {title}\n")


def table(title, head, rows):
    heading(title)
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def f1(x):
    return f"{x:,.1f}"


def f2(x):
    return f"{x:,.2f}"


def p3(p):
    return "—" if p is None else f"{p:.3f}"


def best_chain(base, first, later, tp, drafter="chain", kmax=15, roofline=False):
    """The k that maximises tok/s for an acceptance model, with the tok/s and the mean_a it gives.
    kmax = 15 is a window of 16 rows: two 8-row activation operands (CUDA_KERNELS.md §2).
    roofline: bytes ÷ the measured DRAM bound only — no launch cost, no exchange cost."""
    best = None
    for k in range(0, kmax + 1):
        c = replace(base, k=k, drafter=drafter)
        a = mean_a(k, first, later)
        if roofline:
            t = (streamed(c) if tp == 1 else tp2_rank_bytes(c)) / DRAM
        else:
            t = step_s(c) if tp == 1 else tp2_step_s(c)
        if best is None or a / t > best[1]:
            best = (k, a / t, a, t)
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="run the self-checks and print nothing else")
    args = ap.parse_args()
    check()
    SECTION[0] = 0
    if args.check:
        print("roofline_200tps: self-checks passed")
        return

    print("# GB10 roofline for 200 tok/s at c1 (tools/roofline_200tps.py)")
    print("\nEvery number below is a projection, except the rows marked [MEASURED]; the self-checks passed.")

    m1_bw = streamed(Cfg(k=0, full_head=True)) * M1_TOK_S  # the effective bandwidth of M1's exact decode step
    table(
        "Budget: bytes per emitted token at 200 tok/s",
        ["Effective bandwidth of the step", "GB/s", "MB per emitted token"],
        [
            (f"M1 as measured: 3,135.3 MB in {1e3 / M1_TOK_S:.2f} ms [MEASURED: M1_NOTES.md §3]", f1(m1_bw / 1e9), f1(m1_bw / TARGET / MB)),
            ("conservative bandwidth", "200.0", f1(CONSERVATIVE / TARGET / MB)),
            ("the K = 2 design: 4,049.7 MB in 19.31 ms", f1(streamed(Cfg()) / step_s(Cfg()) / 1e9), f1(streamed(Cfg()) / step_s(Cfg()) / TARGET / MB)),
            ("practical bandwidth, no residual", "225.0", f1(PRACTICAL / TARGET / MB)),
            ("measured DRAM bound, no residual", "233.0", f1(DRAM / TARGET / MB)),
            ("peak bandwidth, never observed", "273.0", f1(PEAK / TARGET / MB)),
        ],
    )

    a2 = A2
    k0 = Cfg(k=0, full_head=True)
    rows = [("M1 as measured, K = 0, eager [MEASURED: M1_NOTES.md §3]", f1(streamed(k0) / MB), f2(1e3 / M1_TOK_S), "1.000", f1(M1_TOK_S), f1(streamed(k0) / MB), f2(TARGET / M1_TOK_S))]
    for name, c, a, t in (
        ("K = 0 as specified", k0, 1.0, step_s(k0)),
        ("K = 2 as specified", Cfg(), a2, step_s(Cfg())),
        ("K = 2, L1–L4", LOSSLESS, a2, step_s(LOSSLESS)),
        ("K = 2, L1–L4, no residual at 233 GB/s [ROOFLINE]", LOSSLESS, a2, streamed(LOSSLESS) / DRAM),
        ("K = 2, the lever stack of V2_IDEAS §3.6", V2_STACK, a2, step_s(V2_STACK)),
    ):
        rows.append((name, f1(streamed(c) / MB), f2(t * 1e3), f"{a:.3f}", f1(a / t), f1(streamed(c) / a / MB), f2(TARGET * t / a)))
    for name, c in (("TP = 2, K = 2 as specified", Cfg()), ("TP = 2, K = 2, L1–L4", LOSSLESS), ("TP = 2, K = 2, the lever stack of V2_IDEAS §3.6", V2_STACK)):
        t = tp2_step_s(c)
        rows.append((name, f1(tp2_rank_bytes(c) / MB), f2(t * 1e3), f"{a2:.3f}", f1(a2 / t), f1(tp2_rank_bytes(c) / a2 / MB), f2(TARGET * t / a2)))
    table("Where NemoChonk-Nano stands (225 GB/s unless stated; 57.14% acceptance at K = 2)", ["Configuration", "MB streamed (per rank)", "Step ms", "mean_a", "tok/s", "MB per emitted token", "× missing to 200"], rows)

    for title, base in (("Chains of K drafts, MTP drafter run K times, L1–L4", LOSSLESS), ("The same with every byte lever at its estimate", EVERY_LEVER)):
        rows = []
        for k in (0, 1, 2, 3, 4, 5, 6, 7, 8):
            c = replace(base, k=k)
            p, t1, t2 = parts(c), step_s(c), tp2_step_s(c)
            rows.append((k, 1 + k, f1(p["routed experts"] / MB), f1(p["drafter"] / MB), f1(streamed(c) / MB), launches(c), f2(t1 * 1e3), f2(TARGET * t1), f2(t2 * 1e3), f2(TARGET * t2), f2(mean_a(k, *LIVE)), f2(mean_a(k, *BENCH)), f2(mean_a(k, 0.75)), f2(mean_a(k, 0.85))))
        table(
            title + " (225 GB/s)",
            ["K", "Rows", "Routed experts MB", "Drafter MB", "Streamed MB", "Launches", "Step ms, one Spark", "mean_a needed for 200", "Step ms, TP = 2", "mean_a needed for 200", "mean_a: live", "bench", "p = 0.75", "p = 0.85"],
            rows,
        )

    rows = []
    budget = PRACTICAL / TARGET
    for m in (1, 2, 3, 4, 6, 8, 12):
        c0, c1 = replace(LOSSLESS, rows=m, k=m - 1, drafter="free"), replace(LOSSLESS, rows=m + 1, k=m, drafter="free")
        row = streamed(c1) - streamed(c0)
        experts = parts(c1)["routed experts"] - parts(c0)["routed experts"]
        other = row - experts
        draft_pass = parts(replace(LOSSLESS, k=1))["drafter"]
        sib = lambda w: (1 - w) * 28 * distinct(1) * W25_EXPERT + other
        rows.append((f"{m} → {m + 1}", f1(experts / MB), f1(row / MB), f"{row / budget:.2f}", f"{(row + draft_pass) / budget:.2f}", f1(sib(0.5) / MB), f"{sib(0.5) / budget:.2f}", f1(sib(0.8) / MB), f"{sib(0.8) / budget:.2f}"))
    table(
        "What one more verified row costs (MoE, one Spark, L1–L4) and the path probability π that pays for it at 200 tok/s",
        ["Rows", "New routed experts MB", "Row MB", "π needed", "π needed with its own MTP pass", "Row MB if 50% co-routed", "π needed", "Row MB if 80% co-routed", "π needed"],
        rows,
    )

    rows = []
    for name, f in (
        ("L1–L4 (reference)", lambda c: c),
        ("L6: mean active k 8.46 → 7.0", lambda c: replace(c, k_mean=7.0)),
        ("routed experts at trellis 2.0 bits (2.0749 bpw)", lambda c: replace(c, expert=TRELLIS[4])),
        ("routed experts hybrid, half at 1.5 and half at 2.0 bits (1.8249 bpw)", lambda c: replace(c, expert=HYBRID_175)),
        ("routed experts at trellis 1.5 bits (1.5749 bpw)", lambda c: replace(c, expert=TRELLIS[3])),
        ("dead hidden units removed: 1.95% of routed-expert bytes", lambda c: replace(c, dead=DEAD_UNITS)),
        ("L8 at trellis 3.5 bits: shared experts and dense MLPs", lambda c: replace(c, l8=3.5749 / 4.625)),
        ("L2 cache holds 75% of its size in hot bytes", lambda c: replace(c, pinned=int(0.75 * L2_BYTES))),
        ("L2 cache holds its whole size [ROOFLINE bound]", lambda c: replace(c, pinned=L2_BYTES)),
        ("every row routes like row 0 [ROOFLINE bound of co-routing]", lambda c: replace(c, expert=W25_EXPERT * distinct(1) / distinct(c.m))),
    ):
        cells = [name]
        for k in (2, 6):
            ref, c = replace(LOSSLESS, k=k), f(replace(LOSSLESS, k=k))
            cells += [f1((streamed(c) - streamed(ref)) / MB), f2((step_s(c) - step_s(ref)) * 1e3), f"{(step_s(ref) / step_s(c) - 1) * 100:+.1f}%"]
        rows.append(cells)
    table("Byte levers on the MoE path, one at a time on top of L1–L4 (one Spark, 225 GB/s)", ["Lever", "Δ MB at K = 2", "Δ ms", "Δ tok/s", "Δ MB at K = 6", "Δ ms", "Δ tok/s"], rows)

    rows = []
    for name, base in STACKS:
        for tp in (1, 2):
            cells = [name, "one Spark" if tp == 1 else "TP = 2"]
            for first, later, drafter in ((*LIVE, "chain"), (*BENCH, "chain"), (0.75, 0.75, "chain"), (0.85, 0.85, "chain"), (0.75, 0.75, "one-pass"), (0.85, 0.85, "one-pass"), (0.90, 0.90, "one-pass")):
                k, tps, a, _ = best_chain(base, first, later, tp, drafter)
                cells.append(f"{tps:.1f} (K = {k}, {a:.2f})")
            rows.append(cells)
    table(
        "Best chain per acceptance model: tok/s (K, mean_a) at 225 GB/s",
        ["Levers", "Machines", "MTP as measured live", "MTP as benched", "chained, p = 0.75", "chained, p = 0.85", "one pass, p = 0.75", "one pass, p = 0.85", "one pass, p = 0.90"],
        rows,
    )

    rows = []
    for name, base in STACKS:
        for tp in (1, 2):
            cells = [name, "one Spark" if tp == 1 else "TP = 2"]
            for k, drafter in ((2, "chain"), (3, "chain"), (4, "chain"), (6, "chain"), (8, "chain"), (4, "one-pass"), (8, "one-pass")):
                c = replace(base, k=k, drafter=drafter)
                cells.append(f2(TARGET * (step_s(c) if tp == 1 else tp2_step_s(c))))
            rows.append(cells)
    table("mean_a a step needs for 200 tok/s (225 GB/s)", ["Levers", "Machines", "K = 2", "K = 3", "K = 4", "K = 6", "K = 8", "K = 4, one pass", "K = 8, one pass"], rows)

    def acceptance_needed(base, tp, drafter):
        """The smallest constant per-position acceptance whose best chain reaches the target."""
        lo, hi = 0.0, 0.999
        if best_chain(base, hi, hi, tp, drafter)[1] < TARGET:
            return None
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (lo, mid) if best_chain(base, mid, mid, tp, drafter)[1] >= TARGET else (mid, hi)
        return hi, best_chain(base, hi, hi, tp, drafter)

    rows = []
    for name, base in STACKS:
        for tp in (1, 2):
            cells = [name, "one Spark" if tp == 1 else "TP = 2"]
            for drafter in ("chain", "one-pass", "free"):
                got = acceptance_needed(base, tp, drafter)
                cells.append("—" if got is None else f"{got[0]:.3f} (K = {got[1][0]}, {got[1][2]:.2f})")
            rows.append(cells)
    table(
        "Per-position acceptance p a drafter needs for 200 tok/s at its best K ≤ 15: p (K, mean_a), 225 GB/s",
        ["Levers", "Machines", "MTP block run K times", "one pass of the MTP block's size", "drafts that stream no weights"],
        rows,
    )

    rows = []
    for k in (4, 8, 11, 15):
        c = replace(LOSSLESS, k=k, drafter="one-pass")
        rows.append((k, f1(parts(c)["drafter"] / MB), f1(parts(replace(c, drafter="chain"))["drafter"] / MB), f1(streamed(c) / MB), f2(step_s(c) * 1e3), f2(tp2_step_s(c) * 1e3)))
    table(
        "The one-pass drafter of these tables: one pass of a block of the MTP block's shape over K rows (L1–L4, 225 GB/s)",
        ["K", "Drafter MB, one pass", "Drafter MB, MTP run K times", "Streamed MB", "Step ms, one Spark", "Step ms, TP = 2"],
        rows,
    )

    rows = []
    for name, base in (STACKS[1], STACKS[3]):
        for tp in (1, 2):
            for p in (0.75, 0.80, 0.85, 0.90):
                cells = [name, "one Spark" if tp == 1 else "TP = 2", f"{p:.2f}"]
                for scale in (1.0, 2.0, 3.0):
                    k, tps, a, _ = best_chain(replace(base, draft_scale=scale), p, p, tp, "one-pass")
                    cells.append(f"{tps:.1f} (K = {k})")
                rows.append(cells)
    table(
        "A one-pass drafter of one, two and three times those bytes: tok/s at its best K ≤ 15 (225 GB/s)",
        ["Levers", "Machines", "p", "drafter bytes × 1", "× 2", "× 3"],
        rows,
    )

    rows = []
    for name, base in (STACKS[1], STACKS[3]):
        for tp in (1, 2):
            for label, p, drafter in (("MTP run K times", 0.85, "chain"), ("one pass", 0.80, "one-pass"), ("one pass", 0.85, "one-pass"), ("one pass", 0.90, "one-pass")):
                cells = [name, "one Spark" if tp == 1 else "TP = 2", label, f"{p:.2f}"]
                for kmax in (7, 15):
                    k, tps, a, _ = best_chain(base, p, p, tp, drafter, kmax=kmax)
                    cells.append(f"{tps:.1f} (K = {k})")
                rows.append(cells)
    table(
        "What the 8-row activation operand costs: best K ≤ 7 (one operand) against best K ≤ 15 (two operands, weights still streamed once)",
        ["Levers", "Machines", "Drafter", "p", "K ≤ 7", "K ≤ 15"],
        rows,
    )

    heads = (
        ("one Spark, L1–L4, one-pass drafter, p = 0.85, K = 11", replace(LOSSLESS, k=11, drafter="one-pass"), 1, (0.85, 0.85)),
        ("TP = 2, L1–L4, MTP as benched, K = 3", replace(LOSSLESS, k=3), 2, BENCH),
        ("TP = 2, the lever stack of V2_IDEAS §3.6, MTP as benched, K = 3", replace(V2_STACK, k=3), 2, BENCH),
    )
    rows = []
    for name, f in (
        ("as modelled", lambda c, tp, acc: (c, {}, acc)),
        (
            f"streaming and launches together at {m1_bw / 1e9:.1f} GB/s: the effective bandwidth of M1's exact decode step [MEASURED]",
            lambda c, tp, acc: (c, {"bw": m1_bw, "launch_s": 0.0}, acc),
        ),
        ("190 GB/s: the FP16 INT4 path as measured for more than one row", lambda c, tp, acc: (c, {"bw": 190e9}, acc)),
        ("conservative bandwidth, 200 GB/s", lambda c, tp, acc: (c, {"bw": CONSERVATIVE}, acc)),
        ("the measured DRAM bound, 233 GB/s", lambda c, tp, acc: (c, {"bw": DRAM}, acc)),
        ("a launch costs 5 µs inside the graph", lambda c, tp, acc: (c, {"launch_s": 5e-6}, acc)),
        ("rows of a window share no routed expert", lambda c, tp, acc: (replace(c, pool=1e12), {}, acc)),
        ("the drafter streams twice the bytes", lambda c, tp, acc: (replace(c, draft_scale=2.0), {}, acc)),
        ("the drafter streams three times the bytes", lambda c, tp, acc: (replace(c, draft_scale=3.0), {}, acc)),
        ("acceptance 5 points lower at every position", lambda c, tp, acc: (c, {}, (acc[0] - 0.05, acc[1] - 0.05))),
        ("an exchange costs 27 µs: three times ADR-009's 8.7 µs, plus its 1 µs of skew", lambda c, tp, acc: (c, {"base_s": 27e-6} if tp == 2 else {}, acc)),
    ):
        cells = [name]
        for _, c, tp, acc in heads:
            c2, kw, acc2 = f(c, tp, acc)
            t = step_s(c2, **kw) if tp == 1 else tp2_step_s(c2, **kw)
            cells.append(f1(mean_a(c2.k, *acc2) / t))
        rows.append(cells)
    table("Sensitivity of three configurations near 200 tok/s (tok/s, K held)", ["If…"] + [h[0] for h in heads], rows)

    rows = []
    for name, base in STACKS:
        for tp in (1, 2):
            cells = [name, "one Spark" if tp == 1 else "TP = 2"]
            for first, later, drafter in ((*LIVE, "chain"), (*BENCH, "chain"), (0.75, 0.75, "one-pass"), (0.85, 0.85, "one-pass")):
                k, tps, a, _ = best_chain(base, first, later, tp, drafter, roofline=True)
                cells.append(f"{tps:.1f} (K = {k})")
            rows.append(cells)
    table(
        "Ceilings [ROOFLINE]: bytes ÷ 233 GB/s, no launch cost, no exchange cost, best K ≤ 15",
        ["Levers", "Machines", "MTP as measured live", "MTP as benched", "one pass, p = 0.75", "one pass, p = 0.85"],
        rows,
    )

    rows = []
    for a in (1.0, 2.143, 3.0, 4.0, 5.0, 6.0, 6.5):
        cells = [f"{a:.3f}".rstrip("0").rstrip(".")]
        for bw in (PRACTICAL, DRAM):
            eq = a * bw / TARGET  # bytes the step may stream, launches counted as bytes
            cells.append(f1((eq - 330 * LAUNCH_S * bw) / MB))
        cells.append(f1((a * PRACTICAL / TARGET - 330 * LAUNCH_S * PRACTICAL) * 8 / 4.625 / 1e9))
        rows.append(cells)
    table("Dense models: bytes a step may stream at 200 tok/s (330 launches, as for 32 blocks)", ["mean_a", "MB per step at 225 GB/s", "MB per step at 233 GB/s", "≈ parameters at 4.625 bpw, 10⁹, with no KV rows and no drafter"], rows)

    rows = []
    for model in (LLAMA_8B, LLAMA_70B):
        for ctx in (CTX, 32768):
            t0 = model.step_s(ctx)
            cells = [model.name, f"{ctx:,}", f1((model.weights + model.kv(ctx)) / MB), f2(t0 * 1e3), f1(1 / t0), f2(TARGET * t0)]
            for drafter, k in (("chain", 6), ("chain", 8), ("chain", 12), ("one-pass", 12)):
                cells.append(f2(TARGET * model.step_s(ctx, drafter, k)))
            cells.append(f2(TARGET * model.step_s(ctx, "one-pass", 12, tp=2)))
            rows.append(cells)
    table(
        "Dense models at c1 (INT4-g32, Q2 screen, BF16 KV rows, 225 GB/s): tok/s at K = 0 and the mean_a 200 tok/s needs",
        ["Model", "Context", "MB per step", "Step ms, K = 0", "tok/s, K = 0", "mean_a needed, free drafts", "chained drafter, K = 6", "chained, K = 8", "chained, K = 12", "one-pass drafter, K = 12", "one pass, K = 12, TP = 2"],
        rows,
    )

    def constant_p(tau, k):
        """The constant per-position acceptance of a chain of k drafts whose mean_a is tau, None if no chain of k has it."""
        lo, hi = 0.0, 1.0
        if tau > 1 + k:
            return None
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if mean_a(k, mid, mid) < tau else (lo, mid)
        return hi

    rows = []
    for name, tau, drafter, k in (
        ("EAGLE-3, Llama-3.1-8B, mean of five tasks (arXiv 2503.01840v3, Table 1)", 6.23, "chain", 8),
        ("EAGLE-3, Qwen3-8B, tree of 60 (arXiv 2602.06036v1, Table 1)", 3.40, "chain", 8),
        ("DFlash, Qwen3-8B, mean of seven tasks (same table)", 6.49, "one-pass", 15),
        ("DFlash, Qwen3-8B, MT-Bench (same table)", 4.24, "one-pass", 15),
        ("DFlash, Qwen3-Coder-30B-A3B, LiveCodeBench (same paper, Table 3)", 6.42, "one-pass", 15),
    ):
        cells = [name, f2(tau), drafter, k, p3(constant_p(tau, k))]
        for ctx in (CTX, 32768):
            cells.append(f1(tau / LLAMA_8B.step_s(ctx, drafter, k)))
        cells.append(f1(tau / LLAMA_8B.step_s(CTX, drafter, k, tp=2)))
        rows.append(cells)
    table(
        "A dense model of Llama-3.1-8B's size at acceptance lengths published for other machines: tok/s",
        ["Published acceptance length", "tokens per cycle", "Drafter costed as", "K", "constant p with the same mean_a", "5,633 tokens", "32,768 tokens", "5,633 tokens, TP = 2"],
        rows,
    )

    rows = []
    for name, c, bw, tp in (
        ("K = 0 as specified", Cfg(k=0, full_head=True), PRACTICAL, 1),
        ("K = 0 as specified", Cfg(k=0, full_head=True), DRAM, 1),
        ("K = 2, L1–L4", LOSSLESS, PRACTICAL, 1),
        ("K = 2, L1–L4", LOSSLESS, DRAM, 1),
        ("K = 4, L1–L4", replace(LOSSLESS, k=4), PRACTICAL, 1),
        ("K = 2, every byte lever", EVERY_LEVER, PRACTICAL, 1),
        ("K = 2, L1–L4, TP = 2", LOSSLESS, PRACTICAL, 2),
        ("K = 4, L1–L4, TP = 2", replace(LOSSLESS, k=4), PRACTICAL, 2),
    ):
        n = (412 if c.l4 else 482) - 6
        if tp == 1:
            stream_us, fixed_us = trunk(c) / bw / 40 * 1e6, n * LAUNCH_S / 40 * 1e6
        else:
            both = 28 * (GATE + LATENT) + 8 * (DSA_KV + DSA_WQB + DSA_WK) + 8 * c.m * KV_ROW + 8 * c.ctx * INDEX_KEY  # read by both ranks
            rank_trunk = (trunk(c) - both) / 2 + both
            stream_us, fixed_us = rank_trunk / bw / 40 * 1e6, (n * LAUNCH_S + 100 * 9.7e-6 + (72 * c.m * 12288 + 28 * c.m * 3072) / (98e9 / 8)) / 40 * 1e6
        per_rank = trunk(c) / 40 if tp == 1 else rank_trunk / 40
        fit = (300 - fixed_us) * 1e-6 * bw  # what a rank streams in the time that is left; a block has what both read only once
        rows.append((name, f"{bw / 1e9:.0f}", f1(trunk(c) / 40 / MB), f1(stream_us), f1(fixed_us), f1(stream_us + fixed_us), f1((fit if tp == 1 else 2 * fit - both / 40) / MB), f1(per_rank / 300e-6 / 1e9)))
    table(
        "The trunk per block (mean over 40 blocks) against 300 µs",
        ["Configuration", "GB/s", "MB per block", "Streaming µs", "Launches and exchanges µs", "µs per block", "MB per block that fit in 300 µs", "GB/s a rank needs for 300 µs with no residual at all"],
        rows,
    )

    rows = []
    for k in (0, 2, 3, 4, 6, 8):
        cells = [k]
        for drafter in ("chain", "one-pass"):
            c = replace(LOSSLESS, k=k, drafter=drafter)
            rest = (parts(c)["head"] + parts(c)["drafter"]) / PRACTICAL + (launches(c) - (412 - 6)) * LAUNCH_S
            t = 40 * 300e-6 + rest
            cells += [f2(t * 1e3), f2(TARGET * t)]
        cells += [f2(mean_a(k, *BENCH)), f2(mean_a(k, 0.75, 0.75)), f2(mean_a(k, 0.85, 0.85))]
        rows.append(cells)
    table(
        "If every block of the trunk took 300 µs whatever the window: the step and the mean_a 200 tok/s needs (head and drafter at 225 GB/s, L1–L4)",
        ["K", "Step ms, MTP run K times", "mean_a needed", "Step ms, one-pass drafter", "mean_a needed", "mean_a: MTP as benched", "p = 0.75", "p = 0.85"],
        rows,
    )

    heading("Tensor-core work of a window")
    for m in (3, 5, 9, 16):
        print(
            f"- {m} rows: {m * MAC_ROW / MAC_RATE * 1e3:.2f} ms at the baseline's average prefill rate of 1.60 × 10¹³ MAC/s [ESTIMATE], "
            f"{m * MAC_ROW / M1_K04_MAC_RATE * 1e3:.2f} ms at the 3.5 × 10¹³ MAC/s of K04 in prefill [MEASURED: M1_NOTES.md §7]"
        )

    heading("Other figures ADR-011 and ADR-012 quote")
    k2, low = Cfg(), LOSSLESS
    k0 = Cfg(k=0, full_head=True)
    m1_step = 1 / M1_TOK_S
    t_low, t_k3 = step_s(low), step_s(replace(low, k=3))
    tp_k2, tp_k3 = tp2_step_s(low), tp2_step_s(replace(low, k=3))
    tp_stream = tp2_rank_bytes(replace(low, k=3)) / PRACTICAL

    def needed(scale):
        got = acceptance_needed(replace(low, draft_scale=scale), 1, "one-pass")
        return p3(got and got[0])

    screen6 = replace(low, k=6)
    lines = [
        f"M1's exact decode step [MEASURED: M1_NOTES.md §3]: {M1_TOK_S} tok/s, {m1_step * 1e3:.2f} ms for {streamed(k0) / MB:,.1f} MB, an effective bandwidth of {m1_bw / 1e9:.1f} GB/s; "
        f"its residual against bytes ÷ 233 GB/s is {(m1_step - streamed(k0) / DRAM) * 1e3:.2f} ms, {(m1_step - streamed(k0) / DRAM) / m1_step:.1%} of the step (the K = 0 design: {(step_s(k0) - streamed(k0) / DRAM) / step_s(k0):.1%})",
        f"the K = 2 step at M1's effective bandwidth: {streamed(k2) / m1_bw * 1e3:.2f} ms, {A2 / (streamed(k2) / m1_bw):.1f} tok/s; with L1–L4 {A2 / (streamed(low) / m1_bw):.1f}",
        f"time per emitted token of the K = 2 design with L1–L4: {t_low / A2 * 1e3:.2f} ms at bench acceptance, {t_low / A2_LIVE * 1e3:.2f} ms live; at 200 tok/s: 5.00 ms = {PRACTICAL * 5e-3 / MB:,.0f} MB at 225 GB/s",
        f"K = 2 with L1–L4 at live acceptance: {A2_LIVE / t_low:.1f} tok/s; K = 3: {mean_a(3, *LIVE) / t_k3:.1f} ({(mean_a(3, *LIVE) / t_k3) / (A2_LIVE / t_low) - 1:+.1%}); under TP = 2: {A2_LIVE / tp_k2:.1f} and {mean_a(3, *LIVE) / tp_k3:.1f} ({(mean_a(3, *LIVE) / tp_k3) / (A2_LIVE / tp_k2) - 1:+.1%})",
        f"mean_a of an endless chain of the shipped drafter: {1 + LIVE[0] / (1 - LIVE[1]):.2f} live, {1 + BENCH[0] / (1 - BENCH[1]):.2f} bench",
        f"path probability of the shipped drafter's drafts, live: {LIVE[0]:.2f} and {LIVE[0] * LIVE[1]:.2f}",
        f"one MTP pass: {parts(replace(k2, k=1))['drafter'] / MB:.1f} MB as specified, {parts(replace(low, k=1))['drafter'] / MB:.1f} MB with levers L1 and L2",
        f"per-position acceptance a one-pass drafter needs on one Spark with L1–L4 at 1, 2 and 3 times its bytes: {needed(1)}, {needed(2)}, {needed(3)}",
        f"the screen of the LM head at half its bytes: −{Q2 / 2 / MB:.1f} MB, {t_low / (t_low - Q2 / 2 / PRACTICAL) - 1:+.1%} at K = 2, {step_s(screen6) / (step_s(screen6) - Q2 / 2 / PRACTICAL) - 1:+.1%} at K = 6; with no screen at all {t_low / (t_low - Q2 / PRACTICAL) - 1:+.1%}",
        f"a draft shortlist of 16,384 rows instead of 44,800, screened: −{(DRAFT_HEAD - L1_PASS) * (1 - 16384 / 44800) / MB:.1f} MB per pass",
        f"step residual against bytes ÷ 233 GB/s: {(step_s(k2) - streamed(k2) / DRAM) / step_s(k2):.1%} of the K = 2 step as specified, {(t_low - streamed(low) / DRAM) / t_low:.1%} with L1–L4 ({(t_low - streamed(low) / DRAM) * 1e3:.2f} ms); effective bandwidth {streamed(k2) / step_s(k2) / 1e9:.1f} and {streamed(low) / t_low / 1e9:.1f} GB/s; at a bandwidth of 200 GB/s {streamed(low) / step_s(low, CONSERVATIVE) / 1e9:.1f}",
        "fusing 450 launches down to 300: " + ", ".join(f"{1 / (1 - 150 * c / (streamed(low) / PRACTICAL + 450 * c)) - 1:+.1%} if a launch costs {c * 1e6:g} µs" for c in (1e-6, 2.5e-6, 5e-6)),
        f"10 µs per MoE block: {28 * 10e-6 * 1e3:.2f} ms per step, {t_low / (t_low - 28 * 10e-6) - 1:+.1%}",
        f"TP = 2, K = 3, L1–L4: step {tp_k3 * 1e3:.2f} ms, of which {(tp_k3 - tp_stream) * 1e3:.2f} ms are launches and exchanges; 200 tok/s needs {(tp_k3 - mean_a(3, *BENCH) / TARGET) / (tp_k3 - tp_stream):.0%} of that removed at bench acceptance, {(tp_k3 - mean_a(3, *LIVE) / TARGET) / (tp_k3 - tp_stream):.0%} at live",
        "ceiling of one Spark with every byte lever and the shipped drafter at the 273 GB/s peak [ROOFLINE]: " + " and ".join(f"{best_chain(EVERY_LEVER, *acc, 1, roofline=True)[1] * PEAK / DRAM:.1f}" for acc in (LIVE, BENCH)) + " tok/s",
        f"K = 0 with every block at 300 µs and the full head at 233 GB/s: {1 / (40 * 300e-6 + HEAD_FULL / DRAM):.1f} tok/s; at the DRAM bound a K = 0 block streams for {trunk(Cfg(k=0, full_head=True)) / 40 / DRAM * 1e6:.1f} µs, which leaves {300 - trunk(Cfg(k=0, full_head=True)) / 40 / DRAM * 1e6:.1f} µs for {(482 - 6) / 40:.1f} launches",
        f"M1 as measured, per block: {(m1_step - M1_HEAD_S) / 40 * 1e6:.0f} µs [({m1_step * 1e3:.2f} − {M1_HEAD_S * 1e3:.2f}) ms ÷ 40, M1_NOTES.md §3]; a feature dump of 10⁸ tokens at the 3,520 tok/s of cold prefill takes {1e8 / 3520 / 3600:.1f} hours and {1e8 * D * 2 / 1e9:.1f} GB per dumped sublayer output in FP16",
        f"routed experts a three-row window reads: {28 * distinct(3):.0f}; a block at trellis 1.5 instead of 2.0 bits saves {(TRELLIS[4] - TRELLIS[3]) * distinct(3) / MB:.2f} MB per step; hybrid against exl3-2.0: −{(TRELLIS[4] - HYBRID_175) * 28 * distinct(3) / MB:.1f} MB",
        f"the L2 cache: {streamed(low) / L2_BYTES:.0f} of them in a K = 2 step; it holds {L2_BYTES / W25_EXPERT:.1f} routed experts or {L2_BYTES / GATE:.0f} router gates; six gates are {6 * GATE / MB:.1f} MB, {6 * GATE / PRACTICAL * 1e3:.2f} ms",
        f"every routed expert of every latent MoE, read densely: {28 * EXPERTS * W25_EXPERT / 1e9:.1f} GB per step, {28 * EXPERTS * W25_EXPERT / PRACTICAL * 1e3:.0f} ms at 225 GB/s [ROOFLINE]",
        f"a dense model of Llama-3.1-8B's size, one-pass drafter, K = 12: mean_a {TARGET * LLAMA_8B.step_s(CTX, 'one-pass', 12):.2f}, a constant p of {p3(constant_p(TARGET * LLAMA_8B.step_s(CTX, 'one-pass', 12), 12))}",
    ]
    for line in lines:
        print(f"- {line}")


if __name__ == "__main__":
    main()
