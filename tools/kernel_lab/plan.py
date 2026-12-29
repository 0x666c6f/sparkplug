#!/usr/bin/env python3
"""The launches and the bytes of a decode step, for any number of streams and drafts. No GPU.

    python3 -IB tools/kernel_lab/plan.py                            1, 2, 4 and 8 streams with K = 0, 1 and 2
    python3 -IB tools/kernel_lab/plan.py --streams 1 --k 2,3,5,7    one stream with wider windows
    python3 -IB tools/kernel_lab/plan.py --streams 8 --k 2          one step, family by family
    python3 -IB tools/kernel_lab/plan.py --streams 8 --k 2 --list   every launch of it, in program order
    python3 -IB tools/kernel_lab/plan.py --check <export.sqlite>…   compare with the steps of nsys exports

`Step` repeats the step program of crates/sparkplug-models/src/hybrid.rs (`emit_step`) and what
crates/sparkplug-cuda/src/device.rs does with it; limits.py gives the launches of each call. --check holds
the plan against runs: every kernel of every step, in program order, with its grid, threads and shared
memory; for a build whose kernels had other blocks, the kernels and their order alone, and it says so.
Exit status: 0 if all steps are as planned, 1 if not, 2 if an export could not be read or there was nothing to plan.

Launches are what the source does. Bytes follow from the tensors' sizes, except the experts': how many
different ones the rows pick is an [ESTIMATE], `routes_of_an_expert`.
"""
import argparse
import functools
import itertools
import math
import sys
from collections import Counter, namedtuple
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import limits  # noqa: E402
from byte_budget import MEAN_ROUTES, MXFP4_EXPERT, PRACTICAL_BW, W25_EXPERT, int4, mxfp8, parse_pattern  # noqa: E402
from exports import FULL_HEAD_ENDS, STEP_BOUNDARY, BadExport, Export  # noqa: E402
from lab import table  # noqa: E402
from limits import MAX_ENTRIES, MAX_WINDOW, NANO, STEP_ROWS, DoesNotFit, ceil_div, launch  # noqa: E402

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"  # docs/WEIGHT_FORMAT.md §4.2
HEAD_PART_CALLS = 16  # device.rs: a step's graph is cut after this many launcher calls
MAX_K = MAX_WINDOW - 1  # `--mtp-k` 0..=7
DEFAULT_K, FULL_K_STREAMS = 2, 3  # engine/mod.rs `default_k`; SPK_FULL_K_ENTRIES: more streams make one draft each


def most_k(streams):
    """The most drafts a stream's window has room for (engine/batch.rs `drafts_for_rows`)."""
    return min(STEP_ROWS // streams - 1, MAX_K)


def default_k(streams):
    """The drafts of a step with `--k-policy fixed`, the default of `run` and `bench` (engine/batch.rs `drafts_for_batch`).
    With `auto`, that of `serve`, the engine picks them by what they bring."""
    return min(DEFAULT_K if streams <= FULL_K_STREAMS else 1, most_k(streams))


# What the launchers did, option by option: today's way first, then each earlier one and the commit that ended it.
HISTORY = {
    "dual": (True, False),  # the routed experts run on a side lane
    "k09": (
        "step",
        "three records",  # 3a718e6: windows of four rows at most
        "step, no factors",  # SPK_GDP_FACTOR_COMMIT
        "prep + scan",  # two kernels per entry
    ),
    "k05": (
        "draft tile",  # one BF16 tile per block for a single-row gate without a control block
        "draft GEMM",  # 5dcc6aa: gates without a control block take the BF16 GEMM
        "in flight",  # K05 reads the gate of a batch in one launch, and K11 and K12 take a batch in one call
        "one load at a time",  # 919bb23: other blocks for the gate of up to eight rows
        "by entry",  # cc72df5: K11 and K12 ran entry by entry, and the gate had a launch per eight rows
    ),
    "k06": (
        "batch",  # from five rows on, up to eight routes of an expert share one read of it
        "by route",  # bbb05c4: k_expert_line for any number of rows
        "by route, dealt out",  # 2c9914d: its blocks had their items from the start and not from a queue, in K08 too
    ),
    "k08": (
        "batch",  # W1 of the drafter's experts: from two rows on, up to eight routes of an expert share one read of it
        "by route",  # before k08_batch.cu: k_expert_line for any number of rows
    ),
    "k11": (
        "a step's own",  # scan and select, where the rows of a window share a copy of the keys, for a stream alone too
        "one to four rows a copy",  # k_dsa_scan and k_dsa_select in every pass
        "one, three or four rows a copy",  # 6562d82: and the head weights were not beside the queries
    ),
    "k03": (
        "once",  # a matrix is read once a step, and the first one behind a fork leaves SMs to the side lane
        "48 blocks",  # 5fcf539: that one took them all too
        "24 warps",  # 5b6fe71: other blocks for 9 to 16 rows
        "reads eagle twice",  # 63a3761: the one window that is too wide for its kernel
        "by window",  # the batch had no kernels of its own
    ),
    "heads": (
        "once",  # K13 and L1 read their head once for all entries
        "512 threads",  # 6687771: larger blocks in K13 for up to four rows
        "spilling",  # 7a314ff: and other blocks for 5 to 12 rows and for more than 16
        "by entry",
    ),
    "draft_screen": (True, False),  # lever L1; without it the whole INT4 draft head is read
    "full_head": (
        "one window",  # entries share the reads of the bare full head, and one k_head_check, where that saves a read
        "by entry",  # before k_head_check: each entry read it on its own, with a k_head_post
    ),
}


@dataclass(frozen=True)
class Build:
    """The defaults are today's source; the rest is what earlier builds did (HISTORY), whose exports are still of use."""

    dual: bool = True
    k09: str = "step"
    k05: str = "draft tile"
    k06: str = "batch"
    k08: str = "batch"
    k11: str = "a step's own"
    k03: str = "once"
    heads: str = "once"
    draft_screen: bool = True
    full_head: str = "one window"

    def __str__(self):
        flags = {"dual": "one lane", "draft_screen": "whole draft head"}
        names = {"k09": "K09 as ", "k05": "K05 and DSA ", "k06": "K06 ", "k08": "K08 ", "k11": "DSA scan with ", "k03": "K03 ", "heads": "heads ", "full_head": "full head "}
        said = [flags.get(name) or names[name] + getattr(self, name) for name, ways in HISTORY.items() if getattr(self, name) != ways[0]]
        return "; ".join(said) or "today's source"

    @property
    def age(self):
        """How many steps back from today's source."""
        return sum(ways.index(getattr(self, name)) for name, ways in HISTORY.items())

    def older(self):
        """The builds with one option older than this one's."""
        for name, ways in HISTORY.items():
            for way in ways[ways.index(getattr(self, name)) + 1 :]:
                yield replace(self, **{name: way})


@dataclass(frozen=True)
class Shape:
    streams: int = 1
    k: int = 2  # drafts the step verifies
    drafts: int = 2  # drafts it makes for the next step; 0: the drafter only stores its KV rows; -1: no drafter
    head: str = "screen"  # arch.rs `HeadMode`: the Q2 screen, "full", or "audit": both, in every 128th step (--head-audit)

    @property
    def window(self):
        return 1 + self.k

    @property
    def rows(self):
        return self.streams * self.window

    def __str__(self):
        drafter = {-1: "no drafter", 0: "no drafts", 1: "1 draft"}.get(self.drafts, f"{self.drafts} drafts")
        head = {"screen": "", "full": ", whole head", "audit": ", audited"}[self.head]
        return f"{self.streams} x {self.window} row{'s' * (self.window > 1)}, {drafter}{head}"


# lane: "main" or "side". forked: between a fork and its join, of which a block has at most one. once: bytes
# of the weights the call needs. read: bytes its launches load, pass by pass. state: GDP states, KV rows and
# indexer keys, read and written. guess: once and read rest on how many different experts the rows pick.
Call = namedtuple("Call", "lane block forked what launches once read state guess", defaults=(0, 0, 0, False))


def weight_bytes(m):
    return int4(m.n, m.k) if m.fmt == "int4" else mxfp8(m.n, m.k) if m.fmt == "mxfp8" else 2 * m.n * m.k


# {(streams, rows of each): different experts a layer}, as counted on real text [MEASURED: kern2.out for one stream,
# MEASURED.md, R8, for several: the raw logs of docs/PERF_LEDGER.md]. The first and the last come from many steps, the
# others from few.
COUNTED = {(1, 3): 19.3, (8, 2): 75.2, (3, 3): 44.4, (5, 2): 52.1, (6, 2): 58.2, (7, 2): 70.9}
# What the plan takes for any step: a text's rows pick from TEXT_POOL equally likely experts of a layer, and those of all
# texts lie among POOL of the 512. It gives the counts of many steps to 5 %, the others to 14 % (docs/KERNEL_LAB.md §3.4).
TEXT_POOL, POOL = 55.0, 112.0


@functools.lru_cache(maxsize=None)
def routes_of_an_expert(texts, rows, per_row):
    """[p0, p1, ...]: how likely an expert of the pool has 0, 1, ... routes, if each of `texts` has `rows`."""
    mean = rows * per_row / TEXT_POOL
    if rows == 1:  # which has an expert once or not at all
        text = [1 - mean, mean]
    else:
        text = [math.exp(-mean)]
        while len(text) <= mean or text[-1] > 1e-12:
            text.append(text[-1] * mean / len(text))
    likely = TEXT_POOL / POOL
    text = [likely * p for p in text]
    text[0] += 1 - likely
    all_ = [1.0]
    for _ in range(texts):
        all_ = [sum(all_[i] * text[k - i] for i in range(max(0, k - len(text) + 1), min(k + 1, len(all_)))) for k in range(len(all_) + len(text) - 1)]
    return all_


def groups_of(most, texts, rows, per_row=MEAN_ROUTES, copies=1):
    """How often a layer's experts are read if one read serves up to `most` routes of an expert. `copies`: how many
    streams make each of these routes."""
    return POOL * sum(p * math.ceil(n * copies / most) for n, p in enumerate(routes_of_an_expert(texts, rows, per_row)))


def different_experts(texts, rows, per_row=MEAN_ROUTES):
    return POOL * (1 - routes_of_an_expert(texts, rows, per_row)[0])


@functools.lru_cache(maxsize=None)
def linear_launches(m, rows, steps, k03, first):
    if steps and k03 == "by window":
        return tuple(limits.launch_tiles(m, rows, commit=False, steps=True))
    warps = 16 if k03 in ("once", "48 blocks") else 24
    return tuple(limits.linear(m, rows, steps, wide_window=k03 != "reads eagle twice", warps=warps, first=first and k03 == "once"))


class Program:
    """Launcher calls in program order: a fork's side lane first, then its main lane."""

    def __init__(self, g, build, rows, window, steps):
        self.g, self.build, self.rows, self.window, self.steps = g, build, rows, window, steps
        self.m = limits.matrices(g)
        self.calls = []
        self.lane, self.block, self.forked = "main", "", False
        self.room = False  # from a fork to the main lane's first matrix (rt_internal.h `room`)

    def fork(self):
        """The side lane comes first; the caller goes on to the main one."""
        self.lane, self.forked, self.room = "side", True, True

    def join(self):
        self.forked = self.room = False

    @property
    def pairs(self):
        """Whether the scan has a copy of the keys for two rows."""
        return self.build.k11 != "one, three or four rows a copy"

    def call(self, what, launches, once=0, read=None, state=0, guess=False):
        self.calls.append(Call(self.lane, self.block, self.forked, what, tuple(launches), once, once if read is None else read, state, guess))

    @property
    def launches(self):
        return [x for c in self.calls for x in c.launches]

    @property
    def call_of_each(self):
        """The call of every launch."""
        return [c for c in self.calls for _ in c.launches]

    def linear(self, name, rows=None):
        m, rows = self.m[name], rows or self.rows
        first = self.room and self.lane == "main"
        self.room = self.room and not first
        launches = linear_launches(m, rows, self.steps, self.build.k03, first)
        passes = sum(x.kernel != "k_linear_parts" for x in launches)
        self.call(name.removeprefix("mtp_"), launches, weight_bytes(m), passes * weight_bytes(m))

    def norm(self, what, rows=None):
        self.call(what, limits.k02(self.g, rows or self.rows))

    def embed(self, what="embed", rows=None):
        self.call(what, limits.k01(self.g, rows or self.rows))


class Step(Program):
    def __init__(self, shape, build=Build(), g=NANO, context=5633, same_text=False):
        """`same_text`: the streams run one text, half of them a step ahead, as they do if prod-bench sends every
        stream the same prompt and seed. Their rows are then those of two windows."""
        if shape.streams < 1 or shape.k < 0 or shape.drafts < -1 or context < 0:
            raise ValueError(f"no such step: {shape.streams} streams, K = {shape.k}, {shape.drafts} drafts, {context} positions before it")
        if shape.rows > STEP_ROWS or shape.streams > MAX_ENTRIES:
            raise ValueError(f"{shape.streams} x {shape.window} rows: a step has at most {STEP_ROWS} rows and {MAX_ENTRIES} streams")
        super().__init__(g, build, shape.rows, shape.window, steps=True)
        self.shape, self.context = shape, context
        self.streams = shape.streams
        self.same_text = same_text and shape.streams > 1
        self.trunk()
        self.block = "head"
        self.head()
        self.block = "sampler"
        if shape.drafts < 0:
            self.sample("sample + verify")
        else:
            self.sample("sample")
            self.drafter()

    # ---- the trunk

    def trunk(self):
        self.block = "embed"
        self.embed()
        for b in parse_pattern(PATTERN):
            self.join()
            self.block = f"b{b['block']:02d}"
            self.norm("mixer norm")
            if self.build.dual and b["ffn"] == "E":
                self.fork()
                self.moe_routed()
                self.lane = "main"
            self.mixer(b["mixer"])
            if b["ffn"] is None:
                continue
            self.norm("ffn norm")
            if b["ffn"] == "-":
                self.linear("mlp_w1")
                self.linear("mlp_w2")
                continue
            if not self.forked:
                self.moe_routed()
            self.linear("shared_w1")
            self.linear("shared_w2")
        self.join()
        self.block = "readout"
        self.norm("readout norm")

    def mixer(self, kind):
        if kind == "M":
            self.linear("wqkv_gate")
            self.gdp()
            self.linear("gdp_o_proj")
        else:
            self.linear("dsa_qkv")
            self.dsa_append(self.window)
            self.dsa_attend(self.window)

    def per_entry(self, plan):
        """device.rs launches K14 of a batch entry by entry, and the whole head but where its entries share it."""
        return plan * self.streams

    def by_batch(self, plan, window, batch):
        """One call for all entries where the build's launcher takes a `batch`, else one per entry."""
        if batch:
            return plan(self.g, self.streams * window, entry_rows=window if self.streams > 1 else 0)
        return self.per_entry(plan(self.g, window))

    def gdp(self):
        g, n, w = self.g, self.streams, self.window
        build = self.build.k09
        if build == "prep + scan":
            launches = self.per_entry([launch("k_gdp_prep", (g.gdp_heads, w * (g.householder + 1)), 256), launch("k_gdp_scan<0>", g.gdp_heads, 1024)])
        elif build == "step":
            launches = limits.k09(g, w, n)
        else:
            if w > 4:
                raise DoesNotFit(f"K09 as {build}: a window had four rows at most, not {w}")
            factors = build == "three records"
            # Without factor records the gated reads (value_dim floats a row) had a place of their own.
            smem = sum(limits.k09_parts(g, w, factor=factors, max_chain=3).values()) + (0 if factors else w * g.value_dim * 4)
            kernel = "k_gdp_step<16>" if not factors else f"k_gdp_step<16,{w}>" if w in (1, 3) else "k_gdp_step<0,0>"
            launches = [launch(kernel, (g.gdp_heads, n), 1024, smem, limits.GDP_SMEM)]
        weights = 2 * g.d_model * g.gdp_heads * (g.householder + 1) + 8 * g.conv_channels
        state, conv = 4 * g.gdp_heads * g.value_dim * g.key_dim, 6 * g.conv_channels
        # In: one state and one conv window. Out, per row: a conv window and a state, which with factor
        # records is whole for the first row only (and for one position in 64, not counted).
        later = 4 * g.gdp_heads * (g.householder * (g.key_dim + g.value_dim) + 1) if build in ("step", "three records") else state
        self.call("gdp", launches, weights, n * weights, n * (state + conv + state + (w - 1) * later + w * conv))

    def dsa_append(self, window):
        rows, projection = self.streams * window, weight_bytes(self.m["wk_wp"])
        launches = self.by_batch(limits.k11_append, window, self.dsa_batch)
        passes = sum(x.grid[1] for x in launches if x.kernel.startswith("k_dsa_dots"))  # one per row, or per four
        self.call("dsa append", launches, projection, passes * projection, rows * (self.kv_row + self.index_key))

    def dsa_attend(self, window):
        rows = self.streams * window
        self.linear("wq_b", rows)
        batch = self.dsa_batch
        self.call("dsa top-k", self.by_batch(functools.partial(limits.k11_topk, pairs=self.pairs, step=self.build.k11 == "a step's own"), window, batch), state=self.streams * self.context * self.index_key)
        self.call("attention", self.by_batch(limits.k12, window, batch), state=rows * min(self.g.idx_topk, self.context) * self.kv_row)
        self.linear("dsa_o_proj", rows)

    @property
    def dsa_batch(self):
        return self.build.k05 != "by entry"

    @property
    def kv_row(self):
        return 2 * self.g.head_dim + 8 * ceil_div(self.g.head_dim, 128)

    @property
    def index_key(self):
        return self.g.idx_dim + 4

    # ---- routed experts

    @property
    def expert_queue(self):
        return self.build.k06 != "by route, dealt out"

    def moe_routed(self):
        self.router(self.rows, self.window)
        self.linear("latent_down")
        self.experts(limits.k06(self.g, self.rows, self.expert_queue, self.build.k06 == "batch"), self.rows, MEAN_ROUTES, W25_EXPERT)
        self.linear("latent_up")

    def router(self, rows, window, draft=False):
        steps = not draft or self.build.k05 not in ("draft tile", "draft GEMM")
        launches = limits.k05(self.g, rows, window if self.streams > 1 else 0, gate_once=self.dsa_batch,
                              in_flight=self.build.k05 not in ("one load at a time", "by entry"), steps=steps, gate_tile=self.build.k05 == "draft tile")
        # A linear gate reads the weights once. The trunk and large batches read them once per eight rows.
        passes = 1 if launches[0].kernel.startswith("k_linear") else ceil_div(rows, 8)
        gate = weight_bytes(self.m["router_gate"])
        self.call("router", launches, gate, passes * gate)

    def experts(self, launches, rows, routes_per_row, expert):
        """`expert`: the bytes of one, half of them W1's. The line kernels read W1 once for up to three routes
        of an expert (one row has no two), and W2 once per route; the batch kernels read both once for up to eight;
        the others read each expert once."""
        window = rows // self.streams
        picks, copies = (self.streams, window, routes_per_row), 1
        if self.same_text:
            picks, copies = (1, 2 * window, routes_per_row), self.streams / 2
        ran, different = launches[0].kernel, different_experts(*picks)
        read = different
        if ran.startswith("k_expert_line"):
            read = (groups_of(3, *picks, copies) + rows * routes_per_row) / 2
        elif ran == "k_expert_batch_mxfp4":  # W1 alone
            read = (groups_of(limits.BATCH_ROUTES, *picks, copies) + rows * routes_per_row) / 2
        elif ran.startswith("k_expert_batch"):
            read = groups_of(limits.BATCH_ROUTES, *picks, copies)
        self.call("experts", launches, different * expert, read * expert, guess=True)

    # ---- the head and the sampler

    def head(self):
        """One call, also of an audited step, which device.rs splits by entry, and its screen with it. The whole head alone
        is one window for all entries where that saves a read of it, and split where not."""
        g, w, mode = self.g, self.window, self.shape.head
        older = {} if self.build.heads == "once" else {"threads": 512}
        if self.build.heads in ("spilling", "by entry"):
            older["shapes"] = limits.SCREEN_ROWS_THAT_SPILL
        screen = functools.partial(limits.k13_screen, **older)
        if mode == "screen":
            what, launches = "head screen", self.by_batch(screen, w, self.build.heads != "by entry")
        elif mode == "full":
            shared = self.build.full_head == "one window" and limits.shares_full_head(g, self.streams, w)
            what, launches = "whole head", self.by_batch(limits.k13_full, w, shared)
        else:
            what, launches = "whole head + screen", self.per_entry([*limits.k13_full(g, w), *screen(g, w)])
        whole, q2 = weight_bytes(self.m["head"]), self.q2_bytes(g.vocab)
        read = sum(whole * x.kernel.startswith("k_linear") + q2 * x.kernel.startswith("k_head_screen") for x in launches)
        self.call(what, launches, whole * (mode != "screen") + q2 * (mode != "full"), read)

    def q2_bytes(self, rows):
        return rows * self.g.d_model // 4 + rows * self.g.d_model // 16

    def sample(self, what):
        """From the screen's candidates if there are any. To verify, K14 looks at no logits."""
        self.call(what, self.per_entry(limits.k14(self.g, self.window, logits=self.shape.head == "full" and what != "verify")))

    # ---- the drafter

    def drafter(self):
        n, drafts = self.streams, self.shape.drafts
        self.block = "mtp rows"
        self.mtp_input(self.rows)
        self.mtp_append(self.window)
        if drafts > 0:
            self.dsa_attend(self.window)
        self.sample("verify")
        for j in range(drafts):
            self.block = f"draft {j}"
            if j == 0:
                self.embed("commit row", n)
                self.embed("commit row", n)
                self.mtp_ffn(beside=lambda: None)
            else:
                self.mtp_input(n)
                self.mtp_ffn(beside=lambda: (self.mtp_append(1), self.dsa_attend(1)))
            self.norm("output norm", n)
            self.draft_head()

    def mtp_input(self, rows):
        self.embed(rows=rows)
        self.norm("eagle norms", rows)
        self.linear("eagle", rows)

    def mtp_append(self, window):
        self.norm("mixer norm", self.streams * window)
        self.linear("dsa_qkv", self.streams * window)
        self.dsa_append(window)

    def mtp_ffn(self, beside):
        n = self.streams
        if self.build.dual:
            self.fork()
            self.norm("shortcut norm", n)
            self.mtp_experts()
            self.lane = "main"
            beside()
            self.norm("ffn norm", n)
            self.linear("shared_w1", n)
            self.join()
            self.linear("latent_up", n)
        else:
            beside()
            self.norm("ffn norm", n)
            if n > 1:
                self.norm("shortcut norm", n)
            self.mtp_experts()
            self.linear("latent_up", n)
            self.linear("shared_w1", n)
        self.linear("shared_w2", n)

    def mtp_experts(self):
        self.router(self.streams, 1, draft=True)
        self.linear("mtp_latent_down", self.streams)
        self.experts(limits.k08(self.g, self.streams, self.expert_queue, batch=self.build.k08 == "batch"), self.streams, self.g.top_k, MXFP4_EXPERT)

    def draft_head(self):
        if self.build.draft_screen:
            launches, once, kernel = self.by_batch(limits.l1, 1, self.build.heads != "by entry"), self.q2_bytes(self.g.shortlist), "k_q2_screen"
        else:
            launches, once, kernel = self.per_entry(limits.l1_full(self.g, 1)), weight_bytes(self.m["draft_head"]), "k_linear"
        self.call("draft head", launches, once, once * sum(x.kernel.startswith(kernel) for x in launches))

    def graphs(self):
        """Launches in each of the step's two graphs. device.rs does not cut inside a fork; the first 16 calls
        end in block 2, which has no experts, so the cut never has to wait."""
        first = sum(len(c.launches) for c in self.calls[:HEAD_PART_CALLS])
        return first, len(self.launches) - first


class Prefill(Program):
    """`emit_prefill`: the launches of a pass over `rows` tokens from position `start`. `mtp`: with the
    drafter's KV rows. Its bytes are not modelled, and of `build` it follows the scan and the single-row gate."""

    def __init__(self, rows, mtp=True, start=0, g=NANO, build=Build()):
        super().__init__(g, build, rows, rows, steps=False)
        self.embed()
        for b in parse_pattern(PATTERN):
            self.block = f"b{b['block']:02d}"
            self.norm("mixer norm")
            if b["mixer"] == "M":
                self.linear("wqkv_gate")
                self.call("gdp", limits.k10(g, rows))
                self.linear("gdp_o_proj")
            else:
                self.linear("dsa_qkv")
                self.call("dsa append", limits.k11_append(g, rows, from_ctl=False))
                self.linear("wq_b")
                self.call("dsa top-k", limits.k11_topk(g, rows, start, pairs=self.pairs))
                self.call("attention", limits.k12(g, rows, parts_floats=0))
                self.linear("dsa_o_proj")
            if b["ffn"] is None:
                continue
            self.norm("ffn norm")
            if b["ffn"] == "-":
                self.linear("mlp_w1")
                self.linear("mlp_w2")
            else:
                self.call("router", limits.k05(g, rows, steps=False, gate_tile=build.k05 == "draft tile"))
                self.linear("latent_down")
                self.call("experts", limits.k07(g, rows))
                self.linear("latent_up")
                self.linear("shared_w1")
                self.linear("shared_w2")
        self.block = "readout"
        self.norm("readout norm")
        if mtp:
            self.block = "mtp rows"
            self.embed()
            self.norm("eagle norms")
            self.linear("eagle")
            self.norm("mixer norm")
            self.linear("dsa_qkv")
            self.call("dsa append", limits.k11_append(g, rows, from_ctl=False))


# ---- against an export ---------------------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def same_kernel(ran, planned):
    """Equal names, or one with more template arguments than the other: k_resid_norm of an earlier build is
    k_resid_norm<2> now, and a trial build has k_router_gate_rows<8> where the source has no argument."""
    (a, more), (b, fewer) = sorted((name.rstrip(">").partition("<")[::2] for name in (ran, planned)), key=lambda x: -len(x[1]))
    return a == b and (not fewer or f"{more},".startswith(f"{fewer},"))


def shape_of(k):
    return (k.name, k.grid, k.threads, k.dynamic) if hasattr(k, "name") else (k.kernel, k.grid, k.threads, k.dynamic)


def said(k):
    if k is None:
        return "nothing"
    name, grid, threads, dynamic = shape_of(k)
    return f"{name} {'x'.join(map(str, grid))}, {threads} threads, {dynamic:,} B"


# How closely the kernels of a step are the planned ones, in the planned order: to the byte, that is with their grids,
# threads and shared memory; by their names, as in a build with other blocks; or but for their template arguments, as in
# a trial of another shape. The last is enough to know what a kernel does, and not enough to be as planned.
EXACT, NAMED, ALIKE = range(3)


def first_difference(ran, planned, fit=EXACT):
    """Where the kernels that ran leave the plan, or None."""
    for i, (a, b) in enumerate(itertools.zip_longest(ran, planned)):
        if a is None or b is None:
            return i
        (name, *shape), (planned_name, *planned_shape) = shape_of(a), shape_of(b)
        same = name.partition("<")[0] == planned_name.partition("<")[0] if fit == ALIKE else same_kernel(name, planned_name)
        if not same or fit == EXACT and shape != planned_shape:
            return i
    return None


@functools.lru_cache(maxsize=None)
def step_or_none(shape, build):
    try:
        return Step(shape, build)
    except (ValueError, DoesNotFit):
        return None


def drafts_made(kernels):
    """The drafts a step made, by its embeddings: one of the trunk, one of the drafter's rows, two of the first draft
    and one of each further draft."""
    embeddings = sum(k.name == "k_embed_gather" for k in kernels)
    return embeddings - 3 if embeddings > 3 else embeddings - 2


def head_of(kernels):
    """The head a step ran, by its kernels up to the sampler: the drafter may have a whole head too. Which check a whole
    head ends in is the build's, not the step's."""
    ran = {k.name for k in itertools.takewhile(lambda k: k.name != "k_sample_verify", kernels)}
    return "screen" if not ran & FULL_HEAD_ENDS else "audit" if STEP_BOUNDARY in ran else "full"


def shapes_of(kernels):
    """What a step may be by its first embedding, the trunk's, which tells its rows."""
    rows, drafts, head = kernels[0].grid[1], drafts_made(kernels), head_of(kernels)
    return [Shape(rows // window, window - 1, drafts, head) for window in range(MAX_WINDOW, 0, -1) if rows % window == 0]


def nearest_build(kernels, build, fit=EXACT):
    """The nearest build whose step launches these kernels, no option of it newer than in `build`; or None. A call's
    launches depend on one option, so these are set one after the other: each time the older way that agrees with
    the longest start of the step."""

    def agrees(shape, build):
        step = step_or_none(shape, build)
        i = first_difference(kernels, step.launches, fit) if step else -1
        return len(kernels) + 1 if i is None else i

    found = []
    for shape in shapes_of(kernels):
        now, at = build, agrees(shape, build)
        while at <= len(kernels):
            longest, _, older = max(((agrees(shape, b), -b.age, b) for b in now.older()), key=lambda x: x[:2], default=(at, 0, now))
            if longest <= at:
                break
            now, at = older, longest
        else:
            found.append(now)
    return min(found, key=lambda b: b.age, default=None)


def planned_step(kernels, build, fit=EXACT):
    """(the step of `build` that launches these kernels in this order, or None; where the closest differs)."""
    closest = -1, f"no step has {kernels[0].grid[1]} rows"
    for shape in shapes_of(kernels):
        step = step_or_none(shape, build)
        if not step:
            continue
        planned = step.launches
        i = first_difference(kernels, planned, fit)
        if i is None:
            return step, None
        if i > closest[0]:
            a, b = (x[i] if i < len(x) else None for x in (kernels, planned))
            closest = i, f"kernel {i} of {len(kernels)} is {said(a)}; the closest plan ({step.shape}; {build}) has {said(b)}"
    return None, closest


def cut_off(kernels, build, fit=EXACT):
    """Whether a step of `build` starts with these kernels and has more of them: the trace may have ended while it ran.
    If a fork ran then, either lane has only its first kernels, and those of the side lane come first in the program."""
    for shape in shapes_of(kernels):
        for drafts in 0, most_k(shape.streams):  # a step of fewer drafts, or without a drafter, starts as that of the most does
            if not (step := step_or_none(replace(shape, drafts=drafts), build)):
                continue
            planned, calls = step.launches, step.call_of_each
            at = first_difference(kernels, planned, fit)
            if at == len(kernels):
                return True
            if at is not None and at < len(planned) and calls[at].lane == "side":
                main = [x for x, c in zip(planned[at:], calls[at:]) if c.block == calls[at].block and c.forked and c.lane == "main"]
                if first_difference(kernels[at:], main[: len(kernels) - at], fit) is None:
                    return True
    return False


class Reading:
    """The steps of an export beside the plan of each. The last one is left out if the trace ended in its sampler or drafter;
    if it ended sooner, `Export.steps` has done so.

    build: the nearest to today's that plans every kind of step, but for those no build plans; None if it is
    all of them. steps: [(kernels by graph, Step or None)]. fits: how closely each step is as planned, None if it
    has no plan. why: how those differ."""

    def __init__(self, export, boundary=STEP_BOUNDARY):
        graphs = export.steps(boundary)
        kinds = {}  # equal steps are planned once
        for step in graphs:
            kernels = [k for nodes in step for k in nodes]
            kinds.setdefault(tuple(map(shape_of, kernels)), kernels)
        self.build, fits = self.find_build(sorted(kinds.values(), key=lambda ks: -ks[0].grid[1]))
        build = self.build or Build()
        plans = {kind: planned_step(ks, build, fits.get(id(ks), ALIKE)) for kind, ks in kinds.items()}
        ran = [tuple(shape_of(k) for nodes in step for k in nodes) for step in graphs]
        # Between two entries' samplers it can look like a whole step of fewer streams, but for template arguments.
        last, others = kinds[ran[-1]], max((fits.get(id(kinds[kind]), EXACT) for kind in ran[:-1]), default=EXACT)
        if fits.get(id(last), ALIKE + 1) > others and cut_off(last, build, others):
            graphs, ran = graphs[:-1], ran[:-1]
            if not graphs:
                raise BadExport(f"{export.path}: the trace ended in the only step, so there is no whole decode step")
        self.why = list(dict.fromkeys(plans[kind][1][1] for kind in dict.fromkeys(ran) if plans[kind][1]))
        self.steps = [(step, plans[kind][0]) for step, kind in zip(graphs, ran)]
        self.fits = [fits.get(id(kinds[kind])) for kind in ran]

    @staticmethod
    def find_build(kinds):
        """(build, {id of a kind it plans: how closely}). Each kind may take an option further back, the widest
        first: no single step shows all that differs."""
        build, fits = Build(), {}
        for fit in EXACT, NAMED, ALIKE:
            for kernels in kinds:
                if id(kernels) in fits:
                    continue
                older = nearest_build(kernels, build, fit)
                if older and all(planned_step(ks, older, fits[id(ks)])[0] for ks in kinds if id(ks) in fits):
                    build = older
                    fits[id(kernels)] = fit
        return (build if fits else None), fits

    def other_shapes(self):
        """{(what ran, what is planned)} for the planned kernels that ran with another grid or block."""
        return {
            (said(a), said(b))
            for graphs, step in self.steps
            if step
            for a, b in zip((k for nodes in graphs for k in nodes), step.launches)
            if shape_of(a)[1:] != shape_of(b)[1:]
        }


@functools.lru_cache(maxsize=None)
def prefill_plans(rows, build):
    """One start per distinct sequence of scans and selectors, with and without the drafter's rows."""
    # K11 compares the visible length at each group's end to both thresholds. Include the first
    # position past each boundary, even for a short final group. A single start governs both tests.
    starts = {0}
    for end in itertools.accumulate(limits.split_rows(rows, limits.SCORE_ROWS)):
        if end > limits.SEL_PF_MIN_VIS:
            break
        for threshold in (NANO.idx_topk, limits.SEL_PF_MIN_VIS):
            if end <= threshold:
                starts.add(threshold - end + 1)
    return [(mtp, Prefill(rows, mtp, start, build=build).launches) for mtp, start in itertools.product((True, False), sorted(starts))]


def prefill_passes(eager, fit=EXACT, build=Build()):
    """The prefill passes among the kernels launched one by one, [(rows, with the drafter's rows, kernels)],
    and a count of the kernels that are in none."""
    passes, at, loose = [], 0, Counter()
    while at < len(eager):
        k = eager[at]
        found = 0
        if k.name == "k_embed_gather":
            for mtp, planned in prefill_plans(k.grid[1], build):
                if first_difference(eager[at : at + len(planned)], planned, fit) is None:
                    found = len(planned)
                    passes.append((k.grid[1], mtp, found))
                    break
        if not found:
            loose[k.name] += 1
        at += found or 1
    return passes, loose


def check(path, boundary=STEP_BOUNDARY):
    """Prints how an export compares with the plan. True if every step is as planned."""
    export = Export(path)
    reading = Reading(export, boundary)
    counted, good = Counter(), 0
    for (graphs, step), fit in zip(reading.steps, reading.fits):
        ran = tuple(map(len, graphs))
        good += bool(step) and step.graphs() == ran and fit != ALIKE
        counted[(str(step.shape), step.shape.rows, step.graphs()) if step else ("no plan", 0, ()), ran, fit] += 1
    print(f"{path}: {len(reading.steps)} steps, {good} as planned; build: {reading.build or 'unknown'}")
    if {NAMED, ALIKE} & set(reading.fits):
        print("Some have the planned kernels in the planned order, but not all their grids and blocks (listed below).")
    but = {None: "", EXACT: "", NAMED: "but for blocks", ALIKE: "NO: other template arguments"}
    rows = [
        [shape, n, sum(ran), " + ".join(map(str, ran)), " + ".join(map(str, planned)) or "-", but[fit]]
        for ((shape, _, planned), ran, fit), n in sorted(counted.items(), key=lambda x: (x[0][0][1], x[0][0][0], x[0][1]))
    ]
    print(table(["step", "steps", "kernels", "in graphs of", "planned", ""], rows))
    for ran, planned in sorted(reading.other_shapes()):
        print(f"ran {ran}; planned {planned}")
    loosest = max((fit for fit in reading.fits if fit is not None), default=EXACT)
    passes, loose = prefill_passes(export.eager(), loosest, reading.build or Build())
    if passes:  # held to no more than the steps were
        by = {EXACT: "", NAMED: " by the kernels' names", ALIKE: " by the kernels' names without their arguments"}[loosest]
        print(f"prefill as planned{by}, rows (kernels):", ", ".join(f"{rows} ({n})" for rows, _, n in sorted(passes)))
    in_steps = sum(len(nodes) for graphs, _ in reading.steps for nodes in graphs)
    in_prefill, probe = sum(n for _, _, n in passes), loose.pop("k_stream_read", 0)
    cut = len(export.kernels) - in_steps - len(export.eager())
    print(f"{len(export.kernels):,} kernels: {in_steps:,} in steps, {in_prefill:,} in those prefill passes, {probe} of the bandwidth probe, {cut} in steps cut off by the trace, {sum(loose.values())} others")
    if loose:
        print("others, not compared:", ", ".join(f"{n} {name}" for name, n in loose.most_common()))
    for why in reading.why:
        print("NOT AS PLANNED:", why)
    return good == len(reading.steps)


def check_all(paths, boundary=STEP_BOUNDARY):
    """The exit status of --check. An export that cannot be read keeps no other back."""
    status = 0
    for path in paths:
        try:
            status = max(status, 0 if check(path, boundary) else 1)
            print()
        except BadExport as e:
            print(f"plan: {e}", file=sys.stderr)
            status = 2
    return status


# ---- tables ----------------------------------------------------------------------------------------------------

FAMILY = {
    "K01 embedding": ("embed", "commit row"),
    "K02 norms": ("mixer norm", "ffn norm", "readout norm", "eagle norms", "shortcut norm", "output norm"),
    "K03 linear": ("wqkv_gate", "gdp_o_proj", "mlp_w1", "mlp_w2", "shared_w1", "shared_w2", "dsa_qkv", "dsa_o_proj", "wq_b", "latent_down", "latent_up", "eagle"),
    "K05 router": ("router",),
    "K06, K08 experts": ("experts",),
    "K09 gdp": ("gdp",),
    "K11 dsa index": ("dsa append", "dsa top-k"),
    "K12 attention": ("attention",),
    "K13 head": ("head screen", "whole head", "whole head + screen"),
    "K14 sampler": ("sample", "verify", "sample + verify"),
    "L1 draft head": ("draft head",),
}
FAMILY_OF = {what: family for family, whats in FAMILY.items() for what in whats}


def mb(x):
    return f"{x / 1e6:,.1f}" if x else "-"


def total(step, field):
    return sum(getattr(c, field) for c in step.calls)


def grid_table(streams, ks, context):
    """A line for every step there is, and why the others are none. ValueError if all of them are none."""
    rows, refused = [], []
    for n, k in itertools.product(streams, ks):
        try:
            s = Step(Shape(n, k, k or -1), context=context)
        except (ValueError, DoesNotFit) as e:
            refused.append(f"streams {n}, K {k}: {e}")
            continue
        once, read, state = (total(s, f) for f in ("once", "read", "state"))
        rows.append([n, k, s.rows, len(s.calls), len(s.launches), " + ".join(map(str, s.graphs())), mb(once), mb(read), mb(state), f"{(read + state) / PRACTICAL_BW * 1e3:.1f}", "yes" if k == default_k(n) else ""])
    if not rows:
        raise ValueError("\n".join(refused))
    head = ["streams", "K", "rows", "calls", "launches", "in graphs of", "weights MB", "as read MB", "state MB", "ms at 225 GB/s", "default"]
    return "\n".join([table(head, rows, left=0), *refused])


def step_table(step):
    sums = {}
    for c in step.calls:
        family = FAMILY_OF[c.what]
        part = "drafter" if c.block.startswith(("mtp", "draft")) and family != "K14 sampler" else "trunk"
        t = sums.setdefault((part, family), [0, 0, 0, 0, 0, ""])
        for i, v in enumerate((1, len(c.launches), c.once, c.read, c.state)):
            t[i] += v
        t[5] = "[ESTIMATE]" if c.guess else ""
    rows = [[part, family, *t[:2], *map(mb, t[2:5]), t[5]] for (part, family), t in sorted(sums.items(), key=lambda x: (x[0][0] == "drafter", x[0][1]))]
    rows.append(["total", "", len(step.calls), len(step.launches), *(mb(total(step, f)) for f in ("once", "read", "state")), ""])
    return table(["part", "family", "calls", "launches", "weights MB", "as read MB", "state MB", ""], rows, left=2)


def launch_table(step):
    rows = [[i, c.block, c.lane, c.what, x.kernel, "x".join(map(str, x.grid)), x.threads, f"{x.dynamic:,}"] for i, (c, x) in enumerate(zip(step.call_of_each, step.launches))]
    return table(["#", "block", "lane", "call", "kernel", "grid", "threads", "dynamic B"], rows, left=5)


NOTES = """
weights: every tensor and expert once. As read: every pass of every launch, so more than DRAM delivers where a
second pass hits the L2 cache. Vectors (norms, biases), activations and rescored head rows are not counted.
state: GDP states, KV rows and indexer keys, read and written; the keys once per stream. default: the drafts the
engine makes for so many streams. Expert bytes rest on a fit to counted experts, and the times assume 225 GB/s and
nothing else: both are [ESTIMATE]s."""


def numbers(text):
    return [int(x) for x in text.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", type=numbers, default=[1, 2, 4, 8], help="one or more, as in 1,8")
    ap.add_argument("--k", type=numbers, default=[0, 1, 2], help="drafts the step verifies")
    ap.add_argument("--drafts", type=int, choices=range(-1, MAX_K + 1), metavar="N", help="drafts it makes: K unless given; 0 only stores the drafter's KV rows, -1 has no drafter")
    ap.add_argument("--context", type=int, default=5633, help="positions before the step, for the KV rows and the indexer")
    ap.add_argument("--list", action="store_true", help="every launch of one step")
    ap.add_argument("--check", nargs="+", metavar="EXPORT", help="nsys exports to sqlite, traced with --cuda-graph-trace=node")
    ap.add_argument("--boundary", default=STEP_BOUNDARY, metavar="KERNEL", help="for --check, the kernel every step has: k_head_post in a run without the screen, which also means k_head_check")
    a = ap.parse_args(argv)
    try:
        if a.check:
            return check_all(a.check, a.boundary)
        one = len(a.streams) == len(a.k) == 1
        if a.list or a.drafts is not None or one:
            if not one:
                ap.error("--list and --drafts take one --streams and one --k")
            k = a.k[0]
            step = Step(Shape(a.streams[0], k, a.drafts if a.drafts is not None else k or -1), context=a.context)
            if step.shape.drafts > most_k(step.streams):
                raise ValueError(f"{step.shape}: the next step has room for {most_k(step.streams)} a stream at most")
            print(f"{step.shape}: {len(step.calls)} launcher calls, {len(step.launches)} launches in graphs of {' + '.join(map(str, step.graphs()))}\n")
            print(launch_table(step) if a.list else step_table(step) + "\n" + NOTES)
        else:
            print(grid_table(a.streams, a.k, a.context) + "\n" + NOTES)
        return 0
    except (DoesNotFit, ValueError) as e:
        print(f"plan: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
