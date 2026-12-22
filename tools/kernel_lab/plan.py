#!/usr/bin/env python3
"""The launches and the bytes of a decode step, for any number of streams and drafts. No GPU.

    python3 -IB tools/kernel_lab/plan.py                            1, 2, 4 and 8 streams with K = 0, 1 and 2
    python3 -IB tools/kernel_lab/plan.py --streams 8 --k 2          one step, family by family
    python3 -IB tools/kernel_lab/plan.py --streams 8 --k 2 --list   every launch of it, in program order
    python3 -IB tools/kernel_lab/plan.py --check <export.sqlite>…   compare with the steps of nsys exports

`Step` repeats the step program of crates/sparkplug-models/src/hybrid.rs (`emit_step`) and what
crates/sparkplug-cuda/src/device.rs does with it; limits.py gives the launches of each call. --check holds
the plan against runs: every kernel of every step, in program order, with its grid, threads and shared
memory; for a build whose kernels had other blocks, the kernels and their order alone, and it says so.
Exit status: 0 if all steps are as planned, 1 if not, 2 if there was nothing to compare or plan.

Launches are what the source does. Bytes follow from the tensors' sizes, except the experts': how many
different ones the rows pick is the occupancy fit of byte_budget.py, an [ESTIMATE].
"""
import argparse
import functools
import itertools
import math
import sys
from collections import Counter, namedtuple
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import limits  # noqa: E402
from byte_budget import MEAN_ROUTES, MXFP4_EXPERT, PRACTICAL_BW, W25_EXPERT, distinct_experts, int4, mxfp8, parse_pattern  # noqa: E402
from exports import STEP_BOUNDARY, BadExport, Export  # noqa: E402
from lab import table  # noqa: E402
from limits import MAX_ENTRIES, NANO, STEP_ROWS, DoesNotFit, ceil_div, launch  # noqa: E402

PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"  # docs/WEIGHT_FORMAT.md §4.2
HEAD_PART_CALLS = 16  # device.rs: a step's graph is cut after this many launcher calls
MAX_K = 2  # hybrid.rs: RING_ENTRIES - 2
DEFAULT_K, FULL_K_STREAMS = 2, 3  # engine/mod.rs `default_k`; SPK_FULL_K_ENTRIES: more streams make one draft each


def default_k(streams):
    """The drafts of a step under the engine's defaults (engine/batch.rs `drafts_for_batch`)."""
    return DEFAULT_K if streams <= FULL_K_STREAMS else 1


@dataclass(frozen=True)
class Build:
    """The defaults are today's source; the rest is what earlier builds did, whose exports are still of use."""

    dual: bool = True  # the routed experts run on a side lane
    k09: str = "step"  # "step, no factors": before SPK_GDP_FACTOR_COMMIT; "prep + scan": two kernels per entry
    expert_queue: bool = True  # the blocks of k_expert_line take their items from a queue
    dsa_batch: bool = True  # K11 and K12 take a batch in one call, and K05 reads its gate in one launch
    k03: str = "once"  # a matrix is read once a step; "reads eagle twice": for the one window too wide for its
    # kernel; "by window": the batch has no kernels of its own
    head_batch: bool = True  # K13 and L1 read their head once for all entries
    draft_screen: bool = True  # lever L1; without it the whole INT4 draft head is read

    def __str__(self):
        said = [
            "" if self.dual else "one lane",
            "" if self.k09 == "step" else f"K09 as {self.k09}",
            "" if self.expert_queue else "K06's items dealt out",
            "" if self.dsa_batch else "K11 and K12 by entry",
            "" if self.k03 == "once" else f"K03 {self.k03}",
            "" if self.head_batch else "heads by entry",
            "" if self.draft_screen else "whole draft head",
        ]
        return "; ".join(filter(None, said)) or "today's source"


@dataclass(frozen=True)
class Shape:
    streams: int = 1
    k: int = 2  # drafts the step verifies
    drafts: int = 2  # drafts it makes for the next step; 0: the drafter only stores its KV rows; -1: no drafter

    @property
    def window(self):
        return 1 + self.k

    @property
    def rows(self):
        return self.streams * self.window

    def __str__(self):
        drafter = {-1: "no drafter", 0: "no drafts", 1: "1 draft"}.get(self.drafts, f"{self.drafts} drafts")
        return f"{self.streams} x {self.window} row{'s' * (self.window > 1)}, {drafter}"


# lane: "main" or "side". forked: between a fork and its join, of which a block has at most one. once: bytes
# of the weights the call needs. read: bytes its launches load, pass by pass. state: GDP states, KV rows and
# indexer keys, read and written. guess: once and read rest on the occupancy fit.
Call = namedtuple("Call", "lane block forked what launches once read state guess", defaults=(0, 0, 0, False))


def weight_bytes(m):
    return int4(m.n, m.k) if m.fmt == "int4" else mxfp8(m.n, m.k) if m.fmt == "mxfp8" else 2 * m.n * m.k


@functools.lru_cache(maxsize=None)
def groups_of_three(routes):
    """Groups of up to three routes of one expert, for the 92 equally likely experts of `distinct_experts`."""
    p = math.exp(-routes / 92.0)
    total = 0.0
    for n in range(1, 200):
        p *= routes / 92.0 / n
        total += p * ceil_div(n, 3)
    return 92.0 * total


@functools.lru_cache(maxsize=None)
def linear_launches(m, rows, steps, k03):
    if steps and k03 == "by window":
        return tuple(limits.launch_tiles(m, rows, commit=False, steps=True))
    return tuple(limits.linear(m, rows, steps, wide_window=k03 == "once"))


class Program:
    """Launcher calls in program order: a fork's side lane first, then its main lane."""

    def __init__(self, g, build, rows, window, steps):
        self.g, self.build, self.rows, self.window, self.steps = g, build, rows, window, steps
        self.m = limits.matrices(g)
        self.calls = []
        self.lane, self.block, self.forked = "main", "", False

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
        launches = linear_launches(m, rows, self.steps, self.build.k03)
        passes = sum(x.kernel != "k_linear_parts" for x in launches)
        self.call(name.removeprefix("mtp_"), launches, weight_bytes(m), passes * weight_bytes(m))

    def norm(self, what, rows=None):
        self.call(what, limits.k02(self.g, rows or self.rows))

    def embed(self, what="embed", rows=None):
        self.call(what, limits.k01(self.g, rows or self.rows))


class Step(Program):
    def __init__(self, shape, build=Build(), g=NANO, head="screen", context=5633):
        if shape.rows > STEP_ROWS or shape.streams > MAX_ENTRIES:
            raise ValueError(f"{shape.streams} x {shape.window} rows: a step has at most {STEP_ROWS} rows and {MAX_ENTRIES} streams")
        super().__init__(g, build, shape.rows, shape.window, steps=True)
        self.shape, self.head_mode, self.context = shape, head, context
        self.streams = shape.streams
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
            self.block, self.forked = f"b{b['block']:02d}", False
            self.norm("mixer norm")
            self.forked = self.build.dual and b["ffn"] == "E"
            if self.forked:
                self.lane = "side"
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
        self.block, self.forked = "readout", False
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
        """device.rs launches K14 and the whole head of a batch entry by entry."""
        return plan * self.streams

    def by_batch(self, plan, window, batch):
        """One call for all entries where the build's launcher takes a `batch`, else one per entry."""
        if batch:
            return plan(self.g, self.streams * window, entry_rows=window if self.streams > 1 else 0)
        return self.per_entry(plan(self.g, window))

    def gdp(self):
        g, n, w = self.g, self.streams, self.window
        if self.build.k09 == "prep + scan":
            launches = self.per_entry([launch("k_gdp_prep", (g.gdp_heads, w * (g.householder + 1)), 256), launch("k_gdp_scan<0>", g.gdp_heads, 1024)])
        elif self.build.k09 == "step, no factors":
            # The gated reads (value_dim floats a row) still had a place of their own.
            smem = sum(b for _, b in limits.k09_parts(g, w, factor=False)) + w * g.value_dim * 4
            launches = [launch("k_gdp_step<16>", (g.gdp_heads, n), 1024, smem, limits.GDP_SMEM)]
        else:
            launches = limits.k09(g, w, n)
        weights = 2 * g.d_model * g.gdp_heads * (g.householder + 1) + 8 * g.conv_channels
        state, conv = 4 * g.gdp_heads * g.value_dim * g.key_dim, 6 * g.conv_channels
        # In: one state and one conv window. Out, per row: a conv window and a state, which with factor
        # records is whole for the first row only (and for one position in 64, not counted).
        later = 4 * g.gdp_heads * (g.householder * (g.key_dim + g.value_dim) + 1) if self.build.k09 == "step" else state
        self.call("gdp", launches, weights, n * weights, n * (state + conv + state + (w - 1) * later + w * conv))

    def dsa_append(self, window):
        rows, projection = self.streams * window, weight_bytes(self.m["wk_wp"])
        launches = self.by_batch(limits.k11_append, window, self.build.dsa_batch)
        passes = sum(x.grid[1] for x in launches if x.kernel.startswith("k_dsa_dots"))  # one per row, or per four
        self.call("dsa append", launches, projection, passes * projection, rows * (self.kv_row + self.index_key))

    def dsa_attend(self, window):
        rows = self.streams * window
        self.linear("wq_b", rows)
        batch = self.build.dsa_batch
        self.call("dsa top-k", self.by_batch(limits.k11_topk, window, batch), state=self.streams * self.context * self.index_key)
        self.call("attention", self.by_batch(limits.k12, window, batch), state=rows * min(self.g.idx_topk, self.context) * self.kv_row)
        self.linear("dsa_o_proj", rows)

    @property
    def kv_row(self):
        return 2 * self.g.head_dim + 8 * ceil_div(self.g.head_dim, 128)

    @property
    def index_key(self):
        return self.g.idx_dim + 4

    # ---- routed experts

    def moe_routed(self):
        self.router(self.rows, self.window)
        self.linear("latent_down")
        self.experts(limits.k06(self.g, self.rows, self.build.expert_queue), self.rows, MEAN_ROUTES, W25_EXPERT)
        self.linear("latent_up")

    def router(self, rows, window):
        launches = limits.k05(self.g, rows, window if self.streams > 1 else 0, gate_once=self.build.dsa_batch)
        # Blocks for eight rows each read the gate, in launches of their own or side by side in one grid.
        passes = sum(x.grid[1] for x in launches if x.kernel.startswith("k_router_gate"))
        gate = weight_bytes(self.m["router_gate"])
        self.call("router", launches, gate, passes * gate)

    def experts(self, launches, rows, routes_per_row, expert):
        """`expert`: the bytes of one, half of them W1's. The line kernels read W1 once for up to three routes
        of an expert (one row has no two), and W2 once per route; the others read each expert once."""
        routes = rows * routes_per_row
        distinct, groups = (routes, routes) if rows == 1 else (distinct_experts(routes), groups_of_three(routes))
        lines = any(x.kernel.startswith("k_expert_line") for x in launches)
        self.call("experts", launches, distinct * expert, (groups + routes) / 2 * expert if lines else distinct * expert, guess=True)

    # ---- the head and the sampler

    def head(self):
        g, w = self.g, self.window
        if self.head_mode != "screen":
            whole = weight_bytes(self.m["head"])
            launches = self.per_entry(limits.k13_full(g, w))
            self.call("whole head", launches, whole, whole * sum(x.kernel != "k_head_post" for x in launches))
        if self.head_mode != "full":
            launches = self.by_batch(limits.k13_screen, w, self.build.head_batch)
            q2 = self.q2_bytes(g.vocab)
            self.call("head screen", launches, q2, q2 * sum(x.kernel.startswith("k_head_screen") for x in launches))

    def q2_bytes(self, rows):
        return rows * self.g.d_model // 4 + rows * self.g.d_model // 16

    def sample(self, what):
        self.call(what, self.per_entry(limits.k14(self.g, self.window, logits=self.head_mode == "full")))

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
            self.lane, self.forked = "side", True
            self.norm("shortcut norm", n)
            self.mtp_experts()
            self.lane = "main"
            beside()
            self.norm("ffn norm", n)
            self.linear("shared_w1", n)
            self.forked = False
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
        self.router(self.streams, 1)
        self.linear("mtp_latent_down", self.streams)
        self.experts(limits.k08(self.g, self.streams, self.build.expert_queue), self.streams, self.g.top_k, MXFP4_EXPERT)

    def draft_head(self):
        if self.build.draft_screen:
            launches, once, kernel = self.by_batch(limits.l1, 1, self.build.head_batch), self.q2_bytes(self.g.shortlist), "k_q2_screen"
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
    drafter's KV rows. Its bytes are not modelled."""

    def __init__(self, rows, mtp=True, start=0, g=NANO):
        super().__init__(g, Build(), rows, rows, steps=False)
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
                self.call("dsa top-k", limits.k11_topk(g, rows, start))
                self.call("attention", limits.k12(g, rows))
                self.linear("dsa_o_proj")
            if b["ffn"] is None:
                continue
            self.norm("ffn norm")
            if b["ffn"] == "-":
                self.linear("mlp_w1")
                self.linear("mlp_w2")
            else:
                self.call("router", limits.k05(g, rows))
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

K09_BUILDS = ("step", "step, no factors", "prep + scan")
K03_BUILDS = ("once", "reads eagle twice", "by window")


def builds():
    """Today's source, then the earlier builds, the nearest first."""
    yes_no = True, False
    every = [Build(*b) for b in itertools.product(yes_no, K09_BUILDS, yes_no, yes_no, K03_BUILDS, yes_no)]
    return sorted(every, key=lambda b: (not b.dual) + K09_BUILDS.index(b.k09) + (not b.expert_queue) + (not b.dsa_batch) + K03_BUILDS.index(b.k03) + (not b.head_batch))


def same_kernel(ran, planned):
    """Equal names, or fewer template arguments: k_resid_norm of an earlier build is k_resid_norm<2> now."""
    return ran == planned or planned.startswith(ran[:-1] + "," if ran.endswith(">") else ran + "<")


def shape_of(k):
    return (k.name, k.grid, k.threads, k.dynamic) if hasattr(k, "name") else (k.kernel, k.grid, k.threads, k.dynamic)


def said(k):
    if k is None:
        return "nothing"
    name, grid, threads, dynamic = shape_of(k)
    return f"{name} {'x'.join(map(str, grid))}, {threads} threads, {dynamic:,} B"


def first_difference(ran, planned, exact=True):
    """Where the kernels that ran leave the plan, or None. exact=False: only the kernels and their order count,
    not their grids, threads and shared memory."""
    for i, (a, b) in enumerate(itertools.zip_longest(ran, planned)):
        if a is None or b is None:
            return i
        (name, *shape), (planned_name, *planned_shape) = shape_of(a), shape_of(b)
        if not same_kernel(name, planned_name) or exact and shape != planned_shape:
            return i
    return None


@functools.lru_cache(maxsize=None)
def step_or_none(shape, build):
    try:
        return Step(shape, build)
    except (ValueError, DoesNotFit):
        return None


def planned_step(kernels, build, exact=True):
    """(the step of `build` that launches these kernels in this order, or None; where the closest differs)."""
    rows = kernels[0].grid[1]  # of the embedding
    closest = -1, f"no step has {rows} rows"
    for window, drafts in itertools.product(range(MAX_K + 1, 0, -1), (2, 1, 0, -1)):
        step = None if rows % window else step_or_none(Shape(rows // window, window - 1, drafts), build)
        if not step:
            continue
        planned = step.launches
        i = first_difference(kernels, planned, exact)
        if i is None:
            return step, None
        if i > closest[0]:
            a, b = (x[i] if i < len(x) else None for x in (kernels, planned))
            closest = i, f"kernel {i} of {len(kernels)} is {said(a)}; the closest plan ({step.shape}; {build}) has {said(b)}"
    return None, closest


class Reading:
    """The steps of an export beside the plan of each.

    build: the nearest to today's that plans every kind of step, but for those no build plans; None if it is
    all of them. exact: its grids, threads and shared memory are as planned too, not only its kernels.
    steps: [(kernels by graph, Step or None)]. why: how the others differ."""

    def __init__(self, export, boundary=STEP_BOUNDARY):
        graphs = export.steps(boundary)
        kinds = {}  # equal steps are planned once
        for step in graphs:
            kernels = [k for nodes in step for k in nodes]
            kinds.setdefault(tuple(map(shape_of, kernels)), kernels)
        self.build, self.exact = self.find_build(sorted(kinds.values(), key=lambda ks: -ks[0].grid[1]))
        plans = {kind: planned_step(ks, self.build or Build(), self.exact) for kind, ks in kinds.items()}
        self.why = list(dict.fromkeys(differs[1] for _, differs in plans.values() if differs))
        self.steps = [(step, plans[tuple(shape_of(k) for nodes in step for k in nodes)][0]) for step in graphs]

    @staticmethod
    def find_build(kinds):
        """Each kind narrows the builds down, the widest first: no single step shows all that differs."""
        for exact in (True, False):
            left, found = builds(), False
            for kernels in kinds:
                these = [b for b in left if planned_step(kernels, b, exact)[0]]
                if these:
                    left, found = these, True
            if found:
                return left[0], exact
        return None, True

    def other_shapes(self):
        """{(what ran, what is planned)} for the planned kernels that ran with another grid or block."""
        return {
            (said(a), said(b))
            for graphs, step in self.steps
            if step and not self.exact
            for a, b in zip((k for nodes in graphs for k in nodes), step.launches)
            if shape_of(a)[1:] != shape_of(b)[1:]
        }


def prefill_passes(eager, exact=True):
    """The prefill passes among the kernels launched one by one, [(rows, with the drafter's rows, kernels)],
    and a count of the kernels that are in none."""
    passes, at, loose = [], 0, Counter()
    while at < len(eager):
        k = eager[at]
        found = 0
        if k.name == "k_embed_gather" and k.grid[1] > STEP_ROWS:
            # Where the pass starts only shows in whether its first rows have too few positions to need a scan.
            for mtp, start in itertools.product((True, False), (0, NANO.idx_topk)):
                planned = Prefill(k.grid[1], mtp, start).launches
                if first_difference(eager[at : at + len(planned)], planned, exact) is None:
                    found = len(planned)
                    passes.append((k.grid[1], mtp, found))
                    break
        if not found:
            loose[k.name] += 1
        at += found or 1
    return passes, loose


def check(path):
    """Prints how an export compares with the plan. True if every step is as planned."""
    export = Export(path)
    reading = Reading(export)
    counted, good = Counter(), 0
    for graphs, step in reading.steps:
        ran = tuple(map(len, graphs))
        good += bool(step) and step.graphs() == ran
        counted[(str(step.shape), step.shape.rows, step.graphs()) if step else ("no plan", 0, ()), ran] += 1
    print(f"{path}: {len(reading.steps)} steps, {good} as planned; build: {reading.build or 'unknown'}")
    if not reading.exact and reading.build:
        print("Its kernels are the planned ones in the planned order, but not all their grids and blocks (listed below).")
    rows = [[shape, n, sum(ran), " + ".join(map(str, ran)), " + ".join(map(str, planned)) or "-"] for ((shape, _, planned), ran), n in sorted(counted.items(), key=lambda x: (x[0][0][1], x[0][0][0]))]
    print(table(["step", "steps", "kernels", "in graphs of", "planned"], rows))
    for ran, planned in sorted(reading.other_shapes()):
        print(f"ran {ran}; planned {planned}")
    passes, loose = prefill_passes(export.eager(), reading.exact)
    if passes:
        print("prefill as planned, rows (kernels):", ", ".join(f"{rows} ({n})" for rows, _, n in sorted(passes)))
    in_steps = sum(len(nodes) for graphs, _ in reading.steps for nodes in graphs)
    in_prefill, probe = sum(n for _, _, n in passes), loose.pop("k_stream_read", 0)
    cut = len(export.kernels) - in_steps - len(export.eager())
    print(f"{len(export.kernels):,} kernels: {in_steps:,} in steps, {in_prefill:,} in those prefill passes, {probe} of the bandwidth probe, {cut} in steps cut off by the trace, {sum(loose.values())} others")
    if loose:
        print("others, not compared:", ", ".join(f"{n} {name}" for name, n in loose.most_common()))
    for why in reading.why:
        print("NOT AS PLANNED:", why)
    return good == len(reading.steps)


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
    "K13 head": ("head screen", "whole head"),
    "K14 sampler": ("sample", "verify", "sample + verify"),
    "L1 draft head": ("draft head",),
}
FAMILY_OF = {what: family for family, whats in FAMILY.items() for what in whats}


def mb(x):
    return f"{x / 1e6:,.1f}" if x else "-"


def total(step, field):
    return sum(getattr(c, field) for c in step.calls)


def grid_table(streams, ks, context):
    rows, refused = [], []
    for n, k in itertools.product(streams, ks):
        try:
            s = Step(Shape(n, k, k or -1), context=context)
        except (ValueError, DoesNotFit) as e:
            refused.append(f"streams {n}, K {k}: {e}")
            continue
        once, read, state = (total(s, f) for f in ("once", "read", "state"))
        rows.append([n, k, s.rows, len(s.calls), len(s.launches), " + ".join(map(str, s.graphs())), mb(once), mb(read), mb(state), f"{(read + state) / PRACTICAL_BW * 1e3:.1f}", "yes" if k == default_k(n) else ""])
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
engine makes for so many streams. Expert bytes rest on the occupancy fit, and the times assume 225 GB/s and
nothing else: both are [ESTIMATE]s."""


def numbers(text):
    return [int(x) for x in text.split(",")]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", type=numbers, default=[1, 2, 4, 8], help="one or more, as in 1,8")
    ap.add_argument("--k", type=numbers, default=[0, 1, 2], help="drafts the step verifies")
    ap.add_argument("--drafts", type=int, choices=(-1, 0, 1, 2), help="drafts it makes: K unless given; 0 only stores the drafter's KV rows, -1 has no drafter")
    ap.add_argument("--context", type=int, default=5633, help="positions before the step, for the KV rows and the indexer")
    ap.add_argument("--list", action="store_true", help="every launch of one step")
    ap.add_argument("--check", nargs="+", metavar="EXPORT", help="nsys exports to sqlite, traced with --cuda-graph-trace=node")
    a = ap.parse_args(argv)
    try:
        if a.check:
            good = []
            for path in a.check:
                good.append(check(path))
                print()
            return 0 if all(good) else 1
        one = len(a.streams) == len(a.k) == 1
        if max(a.k) > MAX_K:
            print(f"K > {MAX_K} needs more ring entries than hybrid.rs has (RING_ENTRIES)\n")
        if a.list or a.drafts is not None or one:
            if not one:
                ap.error("--list and --drafts take one --streams and one --k")
            k = a.k[0]
            step = Step(Shape(a.streams[0], k, a.drafts if a.drafts is not None else k or -1), context=a.context)
            print(f"{step.shape}: {len(step.calls)} launcher calls, {len(step.launches)} launches in graphs of {' + '.join(map(str, step.graphs()))}\n")
            print(launch_table(step) if a.list else step_table(step) + "\n" + NOTES)
        else:
            print(grid_table(a.streams, a.k, a.context) + "\n" + NOTES)
        return 0
    except (BadExport, DoesNotFit, ValueError) as e:
        print(f"plan: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
