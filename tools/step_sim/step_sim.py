#!/usr/bin/env python3
"""How long a decode step takes, from its bytes and from what single kernels took in recordings. No GPU.

    python3 -IB tools/step_sim/step_sim.py                            1 to 8 streams with every window, drafts by MTP
    python3 -IB tools/step_sim/step_sim.py --streams 8 --k 1          one step: where its time goes
    python3 -IB tools/step_sim/step_sim.py --streams 1 --k 7 --drafts 0      … a window that the host drafted
    python3 -IB tools/step_sim/step_sim.py --streams 8 --k 1 --if "head screen=0.5"   … if a call took half its time
    python3 -IB tools/step_sim/step_sim.py --check                    against the steps timed so far
    python3 -IB tools/step_sim/step_sim.py --against <export.sqlite>  against the steps of an nsys export
    python3 -IB tools/step_sim/step_sim.py --json <file>              the costs of all steps, for the engine

--build names the commit whose kernels these are, in a table, for one step and in the costs alike. A step that no program
takes is refused, and so is an option that means nothing beside the others.

The calls, launches and bytes of a step come from tools/kernel_lab/plan.py. A call alone takes 2 µs a launch,
its bytes at 233 GB/s, and what its kernel computes on top. The two lanes of a fork share the memory, so a fork
takes as long as its longer lane, or as the bytes of both and a few µs in which not both lanes read.

Every time printed here is an [ESTIMATE] for a quiet host. README.md says how good it is and where it is wrong.
Exit status: 0; 1 if --check finds an error above 5 % that README.md does not have; 2 if there is nothing to say, or if
what there is to say cannot be written.
"""
import argparse
import functools
import itertools
import json
import os
import shutil
import sqlite3
import sys
from collections import Counter, namedtuple
from dataclasses import replace
from pathlib import Path

LAB = Path(__file__).resolve().parents[1] / "kernel_lab"
sys.path.insert(0, str(LAB))
import anatomy  # noqa: E402
import limits  # noqa: E402
from exports import BadExport, Export  # noqa: E402
from lab import table  # noqa: E402
from plan import FAMILY_OF, MAX_ENTRIES, MAX_WINDOW, NANO, STEP_ROWS, Build, DoesNotFit, Shape, Step, most_k, step_or_none  # noqa: E402

KERNELS = "6562d82"  # the commit whose kernels the tables are for
TOLERANCE = 0.05
MOST_TIMES = 1000  # the largest factor of --if: no kernel asks for more, and with 1e300 a step has no time that is a number

# ---- what the model knows --------------------------------------------------------------------------------------
# Taken from nsys recordings of 2026-12-22 (one4, h2a-c1, c8line, x-c4-line, x-line16, x-line24, x-q8-r7; for today's
# kernels f1a, x-f4-a, x-f8-a, x-u8-z-a), call by call, as the time a call had its lane beyond its bytes and launches.
# Only REREAD and what a fork takes for each row were fitted to the steps of `CASES`.

GB_S = 233.0  # device memory, by one lane or by both [MEASURED: docs/M0_NOTES.md, 232–233]
LAUNCH_US = 2.0  # from one kernel of a lane to the next
REREAD = 0.65  # the price of an expert's bytes that the step has read before: the rest comes from the L2 cache
ROW_US_PER_MB = 0.08  # K03: what each row adds for every MB of the matrix
NORM_US = 8.0
ROUTER_US = 16.0
ATTENTION_US = 15.0
# "a step's own" is from traces at 8,000 tokens with 1 and 4 streams: once 1.1 µs less than the kernels before, and for each
# stream 0.4 beyond the bytes. The size of the context counts through the bytes alone, so long ones come out too fast.
TOPK_US = {"a step's own": (26.9, 0.4), "one to four rows a copy": (28.0, 1.7), "one, three or four rows a copy": (12.0, 9.5)}  # once; for each stream
# The screens compute more than they read. By the rows of the kernel that takes them:
HEAD_US = {1: 60, 2: 65, 3: 75, 4: 95, 8: 180, 12: 385, 16: 690, 24: 1740}
OLDER_HEAD_US = {  # how much more by plan.py's `Build.heads`
    "512 threads": {1: 60, 2: 75, 3: 95, 4: 100, 8: 125, 24: 0},
    "spilling": {1: 60, 2: 75, 3: 95, 4: 100, 8: 175, 12: 95, 16: 0, 24: 350},
}
DRAFT_HEAD_US = {1: 50, 2: 90, 3: 120, 4: 150, 8: 180}
# What a fork of the trunk takes beyond the bytes of its two lanes, as when the experts wait for their router: so much for
# each of the first 16 rows and so much for each one more, for which K03 has other blocks. Recorded were 3 to 6 µs at 3
# rows, 25 to 37 at 8 and 48 to 78 at 16, of forks that last 430, 680 and 1,000. More rows were recorded on older kernels
# only, with 200 at 24.
FORK_US_PER_ROW = 4.5, 12.0
SPILLED_FORK_US = 160.0  # 13 to 16 rows on bbb05c4, before K03 had blocks for them that do not spill (5b6fe71)
# A fork of one row alone: its lanes hardly overlap (K03 has the device to itself for 140 of its 163 µs). A lone
# stream without drafts took 14.3 ms a step [MEASURED: G-D0 on 2762403, 70.0 tok/s], where the bytes give 13.5.
ONE_ROW_FORK_US = 28.0


def scratch_bytes(g=NANO):
    """K12's partial sums, per row. They are written, and read again from the L2 cache."""
    return 4 * limits.smqa_row_floats(g.attn_heads, g.head_dim, limits.ceil_div(g.idx_topk, limits.SMQA_CHUNK))


def by_kernel(us, rows):
    return next(v for most, v in us.items() if rows <= most)


def cost(call, rows, streams, reread=REREAD, build=Build()):
    """(bytes a call moves, µs it takes alone). `rows`: how many it serves."""
    again = call.read - call.once
    moved = call.once + (reread * again if call.what == "experts" else again) + call.state
    more = 0.0
    if FAMILY_OF[call.what] == "K03 linear":
        more = ROW_US_PER_MB * rows * call.once / 1e6
    elif FAMILY_OF[call.what] == "K02 norms":
        more = NORM_US
    elif call.what == "attention":
        moved += rows * scratch_bytes()
        more = ATTENTION_US
    elif call.what == "dsa top-k":
        once, each = TOPK_US[build.k11]
        more = once + each * streams
    elif call.what == "router":
        more = ROUTER_US
    elif call.what == "head screen":
        # No timings above 24 rows. Scale the last tile by the new tile width.
        more = by_kernel(HEAD_US, rows) if rows <= 24 else HEAD_US[24] * 32 / 24
        if build.heads != "once":
            more += by_kernel(OLDER_HEAD_US["512 threads" if build.heads == "512 threads" else "spilling"], min(rows, 24))
    elif call.what == "draft head":
        more = sum(by_kernel(DRAFT_HEAD_US, n) for n in limits.split_rows(rows, 8))
    return moved, LAUNCH_US * len(call.launches) + moved / GB_S / 1e3 + more


def fork_us(rows, build):
    """What a fork of the trunk takes beyond the bytes of both lanes."""
    if rows == 1:
        return ONE_ROW_FORK_US
    each, each_more = FORK_US_PER_ROW
    if build.k06 != "batch":  # a second read of the experts, which this build makes, hides the rest
        return each * rows
    if 12 < rows <= 16 and build.k03 not in ("once", "48 blocks"):
        return SPILLED_FORK_US
    return each * min(rows, 16) + each_more * max(rows - 16, 0)


# ---- a step ----------------------------------------------------------------------------------------------------

# bound: what sets a fork's time: "bytes", "main" or "side". us: that of `shares`, and in a fork of bytes `fork_us`.
Part = namedtuple("Part", "block forked bound us shares")
BEYOND = "forks, beyond their bytes"
PARTS = "trunk, one lane", "trunk, forks", "head, sampler", "drafter"


def part_of(block, forked):
    where = anatomy.part_of(block)
    return {"head": PARTS[2], "drafter": PARTS[3]}.get(where) or PARTS[forked]


def is_change(how):
    """Whether a call can change so: "once", or a factor from 0 to MOST_TIMES, which NaN is not."""
    return how == "once" or isinstance(how, (int, float)) and 0 <= how <= MOST_TIMES


class Timed:
    """The time of a planned step. `changes`: {call: "once" or a factor}, as --if takes them."""

    def __init__(self, step, changes=None, reread=REREAD):
        self.step, self.parts = step, []
        changes = changes or {}
        unknown = set(changes) - {c.what for c in step.calls}
        if unknown:
            raise ValueError(f"no call {', '.join(sorted(unknown))} in this step; it has {', '.join(dict.fromkeys(c.what for c in step.calls))}")
        if wrong := [f"{call}={how}" for call, how in changes.items() if not is_change(how)]:
            raise ValueError(f"{', '.join(wrong)}: a call reads every byte once, or takes 0 to {MOST_TIMES} times as long")
        n = step.streams
        for (block, forked), calls in itertools.groupby(step.calls, key=lambda c: (c.block, c.forked)):
            rows = n if block.startswith("draft") else step.rows
            costs = [(c, *self.changed(c, changes.get(c.what), rows, reread)) for c in calls]
            lanes = {lane: sum(us for c, _, us in costs if c.lane == lane) for lane in ("main", "side")}
            by_bytes = [moved / GB_S / 1e3 for _, moved, _ in costs]
            beyond = fork_us(step.rows, step.build) if forked and part_of(block, True) == PARTS[1] else 0.0
            if forked and sum(by_bytes) + beyond >= max(lanes.values()):
                bound, shares, us = "bytes", by_bytes, sum(by_bytes) + beyond
            else:
                bound = max(lanes, key=lanes.get)
                shares, us = [us if c.lane == bound else 0.0 for c, _, us in costs], lanes[bound]
            self.parts.append(Part(block, forked, bound, us, [(c, moved, s) for (c, moved, _), s in zip(costs, shares)]))
        self.ms = sum(p.us for p in self.parts) / 1e3

    def changed(self, call, change, rows, reread):
        if change == "once":
            call = call._replace(read=call.once)
        moved, us = cost(call, rows, self.step.streams, reread, self.step.build)
        factor = 1.0 if change in (None, "once") else change
        return factor * moved, factor * us

    def by_part(self):
        """Block by block, as `traced_parts` takes a recording apart: the norm in front of a fork counts with it."""
        forks, out = {p.block for p in self.parts if p.forked}, dict.fromkeys(PARTS, 0.0)
        for p in self.parts:
            out[part_of(p.block, p.block in forks)] += p.us / 1e3
        return out

    def by_call(self):
        """{(call, lane): [calls, MB, ms]}. The ms add up to the step. In a fork that the bytes bound, a call has the
        time of its bytes, and what the fork takes beyond them, if anything, stands by itself; else the lane that ends
        first has none."""
        out = {}
        for p in self.parts:
            more = p.us - sum(us for _, _, us in p.shares) if p.bound == "bytes" else 0.0  # none in a fork of the drafter
            beyond = [(BEYOND, "both", 0.0, more)] if more else []
            for what, lane, moved, us in [(c.what, c.lane, moved, us) for c, moved, us in p.shares] + beyond:
                t = out.setdefault((what, lane), [0, 0.0, 0.0])
                t[0], t[1], t[2] = t[0] + 1, t[1] + moved / 1e6, t[2] + us / 1e3
        return out

    @property
    def mb(self):
        return sum(moved for p in self.parts for _, moved, _ in p.shares) / 1e6


def widest(build):
    """The most rows of a stream's window that the kernels of a build take: four before 3a718e6."""
    return max(w for w in range(1, MAX_WINDOW + 1) if step_or_none(Shape(1, w - 1, -1), build))


def exceeded(streams, window, drafts, build):
    """The limit that such a step goes beyond, as "32 rows", or None if a program takes it. `plan.py` plans some that none
    takes, such as eight streams with seven drafts each, or minus one stream."""
    if streams < 1 or window < 1:
        raise ValueError(f"streams {streams}, K {window - 1}: a step has at least one stream, and K is at least 0")
    if drafts < -1:
        raise ValueError(f"drafts {drafts}: at least 0, or -1 for a step without a drafter")
    deepest = widest(build)
    for n, most, what in (
        (streams, MAX_ENTRIES, "streams"),
        (window, MAX_WINDOW, "rows a window"),
        (streams * window, STEP_ROWS, "rows"),
        (window, deepest, "rows a window on these kernels"),
        (drafts, min(most_k(streams), deepest - 1), "drafts a stream, as many as the next window has room for"),
    ):
        if n > most:
            return f"{most} {what}"
    return None


def planned(streams, window, drafts, build=Build(), same_text=False):
    """The step whose streams have `window` rows each and whose drafter makes `drafts`: -1 without a drafter, 0 where
    it only keeps its KV rows. ValueError if there is no such program."""
    if limit := exceeded(streams, window, drafts, build):
        raise ValueError(f"streams {streams}, K {window - 1}, drafts {drafts}: a step has at most {limit}")
    return Step(Shape(streams, window - 1, drafts), build, same_text=same_text)


def step_ms(streams, window, drafts, build=Build(), same_text=False):
    """ms of such a step."""
    return Timed(planned(streams, window, drafts, build, same_text)).ms


# ---- against what was timed ------------------------------------------------------------------------------------

TIMED = Build(k08="by route", k11="one to four rows a copy")  # none of them read W1 of the drafter's experts once for the rows of a step
BEFORE = replace(TIMED, k11="one, three or four rows a copy", k03="48 blocks")
FIRST = replace(BEFORE, k09="three records", k06="by route", k03="24 warps", heads="spilling")
BUILDS = {
    "e9a437f": FIRST,
    "eb5799b": FIRST,  # the same device code
    "3a718e6": replace(BEFORE, k06="by route", k03="24 warps", heads="spilling"),
    "bbb05c4": replace(BEFORE, k03="24 warps", heads="spilling"),  # experts read once
    "5b6fe71": replace(BEFORE, heads="spilling"),
    "7a314ff": replace(BEFORE, heads="512 threads"),
    "816f28d": BEFORE,
    "5fcf539": replace(TIMED, k11="one, three or four rows a copy"),
    "6562d82": TIMED,
}
# load: the host's 1-minute load. c1: what a c1 step at K = 2 took in the same session, for the busy hosts. Its ratio to
# the quiet one says how much slower everything ran. within: the error allowed, more only for one that README.md explains.
Case = namedtuple("Case", "what shape ms commit load c1 same_text source within", defaults=(None, False, "", TOLERANCE))
QUIET_C1 = 18.15
CALM_LOAD = 6  # of the 20 cores. Every session above it reached 16 or more, and there ratios between steps shift
SWEEP, GATES, NOTES, LEDGER = "docs/M2_NOTES.md §12", "docs/M2_NOTES.md §1", "docs/M2_NOTES.md §10", "docs/PERF_LEDGER.md"
CASES = [
    Case("c1, K = 2", (1, 3, 2), 18.15, "3a718e6", "3–4", source=SWEEP),
    Case("c1, K = 3", (1, 4, 3), 20.89, "3a718e6", "3–4", source=SWEEP),
    Case("c1, K = 4", (1, 5, 4), 23.21, "3a718e6", "3–4", source=SWEEP),
    Case("c1, K = 5", (1, 6, 5), 26.66, "3a718e6", "3–4", source=SWEEP),
    Case("c1, K = 7", (1, 8, 7), 29.87, "3a718e6", "3–4", source=SWEEP),
    Case("c4, eight prompts", (4, 2, 1), 29.25, "e9a437f", "15–23", 19.18, source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 45.55, "e9a437f", "15–23", 19.18, source=LEDGER),
    Case("c4, one prompt", (4, 2, 1), 25.48, "e9a437f", "13–21", 19.26, True, LEDGER),
    Case("c8, one prompt", (8, 2, 1), 40.02, "e9a437f", "13–21", 19.26, True, LEDGER),
    Case("c1, K = 2", (1, 3, 2), 18.09, "eb5799b", "2–3", source=LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 27.18, "eb5799b", "2", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 41.77, "eb5799b", "2", source=LEDGER),
    Case("c4, one prompt", (4, 2, 1), 23.17, "eb5799b", "2", None, True, LEDGER, within=0.10),
    Case("c8, one prompt", (8, 2, 1), 34.96, "eb5799b", "2", None, True, LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 27.06, "eb5799b", "2", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 41.33, "eb5799b", "2", source=LEDGER),
    Case("c8, K = 2", (8, 3, 2), 54.33, "eb5799b", "3", source=LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 27.36, "3a718e6", "2–4", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 41.27, "3a718e6", "2–4", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 39.88, "bbb05c4", "5–22", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 38.75, "5b6fe71", "5–16", source=LEDGER),
    Case("c1, K = 2", (1, 3, 2), 18.02, "7a314ff", "3–6", source=LEDGER),
    Case("c1, K = 4", (1, 5, 4), 22.95, "7a314ff", "4", source=LEDGER),
    Case("c1, K = 7", (1, 8, 7), 28.45, "7a314ff", "3–4", source=LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 26.46, "7a314ff", "2–3", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 38.49, "7a314ff", "2–3", source=LEDGER),
    Case("c1, K = 2", (1, 3, 2), 17.94, "816f28d", "2–5", source=LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 26.13, "816f28d", "2", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 38.08, "816f28d", "2", source=LEDGER),
    Case("c1, K = 2", (1, 3, 2), 17.99, "816f28d", "1–2", source=LEDGER),
    Case("c1, K = 4", (1, 5, 4), 22.32, "816f28d", "1–2", source=LEDGER),
    Case("c1, K = 7", (1, 8, 7), 27.65, "816f28d", "1–2", source=LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 26.18, "816f28d", "2–5", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 37.86, "816f28d", "2–4", source=LEDGER),
    Case("c8, K = 2", (8, 3, 2), 48.62, "816f28d", "1–2", source=LEDGER),
    Case("c1, K = 2", (1, 3, 2), 17.95, "5fcf539", "1–2", source=LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 26.03, "5fcf539", "2–4", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 37.24, "5fcf539", "2–4", source=LEDGER),
    Case("c1, K = 2", (1, 3, 2), 17.96, "6562d82", "2", source=LEDGER),
    Case("c1, K = 4", (1, 5, 4), 21.91, "6562d82", "2", source=LEDGER),
    Case("c1, K = 7", (1, 8, 7), 27.11, "6562d82", "1", source=LEDGER),
    Case("c4, eight prompts", (4, 2, 1), 25.97, "6562d82", "2–3", source=LEDGER),
    Case("c8, eight prompts", (8, 2, 1), 37.18, "6562d82", "2–3", source=LEDGER),
    Case("c8, K = 2", (8, 3, 2), 47.69, "6562d82", "1–2", source=LEDGER),
    Case("c1, K = 0", (1, 1, -1), 13.81, "6562d82", "3", source=GATES),  # 72.4 decode tok/s, one token a step
    Case("c4, eight prompts", (4, 2, 1), 26.30, "6562d82", "2", source=NOTES),
    Case("c8, eight prompts", (8, 2, 1), 38.29, "6562d82", "2", source=NOTES),
    Case("c4, one prompt", (4, 2, 1), 20.64, "6562d82", "2", None, True, NOTES),
    Case("c8, one prompt", (8, 2, 1), 25.98, "6562d82", "2", None, True, NOTES),
]
# docs/ADRs/ADR-003, §"K by the number of streams": {(streams, K): ms} on an older build (12cb969), load 4 to 14.
# Its kernels were slower than those of 3a718e6, so the check looks at how evenly the model of these misses them.
OLDER = {(2, 1): 22.4, (2, 2): 25.5, (3, 1): 26.2, (3, 2): 30.8, (4, 1): 28.9, (4, 2): 36.2, (5, 1): 33.3, (5, 2): 44.5, (6, 1): 37.4, (6, 2): 49.7, (8, 0): 28.25, (8, 1): 44.2, (8, 2): 59.1}


def checked():
    """[(Case, the model's ms, its error)]."""
    out = []
    for case in CASES:
        ms = step_ms(*case.shape, BUILDS[case.commit], case.same_text) * (case.c1 or QUIET_C1) / QUIET_C1
        out.append((case, ms, ms / case.ms - 1))
    return out


def older():
    """{(streams, K): measured over modelled}."""
    return {(n, k): ms / step_ms(n, 1 + k, k or -1, BUILDS["3a718e6"]) for (n, k), ms in OLDER.items()}


def check():
    found = checked()
    said = lambda c, e: "" if abs(e) <= TOLERANCE else "known" if abs(e) <= c.within else "TOO FAR"
    rows = [[c.what, c.commit, f"{c.shape[0]} x {c.shape[1]}", c.load, f"{(c.c1 or QUIET_C1) / QUIET_C1:.3f}", f"{c.ms:.2f}", f"{ms:.2f}", f"{e:+.1%}", said(c, e), c.source] for c, ms, e in found]
    print(table(["step", "kernels", "rows", "host load", "factor", "measured ms", "model ms", "error", "", "source"], rows, left=2))
    ratios = older()
    print(f"\nfactor: the c1 step of that session over {QUIET_C1} ms, 1 where it is not known. One prompt: every stream runs the same text.")
    print(f"ADR-003's {len(ratios)} steps of an older build took {min(ratios.values()):.2f} to {max(ratios.values()):.2f} times what the model gives 3a718e6.")
    known = sum(said(c, e) == "known" for c, _, e in found)
    print(f"{len(found)} steps on {len({c.commit for c in CASES})} builds, {sum(abs(e) <= TOLERANCE for _, _, e in found)} of them within {TOLERANCE:.0%}" + (f"; {known} known to be further off: README.md, 'Where it is wrong'" if known else "") + ".")
    return all(abs(e) <= c.within for c, _, e in found)


def steps_of(path):
    """(the steps of an export, what to say about their lanes, the kinds of them that plan.py knows). BadExport also for what
    exports.py lets through: a file that may not be opened, and kernels without a name or a time."""
    try:
        played, said = anatomy.play(Export(path))
        for k in itertools.chain.from_iterable(s.kernels for s in played):
            if not (isinstance(k.start, int) and isinstance(k.end, int)):  # SQLite would even keep an infinite one
                raise TypeError(f"{k.name} ran from {k.start} to {k.end} ns")
        return played, said, [k for k in anatomy.kinds(played) if k.calls]
    except sqlite3.Error as e:
        raise BadExport(f"{path}: {e}") from None
    except (AttributeError, LookupError, TypeError, ValueError) as e:
        raise BadExport(f"{path}: damaged, as if its kernels had no names or times ({type(e).__name__}: {e})") from None


def against(path):
    """Prints how the steps of an export compare with the model. False, and the reason, if there is nothing to compare."""
    try:
        played, said, kinds = steps_of(path)
    except (BadExport, OSError) as e:
        print(f"step_sim: {e}", file=sys.stderr)
        return False
    print(f"{path}: {len(played)} steps; {said}")
    if not kinds:
        print("step_sim: plan.py knows none of these steps, so there is nothing to compare", file=sys.stderr)
        return False
    rows = []
    for k in kinds:
        t = Timed(k.step)
        traced, own = traced_parts(k), t.by_part()
        rows.append([k.name, len(k.steady), f"{k.mean:.2f}", f"{t.ms:.2f}", f"{t.ms / k.mean - 1:+.1%}", *(f"{traced[p]:.2f} {own[p] - traced[p]:+.2f}" for p in PARTS)])
    print("\n" + table(["step", "steady", "traced ms", "model ms", "error", *PARTS], rows))
    print("\nParts: traced ms, and how much more the model has. nsys itself adds 0 to 4 % to a step.")
    return True


def traced_parts(kind):
    """{part: mean ms over a kind's steady steps}. A block lasts from the end of the one before it to its own."""
    out = dict.fromkeys(PARTS, 0.0)
    blocks = [list(numbered) for _, numbered in itertools.groupby(enumerate(kind.calls), key=lambda x: x[1].block)]
    for s in kind.steady:
        before = min(k.start for k in s.kernels)
        for block in blocks:
            end = max(s.kernels[i].end for i, _ in block)
            out[part_of(block[0][1].block, any(c.forked for _, c in block))] += (end - before) / len(kind.steady) / 1e6
            before = end
    return out


# ---- the costs of all steps ------------------------------------------------------------------------------------

FORMAT = "sparkplug-step-costs/1"
ABOUT = {
    "off": "ms of a step without a drafter in its program",
    "track": "ms if the drafter only keeps its KV rows, as behind a window drafted by the host, whose own work is not in it. Only windows of two rows have run this way so far: the last step of a request",
    "draft": "ms if the MTP drafter makes 1, 2, ... drafts for the next step: draft[n - 1] for n",
    "window": "rows of each stream: one token and window - 1 drafts to verify",
    "measured": "steps that were timed on these kernels, each shape once, with different prompts in the streams. drafts: 0 is a step of `off`, n one of draft[n - 1]",
}


def shapes(build=Build()):
    """(streams, window) of every step a program has room for."""
    return [(n, w) for n in range(1, MAX_ENTRIES + 1) for w in range(1, MAX_WINDOW + 1) if not exceeded(n, w, -1, build)]


def calm(case):
    """Whether a step was timed on a host with little else to do, by the highest load of the session."""
    return float(case.load.split("–")[-1]) <= CALM_LOAD


def costs(commit=KERNELS):
    """What --json writes, for the kernels of `commit`. The drafts go as far as the next window has room for them."""
    build = BUILDS[commit]
    if missing := len(shapes()) - len(shapes(build)):  # the engine refuses a table with a hole
        raise ValueError(f"no costs of all steps by the kernels of {commit}: they take windows of at most {widest(build)} rows, which leaves out {missing} of {len(shapes())} shapes")
    ms = lambda *shape: round(step_ms(*shape, build), 2)
    steps = [
        {"streams": n, "window": w, "rows": n * w, "off": ms(n, w, -1), "track": ms(n, w, 0), "draft": [ms(n, w, d) for d in range(1, most_k(n) + 1)]}
        for n, w in shapes()
    ]
    # A reader takes a measured step in place of the model's. So each stands there once, with the first timing in CASES.
    timed = {}
    for c in CASES:
        if c.commit == commit and c.shape[2] and not c.same_text and calm(c):  # 0 would be a drafter that only keeps its KV rows
            timed.setdefault(c.shape, c)
    good = f"within {TOLERANCE:.0%} of the steps under `measured`" if timed else "none of its steps has been timed on one"
    return {
        "format": FORMAT,
        "unit": "ms",
        "kind": f"[ESTIMATE: tools/step_sim, bytes at {GB_S:.0f} GB/s and times of single kernels] on a quiet host; {good}",
        "kernels": commit,
        "about": ABOUT,
        "measured": [{"streams": n, "window": w, "drafts": max(d, 0), "ms": c.ms, "load": c.load, "source": c.source} for (n, w, d), c in sorted(timed.items())],
        "steps": steps,
    }


def written(costs):
    """JSON with one step a line, so that a diff shows which steps changed. ValueError if a time is no number: JSON has no NaN."""
    dumps = functools.partial(json.dumps, ensure_ascii=False, allow_nan=False)
    out = []
    for key, value in costs.items():
        rows = [dumps(row) for row in value] if isinstance(value, list) else None
        text = "[\n    " + ",\n    ".join(rows) + "\n  ]" if rows else dumps(value, indent=2).replace("\n", "\n  ")
        out.append(f"  {dumps(key)}: {text}")
    return "{\n" + ",\n".join(out) + "\n}\n"


def is_stdout(path):
    """Whether what is written to `path` comes out of the standard output, as with /dev/stdout."""
    try:
        return os.path.samestat(path.stat(), os.fstat(sys.stdout.fileno()))
    except (AttributeError, OSError, ValueError):  # there is no such file yet, or no file behind the standard output
        return False


def save(path, text):
    """Writes a file whole or not at all: where there is no room for a table, the one that was there stays."""
    to, there = Path(os.path.realpath(path)), path.exists()  # a link stays one
    if there and not (path.is_file() and to.stat().st_uid == os.geteuid() and os.access(to, os.W_OK) and os.access(to.parent, os.W_OK)):
        # A device, which has no table to lose; a file that would change hands; a folder that takes no second one; or this
        # says why it cannot be written.
        path.write_text(text, encoding="utf-8")
        return
    unfinished = to.with_name(f"step_sim.{os.getpid()}.tmp")
    try:
        with unfinished.open("x", encoding="utf-8") as file:
            file.write(text)
        if there:
            shutil.copymode(to, unfinished)
        unfinished.replace(to)
    except OSError as e:
        raise OSError(e.errno, e.strerror, str(path)) from None
    finally:
        unfinished.unlink(missing_ok=True)


# ---- tables ----------------------------------------------------------------------------------------------------


def grid(streams, ks, build):
    rows, refused = [], []
    for n, k in itertools.product(streams, ks):
        if limit := exceeded(n, 1 + k, k, build):
            refused.append((n, k, limit))
            continue
        off, track, mtp = (step_ms(n, 1 + k, d, build) for d in (-1, 0, k))
        rows.append([n, k, n * (1 + k), f"{off:.1f}", f"{track:.1f}", f"{mtp:.1f}" if k else "-"])
    said = [f"streams {n}, K {k}: a step has at most {limit}" for n, k, limit in refused]
    if not rows:
        raise ValueError("\n".join(said))
    if len(said) > 3:
        said = [f"{left} step{'s' * (left > 1)} left out: more than {limit}" for limit, left in Counter(limit for _, _, limit in refused).most_common()]
    return "\n".join([table(["streams", "K", "rows", "no drafter", "host drafts", "MTP makes K"], rows, left=0), *said])


def one_step(t, before=None):
    forks = [p for p in t.parts if p.forked]
    bound = {b: sum(p.bound == b for p in forks) for b in ("bytes", "main", "side")}
    lines = [f"{t.step.shape}: {t.ms:.2f} ms, {t.mb:,.0f} MB" + (f"; {before.ms:.2f} ms as it is, {t.ms - before.ms:+.2f}" if before else "")]
    lines.append(" + ".join(f"{part} {ms:.2f}" for part, ms in t.by_part().items() if ms))
    lines.append(f"{len(forks)} forks: {bound['bytes']} take as long as the bytes of both lanes, {bound['main']} as the main lane, {bound['side']} as the side lane\n")
    rows = [[what, lane, calls, f"{mb:,.0f}" if mb else "-", f"{ms:.2f}", f"{ms / t.ms:.1%}"] for (what, lane), (calls, mb, ms) in sorted(t.by_call().items(), key=lambda x: -x[1][2])]
    return "\n".join(lines) + table(["call", "lane", "calls", "MB", "ms", "share"], rows, left=2)


def number(text):
    """`8`. An underscore is no digit here: int() takes 1_6 for 16."""
    if "_" in text:
        raise ValueError(text)
    return int(text)


def numbers(text):
    """`1,8`."""
    return [number(x) for x in text.split(",")]


def change(text):
    """`experts=once`, `head screen=0.5`."""
    call, _, given = map(str.strip, text.partition("="))
    how = given if given == "once" else float(given)
    if not call or "_" in given or not is_change(how):  # float() takes 0_5 for 5
        raise ValueError(text)
    return call, how


class Once(argparse.Action):
    """An option with one value. argparse itself takes the last of several, and drops the others without a word."""

    def __call__(self, parser, namespace, values, option=None):
        if getattr(namespace, self.dest) is not None:
            raise argparse.ArgumentError(self, "given twice")
        setattr(namespace, self.dest, values)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", action=Once, type=numbers, help="one or more, as in 1,8")
    ap.add_argument("--k", action=Once, type=numbers, help="drafts each stream verifies")
    ap.add_argument("--drafts", action=Once, type=number, choices=range(-1, MAX_WINDOW), metavar="N", help="drafts the MTP drafter makes: K unless given; 0 if the host drafts, -1 without a drafter")
    ap.add_argument("--same-text", action="store_true", help="all streams run one text, half of them a step ahead, so they need fewer experts")
    ap.add_argument("--build", action=Once, choices=BUILDS, metavar="COMMIT", help=f"the kernels of {', '.join(BUILDS)}: the last unless given")
    ap.add_argument("--if", dest="changes", type=change, action="append", default=[], metavar="CALL=once|FACTOR", help=f"a call that reads every byte once, or takes FACTOR times as long, 0 to {MOST_TIMES}")
    other = ap.add_mutually_exclusive_group()
    other.add_argument("--check", action="store_true", help="the model against the steps timed so far, on every build")
    other.add_argument("--against", action="extend", nargs="+", metavar="EXPORT", help="nsys exports to sqlite, traced with --cuda-graph-trace=node; they tell their build")
    other.add_argument("--json", action=Once, type=Path, metavar="FILE", help="write the costs of all steps, by the kernels of --build")
    a = ap.parse_args(argv)
    given = {"--streams": a.streams, "--k": a.k, "--drafts": a.drafts, "--same-text": a.same_text or None, "--if": a.changes or None}
    for mode, on, also in ("--check", a.check, {"--build": a.build}), ("--against", a.against, {"--build": a.build}), ("--json", a.json, {}):
        if on and (idle := [option for option, value in (given | also).items() if value is not None]):
            ap.error(f"{mode} takes no {' or '.join(idle)}")
    changes = dict(a.changes)
    if len(changes) < len(a.changes):
        ap.error("--if names a call twice")
    commit, streams, ks = a.build or KERNELS, a.streams or [1, 2, 3, 4, 6, 8], a.k or list(range(MAX_WINDOW))
    try:
        if a.check:
            return 0 if check() else 1
        if a.against:
            return 0 if all([against(path) for path in a.against]) else 2
        if a.json:
            text, said = written(costs(commit)), f"{a.json}: {len(shapes())} shapes" + (f" by the kernels of {commit}" if a.build else "")
            if is_stdout(a.json):  # whoever reads the table there has no use for a line behind it
                sys.stdout.buffer.write(text.encode("utf-8"))
                print(said, file=sys.stderr)
            else:
                save(a.json, text)
                print(said)
            return 0
        if len(streams) == len(ks) == 1:
            k = ks[0]
            step = planned(streams[0], 1 + k, a.drafts if a.drafts is not None else k or -1, BUILDS[commit], a.same_text)
            print(one_step(Timed(step, changes), Timed(step) if changes else None))
        elif a.drafts is not None or a.changes or a.same_text:
            ap.error("--drafts, --if and --same-text take one --streams and one --k")
        else:
            print(grid(streams, ks, BUILDS[commit]) + f"\n\nms on a quiet host by the kernels of {commit} [ESTIMATE]. K: drafts each stream verifies. host drafts: the drafter only keeps its KV rows.")
        return 0
    except (DoesNotFit, ValueError, OSError) as e:
        print(f"step_sim: {e}", file=sys.stderr)
        return 2


def ended(status):
    """`status`, or 2 if what was printed did not get out. Python itself can lose a page to a full disk and exit with 0."""
    try:
        print(end="", flush=True)
    except OSError as e:
        print(f"step_sim: {e}", file=sys.stderr)
        sys.stdout = None  # or Python tries once more, and exits with 120
        return 2
    return status


if __name__ == "__main__":
    sys.exit(ended(main()))
