#!/usr/bin/env python3
"""Where the time of a decode step goes: an nsys export taken apart by lane and kernel. No GPU.

    python3 -IB tools/kernel_lab/anatomy.py <export.sqlite>               each kind of step by lane, the commonest by kernel
    python3 -IB tools/kernel_lab/anatomy.py <export.sqlite> --step 3      … another line of that list by kernel
    python3 -IB tools/kernel_lab/anatomy.py <export.sqlite> --by call     by what the step program calls them, with their GB/s
    python3 -IB tools/kernel_lab/anatomy.py <export.sqlite> --by block    block by block

The export: `nsys export --type sqlite` of a run traced with `--cuda-graph-trace=node`. One without the step
boundary kernel (k_head_order, or --boundary) is refused, with exit status 2: it has no steps.

A step lasts from its first kernel's start to its last one's end. Figures are means over the steady steps of
a kind: those within 12 % of its median. plan.py says on which lane a kernel ran. Steps it has no plan for get
their lanes by kernel name, which leaves the latent projections on the main lane.

A lane is busy while one of its kernels runs, and its kernels overlap: the next one starts early, reads
weights, then waits for the one before. So a lane's time belongs to the oldest of its kernels still running:
`ms` adds up to the lane's busy time, while the durations nsys traced (`traced ms`) add up to more.
"""
import argparse
import statistics
import sys
from collections import Counter, namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exports import STEP_BOUNDARY, BadExport, Export  # noqa: E402
from lab import table  # noqa: E402
from plan import Reading  # noqa: E402

# How the names of the routed experts' kernels start; k_s2_: --packed-scales; the last two: W2 by column.
SIDE_KERNELS = "k_router_", "k_linear_gate_bf16", "k_linear_gemm<2>", "k_expert", "k_s2_", "k_w2_columns", "k_columns_"
STEADY = 0.12

# One step: its kernels in program order, the lane of each, the plan's call of each, and its plan (None without one).
Played = namedtuple("Played", "kind kernels lanes calls step")


def part_of(block):
    """The part of a step a plan's block belongs to."""
    return "head" if block in ("head", "sampler") else "drafter" if block.startswith(("mtp", "draft")) else "trunk"


def lane_by_name(kernel):
    return "side" if kernel.name.startswith(SIDE_KERNELS) else "main"


def span(kernels):
    return max(k.end for k in kernels) - min(k.start for k in kernels)


def sweep(kernels, lanes):
    """One step's time in ns: ({"both", "main", "side", "idle"}, [own], [alone]).

    own: how long a kernel was the oldest one running on its lane; alone: the part of it when the other
    lane was idle. `main` and `side` are the times when only that lane was busy."""
    events = [(t, begins, i) for i, k in enumerate(kernels) if k.end > k.start for t, begins in ((k.start, 1), (k.end, 0))]
    events.sort()
    time, own, alone = dict.fromkeys(("both", "main", "side", "idle"), 0), [0] * len(kernels), [0] * len(kernels)
    running = {"main": set(), "side": set()}
    now = events[0][0]
    for t, begins, i in events:
        if t > now:
            oldest = [min(live) for live in running.values() if live]
            state = "both" if len(oldest) == 2 else lanes[oldest[0]] if oldest else "idle"
            time[state] += t - now
            for j in oldest:
                own[j] += t - now
                if state != "both":
                    alone[j] += t - now
            now = t
        (running[lanes[i]].add if begins else running[lanes[i]].remove)(i)
    return time, own, alone


def joins(kernels, lanes, calls):
    """How much later than the other lane one reached the join, summed over a step's forks: {"main", "side"} in ns."""
    ends = {}
    for k, lane, call in zip(kernels, lanes, calls):
        if call.forked:
            fork = ends.setdefault(call.block, {"main": 0, "side": 0})
            fork[lane] = max(fork[lane], k.end)
    late = {"main": 0, "side": 0}
    for fork in ends.values():
        last = max(fork, key=fork.get)
        late[last] += fork[last] - min(fork.values())
    return late


def parts(kernels, calls):
    """The step's time in ns up to the end of the trunk, of the head and sampler, and of the drafter."""
    ends = {}
    for k, call in zip(kernels, calls):
        part = part_of(call.block)
        ends[part] = max(ends.get(part, 0), k.end)
    out, before = {}, min(k.start for k in kernels)
    for part in ("trunk", "head", "drafter"):
        if part in ends:
            out[part], before = ends[part] - before, ends[part]
    return out


def play(export, boundary=STEP_BOUNDARY, by_name=False):
    """([Played], what to say about how the lanes were found)."""
    if by_name:
        steps, said = [(graphs, None) for graphs in export.steps(boundary)], "lanes by kernel name, as asked"
    else:
        reading = Reading(export, boundary)
        steps, said = reading.steps, f"lanes from plan.py; build: {reading.build}" if reading.build else "no plan for these steps, lanes by kernel name"
        said += "".join(f"\nNOT AS PLANNED: {why}" for why in reading.why)
    out = []
    for graphs, step in steps:
        kernels = [k for nodes in graphs for k in nodes]
        if not any(k.end > k.start for k in kernels):
            raise BadExport(f"{export.path}: a step whose {len(kernels)} kernels all took no time")
        calls = step.call_of_each if step else None
        lanes = [c.lane for c in calls] if step else [lane_by_name(k) for k in kernels]
        rows = kernels[0].grid[1]
        out.append(Played(str(step.shape) if step else f"{rows} row{'s' * (rows > 1)}, {len(kernels)} kernels", kernels, lanes, calls, step))
    return out, said


class Kind:
    """The steady steps of one kind, and their mean times in ms."""

    def __init__(self, steps):
        self.steps = len(steps)
        spans = [span(s.kernels) for s in steps]
        self.median = statistics.median(spans)
        if not any(map(self.near, spans)):  # it lies halfway between two middle ones that differ: take the lower of them
            self.median = statistics.median_low(spans)
        self.steady = [s for s, ns in zip(steps, spans) if self.near(ns)]
        self.name, self.calls, self.step = steps[0].kind, steps[0].calls, steps[0].step
        lanes, late, segments = Counter(), Counter(), Counter()
        self.own, self.alone, self.traced = ([0] * len(steps[0].kernels) for _ in range(3))
        for s in self.steady:
            time, own, alone = sweep(s.kernels, s.lanes)
            lanes.update(time)
            if s.calls:
                late.update(joins(s.kernels, s.lanes, s.calls))
                segments.update(parts(s.kernels, s.calls))
            for i, k in enumerate(s.kernels):
                self.own[i] += own[i]
                self.alone[i] += alone[i]
                self.traced[i] += k.end - k.start
        self.lanes, self.late, self.parts = ({k: self.ms(v) for k, v in c.items()} for c in (lanes, late, segments))
        self.mean = sum(self.lanes.values())

    def near(self, ns):
        return abs(ns - self.median) <= STEADY * self.median

    def ms(self, ns):
        return ns / len(self.steady) / 1e6

    def by(self, what):
        """{key: [launches, ms, alone, share, traced, MB]}; what: "kernel", "call" or "block". MB: weights as read
        and state, from the plan."""
        out = {}
        one = self.steady[0]
        for i, (k, lane) in enumerate(zip(one.kernels, one.lanes)):
            call = self.calls[i] if self.calls else None
            key = (k.name if what == "kernel" else getattr(call, "what" if what == "call" else "block"), lane)
            moved = (call.read + call.state) / len(call.launches) / 1e6 if call else 0
            t = out.setdefault(key, [0, 0, 0, 0, 0, 0])
            for j, v in enumerate((1, self.ms(self.own[i]), self.ms(self.alone[i]), self.ms(self.own[i] + self.alone[i]) / 2, self.ms(self.traced[i]), moved)):
                t[j] += v
        return out


def kinds(played):
    """The kinds of step in a run, the one that took most time first. Those of a kind launch the same kernels: figures
    are means by place in the step, and two that differ may have equally many rows and kernels."""
    groups = {}
    for s in played:
        groups.setdefault((s.kind, tuple(k.name for k in s.kernels)), []).append(s)
    return sorted(map(Kind, groups.values()), key=lambda k: -k.steps * k.median)


def overview(found):
    rows = []
    for i, k in enumerate(found, 1):
        late = [f"{k.late[lane]:.2f}" if k.late else "-" for lane in ("side", "main")]
        rows.append([i, k.name, k.steps, len(k.steady), f"{k.median / 1e6:.2f}", f"{k.mean:.2f}", *(f"{k.lanes[x]:.2f}" for x in ("both", "main", "side", "idle")), *late])
    return table(["#", "step", "steps", "steady", "median ms", "mean ms", "both lanes", "main alone", "side alone", "idle", "side late", "main late"], rows, left=2)


def detail(kind, what):
    rows, sums = [], [0] * 6
    planned = what != "kernel"  # a call's bytes are not those of one of its kernels
    items = sorted(kind.by(what).items(), key=(lambda x: 0) if what == "block" else (lambda x: -x[1][3]))
    for (name, lane), t in items:
        launches, ms, alone, share, traced, moved = t
        # Nothing to divide by if an older kernel of the lane was running all the time.
        bytes_ = [f"{moved:,.1f}" if moved else "-", f"{moved / ms:.0f}" if moved and ms else "-"]
        rows.append([name, lane, launches, f"{ms:.3f}", f"{ms * 1e3 / launches:.1f}", f"{alone:.3f}", f"{share:.3f}", f"{share / kind.mean:.1%}", f"{traced:.3f}", *(bytes_ if planned else [])])
        sums = [a + b for a, b in zip(sums, t)]
    idle = kind.lanes["idle"]
    rows.append(["idle", "", "", "", "", "", f"{idle:.3f}", f"{idle / kind.mean:.1%}", ""] + [""] * 2 * planned)
    rows.append(["step", "", sums[0], f"{sums[1]:.3f}", "", f"{sums[2]:.3f}", f"{sums[3] + idle:.3f}", "", f"{sums[4]:.3f}"] + ([f"{sums[5]:,.1f}", f"{sums[5] / kind.mean:.0f}"] if planned else []))
    return table([what, "lane", "launches", "ms", "us each", "alone ms", "share ms", "share", "traced ms"] + ["MB", "GB/s"] * planned, rows, left=2)


NOTES = """
both lanes, main alone, side alone, idle: they add up to the mean step. side late, main late: how much later than
the other that lane reached the joins, summed over the step's forks. The lanes share the SMs, so one can be alone
because the other found no room to start, and not because a join waits for it.
ms: a lane's time by its oldest running kernel. alone ms: the part of it with the other lane idle. share ms:
alone, plus half of the time with both lanes busy."""
MOVED = """MB: weights as read, and state, from plan.py; the experts' are an [ESTIMATE]. GB/s: MB per ms of the lane, so a
kernel that shares the memory with the other lane has a higher rate than it gets here."""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export")
    ap.add_argument("--step", type=int, default=1, metavar="N", help="which kind of step to take apart: its # in the list")
    ap.add_argument("--by", choices=("kernel", "call", "block"), default="kernel")
    ap.add_argument("--lanes", choices=("plan", "name"), default="plan", help="where a kernel's lane comes from")
    ap.add_argument("--boundary", default=STEP_BOUNDARY, metavar="KERNEL", help="the kernel every step has: k_head_post in a run without the screen, which also means k_head_check")
    a = ap.parse_args(argv)
    try:
        played, said = play(Export(a.export), a.boundary, a.lanes == "name")
    except BadExport as e:
        print(f"anatomy: {e}", file=sys.stderr)
        return 2
    found = kinds(played)
    if not 1 <= a.step <= len(found):
        ap.error(f"--step: the export has kinds 1 to {len(found)}")
    kind = found[a.step - 1]
    if a.by != "kernel" and not kind.calls:
        print(f"anatomy: --by {a.by} needs the plan, and there is none for {kind.name}: {said}", file=sys.stderr)
        return 2
    print(f"{a.export}: {len(played)} steps; {said}\n")
    print(overview(found))
    print(f"\n{kind.name}: {kind.mean:.2f} ms" + (" = " + " + ".join(f"{name} {ms:.2f}" for name, ms in kind.parts.items()) if kind.parts else ""))
    print(f"\n{detail(kind, a.by)}\n{NOTES}" + (f"\n{MOVED}" if a.by != "kernel" else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
