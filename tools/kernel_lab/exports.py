"""Reads an nsys export: the kernels of a run, and the decode steps among them.

`nsys export --type sqlite` of a run traced with `--cuda-graph-trace=node`. A decode step is a captured
graph; device.rs cuts it in two after its first 16 launcher calls, so a step is two graph launches. The
kernels of one graph launch share its correlation id, and their node ids follow the order in which the
step program launched them, whatever stream they ran on: the side lane of a fork first, then the main one.
"""
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import NamedTuple

from lab import kernel_name

STEP_BOUNDARY = "k_head_order"  # K13 runs it once in every step (once per entry before the head served a batch)
FULL_HEAD_ENDS = frozenset({"k_head_post", "k_head_check"})  # the check behind K13's full head: one per entry, or one for all that share it
STEP_START = "k_embed_gather"
KERNELS = "CUPTI_ACTIVITY_KIND_KERNEL"
NUMBERS = "start end streamId correlationId gridX gridY gridZ blockX blockY blockZ staticSharedMemory dynamicSharedMemory registersPerThread".split()
# What no kernel's row may have, as SQL: a tool would end in a traceback on it, or add up times that never were.
FAULTS = {f"no {column}": f"typeof({column}) <> 'integer'" for column in NUMBERS} | {
    "no times (0 is what CUPTI writes then)": "start = 0 and end = 0",
    "an end before the start": "end < start",
    "a grid or block of no size": "min(gridX, gridY, gridZ, blockX, blockY, blockZ) < 1",
}
NODE = "graphNodeId"  # null for a kernel that no graph launched; not every nsys has the column


class BadExport(Exception):
    """Not an export these tools can say anything about."""


def ends_of(boundary):
    """The kernels that stand for a boundary. A run without the screen has the one check of the full head in some steps and
    the other in the rest, so either name means both."""
    return FULL_HEAD_ENDS if boundary in FULL_HEAD_ENDS else frozenset({boundary})


class Kernel(NamedTuple):
    start: int  # ns
    end: int
    stream: int
    correlation: int
    node: int  # 0: launched on its own, not by a graph
    name: str
    grid: tuple
    threads: int
    static: int
    dynamic: int
    registers: int


class Export:
    def __init__(self, path):
        self.path = Path(path)
        try:
            if not self.path.is_file():
                raise BadExport(f"{path}: no such file")
            if beside := self._unfinished():
                raise BadExport(f"{path}: {beside} beside it says that a writer has not finished; wait for nsys, or export again")
            # Read only, and without the journal files a writer would leave beside the export.
            with closing(sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
                self.kernels = self._read(db)
        except (OSError, sqlite3.Error) as e:
            raise BadExport(f"{path}: {e}") from None

    def _unfinished(self):
        """The name of a file with pages that are not in the export yet, or that would be taken back; or None. SQLite
        heeds it, but for `immutable`. The first byte of a journal that is over is 0."""
        for kind in "-wal", "-journal":
            beside = Path(f"{self.path.resolve()}{kind}")
            if beside.is_file():
                with beside.open("rb") as f:
                    if f.read(1).strip(b"\0"):
                        return beside.name

    def _read(self, db):
        columns = {row[1] for row in db.execute(f"pragma table_info({KERNELS})")}
        if not columns:
            raise BadExport(f"{self.path}: no {KERNELS} table; it is not an nsys export with CUDA kernels")
        may_not_be = FAULTS | ({f"no number as {NODE}": f"typeof({NODE}) not in ('integer', 'null')"} if NODE in columns else {})
        faults = " ".join(f"when {is_so} then '{fault}'" for fault, is_so in may_not_be.items())
        if found := db.execute(f"select case {faults} else '' end as fault, count(*) from {KERNELS} where fault <> '' group by fault").fetchone():
            raise BadExport(f"{self.path}: {found[0]} in {found[1]:,} of its kernels")
        names = {}
        for i, text in db.execute(f"select demangledName, value from (select distinct demangledName from {KERNELS}) left join StringIds on id = demangledName"):
            if not text or not isinstance(text, str):
                raise BadExport(f"{self.path}: a kernel without a name (StringIds has none for {i})")
            names[i] = kernel_name(text)
        node = NODE if NODE in columns else "0"
        if {NODE, "globalPid"} <= columns:
            (launched,) = db.execute(f"select count(distinct globalPid) from {KERNELS} where {NODE} <> 0").fetchone()
            if launched > 1:
                raise BadExport(f"{self.path}: graphs of {launched} processes, which a correlation id does not tell apart")
        rows = db.execute(
            f"select start, end, streamId, correlationId, {node}, demangledName, gridX, gridY, gridZ, blockX * blockY * blockZ,"
            f" staticSharedMemory, dynamicSharedMemory, registersPerThread from {KERNELS} order by start, end"
        )
        return [Kernel(s, e, st, c, n or 0, names[d], (x, y, z), t, ss, ds, r) for s, e, st, c, n, d, x, y, z, t, ss, ds, r in rows]

    def require(self, boundary=STEP_BOUNDARY):
        """Refuses an export without the kernel every step has: a `step` found in it would be an accident."""
        ends = ends_of(boundary)
        if any(k.name in ends for k in self.kernels):
            return
        names = ", ".join(sorted({k.name for k in self.kernels})) or "none"
        hint = "" if any(k.node for k in self.kernels) else " Nor has it graph nodes: was it traced with --cuda-graph-trace=node?"
        raise BadExport(f"{self.path}: none of its {len(self.kernels)} kernels is {boundary}, so there is no decode step to take apart.{hint}\nIts kernels: {names}")

    def steps(self, boundary=STEP_BOUNDARY):
        """The decode steps in the order they ran, each a list of graph launches, each a list of kernels in
        program order. A step starts at a graph whose first kernel is the trunk's embedding. The last one is left
        out if it lacks the boundary kernel: the trace ended in it. Any other that does is a step gone wrong."""
        self.require(boundary)
        graphs = {}
        for k in self.kernels:
            if k.node:
                graphs.setdefault(k.correlation, []).append(k)
        steps = []
        for _, nodes in sorted(graphs.items()):
            nodes.sort(key=lambda k: k.node)
            if nodes[0].name == STEP_START:
                steps.append([nodes])
            elif steps:
                steps[-1].append(nodes)
        ends = ends_of(boundary)
        whole = [any(k.name in ends for nodes in graphs for k in nodes) for graphs in steps]
        if not any(whole):
            raise BadExport(f"{self.path}: {boundary} ran, but in no graph that starts with {STEP_START}, so there is no whole decode step")
        return steps if whole[-1] else steps[:-1]

    def eager(self):
        """The kernels launched one by one, in launch order: prefill passes, and the bandwidth probe at start."""
        return sorted((k for k in self.kernels if not k.node), key=lambda k: k.correlation)
