"""Reads an nsys export: the kernels of a run, and the decode steps among them.

`nsys export --type sqlite` of a run traced with `--cuda-graph-trace=node`. A decode step is a captured
graph; device.rs cuts it in two after its first 16 launcher calls, so a step is two graph launches. The
kernels of one graph launch share its correlation id, and their node ids follow the order in which the
step program launched them, whatever stream they ran on: the side lane of a fork first, then the main one.
"""
import sqlite3
from pathlib import Path
from typing import NamedTuple

from lab import kernel_name

STEP_BOUNDARY = "k_head_order"  # K13 runs it once in every step (once per entry before the head served a batch)
STEP_START = "k_embed_gather"
KERNELS = "CUPTI_ACTIVITY_KIND_KERNEL"


class BadExport(Exception):
    """Not an export these tools can say anything about."""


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
        if not self.path.is_file():
            raise BadExport(f"{path}: no such file")
        # Read only, and without the journal files a writer would leave beside the export.
        db = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
        try:
            columns = {row[1] for row in db.execute(f"pragma table_info({KERNELS})")}
            if not columns:
                raise BadExport(f"{path}: no {KERNELS} table; it is not an nsys export with CUDA kernels")
            node = "graphNodeId" if "graphNodeId" in columns else "0"
            names = {i: kernel_name(text) for i, text in db.execute(f"select id, value from StringIds where id in (select demangledName from {KERNELS})")}
            rows = db.execute(
                f"select start, end, streamId, correlationId, {node}, demangledName, gridX, gridY, gridZ, blockX * blockY * blockZ,"
                f" staticSharedMemory, dynamicSharedMemory, registersPerThread from {KERNELS} order by start, end"
            )
            self.kernels = [Kernel(s, e, st, c, n or 0, names[d], (x, y, z), t, ss, ds, r) for s, e, st, c, n, d, x, y, z, t, ss, ds, r in rows]
        except sqlite3.DatabaseError as e:
            raise BadExport(f"{path}: {e}") from None
        finally:
            db.close()

    def require(self, boundary=STEP_BOUNDARY):
        """Refuses an export without the kernel every step has: a `step` found in it would be an accident."""
        if any(k.name == boundary for k in self.kernels):
            return
        names = ", ".join(sorted({k.name for k in self.kernels})) or "none"
        hint = "" if any(k.node for k in self.kernels) else " Nor has it graph nodes: was it traced with --cuda-graph-trace=node?"
        raise BadExport(f"{self.path}: none of its {len(self.kernels)} kernels is {boundary}, so there is no decode step to take apart.{hint}\nIts kernels: {names}")

    def steps(self, boundary=STEP_BOUNDARY):
        """The decode steps in the order they ran, each a list of graph launches, each a list of kernels in
        program order. A step starts at a graph whose first kernel is the trunk's embedding; one without the
        boundary kernel (the trace ended in it) is left out."""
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
        steps = [graphs for graphs in steps if any(k.name == boundary for nodes in graphs for k in nodes)]
        if not steps:
            raise BadExport(f"{self.path}: {boundary} ran, but in no graph that starts with {STEP_START}, so there is no whole decode step")
        return steps

    def eager(self):
        """The kernels launched one by one, in launch order: prefill passes, and the bandwidth probe at start."""
        return sorted((k for k in self.kernels if not k.node), key=lambda k: k.correlation)
