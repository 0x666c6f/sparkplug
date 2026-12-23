"""An nsys-like export made from a plan: what the tests of plan.py and anatomy.py read instead of a run.

The times are invented (every kernel takes what `us` says); only tests may use this.
"""
import itertools
import re
import sqlite3

from exports import KERNELS, Kernel

MAIN, SIDE = 13, 21  # stream ids


def play(step, at=0, correlation=1, us=lambda call, launch: 10, gap=1):
    """The kernels of one step from `at` (µs): one after the other, `gap` µs apart (or -gap µs of overlap), the
    lanes of a fork side by side. Two graph launches, as device.rs makes them."""
    kernels, now, cut = [], at, step.graphs()[0]
    pairs = zip(step.call_of_each, step.launches)
    for _, block in itertools.groupby(enumerate(pairs), key=lambda x: (x[1][0].block, x[1][0].forked)):
        ends = {"main": now, "side": now}
        for i, (call, launch) in block:
            start = ends[call.lane]
            ends[call.lane] = end = start + us(call, launch) + gap
            first = i < cut
            kernels.append(
                Kernel(start * 1000, (end - gap) * 1000, SIDE if call.lane == "side" else MAIN, correlation + (not first), 100 + (i if first else i - cut),
                       launch.kernel, launch.grid, launch.threads, 0, launch.dynamic, 40)
            )  # fmt: skip
        now = max(ends.values())
    return kernels


def eager(program, at=0, correlation=1, stream=MAIN):
    """The kernels of a program launched one by one."""
    return [
        Kernel((at + 10 * i) * 1000, (at + 10 * i + 9) * 1000, stream, correlation + i, 0, x.kernel, x.grid, x.threads, 0, x.dynamic, 40)
        for i, x in enumerate(program.launches)
    ]


def demangled(name):
    base, _, args = name.partition("<")
    args = ", ".join(f"(int){a}" for a in re.findall(r"\d+", args))
    return f"void <unnamed>::{base}<{args}>(<unnamed>::P)" if args else f"<unnamed>::{base}(<unnamed>::P)"


def write(path, kernels, graph_nodes=True):
    """The columns of an export that exports.py reads."""
    names = {name: i for i, name in enumerate(sorted({k.name for k in kernels}), 1)}
    db = sqlite3.connect(path)
    db.execute("pragma synchronous = off")  # a test's file need not survive a power cut, and a sync takes seconds on a busy disk
    db.execute("create table StringIds (id integer primary key, value text)")
    db.executemany("insert into StringIds values (?, ?)", [(i, demangled(name)) for name, i in names.items()])
    columns = "start, end, streamId, correlationId, demangledName, gridX, gridY, gridZ, blockX, blockY, blockZ, staticSharedMemory, dynamicSharedMemory, registersPerThread"
    db.execute(f"create table {KERNELS} ({columns}{', graphNodeId' if graph_nodes else ''})")
    rows = [(k.start, k.end, k.stream, k.correlation, names[k.name], *k.grid, k.threads, 1, 1, k.static, k.dynamic, k.registers, *([k.node or None] if graph_nodes else [])) for k in kernels]
    db.executemany(f"insert into {KERNELS} values ({', '.join('?' * (14 + graph_nodes))})", rows)
    db.commit()
    db.close()
    return path
