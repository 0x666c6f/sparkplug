#!/usr/bin/env python3
"""Tests of exports.py, on small exports made by hand. What a damaged one must not do is pass for a run."""
import contextlib
import io
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anatomy  # noqa: E402
import fake_export  # noqa: E402
import plan  # noqa: E402
from exports import KERNELS, NUMBERS, STEP_BOUNDARY, STEP_START, BadExport, Export, Kernel  # noqa: E402
from plan import Shape, Step  # noqa: E402

ONE = Kernel(start=1000, end=5000, stream=13, correlation=7, node=0, name="k_a<1,2>", grid=(2, 3, 4), threads=256, static=16, dynamic=64, registers=40)


def graph(correlation, *names, node=100, start=1000):
    """The kernels of a graph launch, one after the other."""
    return [ONE._replace(name=name, correlation=correlation, node=node + i, start=start + 10 * i, end=start + 10 * i + 9) for i, name in enumerate(names)]


def names(steps):
    return [[[k.name for k in nodes] for nodes in graphs] for graphs in steps]


class Made(unittest.TestCase):
    """With a folder for its exports."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "run.sqlite"

    def write(self, kernels, *changes, **kw):
        """An export of these kernels, after some SQL."""
        self.path.unlink(missing_ok=True)
        fake_export.write(self.path, kernels, **kw)
        with closing(sqlite3.connect(self.path)) as db:
            for change in ("pragma synchronous = off", *changes):
                db.execute(change)
            db.commit()
        return self.path

    def refused(self, path, *says):
        with self.assertRaises(BadExport) as e:
            Export(path)
        for text in (str(path), *says):
            self.assertIn(text, str(e.exception))


class Reading(Made):
    def test_a_kernels_numbers(self):
        self.assertEqual(Export(self.write([ONE])).kernels, [ONE])
        (k,) = Export(self.write([ONE], f"update {KERNELS} set blockX = 32, blockY = 4, blockZ = 2")).kernels
        self.assertEqual(k, ONE)  # 256 threads, as before

    def test_in_the_order_they_ran(self):
        late, long = ONE._replace(start=2000), ONE._replace(end=9000)
        self.assertEqual(Export(self.write([late, long, ONE])).kernels, [ONE, long, late])

    def test_without_graph_nodes(self):
        """Traced graph by graph, an export has no column for them."""
        self.assertEqual(Export(self.write([ONE._replace(node=9)], graph_nodes=False)).kernels, [ONE])

    def test_a_kernel_may_start_at_0_or_take_no_time(self):
        kernels = [ONE._replace(start=0), ONE._replace(start=5000)]
        self.assertEqual(Export(self.write(kernels)).kernels, kernels)

    def test_any_file_name(self):
        """It becomes a URI, where some characters mean something else."""
        path = self.folder / "50% of #2, was it? a&b=c.sqlite"
        self.assertEqual(Export(fake_export.write(path, [ONE])).kernels, [ONE])

    def test_is_opened_read_only(self):
        path = self.write([ONE])
        path.chmod(0o444)
        before = path.stat()
        Export(path)
        self.assertEqual((before.st_mtime_ns, before.st_size), (path.stat().st_mtime_ns, path.stat().st_size))
        self.assertEqual(list(self.folder.iterdir()), [path])


class Refusing(Made):
    def test_a_number_that_is_not_there(self):
        for column in NUMBERS:
            for value in "null", "1.5", "'many'":
                with self.subTest(column, value=value):
                    self.refused(self.write([ONE, ONE, ONE], f"update {KERNELS} set {column} = {value} where rowid < 3"), f"no {column} in 2 of its kernels")

    def test_a_graph_node_that_is_no_number(self):
        """Only a kernel that no graph launched has none. Any other value was a traceback, or another place in the graph."""
        for value in "'many'", "1.5", "x'00'":
            with self.subTest(value):
                self.refused(self.write(graph(1, "k_a", "k_b", "k_c"), f"update {KERNELS} set graphNodeId = {value} where rowid < 3"), "no number as graphNodeId in 2 of its kernels")

    def test_times_and_sizes_that_cannot_be(self):
        for change, says in [
            ("start = 0, end = 0", "no times"),
            ("end = start - 1", "an end before the start"),
            ("gridY = 0", "a grid or block of no size"),
            ("blockZ = -1", "a grid or block of no size"),
        ]:
            with self.subTest(change):
                self.refused(self.write([ONE, ONE], f"update {KERNELS} set {change} where rowid = 1"), says, "in 1 of its kernels")

    def test_a_name_that_is_not_there(self):
        for change in ("delete from StringIds", "update StringIds set value = null", "update StringIds set value = ''", f"update {KERNELS} set demangledName = null", "update StringIds set value = x'ff'"):
            with self.subTest(change):
                self.refused(self.write([ONE], change), "a kernel without a name")

    def test_another_schema(self):
        self.refused(self.write([ONE], f"alter table {KERNELS} rename column gridZ to depth"), "gridZ")
        self.refused(self.write([ONE], "drop table StringIds"), "StringIds")
        self.refused(self.write([ONE], f"drop table {KERNELS}"), "not an nsys export with CUDA kernels")

    def test_graphs_of_two_processes(self):
        """Both count their launches from 1: a graph of one would get the other's kernels."""
        kernels, column = graph(1, "k_a", "k_b"), f"alter table {KERNELS} add column globalPid"
        self.refused(self.write(kernels, column, f"update {KERNELS} set globalPid = rowid"), "graphs of 2 processes")
        alone = self.write([*kernels, ONE], column, f"update {KERNELS} set globalPid = graphNodeId is null")
        self.assertEqual(len(Export(alone).kernels), 3)  # the other process launched no graph

    def test_a_file_it_cannot_read(self):
        self.refused(self.path, "no such file")
        self.refused(self.folder, "no such file")
        self.path.write_text("not a database, but long enough to look like something\n" * 40)
        self.refused(self.path, "not a database")
        self.path.write_bytes(b"")
        self.refused(self.path, "not an nsys export")

    def test_an_export_that_is_still_written(self):
        """SQLite keeps what is not in the file yet, or would be taken back, in another beside it. That was ignored: a run
        whose broken step was there was as planned."""
        more, path = f"insert into {KERNELS} select * from {KERNELS}", self.write([ONE])
        with closing(sqlite3.connect(path)) as db:
            db.execute("pragma journal_mode = wal")
            db.execute(more)
            db.commit()
            self.refused(path, "run.sqlite-wal")
            link = path.with_name("link.sqlite")
            link.symlink_to(path)
            self.refused(link, "run.sqlite-wal")
        self.assertEqual(len(Export(path).kernels), 2)  # the writer has closed it, so all is in the file
        with closing(sqlite3.connect(path)) as db:
            for change in "pragma journal_mode = persist", "pragma synchronous = off", more:
                db.execute(change)
            self.refused(path, "run.sqlite-journal")
            db.commit()
            self.assertGreater(Path(f"{path}-journal").stat().st_size, 0)  # which is over, by its first byte
            self.assertEqual(len(Export(path).kernels), 4)

    @unittest.skipIf(os.geteuid() == 0, "root may read everything")
    def test_a_file_it_may_not_read(self):
        path = self.write([ONE])
        path.chmod(0)
        self.refused(path)
        self.addCleanup(self.folder.chmod, 0o700)
        self.folder.chmod(0)
        self.refused(path)

    def test_the_tools_say_that_they_could_not_do_their_work(self):
        """Exit status 2 with the reason, and no traceback: that ends with 1, which is plan.py's `not as planned`."""
        step = fake_export.play(Step(Shape(1, 0, -1)), at=100)
        for change in "end = null", "graphNodeId = 'x'", "correlationId = null", "gridY = null", "blockX = null", "dynamicSharedMemory = null", "demangledName = 0", "end = start - 1", "start = 0, end = 0":
            path = self.write(step, f"update {KERNELS} set {change} where rowid = 30")
            for tool, args in (plan, ["--check", path]), (anatomy, [path]), (anatomy, [path, "--lanes", "name"]):
                with self.subTest(change, tool=tool.__name__):
                    out, err = io.StringIO(), io.StringIO()
                    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                        status = tool.main([str(a) for a in args])
                    self.assertEqual((status, out.getvalue()), (2, ""))
                    self.assertRegex(err.getvalue(), rf"^{tool.__name__}: .*run\.sqlite: .* kernel")


class Steps(Made):
    WHOLE = (STEP_START, "k_a"), ("k_b", STEP_BOUNDARY, "k_c")

    def steps(self, *graphs):
        return names(Export(self.write([k for i, g in enumerate(graphs) for k in graph(i + 1, *g, start=1000 * (i + 1))])).steps())

    def test_two_graphs_a_step(self):
        one = [list(g) for g in self.WHOLE]
        self.assertEqual(self.steps(*self.WHOLE), [one])
        self.assertEqual(self.steps(*self.WHOLE, *self.WHOLE), [one, one])

    def test_program_order_is_not_the_order_of_time(self):
        """Lanes overlap: a graph's kernels go by their nodes, and the graphs by their correlation ids."""
        first, second = graph(1, *self.WHOLE[0], start=5000), graph(2, *self.WHOLE[1], start=1000)
        backwards = [k._replace(start=9000 - k.node, end=9500 - k.node) for k in first] + second
        self.assertEqual(names(Export(self.write(backwards)).steps()), [[list(g) for g in self.WHOLE]])

    def test_kernels_outside_graphs_are_in_no_step(self):
        eager = [ONE._replace(correlation=c, start=s, name=n) for c, s, n in ((50, 3000, "k_late"), (40, 4000, "k_early"))]
        export = Export(self.write([*graph(1, *self.WHOLE[0]), *graph(2, *self.WHOLE[1]), *eager]))
        self.assertEqual(names(export.steps()), [[list(g) for g in self.WHOLE]])
        self.assertEqual([k.name for k in export.eager()], ["k_early", "k_late"])  # as launched, not as they ran

    def test_steps_the_trace_cut(self):
        """It may begin and end inside one."""
        one = [list(g) for g in self.WHOLE]
        self.assertEqual(self.steps(self.WHOLE[1], *self.WHOLE, self.WHOLE[0]), [one])

    def test_a_step_that_lost_its_boundary_is_not_cut(self):
        """Only the last one can be. Another that lacks the kernel is there to be found: left out, all would be as planned."""
        one, lost = [list(g) for g in self.WHOLE], [list(self.WHOLE[0]), ["k_b", "k_c"]]
        self.assertEqual(self.steps(*self.WHOLE, *lost, *self.WHOLE), [one, lost, one])
        self.assertEqual(self.steps(*lost, *self.WHOLE), [lost, one])
        self.assertEqual(self.steps(*self.WHOLE, *lost), [one])

    def test_either_check_of_the_full_head_ends_a_step(self):
        """Asked for one, both count, and no other kernel does; asked for another, neither does."""
        post, check, other = ([[STEP_START, "k_a"], [name]] for name in ("k_head_post", "k_head_check", "k_head_collect"))
        path = self.write([k for i, g in enumerate((*other, *post, *check, *other)) for k in graph(i + 1, *g, start=1000 * (i + 1))])
        for boundary in "k_head_post", "k_head_check":
            self.assertEqual(names(Export(path).steps(boundary)), [other, post, check])
        self.assertEqual(names(Export(path).steps("k_head_collect")), [other, post, check, other])
        with self.assertRaisesRegex(BadExport, f"kernels is {STEP_BOUNDARY}, so there is no decode step"):
            Export(path).steps()

    def test_no_whole_step(self):
        for graphs in ([("k_a", STEP_BOUNDARY)], [(STEP_START, "k_a")] * 3 + [("k_x", "k_a")]):
            path = self.write([ONE._replace(name=STEP_BOUNDARY)] + [k for i, g in enumerate(graphs) for k in graph(10 + i, *g)])
            with self.assertRaisesRegex(BadExport, "no whole decode step"):
                Export(path).steps()

    def test_an_export_without_the_boundary(self):
        for kernels, hint in (([ONE], True), (graph(1, "k_a", STEP_START), False)):
            with self.assertRaisesRegex(BadExport, f"kernels is {STEP_BOUNDARY}, so there is no decode step") as e:
                Export(self.write(kernels)).steps()
            self.assertEqual("--cuda-graph-trace=node" in str(e.exception), hint)
            self.assertIn("Its kernels: k_a", str(e.exception))
        with self.assertRaisesRegex(BadExport, "none of its 0 kernels"):
            Export(self.write([])).steps()


if __name__ == "__main__":
    unittest.main()
