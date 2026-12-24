#!/usr/bin/env python3
"""Tests of proto.py: its tables against the crate and the documents, how it runs what it runs, and what it makes of
failures. They work in folders of their own, not in build/, and wait for nobody's flag."""
import contextlib
import filecmp
import io
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proto  # noqa: E402

HERE = Path(proto.__file__).resolve().parent
README = (HERE / "README.md").read_text(encoding="utf-8")
SPECS = (proto.ROOT / "docs/P4_P5_SPECS.md").read_text(encoding="utf-8")
RING = (HERE / "kernels/k07_ring.cu").read_text(encoding="utf-8")
SH = "/bin/sh"


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.at = Path(folder.name)
        self.patch(BUILD=self.at / "build", QUIET=self.at / "quiet", JOBS=2)

    def patch(self, **names):
        for name, value in names.items():
            p = mock.patch.object(proto, name, value)
            p.start()
            self.addCleanup(p.stop)

    def main(self, *args):
        """(exit status, standard output, standard error)"""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                status = proto.main([str(a) for a in args])
            except SystemExit as e:
                status = e.code
        return status, out.getvalue(), err.getvalue()

    def fails(self, says, f, *args, **kw):
        """`f` ends with an error that says `says`."""
        with self.assertRaises(SystemExit) as e:
            f(*args, **kw)
        self.assertIn(says, str(e.exception))
        return str(e.exception)

    def file(self, name, text="", mode=0o644):
        path = self.at / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        path.chmod(mode)
        return path


class Settings(Case):
    def test_an_empty_variable_is_not_set(self):
        for env, want in ({}, "6"), ({"X": ""}, "6"), ({"X": "3"}, "3"):
            with self.subTest(env), mock.patch.dict(os.environ, env):
                self.assertEqual(proto.setting("X", "6"), want)

    def test_how_many_is_a_whole_number_from_one(self):
        for said, want in ("1", 1), ("6", 6), ("016", 16), ("", 4):
            with self.subTest(said), mock.patch.dict(os.environ, X=said):
                self.assertEqual(proto.count("X", "4"), want)
        for said in "0", "00", "-1", "2.5", "abc", " 2", "2 ", "1e3", "٣", "99999999999":
            with self.subTest(said), mock.patch.dict(os.environ, X=said):
                self.fails(f"X={said}: how many is a whole number", proto.count, "X", "4")

    def test_a_wrong_setting_is_said_in_one_line(self):
        for env, says in ({"P4P5_JOBS": "none"}, "P4P5_JOBS=none: how many"), ({"P4P5_JOBS": "0"}, "P4P5_JOBS=0: how many"):
            with self.subTest(env):
                r = subprocess.run([sys.executable, "-B", HERE / "proto.py", "test"], env={**os.environ, **env}, capture_output=True, text=True)
                self.assertEqual((r.returncode, r.stdout, r.stderr.count("\n")), (1, "", 1))
                self.assertTrue(r.stderr.startswith(says), r.stderr)

    def test_the_build_folder_does_not_move_with_the_current_one(self):
        for said, want in ("rel", str(self.at / "rel")), ("", str(HERE / "build")):
            code = "import proto; print(proto.BUILD)"
            r = subprocess.run([sys.executable, "-B", "-c", code], cwd=self.at, env={**os.environ, "PYTHONPATH": str(HERE), "P4P5_BUILD": said, "P4P5_JOBS": ""}, capture_output=True, text=True)
            self.assertEqual(r.stdout, want + "\n", r.stderr)


class Lane(Case):
    """The flag of the GPU lane."""

    def wait(self, *steps):
        """Waits; each sleep takes the next of `steps`. What it said."""
        err = io.StringIO()
        todo = list(steps)
        with contextlib.redirect_stderr(err), mock.patch.object(proto.time, "sleep", lambda s: todo.pop(0)()):
            proto.wait_quiet()
        self.assertEqual(todo, [])
        return err.getvalue()

    def test_no_flag_and_an_old_one_do_not_wait(self):
        self.assertEqual(self.wait(), "")
        proto.QUIET.touch()
        os.utime(proto.QUIET, (time.time() - 31 * 60,) * 2)
        self.assertEqual(self.wait(), "")

    def test_a_young_flag_is_waited_for_and_named_once(self):
        proto.QUIET.touch()
        self.assertEqual(self.wait(proto.QUIET.touch, lambda: None, proto.QUIET.unlink), f"waiting for {proto.QUIET}\n")

    def test_a_flag_that_grows_old_is_waited_for_no_longer(self):
        proto.QUIET.touch()
        self.wait(lambda: os.utime(proto.QUIET, (0, 0)))

    def test_a_flag_that_goes_while_it_is_looked_at(self):
        flag = mock.Mock()
        flag.exists.return_value = True
        flag.stat.side_effect = FileNotFoundError
        self.patch(QUIET=flag)
        self.assertEqual(self.wait(), "")


class Processes(Case):
    def test_a_step_says_what_it_said(self):
        self.assertEqual(proto.run([SH, "-c", "echo out; echo err >&2"]), "out\nerr\n")
        self.assertEqual(proto.run(["cat"], text="µ"), "µ")
        self.assertEqual(proto.run([SH, "-c", r"printf '\377'"]), "\ufffd")

    def test_a_step_that_fails_ends_everything(self):
        said = self.fails("exit 3", proto.run, [SH, "-c", "echo out; echo err >&2; exit 3"])
        self.assertTrue(said.startswith("$ /bin/sh -c 'echo out"), said)
        self.assertIn("\nout\nerr\nexit 3", said)
        self.assertEqual(proto.run([SH, "-c", "echo x; exit 3"], good=(0, 3)), "x\n")
        self.fails("signal 9 (Killed)", proto.run, [SH, "-c", "kill -9 $$"])
        self.fails("exit 127", proto.run, ["/nowhere/to/be/found"])

    def test_no_process_sees_a_gpu_or_reads_the_terminal(self):
        with mock.patch.dict(os.environ, CUDA_VISIBLE_DEVICES="0"):
            self.assertEqual(proto.run([SH, "-c", 'echo "<$CUDA_VISIBLE_DEVICES>"; cat; nice']), f"<>\n{min(os.nice(0) + 15, 19)}\n")

    def test_failures_show_when_the_parent_ignored_sigchld(self):
        """A process inherits that; its children are then gone before anybody asks, and Python takes them for successes."""
        self.addCleanup(signal.signal, signal.SIGCHLD, signal.signal(signal.SIGCHLD, signal.SIG_IGN))
        self.main("test", "no such test")
        self.fails("exit 1", proto.run, ["false"])
        self.assertEqual(proto.execute("/bin/false")[1], 1)

    def test_a_test_gets_its_share_of_the_processes(self):
        said = 'echo "$P4P5_JOBS $*"'
        self.assertEqual(proto.execute(SH, "-c", said, "sh", "--quick", "a b")[:2], ("2 --quick a b\n", 0))
        self.assertEqual(proto.execute(SH, "-c", said, jobs=1)[:2], ("1 \n", 0))

    def test_a_test_that_ends_badly_says_so(self):
        for script, want, code in [  # no signal that makes a core file: this is the system's sh, and its crashes get reported
            ("echo FAILED: x; exit 1", "FAILED: x\n", 1),
            ("printf 'no end of line'", "no end of line\n", 0),
            ("exit 3", "FAILED: sh, exit 3\n", 3),
            ("echo ok; kill -TERM $$", "ok\nFAILED: sh, signal 15 (Terminated)\n", -15),
        ]:
            with self.subTest(script):
                self.assertEqual(proto.execute(SH, "-c", script)[:2], (want, code))

    def test_a_test_may_not_compute_for_ever(self):
        self.assertEqual(proto.execute(SH, "-c", "ulimit -St")[0], "600\n")
        self.assertEqual(proto.ended(-signal.SIGXCPU), "signal 24 (CPU time limit exceeded)")


class Folder(Case):
    """build/, whose content gets deleted."""

    def test_a_new_one_an_empty_one_and_an_old_one_of_its_own(self):
        with proto.claim():
            self.assertTrue((proto.BUILD / "bin").is_dir())
        with proto.claim():
            pass
        (self.at / "empty").mkdir()
        self.file("before/objects/x.o")
        self.file("before/main/kernels/x.cu")
        for name in "empty", "before":
            self.patch(BUILD=self.at / name)
            with self.subTest(name), proto.claim():
                pass

    def test_somebody_elses_is_left_alone(self):
        theirs = self.file("build/main/thesis.tex", "years of work")
        self.fails("there is something in it that proto.py did not make", proto.claim)
        self.assertEqual(self.main("test", "p4_layouts")[0], f"P4P5_BUILD={proto.BUILD}: there is something in it that proto.py did not make")
        self.assertEqual([p for p in proto.BUILD.rglob("*") if p.is_file()], [theirs])

    def test_a_file_is_no_folder(self):
        self.file("build")
        self.fails("File exists", proto.claim)
        self.patch(BUILD=self.at / "build/deeper")
        self.fails("Not a directory", proto.claim)

    def test_two_at_once_need_two(self):
        with proto.claim():
            self.fails("another proto.py is at work in it", proto.claim)
        with proto.claim():
            pass


class Trees(Case):
    def test_the_kernels_here_are_the_crates(self):
        self.assertEqual(proto.not_the_crates(), [])
        self.assertEqual(sorted(p.name for p in (HERE / "kernels").iterdir()), sorted([*proto.S2, *proto.RING]))
        self.patch(CRATE=self.at)
        self.assertEqual(proto.not_the_crates(), [*proto.S2, *proto.RING])

    def test_every_tree_can_be_made_and_has_every_bug_once(self):
        """`patch` without fuzz, and the texts of MUTANTS, against the crate as it is."""
        bugs = {name: [] for name in proto.TREES}
        for m in proto.MUTANTS:
            bugs[proto.TESTS[m[1]][1][1] if m[1] in proto.TESTS else "ring"].append(m)
        for name, (_, _, sources, _) in proto.TREES.items():
            src = proto.tree(name)
            self.assertEqual([f for f in src.rglob("*") if f.suffix in (".rej", ".orig")], [])
            for s in sources:
                self.assertTrue((src / "kernels" / s).exists(), f"{name}: {s}")
            for what, _, file, old, new in bugs[name]:
                with self.subTest(what):
                    text = (src / "kernels" / file).read_text(encoding="utf-8")
                    self.assertEqual(text.count(old), 1)
                    self.assertNotEqual(old, new)
        self.assertEqual({n for n, b in bugs.items() if b}, {"s2", "compact", "ring", "ring1", "ring3"})

    def same(self, a, b):
        for d in "kernels", "shim", "include":
            names = sorted(p.name for p in (a / d).iterdir())
            self.assertEqual(names, sorted(p.name for p in (b / d).iterdir()))
            self.assertEqual(filecmp.cmpfiles(a / d, b / d, names, shallow=False)[1:], ([], []), d)

    def test_main_lacks_the_two_hooks_and_nothing_else(self):
        with mock.patch.dict(proto.TREES, both=({**proto.S2, **proto.RING}, ["p5-hook.patch", "p4-ring-hook.patch"], [], [])):
            self.same(proto.tree("both"), proto.CRATE)

    def test_a_patch_the_crate_lacks_applies_to_it(self):
        """And not only to a tree of the tests, which lacks a hook or both."""
        lacks = {p.name for p in (HERE / "patches").iterdir()} - set(proto.IN_CRATE)
        self.assertEqual(lacks, {"p4-compact.patch", "s2-prefill-grid.patch"})
        for p in lacks:
            with self.subTest(p), mock.patch.dict(proto.TREES, crate=({**proto.S2, **proto.RING}, ["p5-hook.patch", "p4-ring-hook.patch", p], [], [])):
                proto.tree("crate")

    def test_the_two_halves_of_the_prefill_grid_apply_to_the_crate(self):
        with mock.patch.dict(proto.TREES, grid=({}, ["p5-hook.patch", "p4-ring-hook.patch", "s2-prefill-grid.patch", proto.CRATE / "prototypes/patches/k08-prefill-grid.patch"], [], [])):
            out = proto.tree("grid") / "kernels"
        for f in "k06_experts.cu", "k08_s2.cu":
            self.assertNotEqual((out / f).read_bytes(), (proto.CRATE / "kernels" / f).read_bytes(), f)

    def test_a_patch_does_not_land_beside_its_place(self):
        """With the fuzz `patch` allows by default this one would, and nobody would hear of it."""
        for d in "kernels", "shim", "include":
            shutil.copytree(proto.CRATE / d, self.at / "crate" / d)
        file = self.at / "crate/kernels/k06_experts.cu"
        text = file.read_text(encoding="utf-8")
        behind = "SPK_EXPERT_NEXT_BYTES);\n  }\n  ExpP p1, p2;\n"
        self.assertEqual(text.count(behind), 1)
        file.write_text(text.replace(behind, behind.replace("p1, p2", "one, two")), encoding="utf-8")
        self.patch(CRATE=self.at / "crate")
        self.fails("p4-ring-hook.patch\npatching file include", proto.tree, "main")

    def test_an_edit_must_find_its_place_once(self):
        src = proto.tree("main", "mutants/0", [("k06_experts.cu", "constexpr uint32_t kXgSmemLimit = 98304;", "constexpr uint32_t kXgSmemLimit = 1;")])
        self.assertEqual(src, proto.BUILD / "mutants/0")
        self.assertIn("kXgSmemLimit = 1;", (src / "kernels/k06_experts.cu").read_text(encoding="utf-8"))
        self.fails("k06_experts.cu has `no such text` 0 times", proto.tree, "main", edits=[("k06_experts.cu", "no such text", "")])
        self.fails("k06_experts.cu has `;` ", proto.tree, "main", edits=[("k06_experts.cu", ";", "")])

    def test_headers_of_headers(self):
        self.assertEqual(proto.headers(["k07_ring.cu"], proto.CRATE / "kernels"), ["k07_ring.cu", "k06_experts.cuh", "common.cuh", "spk_l2hint.cuh"])

    def test_the_launchers_that_are_renamed_exist(self):
        text = "".join(f.read_text(encoding="utf-8") for f in (proto.CRATE / "kernels").iterdir())
        for e in proto.EXPORTS:
            self.assertRegex(text, rf"\b{e}\(", e)
        for name, like in proto.LIKE.items():
            self.assertEqual(proto.TREES[name][2], proto.TREES[like][2])


class Tables(Case):
    def test_the_tests_and_their_sources(self):
        for name in proto.PLAIN:
            self.assertTrue((HERE / f"tests/{name}.cpp").exists(), name)
        for name, (source, trees, options) in proto.TESTS.items():
            with self.subTest(name):
                text = (HERE / f"tests/{source}.cpp").read_text(encoding="utf-8")
                self.assertEqual(trees[0], "main")
                self.assertLessEqual(set(trees), set(proto.TREES))
                for t in trees[1:]:
                    self.assertIn(f"DECLARE_LAUNCHERS({proto.LIKE.get(t, t)})", text)
                for o in [*options, "--quick"]:
                    self.assertIn(f'"{o}"', text)
        used = {t for _, trees, _ in proto.TESTS.values() for t in trees}
        self.assertEqual(used, set(proto.TREES))
        self.assertEqual({p for _, patches, *_ in proto.TREES.values() for p in patches}, {p.name for p in (HERE / "patches").iterdir()})

    def test_the_documents_count_the_same_bugs(self):
        by = {"S2": 0, "variant A": 0, "the ring": 0}
        for _, test, *_ in proto.MUTANTS:
            by["S2" if test == "s2_kernels" else "variant A" if test == "p4_compact" else "the ring"] += 1
        self.assertIn(f"{len(proto.MUTANTS)} kernels with one bug each: " + ", ".join(f"{n} of {what}" for what, n in by.items()), SPECS)
        self.assertIn(f"{len(proto.MUTANTS)} kernels with a bug put in", README)
        self.assertEqual(len({m[0] for m in proto.MUTANTS}), len(proto.MUTANTS))

    def test_the_readme_has_every_test(self):
        for name in [*proto.PLAIN, *proto.TESTS]:
            self.assertRegex(README, rf"(?m)^\|[^|]*`{name}`[^|]*\|", name)

    def test_p4_order_goes_through_the_protocol_the_kernel_has(self):
        def options(text):
            with mock.patch.object(proto, "execute", lambda exe, *args: args):
                return dict(a.split("=") for a in proto.order(text, []))

        kernel = {"announce": "all", "await": "1", "exit": "1", "w1": "1", "w2": "1", "marks": "1", "early": "0"}
        self.assertEqual(options(RING), kernel)
        mutants = [m for m in proto.MUTANTS if m[1] == "p4_order"]
        changed = [set(options(RING.replace(old, new)).items()) - set(kernel.items()) for _, _, _, old, new in mutants]
        self.assertEqual(changed, [{("exit", "0")}, {("announce", "zero")}, {("await", "0")}, {("early", "1")}])
        self.assertEqual(options(RING.replace("await(&p.st->free[place], kItems2 * lap, seen);", ""))["w1"], "0")
        self.fails("`await` is in no form p4_order knows", proto.order, RING.replace("} while (!there);", "} while (there == 0);"), [])

    def test_p4_order_misses_no_fence_and_no_count(self):
        """A kernel that lacks one of them must not pass for the one that p4_order went through."""
        self.patch(execute=lambda exe, *args: self.fail(f"p4_order took it for {args}"))
        marks = "for (uint32_t i = item * kThreads + tid; i < p.rows * p.top_k; i += kMarks * kThreads) ((uint32_t*)p.y)[(uint64_t)i * kLat] = kAbsent;\n"
        lacking = [("== gridDim.x) {\n      __threadfence();\n", "== gridDim.x) {\n", "`exit` is in no form p4_order knows")]
        for count in "marked", "full[place]", "free[place]":
            says = f"announce(&p.st->{count});`, which p4_order takes for granted"
            lacking.append((f"announce(&p.st->{count});", f"__syncthreads(); if (tid == 0) atomicAdd(&p.st->{count}, 1u);", says))  # no fence
        lacking.append((marks + "      announce(&p.st->marked);", "announce(&p.st->marked);\n      " + marks, "announce(&p.st->marked);`, which"))
        for old, new, says in lacking:
            with self.subTest(new):
                self.assertEqual(RING.count(old), 1)
                self.fails(says, proto.order, RING.replace(old, new), [])


@unittest.skipUnless(shutil.which("g++"), "needs g++")
class Compiling(Case):
    def setUp(self):
        super().setUp()
        proto.BUILD.mkdir()
        self.tree = self.at / "tree"
        self.head = self.file("tree/a.h", "#define N 1\n")
        self.source = self.file("tree/a.cpp", '#include "a.h"\nint n() { return N; }\n')

    def compile(self, tree=None, flags=("-Wall",)):
        """(what went wrong, how many compilers ran, what they said)"""
        tree = tree or self.tree
        obj = tree / "a.o"
        err = io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(proto, "compiler", side_effect=proto.compiler) as ran:
            wrong = proto.compile_all([(obj, ["g++", *flags, "-c", tree / "a.cpp", "-o", obj], [tree / "a.cpp", tree / "a.h"], tree)])
        self.assertLessEqual(set(wrong), {obj})
        return wrong.get(obj), ran.call_count, err.getvalue()

    def test_an_object_is_made_again_only_if_something_went_into_it(self):
        self.assertEqual(self.compile(), (None, 1, ""))
        self.assertEqual(self.compile(), (None, 0, ""))
        shutil.copytree(self.tree, self.at / "copy")
        (self.at / "copy/a.o").unlink()
        self.assertEqual(self.compile(self.at / "copy"), (None, 0, ""))
        self.assertTrue((self.at / "copy/a.o").exists())
        for what, change in [
            ("a flag", lambda: {"flags": ["-Wall", "-O1"]}),
            ("the header", lambda: self.head.write_text("#define N 2\n", encoding="utf-8") and {}),
            ("the source", lambda: self.source.write_text("int n() { return 3; }\n", encoding="utf-8") and {}),
        ]:
            with self.subTest(what):
                self.assertEqual(self.compile(**change()), (None, 1, ""))
        with mock.patch.object(proto, "gxx_version", lambda: "g++ 99"):
            self.assertEqual(self.compile(), (None, 1, ""))
        self.assertEqual({p.suffix for p in (proto.BUILD / "objects").iterdir()}, {".o"})

    def test_a_warning_is_passed_on(self):
        self.source.write_text("int n() { int unused; return 1; }\n", encoding="utf-8")
        wrong, _, said = self.compile()
        self.assertIsNone(wrong)
        self.assertIn("unused variable", said)

    def test_what_does_not_compile_fails_what_needs_it(self):
        self.source.write_text("int n() { return M; }\n", encoding="utf-8")
        for _ in range(2):  # and nothing is kept of it
            wrong, ran, _ = self.compile()
            self.assertEqual(ran, 1)
            self.assertRegex(wrong, r"a\.cpp:1:\d+: error: .M. was not declared")
        trees = [[(self.tree / "a.o",)]]
        self.fails("was not declared", proto.link, "emulator", trees, self.at / "x", {self.tree / "a.o": wrong})

    def test_a_test_depends_on_what_it_includes(self):
        jobs = {obj.name: {f.name for f in needs} for obj, _, needs, _ in proto.common_objects(["s2_grid", "s2_kernels"])}
        self.assertEqual(set(jobs), {"emu.cpp.o", "harness.cpp.o", "s2_kernels.cpp.o"})
        self.assertLessEqual({"s2_kernels.cpp", "harness.h", "cuda_emu.h", "cuda_runtime.h", "rt_internal.h", "sparkplug_cuda.h", "sparkplug_s2.h", "k08_s2.cuh"}, jobs["s2_kernels.cpp.o"])


class Testing(Case):
    """`proto.py test`, with tests that say what they are told to."""

    def setUp(self):
        super().setUp()
        self.ran = []

        def ends(name, out, code):
            return lambda quick: (self.ran.append((name, quick)), (out, code, 0))[1]

        def cannot(quick):
            raise SystemExit("$ g++\nno such option")

        self.patch(PLAIN={"good": ends("good", "ok  it is\n", 0), "partly": ends("partly", "ok  so far\nSKIPPED: the rest\n", 0), "bad": ends("bad", "FAILED: it is not\n", 1), "unbuilt": cannot}, TESTS={})

    def test_how_it_ends(self):
        for names, status, last in [
            (["good"], 0, "all passed"),
            (["good", "partly"], 0, "passed, but a part of partly was SKIPPED"),
            (["bad", "good"], 1, "FAILED: bad"),
            ([], 1, "FAILED: bad, unbuilt"),
        ]:
            with self.subTest(names):
                got, out, _ = self.main("test", *names)
                self.assertEqual((got, out.splitlines()[-1]), (status, last))

    def test_one_that_cannot_be_built_does_not_stop_the_others(self):
        _, out, _ = self.main("test", "unbuilt", "good")
        self.assertIn("== unbuilt (0 s)\nFAILED: cannot be built\n$ g++\nno such option\n== good (0 s)\nok  it is\n", out)

    def test_nor_does_a_tree_or_an_object(self):
        tests = {"no_tree": ("emulator", ["main", "s2"], []), "no_object": ("emulator", ["main"], [])}
        obj = self.at / "main.o"
        self.patch(TESTS=tests, tree=lambda name: name, common_objects=lambda tests: [], compile_all=lambda jobs: {obj: "x.cu:3: an error"})

        def emulated(name, src):
            if name == "s2":
                raise SystemExit("a patch that does not apply")
            return [(obj, [], [], src)]

        self.patch(emulated=emulated)
        status, out, _ = self.main("test", "no_tree", "no_object", "good")
        self.assertEqual((status, out.splitlines()[-1]), (1, "FAILED: no_tree, no_object"))
        self.assertIn("== no_tree (0 s)\nFAILED: cannot be built\na patch that does not apply\n== no_object (0 s)\nFAILED: cannot be built\nx.cu:3: an error\n== good", out)

    def test_quick_goes_anywhere_and_a_name_counts_once(self):
        self.main("test", "good", "--quick", "partly", "good")
        self.assertEqual(sorted(self.ran), [("good", ["--quick"]), ("partly", ["--quick"])])
        self.main("test", "good")
        self.assertEqual(self.ran[2:], [("good", [])])

    def test_no_more_at_once_than_jobs(self):
        for jobs, tests, share in (1, 1, 1), (2, 2, 1), (6, 3, 2):
            seen = []
            self.patch(JOBS=jobs, TESTS={"t": ("emulator", [], [])}, common_objects=lambda tests: [], compile_all=lambda jobs: {}, link=lambda *a: "exe")
            self.patch(execute=lambda exe, *args, jobs: (seen.append(jobs), ("", 0, 0))[1])
            with self.subTest(jobs=jobs), mock.patch.object(proto, "ThreadPoolExecutor", side_effect=proto.ThreadPoolExecutor) as pool:
                self.assertEqual(self.main("test", "t", "good", "partly")[0], 0)
                self.assertEqual((pool.call_args.args, seen), ((tests,), [share]))

    def test_a_kernel_that_is_not_the_crates_is_named(self):
        self.patch(not_the_crates=lambda: ["k07_ring.cu"])
        self.assertIn("NOTE: kernels/k07_ring.cu is not the file the crate has\nall passed\n", self.main("test", "good")[1])

    def test_without_rustc_the_comparison_is_skipped_and_said_to_be(self):
        self.patch(plain=lambda test: test, execute=lambda *args: ("ok  rows\n", 0, 1), rustc=lambda: None)
        self.assertEqual(proto.exhaustive([]), ("ok  rows\nSKIPPED: the comparison with ADR-013's code needs rustc\n", 0, 1))
        self.patch(execute=lambda *args: ("FAILED\n", 1, 1))
        self.assertEqual(proto.exhaustive([]), ("FAILED\n", 1, 1))


class Mutants(Case):
    def test_only_a_test_that_saw_the_bug_caught_it(self):
        for out, code, how in [
            ("ok\n", 0, "SURVIVED"),
            ("ok\nFAILED x.cpp:3: y\nmore\n", 1, "caught"),
            ("emulator: block 1: a warp diverged\nFAILED: p4_compact, exit 70\n", 70, "caught"),
            ("FAILED: p4_compact, signal 11 (Segmentation fault)\n", -11, "caught"),
            ("FAILED: p4_compact, signal 9 (Killed)\n", -9, "NOT RUN"),
            ("FAILED: what is `x`?\n", 2, "NOT RUN"),
            ("nice: no such file\nFAILED: test, exit 127\n", 127, "NOT RUN"),
            ("", 1, "NOT RUN"),
        ]:
            with self.subTest(out):
                got, said = proto.verdict(out, code)
                self.assertEqual(got, how)
                if how == "caught":
                    self.assertEqual(said, next(line for line in out.splitlines() if line.startswith(("FAILED", "emulator:"))))

    def test_a_test_that_somebody_stopped_saw_nothing(self):
        """Only signal 9 was somebody's: a test that `kill`, a closed terminal or Ctrl-C ended had caught its bug."""
        for sent in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT, signal.SIGKILL):
            # Under `nohup` or behind an `&` these tests ignore some of them, and so would the shell below.
            if signal.getsignal(sent) == signal.SIG_IGN:
                signal.signal(sent, signal.SIG_DFL)
                self.addCleanup(signal.signal, sent, signal.SIG_IGN)
            with self.subTest(sent):
                out, code, _ = proto.execute(SH, "-c", f"echo ok; kill -{int(sent)} $$")
                self.assertEqual((code, proto.verdict(out, code)[0]), (-sent, "NOT RUN"))
        for crash in (signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGABRT):
            with self.subTest(crash):
                out, code, _ = proto.execute(SH, "-c", f"echo ok; kill -{int(crash)} $$")
                self.assertEqual((code, proto.verdict(out, code)[0]), (-crash, "caught"))
        # The limit of execute(): blocks that wait for each other never stop, and that is the bug's doing.
        self.assertEqual(proto.verdict("FAILED: p4_order, signal 24 (CPU time limit exceeded)\n", -signal.SIGXCPU)[0], "caught")

    def test_without_a_bug_the_tests_must_pass(self):
        self.patch(test=lambda names, quick: 1)
        self.assertEqual(self.main("mutants", "p4_order")[0], "a test that fails without a bug says nothing about one")

    @unittest.skipUnless(shutil.which("g++"), "needs g++")
    def test_the_bugs_p4_order_sees(self):
        status, out, _ = self.main("mutants", "p4_order")
        self.assertEqual((status, out.splitlines()[-1]), (0, "4 of 4 caught"), out)
        self.assertEqual(out.count("\ncaught    p4_order: "), 4)
        # A change that is no bug survives, and one that cannot be read has not been looked for.
        same, strange = ("a comment", "p4_order", "k07_ring.cu"), ("another loop", "p4_order", "k07_ring.cu", "} while (!there);", "} while (there == 0);")
        self.patch(MUTANTS=[(*same, RING[:400], RING[:400] + " "), strange], test=lambda names, quick: 0)
        status, out, _ = self.main("mutants")
        self.assertEqual((status, out.splitlines()[-1]), (1, "0 of 2 caught"), out)
        self.assertRegex(out, r"(?m)^SURVIVED  p4_order: a comment")
        self.assertRegex(out, r"(?m)^NOT RUN   p4_order: another loop.*\n +k07_ring.cu: `await` is in no form")


PTXAS = """ptxas info    : (C7510) something about performance
ptxas info    : Compiling entry function 'void <unnamed>::k_a<(int)1, (unsigned int)256>(<unnamed>::P)' for 'sm_121a'
ptxas info    : Function properties for void <unnamed>::k_a<(int)1, (unsigned int)256>(<unnamed>::P)
ptxas         .     40 bytes stack frame, 76 bytes spill stores, 44 bytes spill loads
ptxas info    : Used 80 registers, used 5 predicates, 20 bytes cmem[0], compile time = 120.0 ms
ptxas info    : Compiling entry function 'k_b' for 'sm_121a'
ptxas info    : Function properties for k_b
ptxas         .     0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 8 registers, compile time = 1.0 ms
"""


class Report(Case):
    """`proto.py compile`, with a CUDA toolkit made of shell scripts."""

    def setUp(self):
        super().setUp()
        self.patch(NVCC=self.at / "bin/nvcc", lint=lambda: self.at / "bin/lint")
        self.file("ptxas.txt", PTXAS)
        self.file("bin/nvcc", f'#!/bin/sh\n[ "$1" = --version ] && {{ echo "Cuda compilation tools, release 99.1, V99.1.2"; exit; }}\nfor obj; do :; done\necho "$*" > "$obj"\ncat "{self.at}/ptxas.txt" >&2\n', 0o755)
        self.file("bin/cu++filt", "#!/bin/sh\nexec cat\n", 0o755)
        self.disassembly('grep -o "SPK_K06_COMPACT=1" "$2"; true')
        self.file("bin/lint", "#!/bin/sh\ngrep ULEA && exit 1; exit 0\n", 0o755)

    def disassembly(self, script):
        self.file("bin/cuobjdump", f"#!/bin/sh\necho 'Function : k_a'\n{script}\n", 0o755)

    def test_the_rows_of_the_report(self):
        self.assertEqual(proto.figures("t", "f.cu", PTXAS), [("t", "f.cu", "k_a<1, 256>", 80, 40, 76, 44), ("t", "f.cu", "k_b", 8, 0, 0, 0)])

    def test_a_kernel_never_gets_the_figures_of_the_next(self):
        for lost in "Used 80 registers", "40 bytes stack frame", "76 bytes spill stores", "44 bytes spill loads":
            with self.subTest(lost):
                self.fails("f.cu: ptxas does not give all figures of k_a<1, 256>", proto.figures, "t", "f.cu", PTXAS.replace(lost, ""))
        self.fails("f.cu: no kernel in ptxas's report", proto.figures, "t", "f.cu", "ptxas info: nothing")

    def test_a_report_and_its_log(self):
        log = self.file("log.txt", "the last one")
        status, out, err = self.main("compile", "--log", log)
        self.assertEqual((status, err), (0, ""), out)
        self.assertEqual(log.read_text(encoding="utf-8"), out)
        self.assertEqual(sorted(p.name for p in self.at.iterdir()), ["bin", "build", "log.txt", "ptxas.txt"])
        self.assertIn("(release 99.1, V99.1.2); compile only", out)
        self.assertRegex(out, r"(?m)^main +k06_experts\.cu +k_a<1, 256> +80 +40 +76 +44$")
        self.assertRegex(out, r"(?m)^ring +k07_ring\.cu +k_b +8 +0 +0 +0$")
        self.assertRegex(out, r"(?m)^compact=0 +k06_batch\.cu +2 kernels with main's figures$")
        self.assertIn("used as an address): 15 objects, none\n", out)
        self.assertEqual(out.count("the machine code is main’s, instruction for instruction\n"), 3)
        self.assertNotRegex(out, "|".join(proto.LIKE))

    def test_a_hazard_and_a_promise_that_does_not_hold_are_failures(self):
        self.disassembly("echo '/*0010*/ ULEA UR4;'")
        status, out, _ = self.main("compile")
        self.assertEqual(status, 1)
        self.assertRegex(out, r"used as an address\): /\*0010\*/ ULEA UR4;")
        self.disassembly('echo "$2"')
        status, out, _ = self.main("compile")
        self.assertEqual((status, out.count("the machine code is NOT main’s\n")), (1, 3))

    def test_a_tool_that_fails_is_not_taken_for_good_news(self):
        for tool, script, says in [
            ("lint", "exit 101", "exit 101"),
            ("cuobjdump", "exit 0", "cuobjdump finds no kernel in the object"),
            ("cuobjdump", "echo 'Function : k'; exit 1", "exit 1"),
            ("cu++filt", "cat; exit 1", "exit 1"),
            ("nvcc", "echo 'Cuda, release 1'; exit 1", "exit 1"),
            ("nvcc", "echo what", "does not say which release it is"),
        ]:
            with self.subTest(tool=tool, script=script):
                path = self.at / "bin" / tool
                good = path.read_text(encoding="utf-8")
                self.file(f"bin/{tool}", f"#!/bin/sh\n{script}\n", 0o755)
                status, *_ = self.main("compile", "--log", self.at / "log.txt")
                self.assertIn(says, str(status))
                self.assertFalse((self.at / "log.txt").exists())
                self.file(f"bin/{tool}", good, 0o755)

    def test_a_log_that_cannot_be_written_is_known_before_the_work(self):
        self.patch(compile_report=lambda log: self.fail("it compiled"))
        for log in self.at / "none/log.txt", self.at:
            with self.subTest(log):
                status, _, err = self.main("compile", "--log", log)
                self.assertEqual(status, 2)
                self.assertIn(f"cannot write {log}", err)

    def test_a_log_is_written_whole_or_not_at_all(self):
        log = self.file("log.txt", "the last one")
        with self.assertRaises(UnicodeEncodeError):
            proto.write(log, "half of it \ud800")
        self.assertEqual(log.read_text(encoding="utf-8"), "the last one")
        proto.write(log, "this one µ")
        self.assertEqual(log.read_bytes(), "this one µ".encode())
        self.assertEqual([p.name for p in self.at.iterdir() if p.name.startswith(".")], [])


class Lint(Case):
    HAZARD = """\t\tFunction : k_bad
        /*0010*/                   ULEA UR4, UR6, UR8, 0x2 ;    /* 0x0 */
        /*0020*/                   UIADD3.64 UR10, UPT, UPT, UR4, UR12 ;    /* 0x0 */
"""

    @unittest.skipUnless(proto.rustc(), "needs rustc")
    def test_the_lint_of_build_rs_works_here(self):
        with proto.claim():
            exe = proto.lint()
        self.assertEqual(proto.run([exe], text=self.HAZARD, good=(1,)), "k_bad: UIADD3.64 UR10, UPT, UPT, UR4, UR12\n")
        self.assertEqual(proto.run([exe], text=self.HAZARD.replace("UIADD3.64", "UIADD3")), "")

    def test_a_build_rs_without_it_is_an_error(self):
        self.file("build.rs", "fn main() {}\n")
        self.patch(CRATE=self.at)
        self.fails("build.rs: the SASS lint is not where proto.py looks for it", proto.lint)

    def test_so_is_a_machine_without_rustc(self):
        self.patch(rustc=lambda: None)
        self.fails("needs rustc", proto.lint)


class CommandLine(Case):
    def test_help_is_no_error(self):
        status, out, _ = self.main("--help")
        self.assertEqual(status, 0)
        self.assertIn("proto.py mutants [NAME …]", out)
        for command in "test", "mutants", "compile":
            self.assertEqual(self.main(command, "--help")[0], 0)
        self.assertIn(", ".join([*proto.PLAIN, *proto.TESTS]), " ".join(self.main("test", "--help")[1].split()))

    def test_what_makes_no_sense_is_refused_before_any_work(self):
        self.patch(claim=lambda: self.fail("it began"))
        for args, says in [
            ([], "required: command"),
            (["tset"], "invalid choice: 'tset'"),
            (["test", "p4_rings", "emulator"], "no such test: p4_rings. There are s2_exhaustive, p4_layouts"),
            (["test", "--quikc"], "unrecognized arguments: --quikc"),
            (["mutants", "--quick"], "unrecognized arguments: --quick"),
            (["mutants", "p4_layouts"], "no such test: p4_layouts. There are p4_compact, p4_order, p4_ring1, p4_ring3, s2_kernels"),
            (["compile", "ring"], "unrecognized arguments: ring"),
            (["compile", "--log"], "--log: expected one argument"),
        ]:
            with self.subTest(args):
                status, out, err = self.main(*args)
                self.assertEqual((status, out), (2, ""))
                self.assertIn(says, err)

    def test_what_a_reader_of_the_readme_types(self):
        got = []
        self.patch(test=lambda names, quick: got.append(("test", names, quick)), mutants=lambda names: got.append(("mutants", names)), compile_report=lambda log: got.append(("compile", log)))
        lines = re.findall(r"(?m)^\./proto\.py +(.*?)(?: +#.*)?$", README)
        for line in lines:
            self.main(*line.replace("FILE", str(self.at / "log.txt")).split())
        self.assertEqual(len(got), len(lines))
        self.assertLessEqual({"test", "mutants", "compile"}, {g[0] for g in got})
        self.assertIn(("test", [], True), got)


if __name__ == "__main__":
    unittest.main()
