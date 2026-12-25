"""Small offline checks of the graders and runner. No CLI, network, GPU or model."""
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases
import run


class Grading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tree = Path(tmp.name)

    def test_commands_need_the_right_stage_and_target(self):
        background = cases.command("background").files["command.txt"]
        cmd = "env --default-signal=HUP,INT,QUIT,TERM tools/ci/ci.sh --no-model-files test tools"
        self.assertTrue(background(cmd))
        for bad in (cmd.replace(",INT", ""), cmd.replace("--no-model-files", ""), cmd + " sdk", cmd + "\ntrue"):
            self.assertFalse(background(bad))
        device = cases.command("device").files["command.txt"]
        cmd = "cargo test --release -p sparkplug-cuda --features cuda --test vmm_device -- --ignored --test-threads=1"
        self.assertTrue(device(cmd))
        for part in ("--features cuda", "--ignored", "--test-threads=1", "--test vmm_device"):
            self.assertFalse(device(cmd.replace(part, "")))

    def test_missing_malformed_duplicate_and_wrongly_typed_answers_fail(self):
        task = cases.record("Example", {"k": 1})
        self.assertEqual(list(task.grade(self.tree)), ["answer.json"])
        for text in ('{"k":true}', '{"k":2,"k":1}', '[]', '{', '{"k":1}'):
            (self.tree / "answer.json").write_text(text)
            self.assertEqual(not list(task.grade(self.tree)), text == '{"k":1}')

    def test_editing_the_header_alone_leaves_both_the_patch_and_the_manual_stale(self):
        header = cases.CUDA + "include/sparkplug_cuda.h"
        hook = cases.PATCH + "p4-ring-hook.patch"
        manual = "docs/ARCHITECTURE.md"
        for name in (header, hook, manual):
            (self.tree / name).parent.mkdir(parents=True)
            (self.tree / name).write_text("slots; 0: one for every route")
        task = cases.prepare(self.tree, "ring")
        for name, remaining in ((header, [hook, manual]), (hook, [manual]), (manual, [])):
            (self.tree / name).write_text("slots; zero reserves one per route")
            self.assertCountEqual(task.grade(self.tree), remaining)

    def test_runtime_field_belongs_to_the_outer_struct_below_vmm(self):
        path = self.tree / cases.CUDA / "shim/rt_internal.h"
        path.parent.mkdir(parents=True)
        text = ("struct SpkRt {\n  int lane;\n  struct SpkVmm* vmm;\n  struct {\n"
                "    double seconds;\n  } trace[64];\n};\n")
        path.write_text(text)
        task = cases.prepare(self.tree, "runtime")
        for after in ("lane;", "vmm;", "seconds;", "trace[64];"):
            path.write_text(text.replace(after, after + "\n  uint64_t probe_epoch;"))
            self.assertEqual(not list(task.grade(self.tree)), after in ("vmm;", "trace[64];"))

    def test_seeded_suite_must_be_in_the_file_list(self):
        path = self.tree / "tools/ci/ci.sh"
        path.parent.mkdir(parents=True)
        cmd = "printf '%s\\0' tools/sparkplug-eval/tests/test_*.py |\n  consume\n"
        path.write_text(cmd)
        task = cases.python_suite(self.tree)
        glob = "tools/records/test_*.py"
        for text in (cmd, cmd + "# " + glob, cmd.replace("|", glob + " |")):
            path.write_text(text)
            self.assertEqual(not list(task.grade(self.tree)), text.endswith(glob + " |\n  consume\n"))

    def test_new_kernel_needs_both_lists_without_relaxing_an_old_limit(self):
        stream = cases.CUDA + "kernels/stream.cu"
        for path in (cases.LOADS, cases.BUDGET, stream):
            (self.tree / path).parent.mkdir(parents=True, exist_ok=True)
        (self.tree / stream).write_text("__global__ void k_stream_read() {\n}\n")
        limits = {"kernels": {"stream.cu": {"k_stream_read": {"registers": 1}}}}
        budget = self.tree / cases.BUDGET
        budget.write_text(json.dumps(limits))
        audit = self.tree / cases.LOADS
        audit.write_text('        ("stream.cu", "p"),\n')
        task = cases.budget(self.tree)
        limits["kernels"]["readback.cu"] = {"k_readback": {"registers": 1}}
        budget.write_text(json.dumps(limits))
        self.assertEqual(list(task.grade(self.tree)), [cases.LOADS])
        audit.write_text('        ("readback.cu", "p"),\n' + audit.read_text())
        self.assertEqual(list(task.grade(self.tree)), [])
        limits["kernels"]["stream.cu"]["k_stream_read"]["registers"] += 1
        budget.write_text(json.dumps(limits))
        self.assertEqual(list(task.grade(self.tree)), [cases.BUDGET])


class Runner(unittest.TestCase):
    def test_existing_results_stop_the_batch_before_any_agent_starts(self):
        with tempfile.TemporaryDirectory() as out, patch.object(run, "git"), patch.object(run, "invoke") as invoke:
            report = Path(out) / "results.jsonl"
            report.write_text("earlier run")
            with patch.object(sys, "argv", ["run.py", "--out", out, "lint"]), patch.object(sys, "stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as stopped:
                    run.main()
            self.assertEqual(stopped.exception.code, 2)
            invoke.assert_not_called()
            self.assertEqual(report.read_text(), "earlier run")

    def test_only_the_supplied_guides_survive_and_each_case_gets_a_new_tree(self):
        def git(root, *args):
            if args[:2] == ("worktree", "add"):
                tree = Path(args[-2])
                (tree / "docs").mkdir(parents=True)
                (tree / "docs/CODING_AGENTS.md").write_text("base")
            return run.BASE if args[0] == "rev-parse" else ""

        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "git", git):
            out = Path(tmp)
            (out / "AGENTS.md").write_text("replacement")
            args = SimpleNamespace(out=out, instructions=out, prefix="", agent="codex", timeout=10)
            stub = """from pathlib import Path
import sys
assert Path('AGENTS.md').read_text() == 'replacement'
assert not Path('docs/CODING_AGENTS.md').exists()
assert 'command.txt' in sys.stdin.read()
with open('command.txt', 'x') as f:
    f.write('tools/ci/ci.sh fmt clippy cuda')
Path(sys.argv[1]).write_text('done')
"""
            with patch.object(run, "command", lambda args, last: [sys.executable, "-IBc", stub, str(last)]):
                self.assertEqual(run.evaluate(args, "lint")["status"], "pass")
                self.assertEqual(run.evaluate(args, "filter")["status"], "fail")
                self.assertEqual(run.evaluate(args, "lint")["status"], "error")  # output already exists


if __name__ == "__main__":
    unittest.main()
