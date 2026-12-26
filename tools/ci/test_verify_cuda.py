"""Private locks and a fake Cargo. No CUDA, real host lock or release authority."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_cuda as v

SOURCE = ("a" * 40, "b" * 40, False)
OTHER = "dsa::attention_takes_any_selection_at_any_geometry"
FAKE = r"""
import fcntl, os, sys
from pathlib import Path
directory = Path(__file__).parent
gpu = '--features' in sys.argv
with (directory / 'calls').open('a') as log:
    print('gpu' if gpu else 'simulator', file=log)
if gpu:
    assert 'cuda' in sys.argv and 'dsa' in sys.argv
    with (directory / 'lock').open('r+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise AssertionError('missing lease')
else:
    assert '--lib' in sys.argv and '--manifest-path' in sys.argv
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    assert 'SPARKPLUG_CUDA_SIM_ROOT' not in os.environ
name = sys.argv[sys.argv.index('--exact') + 1]
case = os.environ.get('STUB')
if case == 'replace-lock':
    replacement = directory / 'replacement'
    replacement.write_bytes(b'other')
    replacement.replace(directory / 'lock')
if case == 'fail':
    sys.exit(101)
data = bytes(907200)
if case == 'zero-sign':
    data = data[:-1] + b'\x80'
if case == 'short':
    data = data[:-1]
Path(os.environ['SPARKPLUG_K11_TRACE']).write_bytes(data)
if case == 'silent-skip' and '--show-output' in sys.argv:
    print('skipped: nothing to check')
if case != 'skip':
    print('test', name, '... ok')
print('test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 6 filtered out;')
"""


class Source(unittest.TestCase):
    def test_hidden_and_ignored_inputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(v, "ROOT", Path(tmp)):
            def git(*args):
                subprocess.run(["git", *args], cwd=tmp, check=True,
                               env=dict(PATH=os.defpath, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1"))

            git("init", "-q")
            host = v.ROOT / v.HOST
            host.mkdir(parents=True)
            (host / "source").write_text("tracked")
            (v.ROOT / ".gitignore").write_text("*.inc\n")
            git("add", ".")
            git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Fixture")
            self.assertFalse(v.identity()[2])
            ignored = host / "ignored.inc"
            ignored.write_text("hidden input")
            with self.subTest("ignored"):
                self.assertTrue(v.identity()[2])
            ignored.unlink()
            for flag in ("assume-unchanged", "skip-worktree"):
                with self.subTest(flag):
                    git("update-index", "--" + flag, v.HOST + "/source")
                    self.assertTrue(v.identity()[2])
                git("update-index", "--no-" + flag, v.HOST + "/source")
            self.assertFalse(v.identity()[2])


class Verification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.lock = self.root / "lock"
        self.lock.write_bytes(b"retain")
        self.before = self.lock.stat()
        stub = self.root / "cargo"
        stub.write_text("#!" + sys.executable + "\n" + FAKE)
        stub.chmod(0o700)
        self.path = self.root / "capabilities.json"
        self.proof = self.root / "proofs" / "dsa" / (v.SCAN + ".json")
        self.proof.parent.mkdir(parents=True)
        for p in (patch.object(v, "LOCK", self.lock), patch.object(v, "identity", return_value=SOURCE),
                  patch.dict(os.environ, PATH=str(self.root), STUB="", SPARKPLUG_CUDA_SIM_ROOT="foreign"),
                  patch.object(v, "REVIEWED", set())):
            p.start()
            self.addCleanup(p.stop)
        self.issue()

    def issue(self, **changes):
        golden = v.digest(bytes(v.SIZE))
        row = dict(test_id=v.ID, coverage="exact", device_sha256=golden, reference_sha256=golden, bytes=v.SIZE)
        row.update(changes)
        meta = dict(source_sha=SOURCE[0], simulator_version=SOURCE[1])
        self.proof.write_text(json.dumps(dict(**meta, **row, backend="simulator", status="PASS")))
        row["ledger_sha256"] = v.digest(self.proof.read_bytes())
        v.REVIEWED.add(row["ledger_sha256"])
        self.path.write_text(json.dumps(dict(schema=1, **meta, tests=[row])))

    def check(self, mode, outcome, calls, ids=(v.ID,)):
        report = v.dispatch(ids, mode, self.path)
        self.assertEqual(report["outcome"], outcome, report)
        log = self.root / "calls"
        self.assertEqual(log.read_text().splitlines() if log.exists() else [], calls)
        if log.exists():
            log.write_text("")
        if self.lock.exists():
            self.assertTrue(os.path.samestat(self.before, self.lock.stat()))
            self.assertEqual(self.lock.read_bytes(), b"retain")
        if outcome == "DEFERRED_GPU":
            self.assertEqual([r["test_id"] for r in report["queue"]], [ids[-1]])
        return report

    def test_free_and_failure_do_not_fall_back(self):
        self.check("auto", "PASS", ["gpu"])
        self.check("gpu", "PASS", ["gpu"])
        os.environ["STUB"] = "fail"
        self.check("auto", "FAIL", ["gpu"])
        fd = v.acquire(self.lock)
        self.assertIsNotNone(fd)
        os.close(fd)

    def test_gpu_success_is_not_simulator_coverage(self):
        report = self.check("auto", "PASS", ["gpu"])
        self.assertEqual(report["covered"], 0)
        self.assertEqual(report["gpu_passed"], 1)
        self.assertFalse(report["results"][0]["bitwise_parity"])
        report = self.check("simulator", "PASS", ["simulator"])
        self.assertEqual((report["covered"], report["gpu_passed"]), (1, 0))
        self.assertTrue(report["results"][0]["bitwise_parity"])

    def test_dispatch_requires_a_nonempty_unique_selection(self):
        for ids in ([], [v.ID, v.DSA + v.SCAN]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                v.dispatch(ids, "simulator", self.path)
        self.assertFalse((self.root / "calls").exists())

    def test_lock_replaced_before_child(self):
        def recheck():
            other = self.root / "replacement"
            other.touch()
            other.replace(self.lock)
            return SOURCE

        v.identity.side_effect = recheck
        result = v.verify(v.ID, "gpu", self.path, SOURCE)
        self.assertEqual(result["outcome"], "FAIL", result)
        self.assertIn("lock replaced", result["reason"])
        self.assertFalse((self.root / "calls").exists())

    def test_lock_replaced_during_child(self):
        os.environ["STUB"] = "replace-lock"
        report = v.dispatch([v.ID], "auto", self.path)
        self.assertEqual(report["outcome"], "FAIL", report)
        self.assertIn("lock replaced", report["results"][0]["reason"])
        self.assertEqual((self.root / "calls").read_text().splitlines(), ["gpu"])

    def test_occupied_by_separate_process(self):
        with subprocess.Popen([sys.executable, "-c",
                               "import sys,fcntl; f=open(sys.argv[1]); fcntl.flock(f,2); print('ready',flush=True); input()",
                               str(self.lock)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as holder:
            try:
                self.assertEqual(holder.stdout.readline(), b"ready\n")
                with patch.object(v.fcntl, "flock", wraps=fcntl.flock) as flock:
                    report = self.check("auto", "PASS", ["simulator"])
                    self.assertEqual(flock.call_args.args[1], fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.assertEqual(report["results"][0]["route"], "GPU busy")
                self.check("gpu", "DEFERRED_GPU", [])
                self.issue(coverage="partial")
                self.check("auto", "DEFERRED_GPU", [])
            finally:
                holder.communicate(b"\n", timeout=5)

    def test_no_lock_or_driver_and_incomplete_selection(self):
        with patch.object(v, "acquire", side_effect=AssertionError):
            report = self.check("simulator", "DEFERRED_GPU", ["simulator"], [v.ID, OTHER])
            self.assertEqual((report["covered"], report["total"]), (1, 2))
            self.check("simulator", "DEFERRED_GPU", [], ["hardware::timing"])
            self.check("simulator", "DEFERRED_GPU", [], ["dsa::unknown"])

    def test_no_lock_error_is_contention(self):
        with patch.object(v.fcntl, "flock", side_effect=PermissionError):
            self.check("auto", "FAIL", [])
        self.lock.unlink()
        self.check("auto", "FAIL", [])
        self.assertFalse(self.lock.exists())

    def test_replaced_busy_inode(self):
        def replace(fd, flags):
            other = self.root / "replacement"
            other.touch()
            other.replace(self.lock)
            raise BlockingIOError(v.errno.EAGAIN, "busy")

        with patch.object(v.fcntl, "flock", replace):
            with self.assertRaisesRegex(OSError, "replaced"):
                v.acquire(self.lock)

    def test_stale_dirty_and_drift(self):
        for state in [("c"*40, SOURCE[1], False), (SOURCE[0], "d"*40, False), (*SOURCE[:2], True)]:
            v.identity.return_value = state
            self.check("simulator", "DEFERRED_GPU", [])
        v.identity.side_effect = [SOURCE, SOURCE, (*SOURCE[:2], True)]
        self.check("simulator", "FAIL", ["simulator"])

    def test_untrusted_partial_and_corrupt_evidence(self):
        v.REVIEWED.clear()
        self.check("simulator", "DEFERRED_GPU", [])
        for change in (dict(coverage="partial"), dict(coverage="unsupported"), dict(device_sha256=None),
                       dict(reference_sha256="1"*64), dict(bytes=v.SIZE-4), dict(test_id=OTHER)):
            self.issue(**change)
            self.check("simulator", "DEFERRED_GPU", [])
        self.issue()
        self.proof.write_bytes(b"{}")
        self.check("simulator", "DEFERRED_GPU", [])
        self.issue()
        caps = json.loads(self.path.read_bytes())
        caps["tests"] *= 2
        self.path.write_text(json.dumps(caps))
        self.check("simulator", "DEFERRED_GPU", [])
        self.path.write_text('{"schema":1,"schema":1}')
        self.check("simulator", "DEFERRED_GPU", [])
        self.path.unlink()
        self.check("simulator", "DEFERRED_GPU", [])

    def test_unimplemented_adapter_never_runs(self):
        self.proof = self.proof.with_name(OTHER.split("::")[1] + ".json")
        self.issue(test_id=OTHER)
        report = self.check("simulator", "DEFERRED_GPU", [], [OTHER])
        self.assertEqual(report["queue"][0]["reason"], "hardware only")
        self.assertIn("ledger_sha256", report["queue"][0])

    def test_negative_controls(self):
        for case in ("skip", "silent-skip", "short", "fail", "zero-sign"):
            os.environ["STUB"] = case
            self.check("simulator", "FAIL", ["simulator"])


if __name__ == "__main__":
    unittest.main()
