"""CPU checks for gpuq. Drive individual dispatch cycles with private files only."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / "gpuq"))
import gpuq

CLI = [sys.executable, "-IB", gpuq.__file__]
HOLD = [sys.executable, "-c", "import time; time.sleep(20)"]


def item(jid, kind, submitted=0, exclusive=False):
    return dict(id=jid, submitted=submitted, solo=exclusive or kind == "bench", **{"class": kind})


def pick(pending, active=(), limit=2, now=0):
    return gpuq.choose(pending, active, limit, 10, now)


class Policy(unittest.TestCase):
    def test_priority_and_fifo_do_not_depend_on_list_order(self):
        jobs = [item(i, kind) for i, kind in enumerate(reversed(gpuq.CLASSES * 2))]
        order = []
        while jobs:
            head = pick(jobs)
            order.append(head["id"])
            jobs.remove(head)
        self.assertEqual(order, [3, 7, 2, 6, 1, 5, 0, 4])

    def test_aging_even_under_continuous_gates(self):
        old = item(1, "dev")
        for t in range(31):
            gate = item(t + 2, "gate", t)
            self.assertEqual(pick([gate, old], now=t), gate if t < 30 else old)

    def test_promoted_bench_stops_backfill(self):
        jobs = [item(2, "bench"), item(3, "gate", 9)]
        active = [item(1, "dev")]
        self.assertEqual(pick(jobs, active, now=9), jobs[1])
        self.assertIsNone(pick(jobs, active, now=10))
        self.assertEqual(pick(jobs, now=10), jobs[0])

    def test_limit_and_exclusivity_in_both_directions(self):
        jobs = [item(3, "dev")]
        active = [item(1, "frontier"), item(2, "gate")]
        self.assertIsNone(pick(jobs, active))
        self.assertEqual(pick(jobs, active, 3), jobs[0])
        for solo in (item(4, "bench"), item(5, "gate", exclusive=True)):
            self.assertIsNone(pick(jobs, [solo]))
            self.assertIsNone(pick([solo, *jobs], active[:1]))


class LocalQueue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / "OpenBot" / "Shared" / "gpuq"
        self.q = gpuq.Queue(self.root)
        self.addCleanup(self.q.close)
        self.lock = self.home / "lock"
        self.lock.touch(mode=0o400)
        self.d = gpuq.Dispatcher(self.q, self.lock)
        self.addCleanup(self.stop)

    def stop(self):
        with patch.object(gpuq, "GRACE", 0):
            self.until(lambda: not self.d.active, stopping=True)

    def until(self, condition, stopping=False):
        end = time.monotonic() + 10
        while True:
            self.d.tick(stopping)
            if condition():
                return
            self.assertLess(time.monotonic(), end, "dispatch stalled")
            time.sleep(0.01)

    def submit(self, kind="dev", cmd=HOLD, solo=False):
        return self.q.submit(kind, "test", "example", solo, cmd)

    def cli(self, *args, status=0):
        proc = subprocess.run([*CLI, *args], cwd=self.home, env=dict(os.environ, HOME=str(self.home)),
                              capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, status, proc.stderr)
        return proc.stdout

    def busy(self):
        with self.lock.open() as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return False
            except BlockingIOError:
                return True

    def test_lock_excludes_both_ways_for_whole_cohort(self):
        first, second, third = [self.submit() for _ in range(3)]
        with self.lock.open() as legacy:
            fcntl.flock(legacy, fcntl.LOCK_EX)
            self.d.tick()
            self.assertFalse(self.d.active)
            self.assertEqual(len(self.q.pending()), 3)
        self.d.tick()
        self.assertEqual(list(self.d.active), [first, second])
        self.assertTrue(self.busy())
        self.q.cancel(first)
        self.until(lambda: first not in self.d.active)
        self.assertEqual(list(self.d.active), [second, third])
        self.assertTrue(self.busy())
        self.stop()
        self.assertFalse(self.busy())
        self.assertEqual(self.q.job(third)["state"], "interrupted")

    def test_missing_and_symlink_lock_fail_closed(self):
        self.submit()
        self.lock.unlink()
        with self.assertRaises(FileNotFoundError):
            self.d.tick()
        self.lock.symlink_to(self.root / "queue.sqlite3")
        with self.assertRaises(OSError):
            self.d.tick()
        self.assertEqual(len(self.q.pending()), 1)
        self.assertFalse(self.d.active)

    def test_lock_survives_dispatcher_descriptor_close(self):
        self.submit()
        self.d.tick()
        os.close(self.d.fd)
        self.d.fd = None
        self.assertTrue(self.busy())
        self.stop()
        self.assertFalse(self.busy())

    def test_drain_then_run_alone(self):
        current = self.submit()
        self.d.tick()
        bench, other = self.submit("bench"), self.submit("frontier")
        self.d.tick()
        self.assertEqual(list(self.d.active), [current])
        self.q.cancel(current)
        self.until(lambda: bench in self.d.active)
        self.assertEqual(list(self.d.active), [bench])
        gate = self.submit("gate")
        self.d.tick()
        self.assertEqual(list(self.d.active), [bench])
        self.q.cancel(bench)
        self.until(lambda: gate in self.d.active)
        self.assertEqual(list(self.d.active), [gate, other])

    def test_concurrent_submitters_get_distinct_durable_ids(self):
        def submit(i):
            return int(self.cli("submit", "--class", "gate", "--owner", str(i), "--", "true"))

        with ThreadPoolExecutor(max_workers=4) as clients:
            ids = list(clients.map(submit, range(8)))
        self.assertEqual(len(set(ids)), 8)
        self.assertEqual([self.q.job(jid)["owner"] for jid in ids], list(map(str, range(8))))
        self.d.limit = 3
        self.d.tick()
        self.assertEqual(list(self.d.active), sorted(ids)[:3])
        self.until(lambda: all(self.q.job(i)["exit_code"] == 0 for i in ids))

    def test_reject_public_directory(self):
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            gpuq.Queue(self.root)

    def test_shell_exit_does_not_free_worker_slot(self):
        marker = self.home / "release"
        script = 'while [ ! -e "$1" ]; do sleep 0.02; done & exit 0'
        jid = self.submit(cmd=["sh", "-c", script, "sh", str(marker)])
        try:
            self.d.tick()
            self.d.active[jid].process.wait(timeout=5)
            bench = self.submit("bench")
            self.d.tick()
            self.assertEqual(list(self.d.active), [jid])
            self.assertTrue(self.busy())
        finally:
            marker.touch()
        self.until(lambda: bench in self.d.active)
        self.assertEqual(self.q.job(jid)["exit_code"], 0)

    def test_reap_orphans_without_consuming_another_jobs_exit(self):
        def wait_for_exit(pid):
            end = time.monotonic() + 5
            while not os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG):
                self.assertLess(time.monotonic(), end, "worker did not exit")
                time.sleep(0.01)

        # Keep both leaders waitable until their workers have exited.
        script = 'sleep 0.1 & echo $!; exit "$1"'
        jobs = [self.submit(cmd=["sh", "-c", script, "sh", code]) for code in ("23", "42")]
        self.d.tick()
        bench = self.submit("bench", ["true"])
        for jid in jobs:
            leader = self.d.active[jid].process.pid
            wait_for_exit(leader)
            worker = int((self.root / str(jid) / "output.log").read_text())
            wait_for_exit(worker)
        self.d.tick()
        self.assertEqual([self.q.job(j)["exit_code"] for j in jobs], [23, 42])
        self.assertEqual(list(self.d.active), [bench])
        self.until(lambda: not self.d.active)
        self.assertFalse(self.busy())

    def test_submit_status_logs_wait_and_metrics(self):
        command = "import sys; print(sys.argv[1], flush=True); print('err', file=sys.stderr); sys.exit(23)"
        jid = self.cli("submit", "--class", "dev", "--name", "named job", "--owner", "test",
                       "--exclusive", "--", sys.executable, "-c", command, "$(false) ; *").decode().strip()
        self.assertIn(b"queued\tdev\t1\t-\ttest\tnamed job", self.cli("status"))
        self.until(lambda: self.q.job(int(jid))["exit_code"] is not None)
        self.cli("wait", jid, status=23)
        self.assertEqual(self.cli("logs", jid), b"$(false) ; *\nerr\n")
        result = json.loads((self.root / jid / "status.json").read_text())
        self.assertEqual((result["state"], result["exit_code"]), ("failed", 23))
        self.assertEqual(result["wait_seconds"], result["started"] - result["submitted"])
        self.assertEqual(result["run_seconds"], result["finished"] - result["started"])
        self.assertNotIn("argv", result)

    def test_run_blocks_streams_and_returns_exit_status(self):
        cmd = [*CLI, "run", "--owner", "test", "--class", "gate", "--", sys.executable, "-c",
               "import os; print(os.getcwd()); raise SystemExit(42)"]
        with subprocess.Popen(cmd, cwd=self.home, env=dict(os.environ, HOME=str(self.home)),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as client:
            try:
                end = time.monotonic() + 10
                while not self.q.pending():
                    self.assertIsNone(client.poll())
                    self.assertLess(time.monotonic(), end)
                    time.sleep(0.01)
                self.assertIsNone(client.poll())
                self.until(lambda: client.poll() is not None)
                out, err = client.communicate(timeout=5)
                self.assertEqual(client.returncode, 42, err)
                self.assertEqual(out.decode().strip(), str(self.home))
            finally:
                if client.poll() is None:
                    client.kill()

    def test_cancel_before_claim_and_after_completion(self):
        jid = self.submit()
        self.cli("cancel", str(jid))
        self.d.tick()
        self.assertFalse(self.d.active)
        self.cli("wait", str(jid), status=130)
        self.assertEqual(self.q.job(jid)["run_seconds"], 0)
        done = self.submit(cmd=["true"])
        self.until(lambda: self.q.job(done)["state"] == "done")
        self.cli("cancel", str(done))
        self.cli("wait", str(done))

    def test_running_cancel_kills_uncooperative_group(self):
        ready = self.home / "ready"
        cmd = ["sh", "-c", 'trap "" TERM; echo ok > "$1"; exec sleep 20', "sh", str(ready)]
        jid = self.submit(cmd=cmd)
        self.until(ready.exists)
        pid = self.d.active[jid].process.pid
        self.cli("cancel", str(jid))
        with patch.object(gpuq, "GRACE", 0):
            self.until(lambda: not self.d.active)
        self.assertEqual(self.q.job(jid)["state"], "cancelled")
        with self.assertRaises(ProcessLookupError):
            os.killpg(pid, 0)
        self.assertFalse(self.busy())

    def test_interrupted_submit_leaves_no_reusable_directory(self):
        # Crash between mkdir and SQLite commit. Never attach a new job to old output.
        old = self.root / "1"
        old.mkdir()
        (old / "output.log").write_text("stale")
        jid = self.submit(cmd=["true"])
        self.assertNotEqual(jid, 1)
        self.until(lambda: self.q.job(jid)["state"] == "done")
        self.assertEqual(self.cli("logs", str(jid)), b"")
        self.assertEqual((old / "output.log").read_text(), "stale")

    def test_restart_preserves_queue_without_replay(self):
        started, cancelling, queued = [self.submit() for _ in range(3)]
        for _ in range(2):
            self.q.claim([], 2, 300)
        self.q.cancel(cancelling)
        other = gpuq.Queue(self.root)
        self.addCleanup(other.close)
        other.recover()
        self.assertEqual(other.job(started)["exit_code"], 125)
        self.assertEqual(other.job(cancelling)["exit_code"], 130)
        self.assertEqual([j["id"] for j in other.pending()], [queued])

    def test_spawn_failure_and_signal_do_not_block_queue(self):
        self.d.limit = 1
        bad = self.submit(cmd=[str(self.home / "absent")])
        signalled = self.submit(cmd=["sh", "-c", "kill -TERM $$"])
        self.until(lambda: self.q.job(signalled)["exit_code"] is not None)
        self.assertEqual(self.q.job(bad)["exit_code"], 127)
        self.assertIn(b"gpuq:", self.cli("logs", str(bad)))
        self.assertEqual(self.q.job(signalled)["exit_code"], 128 + signal.SIGTERM)

    def test_cli_rejects_bad_requests(self):
        for args in (["submit", "--owner", "test", "--class", "gate", "--"],
                     ["submit", "--owner", "test", "--class", "other", "--", "true"],
                     ["wait", "0"], ["cancel", "../1"]):
            self.cli(*args, status=2)
        self.cli("logs", "999", status=1)
        self.assertEqual(self.q.pending(), [])


if __name__ == "__main__":
    unittest.main()
