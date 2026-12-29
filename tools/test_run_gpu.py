#!/usr/bin/env python3
"""Tests of crates/sparkplug-cuda/prototypes/run_gpu.sh: nothing starts without the lock, and the lock lasts as long as the
command.

Offline, standard library only, no GPU: `nvidia-smi` is a stub, and every lock is a temporary file.

Usage:
    python3 -IB tools/test_run_gpu.py
"""
import fcntl
import os
import signal
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "crates/sparkplug-cuda/prototypes/run_gpu.sh"
# Ends by itself, should a test fail to stop it.
SAMPLER = '#!/bin/bash\necho "2000, 50, 20"\necho $$ >> "$T/sampler"\nexec sleep 15\n'
FLOCK = '#!/bin/bash\necho >> "$T/flock"\n[ -z "${NO_FLOCK:-}" ] || exit 1\nexec {} "$@"\n'
# Runs until the file `go` is there.
HOLD = 'echo $$ > "$T/started"; until [ -e "$T/go" ]; do sleep 0.02; done'


def until(condition, what, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > end:
            raise AssertionError("waited in vain: " + what)
        time.sleep(0.01)


def running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()[0] != "Z"
    except (FileNotFoundError, ProcessLookupError):
        return False


class RunGpu(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for name in ("bin", "tmp"):
            (self.dir / name).mkdir()
        real = next(p for p in ("/usr/bin/flock", "/bin/flock") if os.path.exists(p))
        for name, text in (("nvidia-smi", SAMPLER), ("flock", FLOCK.replace("{}", real))):
            (self.dir / "bin" / name).write_text(text)
            (self.dir / "bin" / name).chmod(0o755)
        self.lock = self.dir / "lock"
        self.lock.touch()
        # As for a user who does not own it.
        self.lock.chmod(0o444)
        self.addCleanup((self.dir / "go").touch)

    def start(self, command, *, lock=None, inherited=False, **env):
        argv = ["bash", str(SCRIPT), "bash", "-c", command]
        if inherited:
            argv = ["bash", "-c", 'exec 9<"$0"; exec "$@"', str(self.dir / "bin/flock"), *argv]
        return subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env={
            "PATH": f"{self.dir}/bin:/usr/bin:/bin", "T": str(self.dir), "TMPDIR": f"{self.dir}/tmp", "LC_ALL": "C",
            "P1_LOCK": str(lock or self.lock), "P1_MIN_GIB": "0", "P1_SECONDS": "10", **env})

    def run_gpu(self, command, **options):
        p = self.start(command, **options)
        out, err = p.communicate(timeout=20)
        return p.returncode, out, err

    def busy(self):
        with self.lock.open("rb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False

    def nothing_started(self, result):
        status, _, err = result
        self.assertEqual(status, 75, err)
        self.assertIn("not run", err)
        self.assertFalse((self.dir / "payload").exists(), "the command ran without the lock")
        self.assertFalse((self.dir / "sampler").exists(), "the sampler ran without the lock")
        self.assertEqual(list((self.dir / "tmp").iterdir()), [])

    def test_no_run_unless_the_lock_opens(self):
        missing, secret = self.dir / "missing", self.dir / "secret"
        secret.touch()
        secret.chmod(0)
        for lock in (missing, self.dir / "bin", secret):
            if lock == secret and os.access(secret, os.R_OK):
                continue  # root reads everything
            for inherited in (False, True):
                with self.subTest(lock=lock.name, inherited=inherited):
                    self.nothing_started(self.run_gpu('echo > "$T/payload"', lock=lock, inherited=inherited))
        self.assertFalse(missing.exists(), "the lock was created")

    def test_no_run_unless_the_lock_is_taken(self):
        for inherited in (False, True):
            with self.subTest(inherited=inherited):
                self.nothing_started(self.run_gpu('echo > "$T/payload"', inherited=inherited, NO_FLOCK="1"))

    def test_too_little_memory(self):
        self.nothing_started(self.run_gpu('echo > "$T/payload"', P1_MIN_GIB="99999999"))
        self.assertFalse(self.busy())

    def test_status_output_and_cleanup(self):
        for wanted in (0, 3):
            with self.subTest(status=wanted):
                status, out, err = self.run_gpu(f'until [ -s "$T/sampler" ]; do sleep 0.02; done; echo out; exit {wanted}')
                self.assertEqual((status, out), (wanted, "out\n"), err)
                self.assertIn("SM clock 2000 MHz", err)
                self.assertFalse(self.busy())
                self.assertEqual(list((self.dir / "tmp").iterdir()), [])
                for pid in (self.dir / "sampler").read_text().split():
                    self.assertFalse(running(pid), "the sampler is still there")
                (self.dir / "sampler").unlink()

    def test_waits_for_the_lock_of_another(self):
        with self.lock.open("rb") as other:
            fcntl.flock(other, fcntl.LOCK_EX)
            p = self.start('echo > "$T/payload"', inherited=True)
            until((self.dir / "flock").exists, "the script asks for the lock")
            time.sleep(0.3)
            self.assertIsNone(p.poll(), "did not wait")
            self.assertFalse((self.dir / "payload").exists() or (self.dir / "sampler").exists(), "ran beside the holder")
        self.assertEqual(p.communicate(timeout=20)[1].count("not run"), 0)
        self.assertEqual(p.returncode, 0)
        self.assertTrue((self.dir / "payload").exists())

    def test_runs_take_turns(self):
        runs = [self.start('echo start >> "$T/turns"; sleep 0.1; echo end >> "$T/turns"') for _ in range(4)]
        for p in runs:
            p.communicate(timeout=20)
        self.assertEqual([p.returncode for p in runs], [0] * 4)
        self.assertEqual((self.dir / "turns").read_text().split(), ["start", "end"] * 4)

    def test_the_lock_lasts_until_a_stopped_command_is_gone(self):
        # The command takes its time after the signal of `timeout`.
        p = self.start(f"trap 'echo > \"$T/stopped\"' TERM; {HOLD}", P1_SECONDS="2")
        until((self.dir / "stopped").exists, "the time limit")
        self.assertTrue(self.busy(), "the lock was given up while the command was still there")
        (self.dir / "go").touch()
        _, err = p.communicate(timeout=20)
        self.assertEqual(p.returncode, 124)
        self.assertIn("stopped after 2 seconds", err)
        self.assertFalse(self.busy())

    def test_a_process_left_behind_keeps_the_lock(self):
        p = self.start(f"({HOLD}) > /dev/null 2>&1 &")
        p.communicate(timeout=20)
        self.assertEqual(p.returncode, 0)
        until((self.dir / "started").exists, "the process left behind")
        self.assertTrue(self.busy())
        (self.dir / "go").touch()
        until(lambda: not self.busy(), "the lock to be free")

    def test_a_killed_script_leaves_the_lock_to_its_command(self):
        for number, sampler_goes in ((signal.SIGTERM, True), (signal.SIGKILL, False)):
            with self.subTest(signal=number.name):
                for name in ("go", "started", "sampler"):
                    (self.dir / name).unlink(missing_ok=True)
                p = self.start(f"exec > /dev/null 2>&1; {HOLD}")
                until(lambda: all((self.dir / n).exists() and (self.dir / n).read_text() for n in ("started", "sampler")), "the start")
                sampler = (self.dir / "sampler").read_text().strip()
                p.send_signal(number)
                p.wait(timeout=20)
                self.assertTrue(self.busy(), "the lock was given up while the command was still there")
                if sampler_goes:
                    until(lambda: not running(sampler), "the end of the sampler")
                    self.assertEqual(list((self.dir / "tmp").iterdir()), [])
                (self.dir / "go").touch()
                until(lambda: not self.busy(), "the lock to be free, with the sampler alive or not", 5)
                if running(sampler):
                    os.kill(int(sampler), signal.SIGTERM)
                p.stdout.close()
                p.stderr.close()


if __name__ == "__main__":
    unittest.main()
