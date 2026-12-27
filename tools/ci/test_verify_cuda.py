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
published = 'crates/sparkplug-cuda/prototypes/hosttest_standalone/Cargo.toml' in sys.argv
with (directory / 'calls').open('a') as log:
    print('gpu' if gpu else 'published' if published else 'simulator', file=log)
assert os.environ.get('SPARKPLUG_CUDA_SIM_ROOT') == (str(directory / 'emulator') if published else None)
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

            with self.assertRaises(subprocess.CalledProcessError):
                v.published_identity()
            pin = v.ROOT / v.PUBLISHED / "build.rs"
            pin.parent.mkdir()
            versions = {v.identity()[1]}
            for content in ("one emulator", "another emulator"):
                pin.write_text(content)
                git("add", ".")
                git("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid", "commit", "-qm", "Pin")
                sha, version, dirty = v.published_identity()
                self.assertEqual((sha, dirty), (v.identity()[0], False))
                self.assertTrue(version.endswith(":" + v.identity()[1]))
                versions.add(version)
            self.assertEqual(len(versions), 3)

            head, base = v.git("rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines()
            manifest = dict(base_head=head, base_tree=base)
            source = host / "source"
            source.write_text("reviewed staged source")
            git("add", v.HOST + "/source")
            candidate = v.git("write-tree").decode().strip()
            self.assertEqual(v.private_identity(candidate, manifest), (head, base))
            self.assertIsNone(v.private_identity(candidate, dict(manifest, base_head="stale")))
            with self.assertRaisesRegex(ValueError, "changed candidate checkout"):
                v.private_identity(base, manifest)
            source.write_text("changed after staging")
            with self.assertRaisesRegex(ValueError, "changed candidate checkout"):
                v.private_identity(candidate, manifest)


class CandidateBinding(unittest.TestCase):
    def test_private_cli_reaches_dispatch_in_isolated_mode(self):
        command = [sys.executable, "-ISB", str(Path(v.__file__).resolve()), "--backend", "simulator",
                   "--private-rehearsal", "unused", "/unused", "0", "unknown::unmapped"]
        result = subprocess.run(command, cwd=v.ROOT, capture_output=True, timeout=5)
        self.assertEqual((result.returncode, result.stderr), (75, b""))
        row, = json.loads(result.stdout)["results"]
        self.assertEqual(row["reason"], "unmapped private ID")

    def test_private_lock_must_belong_to_inherited_descriptor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp).resolve() / "private.lock"
            path.touch(mode=0o600)
            with path.open("rb+") as holder, path.open("rb+") as separate:
                fd = holder.fileno()
                with self.assertRaisesRegex(ValueError, "does not hold the exclusive lock"):
                    v.check_private_lock(fd, path)
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
                with self.assertRaisesRegex(ValueError, "does not hold the exclusive lock"):
                    v.check_private_lock(fd, path)
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                v.check_private_lock(fd, path)
                with self.assertRaisesRegex(ValueError, "does not hold the exclusive lock"):
                    v.check_private_lock(separate.fileno(), path)
                with patch.object(v, "LOCK", path):
                    with self.assertRaisesRegex(ValueError, "host lock cannot be used"):
                        v.check_private_lock(fd, path)

    def test_private_launch_checks_digest_and_passes_lock_to_stand_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve()
            path = work / "private.lock"
            path.touch(mode=0o600)
            binary = work / "stand-in"
            with path.open("rb+") as holder:
                fd = holder.fileno()
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                binary.write_text(
                    "#!/bin/sh\nset -eu\n"
                    f"grep -Eq 'FLOCK[[:space:]]+ADVISORY[[:space:]]+WRITE' /proc/self/fdinfo/{fd}\n"
                    'test "$CUDA_VISIBLE_DEVICES" = ""\n'
                    'test "$*" = "--exact fixture::step --test-threads=1 --nocapture"\n'
                    'mkdir -p "$SPK_K11_EVIDENCE"\n'
                    'printf ok > "$SPK_K11_EVIDENCE/probe"\n'
                    "printf '\\nrunning 1 test\\ntest fixture::step ... ok\\n\\n"
                    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
                    "5 filtered out; finished in 0.01s\\n\\n'\n"
                )
                binary.chmod(0o500)
                pin = {"bytes": binary.stat().st_size, "sha256": v.digest(binary.read_bytes())}
                row = {"selector": "fixture::step"}
                rejected = work / "rejected"
                rejected.mkdir(mode=0o700)
                with self.assertRaisesRegex(ValueError, "changed or writable private ELF"):
                    v.run_private(v.STEP, row, rejected, fd, binary, dict(pin, sha256="0" * 64))
                self.assertFalse((rejected / "run/streams/probe").exists())
                out = v.run_private(v.STEP, row, work, fd, binary, pin)
                self.assertEqual((out / "probe").read_bytes(), b"ok")

    def test_exact_staged_ids_have_no_production_approval(self):
        manifest = v.candidate_manifest()
        self.assertEqual(manifest["state"], "candidate-review")
        self.assertEqual(manifest["cases"].keys(), v.CANDIDATE_IDS)
        k11, w2 = (manifest["cases"][test] for test in (v.STEP, v.W2))
        self.assertEqual((k11["scope"]["calls"], k11["scope"]["rows"], k11["scope"]["stride"]),
                         (90, 522, 26000))
        self.assertEqual((len(w2["scope"]["cases"]), w2["scope"]["record_bytes"], w2["scope"]["stats_bytes"]),
                         (8, 320864256, 128))
        self.assertEqual((len(k11["streams"]), len(w2["streams"])), (2, 24))
        self.assertFalse(v.REVIEWED)
        with patch.object(v, "identity", return_value=SOURCE), patch.object(v, "run_case") as launch:
            ids = [v.STEP, v.W2, "hardware::timing"]
            result = v.dispatch(ids, "simulator", None)
            self.assertEqual((result["outcome"], result["covered"]), ("DEFERRED_GPU", 0))
            self.assertEqual([row["test_id"] for row in result["queue"]], ids)
            launch.assert_not_called()

    def test_candidate_packet_and_cpu_trace_are_content_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            package = {}

            def save(name, data):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
                return {"bytes": len(data), "sha256": v.digest(data)}

            def json_pin(name, doc):
                return save(name, json.dumps(doc).encode())

            elf = save("cpu/elf", b"fixture execution package")
            package["elf"] = root / "cpu/elf"
            cases = {}
            for test, lane, output, trace in (
                (v.STEP, "step", "ids.i32le", "host.i32le"),
                (v.W2, "w2", "case/output.bin", "case/output.bin"),
            ):
                streams = {"inputs.bin": save(f"{lane}/raw/inputs.bin", b"input"),
                           output: save(f"{lane}/raw/{output}", test.encode())}
                save(f"{lane}/trace/inputs.bin", b"input")
                save(f"{lane}/trace/{trace}", test.encode())
                save(f"{lane}/trace/guard.txt", b"guard verified")
                row = {"selector": f"fixture::{lane}", "scope": {"entry": lane}, "streams": streams}
                row["proof"] = json_pin(f"{lane}/proof.json", dict(
                    row, test_id=test, source="historical", private_tree="overlay", hosttest="fixture",
                    binary=elf["sha256"], capture_sha256="capture"))
                row["review"] = json_pin(f"{lane}/01R.json", dict(
                    test_id=test, proof_sha256=row["proof"]["sha256"], decision="PASS", use="single-private-route"))
                cases[test] = row
            manifest = dict(base_head="main", base_tree="tree", historical_head="historical",
                            historical_overlay_tree="overlay", hosttest_tree="fixture",
                            cpu_package={"elf": elf},
                            device_capture={"actual_r2_capture_receipt": {"sha256": "capture"}}, cases=cases)
            base = ("main", "tree")
            step, w2 = root / "step", root / "w2"
            with patch.object(v, "candidate_manifest", return_value=manifest):
                for test, packet in ((v.STEP, step), (v.W2, w2)):
                    self.assertIsNone(v.review_candidate(test, base, packet, package, packet / "trace"))
                self.assertEqual(v.review_candidate("unknown", base, None, None), "unsupported ID")
                self.assertEqual(v.review_candidate(v.STEP, ("old", "tree"), step, package), "stale source")
                self.assertEqual(v.review_candidate(v.STEP, base, None, package), "missing candidate evidence")
                with self.assertRaisesRegex(ValueError, r"evidence.*: proof\.json"):
                    v.review_candidate(v.STEP, base, w2, package)
                with self.assertRaisesRegex(ValueError, "incomplete CPU"):
                    v.review_candidate(v.STEP, base, step, {})
                (step / "trace/host.i32le").write_bytes(b"x" * len(v.STEP))
                with self.assertRaisesRegex(ValueError, "changed evidence"):
                    v.review_candidate(v.STEP, base, step, package, step / "trace")
                (step / "raw/inputs.bin").write_bytes(b"Input")
                with self.assertRaisesRegex(ValueError, "changed evidence"):
                    v.review_candidate(v.STEP, base, step, package)
                (step / "raw/inputs.bin").unlink()
                (step / "raw/inputs.bin").symlink_to(w2 / "raw/inputs.bin")
                with self.assertRaisesRegex(ValueError, "linked evidence"):
                    v.review_candidate(v.STEP, base, step, package)

            (step / "raw/inputs.bin").unlink()
            (step / "raw/inputs.bin").write_bytes(b"input")
            (step / "trace/host.i32le").write_bytes(v.STEP.encode())
            step.rename(root / "packet")
            packet = root / "packet"
            index = {}
            for lane, folder in (("k11", packet), ("columns", w2)):
                for path in (folder / "trace").rglob("*"):
                    if path.is_file():
                        data = path.read_bytes()
                        name = path.relative_to(folder / "trace")
                        index[f"native/{lane}/{name}"] = {"bytes": len(data), "sha256": v.digest(data)}
            index_pin = json_pin("cpu/manifest.json", index)
            private = ("candidate", root, 21)
            with (patch.object(v, "candidate_manifest", return_value=manifest),
                  patch.object(v, "CPU_MANIFEST", index_pin),
                  patch.object(v, "private_identity", return_value=base) as identity,
                  patch.object(v, "check_private_lock") as lock,
                  patch.object(v, "check_runtime") as runtime,
                  patch.object(v, "run_private", return_value=packet / "trace") as launch):
                def check(test, outcome, backend="none"):
                    report = v.dispatch([test], "simulator", None, private)
                    row, = report["results"]
                    self.assertEqual((report["outcome"], report["covered"], report["gpu_passed"]),
                                     (outcome, 0, 0), row["reason"])
                    self.assertEqual(row["backend"], backend)
                    self.assertEqual(row["private_verified"], backend == "private-cpu")

                check(v.STEP, "PASS", "private-cpu")
                launch.assert_called_once()
                launch.reset_mock()
                check(v.W2, "FAIL")  # K11 packet presented to W2
                check("unknown::unmapped", "DEFERRED_GPU")
                identity.return_value = None
                check(v.STEP, "DEFERRED_GPU")
                identity.side_effect = ValueError("changed candidate checkout")
                check(v.STEP, "FAIL")
                identity.side_effect = None
                identity.return_value = base
                (packet / "raw/inputs.bin").write_bytes(b"Input")
                check(v.STEP, "FAIL")
                launch.assert_not_called()
                packet.rename(step)
                w2.rename(packet)
                runtime.side_effect = ValueError("runtime loader or library binding changed")
                check(v.W2, "FAIL")
                launch.assert_not_called()
                runtime.side_effect = None
                lock.side_effect = ValueError("private lock is free")
                check(v.W2, "FAIL")
                launch.assert_not_called()
                lock.side_effect = None
                check(v.W2, "PASS", "private-cpu")
                launch.assert_called_once()
                (packet / "trace/guard.txt").write_bytes(b"guard replaced")
                check(v.W2, "FAIL")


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

    def issue(self, version=SOURCE[1], **changes):
        golden = v.digest(bytes(v.SIZE))
        row = dict(test_id=v.ID, coverage="exact", device_sha256=golden, reference_sha256=golden, bytes=v.SIZE)
        row.update(changes)
        meta = dict(source_sha=SOURCE[0], simulator_version=version)
        self.proof.write_text(json.dumps(dict(**meta, **row, backend="simulator", status="PASS")))
        row["ledger_sha256"] = v.digest(self.proof.read_bytes())
        v.REVIEWED.add(row["ledger_sha256"])
        self.path.write_text(json.dumps(dict(schema=1, **meta, tests=[row])))

    def check(self, mode, outcome, calls, ids=(v.ID,), emulator=None):
        report = v.dispatch(ids, mode, self.path, emulator=emulator)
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

    def test_published_emulator_is_opt_in_and_needs_its_own_proof(self):
        emulator = self.root / "emulator"
        emulator.mkdir()
        version = "published:" + "e" * 40 + ":" + SOURCE[1]
        fd = v.acquire(self.lock)
        self.addCleanup(os.close, fd)
        with patch.object(v, "git", return_value=b"e" * 40 + b"\n") as git:
            # setUp sets the variable of the published emulator. It selects nothing.
            self.check("auto", "PASS", ["simulator"])
            git.assert_not_called()
            report = self.check("auto", "DEFERRED_GPU", [], emulator=emulator)
            self.assertEqual(report["queue"][0]["reason"], "stale source or simulator")
            self.issue(version)
            for mode in ("auto", "simulator"):
                report = self.check(mode, "PASS", ["published"], emulator=emulator)
                self.assertEqual((report["covered"], report["results"][0]["simulator_version"]), (1, version))
            self.check("auto", "DEFERRED_GPU", [])
            self.check("auto", "DEFERRED_GPU", [], [v.STEP], emulator)
            for case in ("fail", "zero-sign", "short", "skip", "silent-skip"):
                with self.subTest(case), patch.dict(os.environ, STUB=case):
                    self.check("auto", "FAIL", ["published"], emulator=emulator)
            v.REVIEWED.clear()
            self.check("auto", "DEFERRED_GPU", [], emulator=emulator)

    def test_published_emulator_leaves_the_gpu_first(self):
        emulator = self.root / "emulator"
        emulator.mkdir()
        with patch.object(v, "git", return_value=b"e" * 40 + b"\n"):
            self.check("auto", "PASS", ["gpu"], emulator=emulator)
            with patch.dict(os.environ, STUB="fail"):
                self.check("auto", "FAIL", ["gpu"], emulator=emulator)
            relative = Path(os.path.relpath(emulator))
            self.assertTrue(relative.is_dir())
            for mode, root in (("gpu", emulator), ("auto", relative), ("auto", self.root / "missing")):
                with self.subTest(mode=mode, root=root), self.assertRaisesRegex(ValueError, "published emulator requires"):
                    v.dispatch([v.ID], mode, self.path, emulator=root)
            with self.assertRaisesRegex(ValueError, "private rehearsal"):
                v.dispatch([v.ID], "simulator", None, ("a" * 40, self.root, 0), emulator)
        self.assertFalse((self.root / "calls").read_text())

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
                self.check("auto", "DEFERRED_GPU", [], [v.STEP])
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
