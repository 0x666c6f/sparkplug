"""One local task, one frozen contract, fixed verification commands."""

import argparse
import contextlib
import fcntl
import hashlib
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).absolute().parent))
from contract import (
    CLASSES, DIGEST, FIXTURES, SHA, Refused, atomic, directory, encoded, integer, json_data, limited,
    load_contract, matches, need, object_fields, positive, protected, read_private, regular, repo_file,
    sha256, task_lock, under,
)

from reports import baseline_reports, check_device, check_timed_baseline, decode_report, greedy_report, memory_sample

VERIFIER = Path(__file__).absolute().parents[1]
ROOT = Path.cwd()
GIB = 1 << 30
GPU_LOCK = Path("/tmp/sp-gpu.lock")
GIT = ["/usr/bin/git", "-c", "core.fsmonitor=false", "-c", "core.filemode=true", "-c", "core.hooksPath=/dev/null"]
GIT_ENV = {
    "PATH": "/usr/bin:/bin", "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_NO_REPLACE_OBJECTS": "1", "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0",
}
PYTHON = ["/usr/bin/python3", "-IB"]
TEST_SUMMARY = re.compile(rb"^test result: ok\. (\d+) passed; 0 failed; 0 ignored; 0 measured; 0 filtered out(?:;|$)", re.M)
SECRET = re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:ghp_|github_pat_|sk_(?:live|test)_|AKIA)[A-Za-z0-9_]{12,}")


def git(*args):
    out = subprocess.run([*GIT, *args], cwd=ROOT, env=GIT_ENV, capture_output=True, timeout=30)
    need(out.returncode == 0, "Git check failed")
    return out.stdout


def revision():
    need(ROOT == ROOT.resolve() and os.fsdecode(git("rev-parse", "--show-toplevel")).strip() == str(ROOT), "expected an isolated repository root")
    head = git("rev-parse", "--verify", "HEAD").decode().strip()
    branch = git("symbolic-ref", "--quiet", "HEAD").decode().strip()
    need(matches(SHA, head) and branch.startswith("refs/heads/"), "expected a committed branch")
    need(not git("status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none"), "dirty worktree or index")
    need(all(row.startswith(b"H ") for row in git("ls-files", "-v", "-z").split(b"\0") if row),
         "hidden or unmerged Git index entries")
    need(all(row.startswith((b"100644 ", b"100755 ")) for row in git("ls-files", "--stage", "-z").split(b"\0") if row),
         "tracked symlink, submodule or unsupported file")
    for marker in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "rebase-merge", "rebase-apply", "sequencer"):
        path = ROOT / os.fsdecode(git("rev-parse", "--git-path", marker)).strip()
        need(not path.exists(), "Git operation in progress")
    return head, branch


def changes(base, head):
    git("merge-base", "--is-ancestor", base, head)
    names = git("diff", "--no-renames", "--name-only", "-z", base, head)
    return [os.fsdecode(name) for name in names.split(b"\0") if name]


def scope(c, base, head):
    for path in changes(base, head):
        need(not protected(path) and any(under(path, p) for p in c["in_scope"]) and
             not any(under(path, p) for p in c["out_of_scope"]), "candidate changed an out-of-scope or protected path")


def check_secrets(base, head):
    # Scan committed additions without including any matched value in diagnostics.
    delta = git("diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--unified=0", base, head)
    need(not any(SECRET.search(line) for line in delta.splitlines() if line.startswith(b"+")), "possible credential in candidate diff")


def resources():
    with open("/proc/meminfo", encoding="ascii") as info:
        values = [line.split()[1:] for line in info if line.startswith("MemAvailable:")]
    need(len(values) == 1 and len(values[0]) == 2 and values[0][1] == "kB", "unknown available RAM")
    ram = int(values[0][0]) * 1024
    disk = shutil.disk_usage(ROOT).free
    need(ram >= 60 * GIB and disk >= 142_000_000_000, "resource floor: 60 GiB RAM and 142 GB disk required")
    return {"available_ram_bytes": ram, "available_disk_bytes": disk}


@contextlib.contextmanager
def gpu_lock(path):
    # This file is provisioned by the host. Never create, truncate, replace or unlink it.
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        need(stat.S_ISREG(info.st_mode) and info.st_nlink == 1, "invalid GPU lock file")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("GPU lock busy") from None
        same_lock(path, fd)
        yield fd
    finally:
        os.close(fd)


def same_lock(path, fd):
    before, after = os.fstat(fd), path.stat(follow_symlinks=False)
    need((before.st_dev, before.st_ino) == (after.st_dev, after.st_ino), "GPU lock replaced")


def measurements(data):
    m = object_fields(json_data(data), "decode_tok_s sampled_vram_bytes samples", "performance metrics")
    need(positive(m["decode_tok_s"]) and integer(m["sampled_vram_bytes"], 1, 1 << 50) and integer(m["samples"], 2, 7200),
         "missing, nonfinite or contradictory performance measurements")
    return m


def accuracy(data):
    m = object_fields(json_data(data), "greedy_sha256 differing_prompts", "accuracy metrics")
    need(matches(DIGEST, m["greedy_sha256"]) and integer(m["differing_prompts"], 0, 0), "unestablished greedy exactness")
    return m


def test_count(output):
    summaries = list(TEST_SUMMARY.finditer(output))
    need(len(summaries) == 1 and output.count(b"test result:") == 1, "missing or contradictory unit-test summary")
    return int(summaries[0][1])


def mandatory(c):
    return CLASSES if c["acceptance"]["cuda"] is not None else CLASSES[:3]


def exhausted(c, state):
    return [stage for stage in mandatory(c) if state["attempts"][stage] >= c["max_attempts"].get(stage, 3)]


def state_for(c, raw, head, branch, fixture, pin):
    return {"schema": 2, "task_id": c["task_id"], "contract_sha256": sha256(raw), "verifier_sha": pin,
            "base_sha": head, "branch": branch, "current_sha": head, "mode": "fixture" if fixture else "real",
            "phase": "ready", "attempts": dict.fromkeys(CLASSES, 0), "pending": None, "active_run": None,
            "hypothesis_changed": False, "last_result": None}


def reconcile(c, raw, state, fixture, pin, *, expected=None, active=None):
    object_fields(state, "schema task_id contract_sha256 verifier_sha base_sha branch current_sha mode phase attempts pending active_run hypothesis_changed last_result",
                  "task state")
    need(type(state["schema"]) is int and state["schema"] == 2 and type(state["hypothesis_changed"]) is bool and
         state["phase"] in ("ready", "verified", "verifying", "stopped"), "invalid task state")
    need(state["task_id"] == c["task_id"] and state["contract_sha256"] == sha256(raw), "contract changed")
    need(state["mode"] == ("fixture" if fixture else "real"), "fixture and real state cannot be mixed")
    need(state["verifier_sha"] == pin, "reviewed verifier changed")
    need(state["active_run"] == active and (active is not None or state["pending"] is None),
         "interrupted check: preserve evidence and escalate")
    need((state["phase"] == "verifying") == (active is not None), "inconsistent run state")
    need(matches(SHA, state["current_sha"]) and matches(SHA, state["base_sha"]) and
         set(state["attempts"]) == set(CLASSES) and all(integer(n, 0, c["max_attempts"].get(k, 3))
         for k, n in state["attempts"].items()), "invalid task state")
    head, branch = revision()
    need((head, branch) == (expected or state["current_sha"], state["branch"]), "stale or different HEAD/branch")
    pin_inputs(pin, head)
    scope(c, state["base_sha"], head)
    return head


def pin_inputs(pin, head):
    paths = changes(pin, head)
    need(not any(protected(path) for path in paths), "reviewed verifier or protected inputs differ")
    for path in (".cargo", ".cargo/config", ".cargo/config.toml", "rustfmt.toml", ".rustfmt.toml", "rust-toolchain", "rust-toolchain.toml"):
        local = ROOT / path
        if local.exists() or local.is_symlink():
            need(not local.is_symlink() and git("ls-files", "-z", "--", path), "unreviewed local Cargo configuration")



def published(parent, state):
    pointer = state["last_result"]
    if pointer is None:
        need(state["phase"] == "ready", "missing published verification record")
        return
    object_fields(pointer, "run sha256", "evidence pointer")
    need(matches(re.compile(r"run-[0-9a-f]{24}"), pointer["run"]), "invalid evidence run")
    fd = directory(parent, pointer["run"])
    try:
        with os.fdopen(regular(fd, "evidence.json"), "rb") as stream:
            raw = limited(stream, 4 << 20)
    finally:
        os.close(fd)
    need(sha256(raw) == pointer["sha256"], "published verification evidence changed")
    evidence = json_data(raw)
    need(all(evidence[key] == state[key] for key in ("contract_sha256", "verifier_sha", "mode", "branch", "base_sha")) and
         evidence["tested_sha"] == state["current_sha"] and evidence["run"] == pointer["run"], "stale verification evidence")
    success = "FIXTURE_PASS" if state["mode"] == "fixture" else "PASS"
    need(evidence["result"] == (success if state["phase"] == "verified" else "FAIL"), "inconsistent verification result")
    return evidence


def same_contract(root_fd, path, raw):
    with repo_file(root_fd, path) as stream:
        need(limited(stream) == raw, "contract changed")


class Verification:
    def __init__(self, c, raw, state, root_fd, parent, contract_path, fixture, allow_cuda, pin):
        self.c, self.raw, self.state = c, raw, state
        self.root_fd, self.parent, self.contract_path, self.fixture = root_fd, parent, contract_path, fixture
        self.allow_cuda, self.pin = allow_cuda, pin
        self.run_id = None
        self.evidence = {"tested_sha": None, "expected_sha": state["current_sha"], "base_sha": state["base_sha"],
                         "branch": state["branch"], "verifier_sha": pin, "contract_sha256": sha256(raw),
                         "mode": "fixture" if fixture else "real", "result": "FAIL", "commands": [], "metrics": {},
                         "criteria": c["acceptance"], "checks": {}}
        self.stage = None

    def check(self):
        same_contract(self.root_fd, self.contract_path, self.raw)
        return reconcile(self.c, self.raw, self.state, self.fixture, self.pin, active=self.run_id)

    def start(self, stage):
        self.check()
        self.stage = stage
        attempts = self.state["attempts"]
        need(attempts[stage] < self.c["max_attempts"].get(stage, 3), "attempts exhausted")
        attempts[stage] += 1
        self.state["pending"] = stage
        atomic(self.parent, "state.json", self.state)

    def finish(self):
        self.check()
        self.state["pending"] = None
        atomic(self.parent, "state.json", self.state)
        self.stage = None

    def publish(self, phase):
        # The immutable record is durable before state can reference it. A crash
        # on either side leaves a pending run or one complete, digest-bound result.
        atomic(self.run_fd, "evidence.json", self.evidence, new=True)
        self.check()
        self.state.update(active_run=None, pending=None, phase=phase,
                          last_result={"run": self.run_id, "sha256": sha256(encoded(self.evidence))})
        atomic(self.parent, "state.json", self.state)

    def fixture_command(self, stage):
        return [*PYTHON, str(VERIFIER / "harness/fixture.py"), self.fixture, stage]

    def command(self, argv, seconds, *, fd=None, sample=False):
        if fd is not None:
            same_lock(self.lock_path, fd)
        entry = {"stage": self.stage or "hygiene", "argv": argv, "exit": None, "timeout": False}
        index = len(self.evidence["commands"])
        self.evidence["commands"].append(entry)
        atomic(self.run_fd, f"command-{index:04}-intent.json", entry, new=True)
        with tempfile.TemporaryFile(dir=self.run_path) as log:
            started = time.monotonic()
            samples = []
            process = subprocess.Popen(argv, cwd=ROOT, env=self.env, stdout=log, stderr=subprocess.STDOUT,
                                       stdin=subprocess.DEVNULL, start_new_session=True, pass_fds=() if fd is None else (fd,))
            def remaining():
                budget = seconds - (time.monotonic() - started)
                if budget <= 0:
                    raise subprocess.TimeoutExpired(argv, seconds)
                return budget

            try:
                if sample:
                    while process.poll() is None:
                        before_ns = time.time_ns()
                        try:
                            measured, _ = self.command(["/usr/bin/nvidia-smi", "--query-gpu=index,uuid,name,memory.used",
                                                        "--format=csv,noheader,nounits"], min(4, remaining()), fd=fd)
                        except Refused:
                            remaining()
                            raise
                        remaining()
                        sample_row = memory_sample(measured, before_ns, time.time_ns(), self.c["acceptance"]["cuda"]["device_uuid"])
                        if process.poll() is None:
                            samples.append(sample_row)
                        budget = remaining()
                        try:
                            process.wait(timeout=min(0.5, budget))
                        except subprocess.TimeoutExpired:
                            continue
                else:
                    process.wait(timeout=remaining())
                # A child or the telemetry probe can return after its wait deadline.
                remaining()
            except subprocess.TimeoutExpired:
                entry["timeout"] = True
                raise Refused("verification subprocess timed out") from None
            finally:
                # The child group must not outlive the lock or continue after a timeout.
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                entry["exit"] = process.wait()
                entry["elapsed_seconds"] = round(time.monotonic() - started, 6)
                atomic(self.run_fd, f"command-{index:04}-result.json", entry, new=True)
            need(entry["exit"] == 0, f"verification subprocess failed in {entry['stage']} (exit {entry['exit']})")
            if fd is not None:
                same_lock(self.lock_path, fd)
            log.seek(0)
            return log.read(8 << 20), samples

    def criterion(self, name, accepted, reason):
        self.evidence["checks"][name] = "PASS" if accepted else "FAIL"
        need(accepted, reason)

    def run_file(self, name):
        with os.fdopen(regular(self.run_fd, name, private=False), "rb") as stream:
            return json_data(limited(stream))

    def rel(self, name):
        return str((self.run_path / name).relative_to(ROOT))

    def gpu(self, gpu, head, baseline):
        lock = self.run_path.parent / "fixture-gpu.lock" if self.fixture else GPU_LOCK
        self.lock_path = lock
        if self.fixture:
            os.close(regular(self.parent, lock.name, os.O_CREAT | os.O_RDWR))
        self.start("accuracy")
        with gpu_lock(lock) as fd:
            self.check()
            if not self.fixture:
                with repo_file(self.root_fd, gpu["artifact"], link_ok=True) as artifact:
                    payload = hashlib.file_digest(artifact, "sha256").hexdigest()
                need(payload == gpu["artifact_sha256"], "artifact digest mismatch")
                self.evidence["metrics"]["before_gpu"] = resources()
                device, _ = self.command(["/usr/bin/nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader,nounits"],
                                         4, fd=fd)
                check_device(device, gpu["device_uuid"])
            if self.fixture:
                exact = accuracy(self.command(self.fixture_command("accuracy"), 5, fd=fd)[0])
            else:
                binary = self.rel("target/release/sparkplug")
                self.command([binary, "bench", gpu["artifact"], "--suite", "exactness", "--gate",
                              "--exactness-digests", gpu["payload_blake3"], "--report", self.rel("accuracy.json")], 1800, fd=fd)
                exact = greedy_report(self.run_file("accuracy.json"), head, gpu["artifact"], gpu["payload_blake3"])
                self.criterion("gx1_identity", exact["gx1_settings_sha256"] == baseline["gx1_settings_sha256"],
                               "G-X1 execution, artifact or host differs from frozen baseline")
            self.evidence["metrics"]["accuracy"] = exact
            self.criterion("greedy_exact", exact["greedy_sha256"] == baseline["greedy_sha256"],
                           "greedy tokens differ from frozen baseline")
            self.finish()
            if not self.fixture:
                self.evidence["metrics"]["before_perf"] = resources()
            self.start("perf")
            if self.fixture:
                perf = measurements(self.command(self.fixture_command("perf"), 5, fd=fd)[0])
            else:
                _, samples = self.command([binary, "bench", gpu["artifact"], "--suite", "decode", "--k", "2",
                                           "--record-decode-evidence", "--report", self.rel("perf.json")], 1800, fd=fd, sample=True)
                perf = decode_report(self.run_file("perf.json"), head, gpu["artifact"], exact["identity"], samples, gpu["device_uuid"])
                with repo_file(self.root_fd, gpu["artifact"], link_ok=True) as artifact:
                    need(hashlib.file_digest(artifact, "sha256").hexdigest() == gpu["artifact_sha256"], "artifact changed")
            self.evidence["metrics"]["perf"] = perf
            self.criterion("decode_throughput", perf["decode_tok_s"] >= baseline["decode_tok_s"] * gpu["min_decode_ratio"],
                           "decode throughput below acceptance")
            if not self.fixture:
                self.evidence["checks"]["timed_decode_identity"] = "FAIL"
                check_timed_baseline(perf, baseline)
                self.evidence["checks"]["timed_decode_identity"] = "PASS"
            peak = perf["sampled_vram_bytes"] if self.fixture else perf["memory"]["sampled_vram_bytes"]
            self.criterion("sampled_vram", peak <= baseline["sampled_vram_bytes"] * gpu["max_sampled_vram_ratio"],
                           "sampled VRAM above acceptance")
            self.finish()

    def verify(self, head, acceptance, gpu):
        self.env = {**GIT_ENV, "HOME": str(self.run_path), "TMPDIR": str(self.run_path),
                    "CARGO_HOME": str(self.run_path.parent / "cargo"), "CARGO_TARGET_DIR": str(self.run_path / "target"),
                    "CARGO_BUILD_JOBS": "1", "CARGO_TERM_COLOR": "never"}
        cargo = shutil.which("cargo") if not self.fixture else None
        if cargo:
            toolchain = Path(cargo).absolute()
            need(not toolchain.is_relative_to(ROOT) and not toolchain.resolve().is_relative_to(ROOT),
                 "Cargo must come from the trusted toolchain")
            self.env["PATH"] = str(toolchain.parent) + ":/usr/bin:/bin"
            if os.environ.get("RUSTUP_HOME"):
                self.env["RUSTUP_HOME"] = os.environ["RUSTUP_HOME"]

        self.start("hygiene")
        check_secrets(self.state["base_sha"], head)
        baseline = None
        if self.fixture:
            self.command(self.fixture_command("hygiene"), 5)
            if gpu is not None:
                baseline = {"greedy_sha256": "a" * 64, "decode_tok_s": 100, "sampled_vram_bytes": 1000}
        else:
            self.command([*PYTHON, str(VERIFIER / "tools/ci/hygiene.py"), str(ROOT)], 120)
            if gpu is not None:
                baseline = baseline_reports(gpu)
            need(cargo is not None, "trusted offline Cargo toolchain unavailable")
            cargo_fd = directory(self.parent, "cargo", create=True)
            try:
                info = os.fstat(cargo_fd)
                need(info.st_uid == os.getuid() and not info.st_mode & 0o077, "Cargo directory must be private")
                for config in ("config", "config.toml"):
                    try:
                        os.stat(config, dir_fd=cargo_fd, follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    raise Refused("task Cargo configuration is not permitted")
            finally:
                os.close(cargo_fd)
            self.command(["/usr/bin/nice", "-n", "15", "cargo", "fmt", "--all", "--", "--check"], 120)
            self.evidence["metrics"]["before_build"] = resources()
        self.finish()
        self.start("build")
        build = self.fixture_command("build") if self.fixture else [
            "/usr/bin/nice", "-n", "15", "cargo", "build", "--release", "--offline", "--locked", "-p", "sparkplug-cli",
            *(["--features", "cuda"] if gpu is not None else []),
        ]
        self.command(build, 1 if self.fixture == "timeout" else acceptance["build_max_seconds"])
        elapsed = self.evidence["commands"][-1]["elapsed_seconds"]
        self.evidence["metrics"]["build_seconds"] = elapsed
        self.criterion("build_time", elapsed <= acceptance["build_max_seconds"], "build exceeded contract")
        self.finish()
        self.start("test")
        if not self.fixture:
            self.evidence["metrics"]["before_tests"] = resources()
        tests = self.fixture_command("test") if self.fixture else [
            "/usr/bin/nice", "-n", "15", "cargo", "test", "--offline", "--locked", "-p", "sparkplug-core", "--test", "image_sizes",
        ]
        count = test_count(self.command(tests, 1200)[0])
        self.evidence["metrics"]["unit_tests_passed"] = count
        self.criterion("unit_tests", count >= acceptance["min_unit_tests"], "too few tests ran")
        self.finish()
        if gpu is not None:
            self.gpu(gpu, head, baseline)
        self.check()


    def run(self):
        head = self.check()
        published(self.parent, self.state)
        need(self.state["phase"] != "stopped" and not exhausted(self.c, self.state), "attempts exhausted: task is stopped")
        acceptance = self.c["acceptance"]
        gpu = acceptance["cuda"]
        if gpu is not None:
            need(self.fixture or self.allow_cuda, "real CUDA verification requires --allow-cuda")
            need(gpu["baseline"]["sha"] == self.state["base_sha"], "frozen CUDA baseline does not belong to base SHA")

        name = "run-" + os.urandom(12).hex()
        self.run_fd = directory(self.parent, name, create=True)
        try:
            self.run_path = ROOT / ".agent-state" / self.c["task_id"] / name
            self.evidence.update(run=name, tested_sha=head)
            atomic(self.run_fd, "intent.json", self.evidence, new=True)
            self.state.update(active_run=name, pending=None, phase="verifying", last_result=None)
            atomic(self.parent, "state.json", self.state)
            self.run_id = name
            try:
                self.verify(head, acceptance, gpu)
            except (Refused, OSError, ValueError, UnicodeError, KeyError, TypeError, RecursionError, subprocess.SubprocessError) as error:
                reason = str(error) if isinstance(error, Refused) else f"verification unavailable ({type(error).__name__})"
                self.evidence.update(reason=reason, failed_stage=self.stage)
                remaining_gate = exhausted(self.c, self.state)
                if remaining_gate:
                    stats = git("diff", "--no-ext-diff", "--no-textconv", "--shortstat",
                                self.state["base_sha"], head).decode().strip()
                    self.evidence["escalation"] = {"root_cause": reason, "attempts": self.state["attempts"],
                                                   "diff_from": self.state["base_sha"], "diff_to": head, "diff_stat": stats,
                                                   "blocker": "attempt budget exhausted", "exhausted": remaining_gate}
                # Failed reconciliation leaves active_run intact and this record
                # available for recovery, without publishing any result.
                self.publish("stopped" if remaining_gate else "ready")
                print("FAIL: " + reason)
                if remaining_gate:
                    print("STOP: attempt budget exhausted; see " + name + "/evidence.json")
                return 1
            self.evidence["result"] = "FIXTURE_PASS" if self.fixture else "PASS"
            self.publish("verified")
            print(self.evidence["result"])
            return 0
        finally:
            os.close(self.run_fd)


def main():
    pin = sys.argv[1] if len(sys.argv) > 1 else None
    need(matches(SHA, pin) and VERIFIER.parent == ROOT / ".agent-state" and VERIFIER.name.startswith("verifier-"),
         "use the independently pinned verifier bootstrap")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("init", "status", "advance", "hypothesis", "verify"))
    parser.add_argument("contract")
    parser.add_argument("--fixture", choices=FIXTURES)
    parser.add_argument("--from-sha")
    parser.add_argument("--to-sha")
    parser.add_argument("--base-sha")
    parser.add_argument("--allow-cuda", action="store_true")
    args = parser.parse_args(sys.argv[2:])
    need(args.action == "advance" or (args.from_sha is None and args.to_sha is None), "SHA arguments are for advance only")
    need((args.action == "init" and matches(SHA, args.base_sha)) or
         (args.action != "init" and args.base_sha is None), "init requires the reviewed full --base-sha")
    need(not args.allow_cuda or (args.action == "verify" and not args.fixture), "CUDA option requires real verification")
    need(args.fixture in (None, "success") or args.action == "verify", "failure fixtures are for verification only")
    root_fd = os.open(ROOT, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        with repo_file(root_fd, args.contract) as stream:
            raw = limited(stream)
        c = load_contract(raw)
        need(not args.fixture or c["task_id"].startswith("fixture-"), "fixture task requires a fixture- slug")
        need(args.fixture or not c["task_id"].startswith("fixture-"), "fixture task cannot enter real mode")
        with task_lock(root_fd, c["task_id"], args.action == "init") as parent:
            same_contract(root_fd, args.contract, raw)
            if args.action == "init":
                head, branch = revision()
                need(head == args.base_sha, "HEAD does not match the reviewed base SHA")
                pin_inputs(pin, head)
                if c["acceptance"]["cuda"] is not None and not args.fixture:
                    need(c["acceptance"]["cuda"]["baseline"]["sha"] == head, "frozen CUDA baseline does not belong to base SHA")
                    baseline_reports(c["acceptance"]["cuda"])
                git("check-ignore", "--no-index", ".agent-state/probe")
                need(not git("ls-files", "--", ".agent-state"), "state must be gitignored and untracked")
                try:
                    read_private(parent, "state.json")
                except FileNotFoundError:
                    pass
                else:
                    raise Refused("task already initialized")
                atomic(parent, "state.json", state_for(c, raw, head, branch, args.fixture, pin))
                print("READY " + head)
                return 0
            state = read_private(parent, "state.json")
            if args.action == "verify":
                return Verification(c, raw, state, root_fd, parent, args.contract, args.fixture, args.allow_cuda, pin).run()
            if args.action == "advance":
                need(matches(SHA, args.from_sha) and matches(SHA, args.to_sha) and args.from_sha != args.to_sha and
                     args.from_sha == state["current_sha"], "explicit old and new SHA required")
                head = reconcile(c, raw, state, args.fixture, pin, expected=args.to_sha)
                published(parent, state)
                need(state["phase"] != "stopped" and not exhausted(c, state), "attempts exhausted: task is stopped")
                scope(c, args.from_sha, head)
                state.update(current_sha=head, phase="ready", last_result=None)
                atomic(parent, "state.json", state)
            else:
                head = reconcile(c, raw, state, args.fixture, pin)
                published(parent, state)
                if args.action == "hypothesis":
                    need(state["phase"] != "stopped" and not exhausted(c, state), "attempts exhausted: task is stopped")
                    need(state["hypothesis_changed"] is False, "hypothesis budget exhausted")
                    state["hypothesis_changed"] = True
                    atomic(parent, "state.json", state)
            label = state["phase"].upper()
            if state["phase"] == "verified" and args.fixture:
                label = "FIXTURE_VERIFIED"
            print(label + " " + head)
            return 0
    finally:
        os.close(root_fd)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Refused, OSError, ValueError, KeyError, TypeError, RecursionError, subprocess.SubprocessError) as error:
        print("FAIL: " + (str(error) if isinstance(error, Refused) else type(error).__name__), file=sys.stderr)
        sys.exit(1)
