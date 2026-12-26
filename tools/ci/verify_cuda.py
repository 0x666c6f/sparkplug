"""Run an exact DSA test on CUDA or replay a reviewed device comparison in hosttest."""
import argparse
import errno
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

ROOT = Path.cwd().resolve()
HOST = "crates/sparkplug-cuda/prototypes/hosttest"
LOCK = Path("/tmp/sp-gpu.lock")
SCAN = "the_scores_of_the_scan_are_the_references_sums"
ID = "dsa::" + SCAN
DSA = "sparkplug-cuda/tests/dsa.rs::"
SIZE = 3 * sum(range(1, 9)) * 3 * 700 * 4


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity():
    def git(*args):
        return subprocess.check_output(
            ["git", "--no-optional-locks", "--no-replace-objects", "-c", "core.fsmonitor=false",
             "-c", "core.filemode=true", *args], cwd=ROOT, timeout=20,
            env=dict(PATH=os.defpath, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1"))

    sha, version = git("rev-parse", "HEAD", "HEAD:" + HOST).decode().splitlines()
    # Match the SIM-DIFF-CI clean checkout gate. Generated inputs and hidden
    # index entries invalidate a proof even if ordinary Git status is empty.
    if (Path(git("rev-parse", "--show-toplevel").decode().rstrip("\n")) != ROOT
            or git("status", "--porcelain", "--ignored", "--untracked-files=all")
            or any(not row.startswith(b"H ") for row in git("ls-files", "-v", "-z").split(b"\0") if row)):
        return sha, version, True
    for row in git("ls-tree", "-rz", sha).rstrip(b"\0").split(b"\0"):
        meta, name = row.split(b"\t", 1)
        mode, kind, oid = meta.split()
        path = ROOT / os.fsdecode(name)
        if (kind != b"blob" or mode not in (b"100644", b"100755") or path.resolve() != path
                or not path.is_file() or bool(path.stat().st_mode & stat.S_IXUSR) != (mode == b"100755")):
            return sha, version, True
        data = path.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode() != oid:
            return sha, version, True
    return sha, version, False


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def check_lock(fd, path):
    if not os.path.samestat(os.fstat(fd), os.stat(path, follow_symlinks=False)):
        raise OSError("lock replaced")


def acquire(path):
    # Only contention on flock means busy. Never create or replace a missing lock.
    fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("not a regular lock")
        busy = False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK):
                raise
            busy = True
        # Contention on a detached inode says nothing about the current lock.
        check_lock(fd, path)
        if not busy:
            return fd
    except BaseException:
        os.close(fd)
        raise
    os.close(fd)
    return None


def run_case(name, fd):
    gpu = fd is not None
    target = (["--release", "-p", "sparkplug-cuda", "--features", "cuda", "--test", "dsa"] if gpu
              else ["--manifest-path", HOST + "/Cargo.toml", "--lib"])
    command = ["cargo", "test", "--offline", "--locked", *target, "--", "--exact", name,
               "--test-threads=1", "--color=never", "--show-output"]
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "scores.bin"
        env = os.environ.copy()
        env.setdefault("CARGO_TARGET_DIR", str(Path(tmp) / "target"))
        env.pop("SPARKPLUG_CUDA_SIM_ROOT", None)
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        env["SPARKPLUG_K11_TRACE"] = str(trace)
        # Keep the lease in the child if the parent is interrupted during a CUDA test.
        if gpu:
            check_lock(fd, LOCK)
        proc = subprocess.run(command, cwd=ROOT, stdout=subprocess.PIPE, env=env, pass_fds=(fd,) if gpu else ())
        if gpu:
            check_lock(fd, LOCK)
        if proc.returncode:
            raise ValueError(f"cargo exit {proc.returncode}")
        text = proc.stdout.decode()
        if (re.search(r"\bskipped\b|\bnothing to check\b", text, re.I)
                or re.findall(r"^test (\S+) \.\.\. (.*)$", text, re.M) != [(name, "ok")]
                or text.count("test result:") != 1
                or not re.search(r"^test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; \d+ filtered out;", text, re.M)):
            raise ValueError("missing or ambiguous exact test result")
        if name == SCAN:
            data = trace.read_bytes()
            if len(data) != SIZE:
                raise ValueError("incomplete score trace")
            return digest(data)
        return None


# Pin per-test proof bytes in the independently reviewed runner, outside the tested
# checkout. There is no reviewed device golden yet. The input cannot grant itself approval.
REVIEWED = frozenset()


def mapping(path, source, result):
    if path is None:
        return "missing capabilities"
    raw = path.read_bytes()
    result["capabilities_sha256"] = digest(raw)
    caps = json.loads(raw.decode(), object_pairs_hook=unique)
    if (not isinstance(caps, dict) or set(caps) != {"schema", "source_sha", "simulator_version", "tests"}
            or type(caps["schema"]) is not int or caps["schema"] != 1 or not isinstance(caps["tests"], list)):
        return "invalid schema"
    sha, version, dirty = source
    if (caps["source_sha"], caps["simulator_version"]) != (sha, version):
        return "stale source or simulator"
    rows = {}
    for row in caps["tests"]:
        if (not isinstance(row, dict) or set(row) != {"test_id", "coverage", "ledger_sha256", "bytes",
                                                     "device_sha256", "reference_sha256"}
                or not isinstance(row["test_id"], str) or row["test_id"] in rows):
            return "invalid or duplicate test"
        rows[row["test_id"]] = row
    test = result["test_id"]
    if test not in rows:
        return "missing ID"
    row = rows[test]
    suite, name = test.split("::")
    raw = (path.parent / "proofs" / suite / (name + ".json")).read_bytes()
    pin = digest(raw)
    if row["ledger_sha256"] != pin:
        return "proof hash mismatch"
    result["ledger_sha256"] = pin
    proof = json.loads(raw.decode(), object_pairs_hook=unique)
    if (not isinstance(proof, dict) or proof.get("source_sha") != sha or proof.get("simulator_version") != version
            or any(k not in proof or proof[k] != v for k, v in row.items() if k != "ledger_sha256")):
        return "proof binding mismatch"
    if row["coverage"] != "exact":
        return "partial" if row["coverage"] == "partial" else "unsupported"
    if test != ID:
        return "hardware only"
    golden = row["device_sha256"]
    if (type(row["bytes"]) is not int or row["bytes"] != SIZE or not isinstance(golden, str)
            or not re.fullmatch("[0-9a-f]{64}", golden) or row["reference_sha256"] != golden
            or proof.get("status") != "PASS" or proof.get("backend") != "simulator"):
        return "incomplete device or reference proof"
    result.update(device_sha256=golden, reference_sha256=golden)
    if pin not in REVIEWED:
        return "unreviewed proof"
    if dirty:
        return "dirty source"
    return None


def verify(test, mode, path, source):
    sha, version, dirty = source
    result = dict(test_id=test, source_sha=sha, simulator_version=version, backend="none", bitwise_parity=False,
                  outcome="DEFERRED_GPU", reason="unsupported ID")
    if not re.fullmatch(r"(dsa|linear)::[a-z0-9_]+", test):
        return result
    target, name = test.split("::")
    suite = ROOT / "crates/sparkplug-cuda/tests" / (target + ".rs")
    if name not in re.findall(r"^#\[test\]\nfn (\w+)\(", suite.read_text(), re.M):
        return result
    fd = None
    try:
        if target != "dsa" and mode != "simulator":
            return result
        if mode != "simulator":
            if dirty:
                return dict(result, reason="dirty source")
            fd = acquire(LOCK)
            if fd is None and mode == "gpu":
                return dict(result, reason="GPU busy")
        if fd is None:
            result["route"] = "GPU busy" if mode == "auto" else "explicit simulator"
            try:
                reason = mapping(path, source, result)
            except (OSError, ValueError, RecursionError):
                reason = "invalid or missing proof"
            if reason:
                return dict(result, reason=reason)
        if dirty or identity() != source:
            return dict(result, reason="dirty or changed source")
        result["backend"] = "gpu" if fd is not None else "simulator"
        actual = run_case(name, fd)
        if actual is not None:
            result["trace_sha256"] = actual
        if fd is None and actual != result["device_sha256"]:
            raise ValueError("score trace mismatch")
        if fd is not None:
            check_lock(fd, LOCK)
            os.close(fd)
            fd = None
        if identity() != source:
            raise ValueError("source changed during run")
        if result["backend"] == "gpu":
            return dict(result, outcome="PASS", reason="GPU test passed without a bitwise parity claim")
        return dict(result, outcome="PASS", bitwise_parity=True, reason="trace matched reviewed device and reference")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(result, outcome="FAIL", reason=str(exc))
    finally:
        if fd is not None:
            os.close(fd)


def dispatch(ids, mode, path):
    ids = ["dsa::" + t[len(DSA):] if t.startswith(DSA) else t for t in ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected a nonempty selection of unique test IDs")
    if mode not in ("auto", "gpu", "simulator"):
        raise ValueError("invalid backend")
    source = identity()
    results = [verify(test, mode, path, source) for test in ids]
    queue = [r for r in results if r["outcome"] == "DEFERRED_GPU"]
    failed = any(r["outcome"] == "FAIL" for r in results)
    return dict(results=results, queue=queue, covered=sum(r["bitwise_parity"] for r in results),
                gpu_passed=sum(r["backend"] == "gpu" and r["outcome"] == "PASS" for r in results),
                total=len(results), outcome="FAIL" if failed else "DEFERRED_GPU" if queue else "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "gpu", "simulator"), default="auto")
    parser.add_argument("--capabilities", type=Path)
    parser.add_argument("tests", nargs="+")
    args = parser.parse_args()
    try:
        report = dispatch(args.tests, args.backend, args.capabilities)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return {"PASS": 0, "FAIL": 1, "DEFERRED_GPU": 75}[report["outcome"]]


if __name__ == "__main__":
    raise SystemExit(main())
