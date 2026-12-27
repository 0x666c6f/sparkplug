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
import sys
import tempfile

ROOT = Path.cwd().resolve()
HOST = "crates/sparkplug-cuda/prototypes/hosttest"
PUBLISHED = HOST + "_standalone"
LOCK = Path("/tmp/sp-gpu.lock")
SCAN = "the_scores_of_the_scan_are_the_references_sums"
ID = "dsa::" + SCAN
DSA = "sparkplug-cuda/tests/dsa.rs::"
SIZE = 3 * sum(range(1, 9)) * 3 * 700 * 4
STEP = "dsa::a_steps_selection_is_the_references_whatever_the_scores"
W2 = "columns::w2_is_stored_as_the_definition_has_it"
CANDIDATE_IDS = frozenset((STEP, W2))
CANDIDATE = Path(__file__).absolute().with_name("cuda_route_binding.json")
CANDIDATE_PIN = "d8edc7a1b208b0c2a3f77e6b13252ca0678fd0948d96e3a74d03db5ea654e20d"
CPU_MANIFEST = {"bytes": 59483, "sha256": "a737bedcfcd5dd25332277341d578f8e8a317754c27f6d3903c45b81a53fccea"}
PRIVATE_ROUTES = {STEP: ("k11", "SPK_K11_EVIDENCE"), W2: ("columns", "SPK_COLUMNS_EVIDENCE")}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "--no-replace-objects", "-c", "core.fsmonitor=false",
         "-c", "core.filemode=true", *args], cwd=ROOT, timeout=20,
        env=dict(PATH=os.defpath, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1"))


def identity():
    sha, version = git("rev-parse", "HEAD", "HEAD:" + HOST).decode().splitlines()
    # Match the SIM-DIFF-CI clean checkout gate. Generated inputs and hidden
    # index entries invalidate a proof even if ordinary Git status is empty.
    if (Path(git("rev-parse", "--show-toplevel").decode().rstrip("\n")) != ROOT
            or git("status", "--porcelain", "--ignored", "--untracked-files=all")
            or any(not row.startswith(b"H ") for row in git("ls-files", "-v", "-z").split(b"\0") if row)):
        return sha, version, True
    return sha, version, not matches_worktree(git("ls-tree", "-rz", sha))


def published_identity():
    """The same source under the published emulator. build.rs of PUBLISHED pins that emulator's content, so
    its tree names it. A proof for one emulator never has the version of the other."""
    sha, version, dirty = identity()
    return sha, f"published:{git('rev-parse', 'HEAD:' + PUBLISHED).decode().strip()}:{version}", dirty


def matches_worktree(tree_rows):
    for row in tree_rows.split(b"\0")[:-1]:
        meta, name = row.split(b"\t", 1)
        mode, kind, oid = meta.split()
        path = ROOT / os.fsdecode(name)
        if (kind != b"blob" or mode not in (b"100644", b"100755") or path.resolve() != path
                or not path.is_file() or bool(path.stat().st_mode & stat.S_IXUSR) != (mode == b"100755")):
            return False
        data = path.read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest().encode() != oid:
            return False
    return True


def private_identity(expected, manifest):
    """Reconcile the actual base, staged tree and every runtime source file."""
    head, tree = git("rev-parse", "HEAD", "HEAD^{tree}").decode().splitlines()
    base = (head, tree)
    if base != (manifest["base_head"], manifest["base_tree"]):
        return None
    if not re.fullmatch(r"[a-f0-9]{40}", expected) or git("cat-file", "-t", expected) != b"tree\n":
        raise ValueError("invalid candidate tree")
    rows = git("ls-tree", "-rz", expected)
    stage = []
    for row in rows.split(b"\0")[:-1]:
        meta, name = row.split(b"\t", 1)
        mode, _, oid = meta.split()
        stage.append(mode + b" " + oid + b" 0\t" + name + b"\0")
    if (Path(git("rev-parse", "--show-toplevel").decode().rstrip("\n")) != ROOT
            or git("ls-files", "--stage", "-z") != b"".join(sorted(stage, key=lambda row: row.split(b"\t", 1)[1]))
            or git("ls-files", "--others", "-z")
            or any(not row.startswith(b"H ") for row in git("ls-files", "-v", "-z").split(b"\0") if row)
            or not matches_worktree(rows)):
        raise ValueError("changed candidate checkout")
    return base


def unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def check_bound_file(path, pin, *, document=False, allow_shared_inode=False):
    """Verify one pinned regular file without following a link or reading past its size."""
    if path.resolve(strict=True) != path:
        raise ValueError(f"linked evidence: {path.name}")
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or (before.st_nlink != 1 and not allow_shared_inode)
                or before.st_size != pin["bytes"] or (document and before.st_size > 65_536)):
            raise ValueError(f"wrong evidence type or size: {path.name}")
        if document:
            data = stream.read(before.st_size + 1)
            sha = digest(data)
        else:
            hasher = hashlib.sha256()
            remaining = before.st_size + 1
            while remaining and (chunk := stream.read(min(remaining, 1_048_576))):
                hasher.update(chunk)
                remaining -= len(chunk)
            sha = hasher.hexdigest()
        after = path.lstat()
        if (sha != pin["sha256"] or not os.path.samestat(before, after)
                or (before.st_size, before.st_mtime_ns, before.st_ctime_ns, before.st_nlink)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns, after.st_nlink)):
            raise ValueError(f"changed evidence: {path.name}")
    return json.loads(data, object_pairs_hook=unique) if document else None


def candidate_manifest():
    return check_bound_file(CANDIDATE, {"bytes": CANDIDATE.lstat().st_size, "sha256": CANDIDATE_PIN},
                            document=True)


def check_streams(root, streams):
    directories = {str(parent) for name in streams for parent in Path(name).parents if parent != Path(".")}
    entries = {str(path.relative_to(root)) for path in root.rglob("*")}
    if entries != streams.keys() | directories:
        raise ValueError("wrong stream inventory")
    for name, pin in streams.items():
        check_bound_file(root / name, pin)


def review_candidate(test, base, packet, cpu_package, trace=None):
    """Check proposed binding evidence without starting a backend or granting approval."""
    if test not in CANDIDATE_IDS:
        return "unsupported ID"
    manifest = candidate_manifest()
    if base != (manifest["base_head"], manifest["base_tree"]):
        return "stale source"
    if packet is None or cpu_package is None:
        return "missing candidate evidence"
    row = manifest["cases"][test]
    proof = check_bound_file(packet / "proof.json", row["proof"], document=True)
    review = check_bound_file(packet / "01R.json", row["review"], document=True)
    if (proof["test_id"] != test or proof["source"] != manifest["historical_head"]
            or proof["private_tree"] != manifest["historical_overlay_tree"]
            or proof["hosttest"] != manifest["hosttest_tree"]
            or proof["selector"] != row["selector"] or proof["scope"] != row["scope"]
            or proof["binary"] != manifest["cpu_package"]["elf"]["sha256"]
            or proof["capture_sha256"] != manifest["device_capture"]["actual_r2_capture_receipt"]["sha256"]
            or review["test_id"] != test or review["proof_sha256"] != row["proof"]["sha256"]
            or review["decision"] != "PASS" or review["use"] != "single-private-route"
            or proof["streams"] != row["streams"]):
        raise ValueError("historical proof or review binding mismatch")
    if cpu_package.keys() != manifest["cpu_package"].keys():
        raise ValueError("incomplete CPU execution package")
    for role, pin in manifest["cpu_package"].items():
        check_bound_file(cpu_package[role], pin)
    raw = packet / "raw"
    check_streams(raw, row["streams"])
    if trace is not None:
        for name, pin in row["streams"].items():
            if test == STEP and name == "ids.i32le":
                name = "host.i32le"
            check_bound_file(trace / name, pin)
    return None


def check_private_lock(holder, path):
    held = os.fstat(holder)
    if (path.resolve(strict=True) != path or not stat.S_ISREG(held.st_mode)
            or held.st_nlink != 1 or held.st_uid != os.getuid() or held.st_mode & 0o077):
        raise ValueError("invalid private lock")
    check_lock(holder, path)
    if LOCK.exists() and os.path.samestat(held, LOCK.stat()):
        raise ValueError("host lock cannot be used for a private route")
    # Linux reports FLOCK ownership per open file description, including an
    # inherited descriptor. A separate open of an occupied inode has no entry.
    # Never attempt to take or convert the caller's lock.
    info = Path(f"/proc/self/fdinfo/{holder}").read_text()
    matches = re.findall(r"^lock:\s+\d+:\s+FLOCK\s+ADVISORY\s+WRITE\s+-?\d+\s+"
                         r"([a-f0-9]+):([a-f0-9]+):(\d+)\s+0\s+EOF\s*$", info, re.M)
    inode = (os.major(held.st_dev), os.minor(held.st_dev), held.st_ino)
    if not any((int(major, 16), int(minor, 16), int(number)) == inode
               for major, minor, number in matches):
        raise ValueError("private descriptor does not hold the exclusive lock")
    check_lock(holder, path)


def check_runtime(cpu, manifest):
    closure = check_bound_file(cpu["elf_closure"], manifest["cpu_package"]["elf_closure"], document=True)
    files = closure["files"]
    library = Path("/usr/lib/aarch64-linux-gnu")
    binary, = [pin for name, pin in files.items() if not Path(name).is_relative_to(library)]
    if binary["sha256"] != manifest["cpu_package"]["elf"]["sha256"]:
        raise ValueError("wrong runtime ELF")
    libraries = {Path(name) for name in files if Path(name).is_relative_to(library)}
    for name in libraries:
        check_bound_file(name, {"bytes": name.stat().st_size, "sha256": files[str(name)]["sha256"]},
                         allow_shared_inode=True)
    interpreter = Path(closure["interpreter"]).resolve(strict=True)
    needed = {name for pin in files.values() for name in pin["needed"]}
    if (interpreter not in libraries
            or {library.joinpath(name).resolve(strict=True) for name in needed} != libraries):
        raise ValueError("runtime loader or library binding changed")


def run_private(test, row, work, holder, binary, binary_pin):
    _, key = PRIVATE_ROUTES[test]
    run = work / "run"
    run.mkdir(mode=0o700)
    out = run / "streams"
    selector = row["selector"]
    command = [str(binary), "--exact", selector, "--test-threads=1", "--nocapture"]
    env = {"PATH": os.defpath, "LANG": "C.UTF-8", "HOME": str(run), "TMPDIR": str(run),
           "CUDA_VISIBLE_DEVICES": "", key: str(out)}
    fd = os.open(binary, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_uid != os.getuid()
                or not st.st_mode & stat.S_IXUSR or st.st_mode & 0o222 or st.st_size != binary_pin["bytes"]
                or hashlib.file_digest(stream, "sha256").hexdigest() != binary_pin["sha256"]):
            raise ValueError("changed or writable private ELF")
        check_private_lock(holder, work / "private.lock")
        # Retain the private lease in the child if the runner is interrupted.
        child = subprocess.run(command, executable=f"/proc/self/fd/{fd}", pass_fds=(fd, holder), cwd=run,
                               env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=180)
    expected = (r"\nrunning 1 test\ntest " + re.escape(selector) + r" \.\.\. ok\n\n"
                r"test result: ok\. 1 passed; 0 failed; 0 ignored; 0 measured; "
                r"5 filtered out; finished in [0-9]+\.[0-9]+s\n\n?")
    if child.returncode or child.stderr or not re.fullmatch(expected, child.stdout.decode()):
        raise ValueError("wrong or failed private test")
    return out


def verify_private(test, expected, work, holder):
    result = dict(test_id=test, outcome="DEFERRED_GPU", backend="none", bitwise_parity=False,
                  private_verified=False, reason="unmapped private ID")
    if test not in CANDIDATE_IDS:
        return result
    try:
        manifest = candidate_manifest()
        base = private_identity(expected, manifest)
        if base is None:
            return dict(result, reason="stale source")
        work = work.absolute()
        st = work.lstat()
        if (work.resolve(strict=True) != work or work.is_relative_to(ROOT) or not stat.S_ISDIR(st.st_mode)
                or st.st_uid != os.getuid() or st.st_mode & 0o077):
            raise ValueError("private route requires an owner-only directory outside the checkout")
        packet = work / "packet"
        cpu = {role: work / "cpu" / role for role in manifest["cpu_package"]}
        reason = review_candidate(test, base, packet, cpu)
        if reason:
            return dict(result, reason=reason)
        index = check_bound_file(work / "cpu" / "manifest.json", CPU_MANIFEST, document=True)
        lane, _ = PRIVATE_ROUTES[test]
        prefix = f"native/{lane}/"
        trace = {name[len(prefix):]: pin for name, pin in index.items() if name.startswith(prefix)}
        if not trace:
            raise ValueError("missing private trace roster")
        lock = work / "private.lock"
        check_runtime(cpu, manifest)
        check_private_lock(holder, lock)
        if private_identity(expected, manifest) != base:
            raise ValueError("source changed before launch")
        out = run_private(test, manifest["cases"][test], work, holder, cpu["elf"], manifest["cpu_package"]["elf"])
        check_private_lock(holder, lock)
        check_streams(out, trace)
        if review_candidate(test, base, packet, cpu, out) is not None:
            raise ValueError("private evidence changed during run")
        check_runtime(cpu, manifest)
        if private_identity(expected, manifest) != base:
            raise ValueError("source changed during run")
        check_private_lock(holder, lock)
        return dict(result, outcome="PASS", backend="private-cpu", private_verified=True,
                    source_sha=base[0], candidate_tree=expected, streams=trace,
                    reason="private CPU trace matched the reviewed streams")
    except (OSError, ValueError, RecursionError, subprocess.SubprocessError) as exc:
        return dict(result, outcome="FAIL", reason=str(exc))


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


def run_case(name, fd, emulator=None):
    gpu = fd is not None
    target = (["--release", "-p", "sparkplug-cuda", "--features", "cuda", "--test", "dsa"] if gpu
              else ["--manifest-path", (HOST if emulator is None else PUBLISHED) + "/Cargo.toml", "--lib"])
    command = ["cargo", "test", "--offline", "--locked", *target, "--", "--exact", name,
               "--test-threads=1", "--color=never", "--show-output"]
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "scores.bin"
        env = os.environ.copy()
        env.setdefault("CARGO_TARGET_DIR", str(Path(tmp) / "target"))
        env.pop("SPARKPLUG_CUDA_SIM_ROOT", None)
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
            if emulator is not None:
                env["SPARKPLUG_CUDA_SIM_ROOT"] = str(emulator)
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


def verify(test, mode, path, source, emulator=None):
    current = identity if emulator is None else published_identity
    sha, version, dirty = source
    result = dict(test_id=test, source_sha=sha, simulator_version=version, backend="none", bitwise_parity=False,
                  outcome="DEFERRED_GPU", reason="unsupported ID")
    # The reviewed fixture uses a private hosttest overlay. It cannot grant an in-tree run.
    if test == W2:
        return dict(result, reason="candidate route awaiting independent release")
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
            if test == STEP:
                return dict(result, reason="candidate route awaiting independent release")
            try:
                reason = mapping(path, source, result)
            except (OSError, ValueError, RecursionError):
                reason = "invalid or missing proof"
            if reason:
                return dict(result, reason=reason)
        if dirty or current() != source:
            return dict(result, reason="dirty or changed source")
        result["backend"] = "gpu" if fd is not None else "simulator"
        actual = run_case(name, fd, emulator)
        if actual is not None:
            result["trace_sha256"] = actual
        if fd is None and actual != result["device_sha256"]:
            raise ValueError("score trace mismatch")
        if fd is not None:
            check_lock(fd, LOCK)
            os.close(fd)
            fd = None
        if current() != source:
            raise ValueError("source changed during run")
        if result["backend"] == "gpu":
            return dict(result, outcome="PASS", reason="GPU test passed without a bitwise parity claim")
        return dict(result, outcome="PASS", bitwise_parity=True, reason="trace matched reviewed device and reference")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return dict(result, outcome="FAIL", reason=str(exc))
    finally:
        if fd is not None:
            os.close(fd)


def dispatch(ids, mode, path, private=None, emulator=None):
    ids = ["dsa::" + t[len(DSA):] if t.startswith(DSA) else t for t in ids]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("expected a nonempty selection of unique test IDs")
    if mode not in ("auto", "gpu", "simulator"):
        raise ValueError("invalid backend")
    if emulator is not None:
        if mode == "gpu" or private is not None:
            raise ValueError("a published emulator requires auto or simulator mode without a private rehearsal")
        if not emulator.is_absolute() or not emulator.is_dir():
            raise ValueError("a published emulator requires the absolute path of a checkout")
    if private is not None:
        if len(ids) != 1 or mode != "simulator" or path is not None:
            raise ValueError("private rehearsal requires one ID and explicit simulator mode")
        results = [verify_private(ids[0], *private)]
    else:
        source = identity() if emulator is None else published_identity()
        results = [verify(test, mode, path, source, emulator) for test in ids]
    queue = [r for r in results if r["outcome"] == "DEFERRED_GPU"]
    failed = any(r["outcome"] == "FAIL" for r in results)
    return dict(results=results, queue=queue, covered=sum(r["bitwise_parity"] for r in results),
                gpu_passed=sum(r["backend"] == "gpu" and r["outcome"] == "PASS" for r in results),
                total=len(results), outcome="FAIL" if failed else "DEFERRED_GPU" if queue else "PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("auto", "gpu", "simulator"), default="auto")
    parser.add_argument("--capabilities", type=Path)
    parser.add_argument("--published-emulator", type=Path, metavar="CHECKOUT",
                        help="simulate under this checkout of sparkplug-cuda-emulator, not the emulator in this tree")
    parser.add_argument("--private-rehearsal", nargs=3, metavar=("TREE", "DIRECTORY", "LOCK_FD"),
                        help="run one separately released CPU fixture under the operator's occupied private lock")
    parser.add_argument("tests", nargs="+")
    args = parser.parse_args()
    try:
        private = None
        if args.private_rehearsal is not None:
            if not (sys.flags.isolated and sys.flags.no_site and sys.dont_write_bytecode):
                raise ValueError("private rehearsal requires python3 -ISB")
            tree, work, holder = args.private_rehearsal
            private = tree, Path(work), int(holder)
        report = dispatch(args.tests, args.backend, args.capabilities, private, args.published_emulator)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return {"PASS": 0, "FAIL": 1, "DEFERRED_GPU": 75}[report["outcome"]]


if __name__ == "__main__":
    raise SystemExit(main())
