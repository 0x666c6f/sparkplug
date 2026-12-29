"""Offline pre-push check. Accept only the immutable object named by the caller."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import time

TEST = "tools/test_cuda_inventory.py"
# Reviewed on Sparkplug 442bc26e. Only the data pin may vary without review.
RULES = "10cffeee9c1b45a3cedf321649e8bead3c68c7448cc49e907cd34d72fc416a9b"
PIN = re.compile(rb'(?m)^BASELINE_SHA256 = "([0-9a-f]{64})"$')
ENV = dict(PATH=os.defpath, LANG="C.UTF-8", CUDA_VISIBLE_DEVICES="",
           GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
           GIT_ALLOW_PROTOCOL="", GIT_NO_REPLACE_OBJECTS="1", GIT_TERMINAL_PROMPT="0")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def git(repo, *args):
    r = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", *args],
                       cwd=repo, env=ENV, capture_output=True, timeout=60)
    require(r.returncode == 0, "git " + args[0] + " failed: " +
            r.stderr.decode(errors="replace").strip()[:300])
    return r.stdout


def verify(root, tree, entries):
    require(git(root, "write-tree").decode().strip() == tree, "temporary index changed")
    for mode, oid, path in entries:
        item = root / path
        bits = item.lstat().st_mode
        require(stat.S_ISREG(bits) and bool(bits & 0o111) == (mode == b"100755"),
                "file type or mode changed: " + path)
        raw = item.read_bytes()
        blob = b"blob %d\0" % len(raw) + raw
        require(hashlib.sha1(blob).hexdigest().encode() == oid, "blob mismatch: " + path)


def materialize(repo, tree, root):
    objects = git(repo, "rev-parse", "--path-format=absolute", "--git-path", "objects").rstrip(b"\n")
    require(b"\n" not in objects, "invalid object path")
    git(root, "init", "-q", "--template=")
    (root / ".git/objects/info/alternates").write_bytes(objects + b"\n")
    entries = []
    for line in git(root, "ls-tree", "-rz", tree).split(b"\0")[:-1]:
        fields, raw = line.split(b"\t", 1)
        mode, kind, oid = fields.split()
        require(kind == b"blob" and mode in (b"100644", b"100755"),
                "unsupported entry: " + os.fsdecode(raw))
        entries.append((mode, oid, os.fsdecode(raw)))
    git(root, "read-tree", tree)
    git(root, "checkout-index", "--all")
    verify(root, tree, entries)
    return entries


def run_tests(root):
    return subprocess.run([sys.executable, "-IB", TEST, "-v"], cwd=root, env=ENV,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=180)


def check_result(run, expected, report):
    log = run.stdout
    counts = re.findall(r"^Ran (\d+) tests? in ", log, re.M)
    passed = re.findall(r"^(test_\w+) \(__main__\.Inventory\.\1\) \.\.\. ok$", log, re.M)
    report.update(test_exit=run.returncode, passed=len(passed), counts=counts)
    require(counts != ["0"], "empty inventory suite: zero tests ran")
    require(len(counts) == 1, "missing or ambiguous unittest summary")
    if "Review inventory before changing the pinned digest" in log:
        raise ValueError("wrong digest: BASELINE_SHA256 differs from cuda_inventory.json")
    if "CUDA inventory changed." in log:
        detail = log.rsplit("preserve retired IDs for review. ", 1)[-1].splitlines()[0]
        raise ValueError("stale CUDA inventory: " + detail[:500])
    require(run.returncode == 0 and log.rstrip().endswith("\nOK"),
            "inventory test failed or missing clean OK: " + log[-400:])
    require(int(counts[0]) == len(expected) and sorted(passed) == sorted(expected),
            "incomplete inventory suite: missing, skipped or duplicate tests")


def check(repo, candidate, report):
    require(re.fullmatch("[0-9a-f]{40}", candidate), "expected a full commit or tree ID")
    kind = git(repo, "cat-file", "-t", candidate).strip()
    require(kind in (b"tree", b"commit"), "expected a commit or tree")
    tree = git(repo, "rev-parse", "--verify", candidate + "^{tree}").decode().strip()
    report.update(tree=tree, kind=kind.decode())
    with tempfile.TemporaryDirectory(prefix="inventory-") as tmp:
        root = Path(tmp)
        entries = materialize(repo, tree, root)
        report.update(files=len(entries))
        raw = (root / TEST).read_bytes()
        require(raw.strip(), "empty inventory test file")
        rules, n = PIN.subn(b'BASELINE_SHA256 = ""', raw)
        require(n == 1, "missing or malformed BASELINE_SHA256 digest")
        require(hashlib.sha256(rules).hexdigest() == RULES,
                "inventory test logic changed: independent review required")
        expected = re.findall(r"^    def (test_\w+)\(self\):", raw.decode(), re.M)
        require(len(expected) == 14 and "test_inventory" in expected, "wrong test roster")
        run = run_tests(root)
        verify(root, tree, entries)
        report.update(verified_after=True)
        check_result(run, expected, report)


def permits(exit_code, report, proposed):
    """Match the actual destination object to this invocation's successful check."""
    return (exit_code == 0 and report.get("verdict") == "PASS"
            and report.get("verified_after") is True
            and report.get("candidate") == proposed and report.get("passed") == 14)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("candidate", help="full Git commit or tree ID, never a moving ref")
    args = parser.parse_args()
    start = time.monotonic()
    report = dict(candidate=args.candidate, verdict="BLOCK")
    try:
        check(args.repo, args.candidate, report)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report["reason"] = str(exc)
    else:
        report["verdict"] = "PASS"
    report["seconds"] = round(time.monotonic() - start, 3)
    print(json.dumps(report, sort_keys=True))
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
