#!/bin/sh
# Bootstrap this script from the independently reviewed Git revision. See README.md.
set -eu
exec /usr/bin/python3 -IB - "$@" <<'PY'
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile

FILES = (
    "harness/verify.sh", "harness/runner.py", "harness/contract.py", "harness/reports.py",
    "harness/fixture.py", "tools/sprint/experiment_registry.py", "tools/ci/hygiene.py",
)
GIT = ["/usr/bin/git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null"]
GIT_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_NO_REPLACE_OBJECTS": "1", "GIT_OPTIONAL_LOCKS": "0"}


def git(*args):
    return subprocess.check_output([*GIT, *args], env=GIT_ENV, timeout=30, stderr=subprocess.DEVNULL)


def main():
    pin, *args = sys.argv[1:]
    root = Path.cwd()
    if not re.fullmatch(r"[0-9a-f]{40}", pin) or git("rev-parse", "--verify", pin + "^{commit}").strip().decode() != pin:
        raise ValueError("expected independently reviewed verifier commit")
    if git("rev-parse", "--show-toplevel").strip().decode() != str(root):
        raise ValueError("run from the repository root")
    git("check-ignore", "--no-index", ".agent-state/probe")
    if git("ls-files", "--", ".agent-state"):
        raise ValueError("state must be untracked")
    data = root / ".agent-state"
    data.mkdir(mode=0o700, exist_ok=True)
    info = data.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("expected private state directory")
    with tempfile.TemporaryDirectory(prefix="verifier-", dir=data) as tmp:
        snapshot = Path(tmp)
        for name in FILES:
            entry = git("ls-tree", pin, "--", name).split(b"\t", 1)
            if len(entry) != 2 or not entry[0].startswith((b"100644 blob ", b"100755 blob ")):
                raise ValueError("reviewed verifier input missing or unsupported")
            path = snapshot / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(git("cat-file", "blob", f"{pin}:{name}"))
        return subprocess.run([sys.executable, "-IB", str(snapshot / "harness/runner.py"), pin, *args]).returncode


try:
    sys.exit(main())
except (ValueError, OSError, subprocess.SubprocessError) as error:
    print(f"FAIL: reviewed verifier bootstrap unavailable ({type(error).__name__})", file=sys.stderr)
    sys.exit(1)
PY
