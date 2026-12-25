#!/usr/bin/env python3
"""Run a check, save its combined output and return its exit status.

    python3 -IB tools/check_log.py cargo test -p sparkplug-cuda --test nc_loads
    python3 -IB tools/check_log.py tools/ci/ci.sh --no-model-files fmt clippy cuda

The command runs as given, without a shell. The private log stays in the temporary directory
even after success. Remove it when done. Only the display is abbreviated.
"""
import re
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

# Look for a diagnostic even if another stage has filled the end of the log since.
DIAGNOSTIC = re.compile(
    r"^error(?:\[\w+\])?:|\berror: |\bpanicked at |^(?:FAIL|ERROR): |^Traceback \(|"
    r"^OVER BUDGET |^Diff in |^== ci: FAILED:|^  FAILED: "
)
RESULT = re.compile(r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; (\d+) measured; (\d+) filtered out")
SKIPS = re.compile(r"^(?:OK|FAILED) \([^)]*\bskipped=(\d+)\b")
COLOR = re.compile(r"\x1b\[[0-9;]*m")


def summary(log):
    tail = deque(maxlen=5)
    diagnostic = []
    through = 0
    skips = 0
    counts = None
    for number, line in enumerate(log, 1):
        line = COLOR.sub("", line.decode(errors="replace").rstrip())
        if result := RESULT.match(line):
            counts = [a + int(b) for a, b in zip(counts or [0] * 5, result.groups())]
        if result := SKIPS.match(line):
            skips += int(result[1])
        if not through and DIAGNOSTIC.search(line):
            through = number + 9
        if len(line) > 300:
            line = line[:300] + " …"
        if number <= through:
            diagnostic.append((number, line))
        tail.append((number, line))

    if skips:
        print(f"unittest skips  {skips}")
    if counts:
        print("libtest totals  {} passed, {} failed, {} ignored, {} measured, {} filtered out".format(*counts))
    last = 0
    for number, line in [*diagnostic, *tail]:
        if number <= last:
            continue
        if number > last + 1:
            print(f"… {number - last - 1} lines omitted")
        print(f"{number}  {line}")
        last = number


def main(args):
    if not args or args[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if args else 2
    with tempfile.NamedTemporaryFile(prefix="sparkplug-", suffix=".log", delete=False) as log:
        print(f"Full log  {log.name}", flush=True)
        try:
            status = subprocess.run(args, stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError as e:
            Path(log.name).unlink()
            print(f"Cannot run {args[0]} ({e.strerror})", file=sys.stderr)
            return 127 if isinstance(e, FileNotFoundError) else 126
        log.seek(0)
        summary(log)
    if status < 0:
        print(f"Killed by signal {-status}")
        return 128 - status
    print(f"Exit status {status}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
