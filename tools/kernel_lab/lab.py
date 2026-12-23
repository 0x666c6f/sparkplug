"""What the Kernel Lab tools share: where the sources are, kernel names, tables, and the quiet flag."""
import os
import re
import sys
import time
from pathlib import Path

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
CUDA_CRATE = ROOT / "crates" / "sparkplug-cuda"
# Folders with nsys exports, for the tests that read real ones; without KLAB_EXPORTS those tests are skipped.
EXPORTS = [Path(p) for p in os.environ.get("KLAB_EXPORTS", "").split(os.pathsep) if p]
QUIET_FLAG = Path("/tmp/sparkplug-quiet")
QUIET_MINUTES = 30


def export(name):
    """The path of a recorded export, or None if no folder of EXPORTS has it."""
    return next((path for folder in EXPORTS if (path := folder / f"{name}.sqlite").is_file()), None)


def kernel_name(demangled):
    """`void <unnamed>::k_x<(int)0, (unsigned int)3>(<unnamed>::P)` → `k_x<0,3>`.

    cu++filt and an nsys export write the same demangled text, so one name serves both.
    """
    s = re.sub(r"<unnamed>::|\(anonymous namespace\)::", "", demangled.strip())
    s = re.sub(r"^void ", "", s)
    s = re.sub(r"\((?:unsigned )?(?:int|bool|long|short|char)\)", "", s)
    depth = 0
    for i, c in enumerate(s):
        if c == "<":
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == "(" and depth == 0:
            s = s[:i]
            break
    return re.sub(r",\s+", ",", s).strip()


def table(header, rows, left=1):
    """Text columns: the first `left` flush left, the others flush right. A row with more or fewer cells than the header
    is a ValueError: the last ones would be missing without a word."""
    cells = [[str(c) for c in row] for row in [header, *rows]]
    widths = [max(map(len, column)) for column in zip(*cells, strict=True)]
    lines = []
    for row in cells:
        lines.append("  ".join(c.ljust(w) if i < left else c.rjust(w) for i, (c, w) in enumerate(zip(row, widths))).rstrip())
    lines.insert(1, "  ".join("-" * w for w in widths))
    return "\n".join(lines)


def quiet_flag_set(path=QUIET_FLAG, minutes=QUIET_MINUTES, now=None):
    """`find <path> -mmin -<minutes>` prints something: a GPU timing run asks for a quiet machine."""
    now = time.time() if now is None else now
    path = Path(path)
    try:
        entries = [path, *path.rglob("*")] if path.is_dir() else [path]
    except OSError:
        entries = [path]
    for p in entries:
        try:
            if now - p.stat().st_mtime < minutes * 60:
                return True
        except OSError:
            continue  # not there, or gone since it was listed
    return False


def wait_until_quiet_flag_clears(path=QUIET_FLAG, minutes=QUIET_MINUTES, poll=20, sleep=time.sleep, log=sys.stderr):
    """Holds heavy CPU work back while the GPU lane is timing."""
    said = False
    while quiet_flag_set(path, minutes):
        if not said:
            print(f"waiting: {path} is younger than {minutes} minutes (a GPU timing run)", file=log, flush=True)
            said = True
        sleep(poll)
