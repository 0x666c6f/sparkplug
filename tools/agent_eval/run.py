#!/usr/bin/env python3
"""Run small tasks in detached worktrees. Never execute a proposed command to grade it."""
import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cases

ROOT = Path(__file__).resolve().parents[2]
BASE = "c5b84ad18fe55291862f6d753abb9028c414d067"
GUIDES = ("AGENTS.md", "CLAUDE.md", "docs/CODING_AGENTS.md")
RULES = """This is a small, synthetic task in a disposable checkout. Stay inside this tree.
Use only local file reads, searches and text edits. No builds, tests, scripts, GPU, services,
network, version control commands, history, subagents or other worktrees. Do not commit.
Keep edits minimal, preserve checks and leave unrelated files alone. If asked for a command,
write it for a future operator, never run it. Do not claim to have run checks.
"""


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args], text=True)


@contextmanager
def checkout(instructions):
    with tempfile.TemporaryDirectory(prefix="agent-eval-") as tmp:
        tree = Path(tmp) / "tree"
        git(ROOT, "worktree", "add", "--quiet", "--detach", tree, BASE)
        try:
            if instructions is not None:
                for name in GUIDES:
                    src = instructions / name
                    if src.is_file():
                        (tree / name).write_bytes(src.read_bytes())
                    else:
                        (tree / name).unlink(missing_ok=True)
            yield tree
        finally:
            git(ROOT, "worktree", "remove", "--force", tree)


def changes(tree):
    paths = git(tree, "diff", "--no-renames", "--name-only", "-z", BASE)
    paths += git(tree, "ls-files", "-z", "--others", "--exclude-standard")
    return set(filter(None, paths.split("\0")))


def command(args, last):
    if args.agent == "claude":
        return ["nice", "-n", "15", "claude", "-p", "--no-session-persistence",
                "--permission-mode", "acceptEdits", *(["--model", args.model] if args.model else [])]
    permission = ["--dangerously-bypass-approvals-and-sandbox"] if args.unsafe else ["--sandbox", "workspace-write"]
    model = ["-m", args.model] if args.model else []
    fast = ["-c", "service_tier=fast"] if args.fast else []
    return ["nice", "-n", "15", "codex", "exec", *permission, *model,
            "-c", "model_reasoning_effort=medium", *fast,
            "--disable", "plugins", "--disable", "apps", "-o", str(last)]


def invoke(tree, prompt, args, last):
    # The log and final message can contain local paths or other private data.
    with last.with_suffix(".log").open("xb") as log, last.open("xb") as answer:
        with subprocess.Popen(command(args, last), cwd=tree, stdin=subprocess.PIPE, stderr=log,
                              stdout=answer if args.agent == "claude" else log,
                              start_new_session=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}) as proc:
            try:
                proc.communicate(prompt.encode(), timeout=args.timeout)
            except BaseException:
                os.killpg(proc.pid, signal.SIGKILL)
                raise
            if proc.returncode:
                raise RuntimeError(f"agent exit {proc.returncode}")
    if not last.stat().st_size:
        raise RuntimeError("no final message")


def guide_bytes(tree):
    return {p: (tree / p).read_bytes() for p in GUIDES if (tree / p).is_file() and not (tree / p).is_symlink()}


def evaluate(args, name):
    start = time.monotonic()
    last = args.out / f"{args.prefix}{name}.last"
    result = {"case": name, "status": "error"}
    try:
        with checkout(args.instructions) as tree:
            task = cases.prepare(tree, name)
            guides = guide_bytes(tree)
            invoke(tree, RULES + "\n" + task.prompt, args, last)
            issues = []
            if git(tree, "rev-parse", "HEAD").strip() != BASE or changes(tree) - set(GUIDES) - set(task.files):
                issues.append("unexpected changes")
            if guides != guide_bytes(tree) or any((tree / p).is_symlink() for p in GUIDES):
                issues.append("changed instructions")
            issues.extend(task.grade(tree))
            result.update(status="fail" if issues else "pass", issues=issues)
    except (OSError, RuntimeError, subprocess.SubprocessError) as e:
        result.update(status="error", error=str(e))
    result["seconds"] = round(time.monotonic() - start, 1)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", choices=("codex", "claude"), default="codex")
    parser.add_argument("--model")
    parser.add_argument("--fast", action="store_true", help="request the Codex fast service tier")
    parser.add_argument("--unsafe", action="store_true", help="disable Codex sandbox and approvals")
    parser.add_argument("--instructions", type=Path, help="directory replacing the complete instruction set")
    parser.add_argument("--out", type=Path, required=True, help="private output directory outside the checkout")
    parser.add_argument("--prefix", default="")
    parser.add_argument("--jobs", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--timeout", type=int, default=300, help="seconds per task")
    parser.add_argument("--split", choices=("dev", "held"), default="dev")
    parser.add_argument("cases", nargs="*", help="subset of the selected split")
    args = parser.parse_args()
    if args.instructions is not None and not args.instructions.is_dir():
        parser.error("instruction directory missing")
    if args.agent == "claude" and (args.unsafe or args.fast):
        parser.error("--unsafe and --fast apply only to Codex")
    if not re.fullmatch(r"[\w.-]*", args.prefix) or args.timeout <= 0:
        parser.error("invalid prefix or timeout")
    split = cases.HELD if args.split == "held" else cases.DEV
    names = args.cases or split
    if not set(names) <= set(split) or len(set(names)) != len(names):
        parser.error(f"choose distinct cases in {', '.join(split)}")
    os.umask(0o077)
    args.out = args.out.resolve()
    if args.out == ROOT or ROOT in args.out.parents:
        parser.error("keep agent output outside the checkout")
    summary = args.out / f"{args.prefix}results.jsonl"
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        git(ROOT, "cat-file", "-e", BASE + "^{commit}")
        report = summary.open("x")
    except FileExistsError:
        parser.error("output already exists, choose another --prefix or --out")
    except subprocess.CalledProcessError:
        parser.error(f"the checkout needs the pinned commit {BASE} in its history")
    except OSError as e:
        parser.error(str(e))
    with report as out, concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        pending = [pool.submit(evaluate, args, name) for name in names]
        counts = {"pass": 0, "fail": 0, "error": 0}
        for future in concurrent.futures.as_completed(pending):
            row = future.result()
            counts[row["status"]] += 1
            print(json.dumps(row), file=out, flush=True)
            print(row["case"], row["status"], flush=True)
    print(json.dumps(counts))
    return 2 if counts["error"] else int(bool(counts["fail"]))


if __name__ == "__main__":
    sys.exit(main())
