"""Strict JSON (a YAML 1.2 subset) contract and private state-file primitives."""

import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys

sys.path.insert(0, str(Path(__file__).absolute().parents[1] / "tools/sprint"))
from experiment_registry import Refused, canonical, once, sha256

CLASSES = ("hygiene", "build", "test", "accuracy", "perf")
SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
SHA = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")
PATH = re.compile(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*")
PROTECTED = ("harness", "tools", "tests", ".github", ".cargo", "crates/sparkplug-cli/src/bench", "crates/sparkplug-cli/src/cli/bench.rs")
FIXTURES = ("success", "hygiene", "build", "test", "metric", "contradictory", "timeout")
LIMIT = 1 << 20


def need(ok, message):
    if not ok:
        raise Refused(message)


def object_fields(value, keys, label):
    need(type(value) is dict and value.keys() == set(keys.split()), f"invalid {label} fields")
    return value


def json_data(data):
    def nonfinite(_value):
        raise Refused("nonfinite JSON value")

    return json.loads(data.decode("utf-8"), object_pairs_hook=once, parse_constant=nonfinite)


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def positive(value):
    return type(value) in (int, float) and 0 < value <= 1e15 and math.isfinite(value)


def matches(regex, value):
    return type(value) is str and regex.fullmatch(value) is not None


def relative(value):
    need(matches(PATH, value) and not {".", "..", ".git", ".agent-state"}.intersection(value.split("/")), "unsafe repository path")
    return value


def under(path, prefix):
    return path == prefix or path.startswith(prefix + "/")


def protected(path):
    parts = path.split("/")
    return (any(under(path, prefix) for prefix in PROTECTED) or
            any(part in {"tests", "tests.rs"} or part.startswith("test_") for part in parts) or
            parts[-1] in {"Cargo.toml", "Cargo.lock", "build.rs", "AGENTS.md", ".gitignore", ".gitattributes", "rust-toolchain.toml", "rust-toolchain", "rustfmt.toml", ".rustfmt.toml", "config", "config.toml"})


def load_contract(data):
    c = object_fields(json_data(data),
                      "schema task_id goal in_scope out_of_scope acceptance max_attempts verification_command", "contract")
    need(type(c["schema"]) is int and c["schema"] == 1, "unsupported contract schema")
    need(matches(SLUG, c["task_id"]), "invalid task slug")
    need(type(c["goal"]) is str and 0 < len(c["goal"].strip()) <= 500, "invalid goal")
    for name in ("in_scope", "out_of_scope"):
        paths = c[name]
        need(type(paths) is list and (name == "out_of_scope" or paths), "invalid scope list")
        for path in paths:
            relative(path)
        need(len(set(paths)) == len(paths), "duplicate scope path")
    need(c["verification_command"] == ["harness/verify.sh"], "unsupported verification command")
    limits = c["max_attempts"]
    need(type(limits) is dict and limits.keys() <= set(CLASSES), "unsupported error class")
    need(all(integer(limit, 1, 3) for limit in limits.values()), "attempt limits must be 1..3")
    acceptance = object_fields(c["acceptance"], "build_max_seconds min_unit_tests cuda", "acceptance")
    need(integer(acceptance["build_max_seconds"], 1, 7200), "invalid build bound")
    need(integer(acceptance["min_unit_tests"], 1, 100000), "invalid test count")
    gpu = acceptance["cuda"]
    if gpu is not None:
        object_fields(gpu, "artifact artifact_sha256 payload_blake3 device_uuid baseline min_decode_ratio max_sampled_vram_ratio", "CUDA acceptance")
        need(relative(gpu["artifact"]).endswith(".splug"), "expected a local .splug artifact")
        for field in ("artifact_sha256", "payload_blake3"):
            need(matches(DIGEST, gpu[field]), "invalid artifact digest")
        need(matches(re.compile(r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"), gpu["device_uuid"]), "invalid GB10 device UUID")
        baseline = object_fields(gpu["baseline"], "sha exactness decode samples", "CUDA baseline")
        need(matches(SHA, baseline["sha"]) and type(baseline["exactness"]) is dict and type(baseline["decode"]) is dict and
             type(baseline["samples"]) is list, "invalid baseline evidence")
        need(positive(gpu["min_decode_ratio"]) and gpu["min_decode_ratio"] >= 1, "decode regressions are not allowed")
        need(positive(gpu["max_sampled_vram_ratio"]) and gpu["max_sampled_vram_ratio"] <= 1, "VRAM regressions are not allowed")
    return c


def directory(parent, name, create=False):
    if create:
        try:
            os.mkdir(name, 0o700, dir_fd=parent)
            os.fsync(parent)
        except FileExistsError:
            pass
    return os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)


def regular(parent, name, flags=os.O_RDONLY, *, private=True, link_ok=False):
    fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600, dir_fd=parent)
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or (not link_ok and info.st_nlink != 1) or
            (private and (info.st_uid != os.getuid() or info.st_mode & 0o077))):
        os.close(fd)
        raise Refused("expected an owned regular file")
    return fd


@contextlib.contextmanager
def repo_file(root_fd, path, *, link_ok=False):
    parts = relative(path).split("/")
    with contextlib.ExitStack() as stack:
        parent = root_fd
        for part in parts[:-1]:
            parent = directory(parent, part)
            stack.callback(os.close, parent)
        with os.fdopen(regular(parent, parts[-1], private=False, link_ok=link_ok), "rb") as stream:
            yield stream


def limited(stream, limit=LIMIT):
    data = stream.read(limit + 1)
    need(len(data) <= limit, "JSON file too large")
    return data


def read_private(parent, name):
    with os.fdopen(regular(parent, name), "rb") as stream:
        return json_data(limited(stream))


def encoded(value):
    return canonical(value) + b"\n"


def atomic(parent, name, value, *, new=False):
    # Same-directory staged write, sync file, replace the name, sync the directory.
    try:
        os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        pass
    else:
        os.close(regular(parent, name))
    temp = ".write-" + secrets.token_hex(12)
    fd = regular(parent, temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded(value))
            stream.flush()
            os.fsync(stream.fileno())
        if new:
            os.link(temp, name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
            os.unlink(temp, dir_fd=parent)
        else:
            os.replace(temp, name, src_dir_fd=parent, dst_dir_fd=parent)
        os.fsync(parent)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temp, dir_fd=parent)


@contextlib.contextmanager
def task_lock(root_fd, task_id, create):
    with contextlib.ExitStack() as stack:
        parent = root_fd
        for name in (".agent-state", task_id):
            parent = directory(parent, name, create)
            stack.callback(os.close, parent)
            info = os.fstat(parent)
            need(info.st_uid == os.getuid() and not info.st_mode & 0o077, "state directory must be private")
        lock = regular(parent, "lock", os.O_RDWR | (os.O_CREAT if create else 0))
        stack.callback(os.close, lock)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused("task lock busy") from None
        yield parent
