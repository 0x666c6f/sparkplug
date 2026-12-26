#!/usr/bin/env python3
"""Which experiments and local gates have run, each under a key made of what its outcome depends on.

    python3 -IB tools/sprint/experiment_registry.py key SPEC.json ...
    python3 -IB tools/sprint/experiment_registry.py plan [--store LOG] SPEC.json ...    what would become of each
    python3 -IB tools/sprint/experiment_registry.py list --store LOG [--live] [--json]
    python3 -IB tools/sprint/experiment_registry.py check --store LOG [--evidence DIR]
    python3 -IB tools/sprint/experiment_registry.py gate-key --profile NAME [--features A,B] [--tool NAME] [--own-target] -- COMMAND ...

These commands do not update the registry. Gate-key runs Git and optional caller-selected version probes; those can
have side effects. Registry methods write local records only, never start workloads. See README.md for boundaries.

Exit codes: 0; 1 if an experiment is not to run, or a file is damaged, missing or refused; 2 for a wrong call.
"""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import NamedTuple

SCHEMA = 1  # in every key and in the first line of a log
CLASSES = ("screen", "confirm", "soak")
LIVE = ("queued", "running")
RESULTS = ("passed", "negative", "futile")
NO_RESULT = ("partial", "error", "invalid", "stale", "cancelled")  # the same run may be tried again
NEXT = {
    "queued": ("running", "error", "stale", "cancelled"),
    "running": (*RESULTS, "partial", "error", "invalid", "stale"),
    **dict.fromkeys(RESULTS, ("invalid",)),
}
PHASES = ("prepare", "load", "warm", "measure", "analyse")

# What the key of an experiment is made of, and what only its entry has.
IDENTITY = ("commit", "tree", "model", "recipe", "artifact_digest", "binary_digest", "binary", "protocol", "flags", "workload",
            "seeds", "hardware", "software", "environment", "class")
COSTS = ("required_memory_gib", "required_disk_gib", "expected_minutes")
OPTIONAL = ("job_id", "replicate", "repeat", "created_at", "status")
# The least that has to be in an object of the identity. It may have more, and then that is in the key too.
WITHIN = {
    "binary": ("commit", "dirty", "profile", "features", "toolchain"),
    "protocol": ("name", "version", "replicates"),
    "workload": ("name",),
    "hardware": ("gpu", "memory_gib"),
    "software": ("kernel", "driver", "cuda"),
    "flags": (),
    "environment": (),
}

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,79}")
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"sha256:[0-9a-f]{64}")
DIGEST = re.compile(r"(?:sha256|blake3):[0-9a-f]{64}")
TIME = "%Y-%m-%dT%H:%M:%SZ"
NOTHING = "sha256:" + hashlib.sha256(b"").hexdigest()
LONGEST = 1 << 20  # bytes of a record: more than any entry needs, and what a mistake would fill the disk with

# Neither the log nor a key holds a place on somebody's machine, or who they are. In a key it would also make one
# experiment look like two from two checkouts.
PRIVATE = (
    ("an absolute path", re.compile(r"""(?:^|[\s=:,;'"(\[{])(?:~[\w.-]*/|/[^\s/]|[A-Za-z]:\\)|/(?:home|Users|root)/""")),
    ("an e-mail address", re.compile(r"[\w.+-]@[\w-]+\.\w")),  # one character before the @: with more, a long word takes minutes
    ("the address of a machine", re.compile(
        r"\b(?:10(?:\.\d{1,3}){3}|192\.168(?:\.\d{1,3}){2}|172\.(?:1[6-9]|2\d|3[01])(?:\.\d{1,3}){2}|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])(?:\.\d{1,3}){2})\b")),
)
NOBODYS = {"host", "hostname", "user", "username", "home", "cwd", "serial", "uuid", "ip", "mac"}

# Variables of a login session. All others are in the key of a gate: one that is not known here can cost a run that was
# not needed, never a result that is not true.
SESSION = re.compile(
    r"_|PWD|OLDPWD|SHLVL|TERM|TERM_.*|COLORTERM|COLUMNS|LINES|SSH_.*|DISPLAY|WAYLAND_DISPLAY|WINDOWID|XDG_SESSION_.*|XDG_SEAT|XDG_VTNR|"
    r"DBUS_SESSION_BUS_ADDRESS|TMUX.*|STY|LS_COLORS|LESS.*|PAGER|EDITOR|VISUAL|HIST.*|MAIL|MOTD_SHOWN|INVOCATION_ID|JOURNAL_STREAM|SYSTEMD_EXEC_PID|CLAUDE.*"
)
TARGETS = ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR")  # in the order in which cargo looks


class Refused(Exception):
    """Why something is not taken into the registry."""


class Damaged(Exception):
    """Why a log cannot be read. Nothing is written to such a log."""


class Decision(NamedTuple):
    verdict: str  # registered, run, replicate, retry, repeat; duplicate, negative, baseline, stale
    go: bool
    why: str
    key: str
    jobs: tuple  # those it rests on
    related: tuple  # negative and futile ones that differ in seeds, protocol or class alone


# ---- keys ----


def plain(value, where):
    """The value in the one spelling it has in a key: 1.0 is 1. Refused if it is not of JSON or tells of a machine."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise Refused(f"{where}: {value} is not a number")
        return int(value) if value.is_integer() else value
    if isinstance(value, str):
        if not value.isprintable():
            raise Refused(f"{where}: {value!r} has a character that does not print")
        for what, pattern in PRIVATE:
            if pattern.search(value):
                raise Refused(f"{where}: {value!r} has {what} in it")
        return value
    if isinstance(value, (list, tuple)):
        return [plain(v, f"{where}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        for name in value:
            if not isinstance(name, str) or not name:
                raise Refused(f"{where}: {name!r} is no name")
            if name.lower() in NOBODYS:
                raise Refused(f"{where}: `{name}` tells whose machine it is")
            plain(name, where)
        return {name: plain(v, f"{where}.{name}") for name, v in value.items()}
    raise Refused(f"{where}: {type(value).__name__} is nothing JSON has")


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")


def sha256(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def key_of(kind, identity):
    return f"{kind}-{hashlib.sha256(canonical({'schema': SCHEMA, 'kind': kind, 'identity': identity})).hexdigest()}"


def experiment_key(entry):
    return key_of("experiment", {name: entry[name] for name in IDENTITY})


def family_key(entry):
    """The same code, files, settings and machine, whatever the seeds, the protocol and the class."""
    return key_of("family", {name: entry[name] for name in IDENTITY if name not in ("seeds", "protocol", "class")})


# ---- entries ----


def fits(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def whole(value, least):
    return isinstance(value, int) and not isinstance(value, bool) and value >= least


def said(value):
    """Whether a fingerprint says something: a build without git calls its commit `unknown`."""
    return value not in (None, "") and not (isinstance(value, str) and value.lower() in ("unknown", "todo", "n/a", "?"))


def is_time(text):
    try:
        return datetime.datetime.strptime(text, TIME).strftime(TIME) == text
    except (TypeError, ValueError):
        return False


def fields(value, needed, optional=(), where="it"):
    """Refused if the object lacks a field, or has one that nothing reads and that would silently be in no key."""
    if not isinstance(value, dict):
        raise Refused(f"{where} is not an object")
    for word, names in (("lacks", set(needed) - set(value)), ("has the unknown", set(value) - set(needed) - set(optional))):
        if names:
            raise Refused(f"{where} {word} {', '.join(f'`{n}`' for n in sorted(map(str, names)))}")


def entry_of(spec):
    """The entry of a job as it is stored, from what is in a SPEC.json, or Refused."""
    fields(spec, IDENTITY + COSTS, OPTIONAL)
    entry = plain(spec, "it")

    def need(right, what):
        if not right:
            raise Refused(what)

    for name in ("commit", "tree"):
        need(fits(COMMIT, entry[name]), f"`{name}` is not the full name of a git object: {entry[name]!r}")
    need(fits(DIGEST, entry["artifact_digest"]), f"`artifact_digest` is not `sha256:` or `blake3:` and 64 digits: {entry['artifact_digest']!r}")
    need(fits(SHA256, entry["binary_digest"]), f"`binary_digest` is not `sha256:` and 64 digits: {entry['binary_digest']!r}")
    need(NOTHING not in (entry["artifact_digest"], entry["binary_digest"]), "a digest is that of an empty file")
    for name in ("model", "recipe"):
        need(isinstance(entry[name], str) and said(entry[name]), f"`{name}` does not say which: {entry[name]!r}")
    need(entry["class"] in CLASSES, f"`class` is not one of {', '.join(CLASSES)}: {entry['class']!r}")
    for name, least in WITHIN.items():
        need(isinstance(entry[name], dict), f"`{name}` is not an object")
        gone = [n for n in least if n not in entry[name]]
        need(not gone, f"`{name}` lacks {', '.join(f'`{n}`' for n in gone)}")
    for name in ("binary", "protocol", "workload", "hardware", "software"):
        blank = [n for n, v in entry[name].items() if not said(v)]
        need(not blank, f"`{name}` does not say what {', '.join(f'`{n}`' for n in blank)} is: write `absent` for what is not there")

    binary, seeds = entry["binary"], entry["seeds"]
    need(fits(COMMIT, binary["commit"]), f"`binary.commit` is not the full name of a commit: {binary['commit']!r}")
    need(isinstance(binary["dirty"], bool), "`binary.dirty` is not true or false")
    need(isinstance(binary["features"], list) and all(isinstance(f, str) for f in binary["features"]), "`binary.features` is not a list of names")
    binary["features"] = sorted(set(binary["features"]))
    need(whole(entry["protocol"]["replicates"], 1), "`protocol.replicates` is not a count of runs")
    need(isinstance(seeds, list) and seeds and all(whole(s, 0) for s in seeds) and len(set(seeds)) == len(seeds), "`seeds` is not a list of different whole numbers")
    entry["seeds"] = sorted(seeds)
    for name in COSTS:
        need(isinstance(entry[name], (int, float)) and not isinstance(entry[name], bool) and entry[name] >= 0, f"`{name}` is not an amount: {entry[name]!r}")
    need(entry["expected_minutes"] > 0, "`expected_minutes` is 0")

    entry.setdefault("replicate", 1)
    need(whole(entry["replicate"], 1), "`replicate` is not the number of a run")
    need(entry["replicate"] <= entry["protocol"]["replicates"], f"replicate {entry['replicate']} is not one of the {entry['protocol']['replicates']} the protocol asks for")
    need("repeat" not in entry or isinstance(entry["repeat"], str) and entry["repeat"].strip(), "`repeat` does not say why")
    need("job_id" not in entry or fits(NAME, entry["job_id"]), f"`job_id` is not a name: {entry.get('job_id')!r}")
    need("created_at" not in entry or is_time(entry["created_at"]), f"`created_at` is not a time such as 2026-01-31T12:00:00Z: {entry.get('created_at')!r}")
    need(entry.pop("status", "queued") == "queued", "a new job is `queued`")
    return entry


# ---- evidence ----


def relative(name):
    return isinstance(name, str) and name not in ("", ".") and "\\" not in name and not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts


def file_below(root, name):
    """The file a reference names. Refused if it is not below `root`, also by way of a link."""
    if not relative(name):
        raise Refused(f"evidence `{name}` is not named from its directory")
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise Refused(f"evidence `{name}` leads out of its directory")
    if not path.is_file():
        raise Refused(f"evidence `{name}` is not there")
    return path


def digest_file(path):
    """(digest, bytes) of a file."""
    h, size = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
            size += len(block)
    return f"sha256:{h.hexdigest()}", size


def evidence(root, name, kind="report", seeds=()):
    """A reference to a file below `root`, as `finish` takes it. A report that ends in .json has to be whole."""
    path = file_below(root, name)
    digest, size = digest_file(path)
    if not size:
        raise Refused(f"evidence `{name}` is empty")
    if name.endswith(".json"):
        try:
            json.loads(path.read_bytes())
        except (ValueError, RecursionError) as why:
            raise Refused(f"evidence `{name}` is cut off or is no JSON: {why}") from None
    return {"kind": kind, "name": name, "digest": digest, "bytes": size, "seeds": sorted(seeds)}


def evidence_faults(root, items):
    """What is wrong with files that were evidence once, one line each."""
    for item in items:
        try:
            digest, size = digest_file(file_below(root, item["name"]))
        except (OSError, Refused) as why:
            yield str(why)
            continue
        if size < item["bytes"]:
            yield f"evidence `{item['name']}` is cut off: {size} of {item['bytes']} bytes"
        elif digest != item["digest"]:
            yield f"evidence `{item['name']}` is another file now"


# ---- the state a log leads to ----


class State:
    """What the records of a log add up to. Every record passes the same rules when it is written and when it is read."""

    schema = SCHEMA
    strict = False

    def __init__(self):
        self.records = 0
        self.jobs = {}
        self.keys = {}  # {key: its jobs}
        self.families = {}
        self.reports = {}  # {digest: the job whose report it is}
        self.baselines = {}  # {key: the last approval}
        self.gates = {}  # {key: its receipts}
        self.targets = {}  # {target directory: checkout}, as digests

    def apply(self, record):
        event = record["event"]
        if (event == "open") != (self.records == 0):
            raise Refused("a log begins with one `open`, and with nothing else")
        if not is_time(record["at"]):
            raise Refused(f"`{record['at']}` is not a time")
        if event == "open":
            if type(record["schema"]) is not int or record["schema"] != self.schema:
                raise Refused(f"its schema is {record['schema']}, and this script knows {self.schema}")
            if self.strict:
                fields(record, ("event", "at", "schema"), where="open record")
        else:
            self.apply_event(record)
        self.records += 1

    def apply_event(self, record):
        handlers = {"job": self.on_job, "status": self.on_status, "phase": self.on_phase,
                    "approve": self.on_approve, "gate": self.on_gate}
        handlers[record["event"]](record)

    def job(self, name):
        if name not in self.jobs:
            raise Refused(f"there is no job `{name}`")
        return self.jobs[name]

    def decide(self, entry, at):
        """What becomes of an entry that is asked for now."""
        key = experiment_key(entry)
        same = self.keys.get(key, [])
        mine = [j for j in same if j["entry"]["replicate"] == entry["replicate"]]
        related = tuple(j["id"] for j in self.families.get(family_key(entry), []) if j["key"] != key and j["status"] in ("negative", "futile"))

        def say(verdict, go, why, jobs=()):
            return Decision(verdict, go, why, key, tuple(j["id"] for j in jobs), related)

        if entry["binary"]["commit"] != entry["commit"]:
            return say("stale", False, f"its binary was built from {entry['binary']['commit'][:9]}, not from {entry['commit'][:9]}")
        if entry["binary"]["dirty"]:
            return say("stale", False, "its binary was built from files that are in no commit")
        live = [j for j in mine if j["status"] in LIVE]
        if live:
            return say("duplicate", False, f"this run is {live[0]['status']}", live)
        done = [j for j in mine if j["status"] in RESULTS]
        futile = [j for j in same if j["status"] == "futile"]
        negative = [j for j in done if j["status"] == "negative"]
        base = [self.jobs[name] for name in self.baseline(key, at)]
        if entry.get("repeat") and (done or futile or base):
            return say("repeat", True, f"beyond the protocol: {entry['repeat']}", done or futile or base)
        if base:
            return say("baseline", False, f"it is an approved baseline until {self.baselines[key]['expires_at']}", base)
        if futile:
            return say("negative", False, "the protocol's rule for futility has ended this experiment", futile)
        if negative:
            return say("negative", False, "this run has a result, and it is negative", negative)
        if done:
            return say("duplicate", False, "this run has a result", done)
        if mine:
            return say("retry", True, f"attempt {len(mine) + 1}: the last one ended as `{mine[-1]['status']}`", mine)
        others = [j for j in same if j["status"] in (*LIVE, *RESULTS)]
        if others:
            return say("replicate", True, f"run {entry['replicate']} of the {entry['protocol']['replicates']} the protocol asks for", others)
        return say("run", True, "nothing is known of it")

    def on_job(self, record):
        entry = record["entry"]
        if entry_of(entry) != entry or not {"job_id", "created_at"} <= set(entry):
            raise Refused("its entry is not as this script writes one")
        if entry["job_id"] in self.jobs:
            raise Refused(f"there is a job `{entry['job_id']}` already")
        verdict = self.decide(entry, record["at"])
        if record["key"] != verdict.key:
            raise Refused(f"the key of `{entry['job_id']}` is not that of its entry")
        if not verdict.go:
            raise Refused(f"`{entry['job_id']}` is not to run: {verdict.why}")
        job = {"id": entry["job_id"], "entry": entry, "key": verdict.key, "verdict": verdict.verdict, "status": "queued", "reason": None, "evidence": [], "times": [["queued", record["at"]]]}
        self.jobs[job["id"]] = job
        self.keys.setdefault(job["key"], []).append(job)
        self.families.setdefault(family_key(entry), []).append(job)

    def on_status(self, record):
        job, status, reason, items = self.job(record["job"]), record["status"], record["reason"], record["evidence"]
        if status not in NEXT.get(job["status"], ()):
            raise Refused(f"`{job['id']}` is {job['status']}, and cannot become `{status}`")
        if not reason and status in (*NO_RESULT, "futile"):
            raise Refused(f"`{status}` needs a reason")
        if plain([reason, items], "it") != [reason, items]:
            raise Refused("its evidence is not as this script writes it")
        self.hold(job, status, items)
        for item in items:
            if item["kind"] == "report":
                self.reports[item["digest"]] = job["id"]
        job["status"], job["reason"] = status, reason
        job["evidence"] = job["evidence"] + items  # what was evidence of a result that is invalid now stays
        job["times"].append([status, record["at"]])

    def hold(self, job, status, items):
        """Refused if the evidence is not whole, or not enough for this status."""
        covered = set()
        for item in items:
            fields(item, ("kind", "name", "digest", "bytes", "seeds"), where="evidence")
            if item["kind"] not in ("report", "log"):
                raise Refused(f"evidence is a `report` or a `log`, not `{item['kind']}`")
            if not fits(SHA256, item["digest"]) or item["digest"] == NOTHING or not whole(item["bytes"], 1):
                raise Refused(f"evidence `{item['name']}` has no digest, or is empty")
            if not relative(item["name"]) or not isinstance(item["seeds"], list):
                raise Refused(f"evidence `{item['name']}` is not named from its directory, or its seeds are no list")
            strange = [s for s in item["seeds"] if not whole(s, 0) or s not in job["entry"]["seeds"]]
            if strange:
                raise Refused(f"evidence `{item['name']}` is of the seeds {strange}, which `{job['id']}` does not have")
            if item["kind"] == "report":
                owner = self.reports.get(item["digest"], job["id"])
                if owner != job["id"]:
                    raise Refused(f"evidence `{item['name']}` is the report of `{owner}`: one run is not two")
                covered.update(item["seeds"])
        if status in RESULTS and not covered:
            raise Refused(f"`{status}` needs a report, with the seeds it is of")
        missing = sorted(set(job["entry"]["seeds"]) - covered)
        if status in ("passed", "negative") and missing:
            raise Refused(f"there is no report of the seeds {missing}: that is `partial`")

    def on_phase(self, record):
        job = self.job(record["job"])
        if job["status"] != "running":
            raise Refused(f"`{job['id']}` is {job['status']}: only a running job has phases")
        if record["phase"] not in PHASES:
            raise Refused(f"`{record['phase']}` is not one of {', '.join(PHASES)}")
        job["times"].append([record["phase"], record["at"]])

    def baseline(self, key, at):
        """The jobs of the baseline approved for this key, if it holds: until it expires, or one of its runs turns out invalid."""
        approval = self.baselines.get(key)
        if approval is None or at >= approval["expires_at"] or any(self.jobs[name]["status"] != "passed" for name in approval["jobs"]):
            return []
        return approval["jobs"]

    def on_approve(self, record):
        names = record["jobs"]
        jobs = [self.job(name) for name in names]
        if not jobs or {j["key"] for j in jobs} != {record["key"]}:
            raise Refused("a baseline is of the runs of one experiment")
        wrong = [j["id"] for j in jobs if j["status"] != "passed"]
        if wrong:
            raise Refused(f"`{wrong[0]}` is {self.jobs[wrong[0]]['status']}, not passed")
        asked = jobs[0]["entry"]["protocol"]["replicates"]
        if sorted(j["entry"]["replicate"] for j in jobs) != list(range(1, asked + 1)):
            raise Refused(f"the protocol asks for {asked} runs, each of them once")
        if not record["reason"] or plain(record["reason"], "the reason") != record["reason"]:
            raise Refused("an approval needs a reason")
        if not is_time(record["expires_at"]) or record["expires_at"] <= record["at"]:
            raise Refused("an approval needs an end, which is still to come")
        self.baselines[record["key"]] = {"jobs": names, "expires_at": record["expires_at"], "reason": record["reason"]}

    def on_gate(self, record):
        if key_of("gate", record["identity"]) != record["key"]:
            raise Refused("the key of a gate is not that of its identity")
        checks, status = record["checks"], record["exit_status"]
        if not isinstance(status, int) or isinstance(status, bool):
            raise Refused(f"{status!r} is no exit status")
        if not checks or not set(checks.values()) <= {"passed", "failed", "skipped"}:
            raise Refused("a receipt says of each check whether it passed, failed or was skipped")
        if status == 0 and ("failed" in checks.values() or "passed" not in checks.values()):
            raise Refused("the gate ended with 0, and a check failed or none ran")
        plain(checks, "the checks")
        if self.targets.setdefault(record["target_dir"], record["checkout"]) != record["checkout"]:
            raise Refused("two checkouts use this target directory: what was built there may be of the other one")
        self.gates.setdefault(record["key"], []).append(record)


# ---- the log ----


def now():
    return datetime.datetime.now(datetime.timezone.utc).strftime(TIME)


def seal(record):
    """A record as a line of the log. The sum finds damage; it is no signature."""
    line = canonical({**record, "sum": hashlib.sha256(canonical(record)).hexdigest()[:16]}) + b"\n"
    if len(line) > LONGEST:
        raise Refused(f"a record of {len(line)} bytes is longer than {LONGEST}")
    return line


def load(data, state_type=State):
    """Return state and the last whole line boundary. Schema 1 may ignore an incomplete tail on read and truncate it
    on a later write; strict schema 2 rejects it. A complete damaged frame is an error in either schema."""
    end = data.rfind(b"\n") + 1
    state = state_type()
    if state.strict and end != len(data):
        raise Damaged("incomplete dispatch record; reconcile before opening the log")
    for number, line in enumerate(data[:end].split(b"\n")[:-1], 1):
        try:
            record = json.loads(line, object_pairs_hook=once if state.strict else None)
            if state.strict and (type(record.get("seq")) is not int or seal({key: value for key, value in record.items() if key != "sum"}) != line + b"\n"):
                raise Refused("noncanonical dispatch record")
            found = record.pop("sum")
            if found != hashlib.sha256(canonical(record)).hexdigest()[:16]:
                raise Refused("its sum is wrong")
            if record.pop("seq") != state.records:
                raise Refused("a line before it is missing, or it is there twice")
            state.apply(record)
        except (Refused, ValueError, KeyError, TypeError, AttributeError, RecursionError) as why:
            raise Damaged(f"line {number}: {why if isinstance(why, Refused) else f'it is no record ({type(why).__name__}: {why})'}") from None
    if not state.records:
        raise Damaged("it is not a registry: it has no first line")
    return state, end


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Registry:
    """A log of records, one line each, to which lines are only added. Each change reads the log, decides and writes under
    one lock, and syncs writes before acknowledgment. An exception is not proof of no write; preserve uncertain history."""

    state_type = State

    def __init__(self, path, clock=now, wait=30.0):
        self.path, self.clock, self.wait = Path(path), clock, wait

    @classmethod
    def create(cls, path, **settings):
        """A new log. An existing file is an error: so is, everywhere else, one that is not there. A wrong name would
        otherwise look like a registry in which nothing has run."""
        self = cls(path, **settings)
        beside = self.path.with_name(f".{self.path.name}.{os.getpid()}.tmp")
        with open(beside, "xb") as f:
            try:
                data = seal({"seq": 0, "event": "open", "schema": self.state_type.schema, "at": self.clock()})
                f.write(data)
                f.flush()
                os.fsync(f.fileno())
                os.link(beside, self.path)  # unlike a rename, this never replaces a file
            finally:
                with contextlib.suppress(FileNotFoundError):
                    beside.unlink()
            sync_directory(self.path.parent)
            self._saved(f, data)
        return self

    def _check_path(self, f):
        here, there = os.fstat(f.fileno()), os.stat(self.path)
        if (here.st_dev, here.st_ino) != (there.st_dev, there.st_ino):
            raise Refused("the registry was replaced by another file")
        return here

    def _read(self, f):
        return f.read()

    def _saved(self, f, data):
        """Hook for subclasses to observe the exact synced bytes."""

    @contextlib.contextmanager
    def locked(self, write):
        """The open log under a lock of its own. The kernel drops it with the process, however that ends."""
        with open(self.path, "r+b" if write else "rb", buffering=0) as f:
            until = time.monotonic() + self.wait
            while True:
                try:
                    fcntl.flock(f, (fcntl.LOCK_EX if write else fcntl.LOCK_SH) | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= until:
                        raise Refused(f"another process has held the registry for {self.wait:g} s") from None
                    time.sleep(0.02)
            self._check_path(f)
            yield f

    def state(self):
        with self.locked(write=False) as f:
            return load(self._read(f), self.state_type)[0]

    def change(self, make):
        """Adds the record that `make(state, at)` returns, if any, and returns the state after it."""
        with self.locked(write=True) as f:
            data = self._read(f)
            state, end = load(data, self.state_type)
            at = self.clock()
            record = make(state, at)
            if record is None:
                if state.strict:
                    self._check_path(f)
                    os.fsync(f.fileno())
                    self._saved(f, data)
                return state
            record = {**record, "at": at}
            line = seal({**record, "seq": state.records})
            state.apply(json.loads(canonical(record)))  # what a reader will see, and its rules, before anything is written
            fd = f.fileno()
            if state.strict:
                self._check_path(f)
            if len(data) > end:
                os.ftruncate(fd, end)
            try:
                written = 0
                while written < len(line):
                    count = os.pwrite(fd, line[written:], end + written)
                    if count == 0:
                        raise OSError("zero-length registry write")
                    written += count
                os.fsync(fd)
            except BaseException:
                # A dispatch tail may contain an unacknowledged intent. Keep it
                # as evidence and fail closed on subsequent opens if incomplete.
                if not state.strict:
                    os.ftruncate(fd, end)
                raise
            if state.strict:
                self._saved(f, data + line)
            return state

    # ---- experiments ----

    def add(self, spec):
        """Registers a job if it is to run, and returns the decision either way. A second call with the same `job_id` and the
        same content changes nothing: whoever died before the answer may ask again."""
        entry, told = entry_of(spec), []

        def make(state, at):
            known = state.jobs.get(entry.get("job_id"))
            if known:
                # JSON distinguishes true from 1 and false from 0, even though Python dict equality does not.
                if canonical({**known["entry"], "created_at": None}) != canonical({**entry, "created_at": None}):
                    raise Refused(f"`{entry['job_id']}` is the name of another job")
                told.append(Decision("registered", known["status"] == "queued", f"it is {known['status']}", known["key"], (known["id"],), ()))
                return None
            told.append(state.decide(entry, at))
            if not told[0].go:
                return None
            attempt = 1 + sum(j["entry"]["replicate"] == entry["replicate"] for j in state.keys.get(told[0].key, []))
            name = f"{told[0].key[11:23]}-r{entry['replicate']}-a{attempt}"
            return {"event": "job", "key": told[0].key, "entry": {"job_id": name, "created_at": at, **entry}}

        state = self.change(make)
        if told[0].go and told[0].verdict != "registered":
            told[0] = told[0]._replace(jobs=(list(state.jobs)[-1], *told[0].jobs))
        return told[0]

    def start(self, job, binary):
        """Record `running` or `stale` based on a binary digest; does not launch or establish ownership or liveness."""
        digest, _ = digest_file(binary)

        def make(state, at):
            right = digest == state.job(job)["entry"]["binary_digest"]
            return {"event": "status", "job": job, "status": "running" if right else "stale", "evidence": [],
                    "reason": None if right else f"the binary is {digest[:19]}, not that of the entry"}

        return self.change(make).jobs[job]["status"]

    def phase(self, job, name):
        self.change(lambda state, at: {"event": "phase", "job": job, "phase": name})

    def finish(self, job, status, reason=None, evidence=()):
        """Ends a job, or marks a result that turned out to be wrong as `invalid`. The same call again changes nothing."""
        items = plain(list(evidence), "evidence")

        def make(state, at):
            known = state.job(job)
            previous = known["evidence"][len(known["evidence"]) - len(items):]
            if known["status"] == status and known["reason"] == reason and canonical(previous) == canonical(items):
                return None
            return {"event": "status", "job": job, "status": status, "reason": reason, "evidence": items}

        self.change(make)

    def approve(self, jobs, expires_at, reason, root):
        """Makes all runs of an experiment a baseline that may stand in for a new run until `expires_at`. Their evidence,
        below `root`, is read again. To withdraw it, mark one of the runs as invalid."""
        def make(state, at):
            for name in jobs:
                for fault in evidence_faults(root, state.job(name)["evidence"]):
                    raise Refused(f"`{name}`: {fault}")
            return {"event": "approve", "key": state.job(jobs[0])["key"] if jobs else None, "jobs": list(jobs), "expires_at": expires_at, "reason": reason}

        self.change(make)

    # ---- local gates ----

    def record_gate(self, before, after, exit_status, checks):
        """A receipt of a gate that ran between two calls of `gate`."""
        if before != after:
            raise Refused("the files, tools or variables of the gate changed while it ran: it is not known what it tested")
        self.change(lambda state, at: {"event": "gate", **before, "exit_status": exit_status, "checks": checks})

    def passed_gate(self, gate, environ=os.environ):
        """The last receipt of this very gate if all runs of it have passed, else None. One that also failed is not settled."""
        refuse_hosted(environ)
        receipts = self.state().gates.get(gate["key"], [])
        return receipts[-1] if receipts and all(r["exit_status"] == 0 for r in receipts) else None


def refuse_hosted(environ):
    if any(environ.get(name, "").lower() not in ("", "0", "false") for name in ("CI", "GITHUB_ACTIONS")):
        raise Refused("this is hosted CI, which runs every gate: receipts are of local runs only")


def git(root, *args):
    try:
        done = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    except OSError as why:
        raise Refused(f"git does not run: {why}") from None
    if done.returncode:
        raise Refused(f"git {args[0]}: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def inputs(root):
    """(digest, count) of every file of the checkout that git does not ignore, as it is on the disk now. Which of them are
    tracked is in it as well: some checks look at those alone."""
    files = []
    tracked = set(git(root, "ls-files", "-z", "--cached").split(b"\0")[:-1])
    for name in sorted(tracked | set(git(root, "ls-files", "-z", "--others", "--exclude-standard").split(b"\0")[:-1])):
        path = os.path.join(os.fsencode(root), name)
        try:
            mode = os.lstat(path).st_mode
        except (FileNotFoundError, NotADirectoryError):
            mode = None
        if mode is None:
            what = "gone"
        elif stat.S_ISLNK(mode):
            what = "link " + sha256(os.readlink(path))
        elif stat.S_ISREG(mode):
            what = ("program " if mode & 0o111 else "file ") + digest_file(path)[0]
        else:
            raise Refused(f"`{os.fsdecode(name)}` is neither a file nor a link: what is in it is not known")
        files.append([name.hex(), name in tracked, what])
    return sha256(canonical(files)), len(files)


def version_of(tool, root, environ):
    """What a tool says of itself. Without it a gate skips checks, so that it is absent counts too."""
    try:
        done = subprocess.run([tool, "-vV" if os.path.basename(tool) in ("rustc", "cargo") else "--version"], cwd=root, env=dict(environ), capture_output=True, timeout=60)
    except (FileNotFoundError, PermissionError):
        return "absent"
    except subprocess.TimeoutExpired:
        raise Refused(f"`{tool}` does not tell its version within 60 s") from None
    if done.returncode or not done.stdout.strip():
        raise Refused(f"`{tool}` does not tell its version")
    return sha256(done.stdout)


def target_of(root, environ, own):
    """The directory cargo builds in. Refused if another checkout may build there too: a test then runs what that one built."""
    named = next((environ[name] for name in TARGETS if environ.get(name)), None)
    path = (root / named).resolve() if named else root / "target"
    if not path.is_relative_to(root) and not own:
        raise Refused("the target directory is outside of the checkout. If no other checkout ever builds there, say so (`own_target`, `--own-target`)")
    return path


def gate(root, command, profile, features=(), tools=(), environ=os.environ, own_target=False):
    """The key of a gate and what it is made of: the commit, every file, the command, profile and features, the tools, and the
    variables. Call it before and after the gate. It holds digests where a value could tell of a machine or be a secret."""
    refuse_hosted(environ)
    root = Path(root).resolve()
    top = Path(os.fsdecode(git(root, "rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve()
    if top != root:
        raise Refused("the root is not that of a checkout: files outside of it would be in no key")
    if not command or not all(isinstance(word, str) for word in command) or not profile:
        raise Refused("a gate has a command, word by word, and a profile (`none` without cargo)")
    digest, count = inputs(root)
    variables = {name: value for name, value in environ.items() if not SESSION.fullmatch(name) and name not in TARGETS}
    identity = plain({
        "commit": git(root, "rev-parse", "HEAD").decode().strip(),
        "inputs": digest,
        "files": count,
        "command": list(command),
        "profile": profile,
        "features": sorted(set(features)),
        "tools": {**{os.path.basename(tool): version_of(tool, root, environ) for tool in tools}, "python": sys.version.split()[0]},
        "variables": sha256(canonical(variables)),
    }, "the gate")
    where = {"checkout": sha256(os.fsencode(root)), "target_dir": sha256(os.fsencode(target_of(root, environ, own_target)))}
    return {"key": key_of("gate", identity), "identity": identity, **where}


# ---- the command line ----


def once(pairs):
    """An object of a file. Python would take the last of two values under one name, and drop the other without a word."""
    found = dict(pairs)
    if len(found) != len(pairs):
        raise Refused(f"it has two values for {', '.join(sorted({f'`{n}`' for n, _ in pairs if [m for m, _ in pairs].count(n) > 1}))}")
    return found


def read_spec(path):
    try:
        return entry_of(json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=once))
    except (OSError, ValueError, RecursionError) as why:
        raise Refused(why) from None


def shown(job):
    return {**job["entry"], "status": job["status"], "key": job["key"], "verdict": job["verdict"], "reason": job["reason"], "times": job["times"], "evidence": job["evidence"]}


def minutes(job):
    """How long a job that has ended ran, or `-`: also for a clock that was set back."""
    at = {what: datetime.datetime.strptime(when, TIME) for what, when in reversed(job["times"])}
    if job["status"] in LIVE or "running" not in at:
        return "-"
    ended = next(at[s] for s, _ in job["times"] if s in (*RESULTS, *NO_RESULT))
    took = (ended - at["running"]).total_seconds() / 60
    return f"{took:.1f}" if took >= 0 else "-"


def plan(state, paths):
    """Prints what would become of each entry if they were added in this order. The state is in memory only."""
    good = True
    for path in paths:
        name, at = Path(path).name, now()
        try:
            entry = read_spec(path)
            if entry.get("job_id") in state.jobs:
                raise Refused(f"there is a job `{entry['job_id']}` already")
            verdict = state.decide(entry, at)
        except Refused as why:
            print(f"{name}: refused: {why}")
            good = False
            continue
        good &= verdict.go
        print(f"{name}: {verdict.verdict}, {'to run' if verdict.go else 'not to run'}: {verdict.why}{' (' + ', '.join(verdict.jobs) + ')' if verdict.jobs else ''}")
        print(f"    {verdict.key}")
        if verdict.related:
            print(f"    no success with other seeds, protocol or class: {', '.join(verdict.related)}")
        if verdict.go:
            state.apply({"event": "job", "at": at, "key": verdict.key, "entry": {"job_id": f"plan-{state.records}", "created_at": at, **entry}})
    return good


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for what in ("key", "plan"):
        p = sub.add_parser(what)
        p.add_argument("specs", nargs="+", metavar="SPEC.json")
    p.add_argument("--store", metavar="LOG", help="without one, nothing has run yet")
    p = sub.add_parser("list")
    p.add_argument("--store", metavar="LOG", required=True)
    p.add_argument("--live", action="store_true", help="only what is queued or running")
    p.add_argument("--json", action="store_true", help="whole entries, one in a line")
    p = sub.add_parser("check")
    p.add_argument("--store", metavar="LOG", required=True)
    p.add_argument("--evidence", metavar="DIR", help="read the files again that are evidence")
    p = sub.add_parser("gate-key")
    p.add_argument("--profile", required=True, help="`none` without cargo")
    p.add_argument("--features", default="", metavar="A,B")
    p.add_argument("--tool", action="append", default=[], metavar="NAME")
    p.add_argument("--own-target", action="store_true", help="no other checkout builds in CARGO_TARGET_DIR")
    p.add_argument("command", nargs="+")
    a = ap.parse_args(argv)
    try:
        if a.what == "key":
            for path in a.specs:
                print(f"{experiment_key(read_spec(path))}  {Path(path).name}")
        elif a.what == "plan":
            return 0 if plan(Registry(a.store).state() if a.store else opened(), a.specs) else 1
        elif a.what == "gate-key":
            root = os.fsdecode(git(".", "rev-parse", "--show-toplevel").rstrip(b"\n"))
            print(json.dumps(gate(root, a.command, a.profile, [f for f in a.features.split(",") if f], a.tool, own_target=a.own_target), indent=1, sort_keys=True))
        else:
            state = Registry(a.store).state()
            if a.what == "check":
                return check(state, a.evidence)
            jobs = [j for j in state.jobs.values() if not a.live or j["status"] in LIVE]
            if a.json:
                print("".join(json.dumps(shown(j), sort_keys=True) + "\n" for j in jobs), end="")
            else:
                rows = [("JOB", "CLASS", "STATUS", "RUN", "MINUTES", "EXPECTED", "CREATED", "KEY")]
                rows += [(j["id"], j["entry"]["class"], j["status"], f"{j['entry']['replicate']}/{j['entry']['protocol']['replicates']}", minutes(j),
                          f"{j['entry']['expected_minutes']:g}", j["entry"]["created_at"], j["key"][11:23]) for j in jobs]
                widths = [max(map(len, column)) for column in zip(*rows)]
                print("\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows))
    except (Refused, Damaged, OSError) as why:
        print(f"experiment_registry: {why}", file=sys.stderr)
        return 1
    return 0


def opened():
    state = State()
    state.apply({"event": "open", "schema": SCHEMA, "at": now()})
    return state


def check(state, root):
    faults = [f"{j['id']}: {fault}" for j in state.jobs.values() for fault in evidence_faults(root, j["evidence"])] if root else []
    print("\n".join(faults) if faults else f"{state.records} records are whole{'' if root else '; the evidence was not read (--evidence)'}")
    return 1 if faults else 0


if __name__ == "__main__":
    sys.exit(main())
