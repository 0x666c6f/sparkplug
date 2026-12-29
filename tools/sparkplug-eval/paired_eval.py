#!/usr/bin/env python3
"""Did the answers get worse? The same questions asked in two ways, and the verdicts compared one by one.

The questions are those of ``suites.py``. They are asked first as a server's users would ask them: several at once, with
as many drafts as the engine likes, and with prompts that the prefix cache knows. Then one thing is changed at a time:

    k           no drafts at all, K = 0
    streams     one question at a time
    cache       every prompt read from its start
    constraint  every reply held to its schema
    before      the engine: an earlier run, read from its report

The exact McNemar test on the questions whose verdict changed says whether answers were lost. Where it finds nothing,
the report says how small a loss it would have found in 80 % of runs.

    paired_eval.py --out-dir results/before                                  # before a change to the engine
    paired_eval.py --out-dir results/after --before results/before --gate    # after it
    paired_eval.py --out-dir results/after --before results/before --resume  # goes on with a run that was cut off
    paired_eval.py --plan                                                    # what that asks for, without a server
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows has no such locks.
    fcntl = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evalkit as kit  # noqa: E402
import model_settings  # noqa: E402
import suites  # noqa: E402

ALPHA = 0.05
MUST_SEE = 5.0
"""A run that would miss a loss of so many points passes nothing. G-Q1 sees about as much with its 300 questions."""
GIVE_UP = 16
"""After so many failures in a row the server is taken for dead."""
COUNT_EVERY = 5.0
"""After so many seconds the server's counters are read and saved once more, for the case that the run is cut off."""
CACHED = 0.9
"""The share of the prompts that has to come from the cache before a run says something about it."""
ANSWER_TOKENS = 305
"""What an answer of GSM8K-300 took on average (docs/M2_NOTES.md §10). A plan counts with it."""
GSM8K_ITEMS = 300


# --- What is compared ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Arm:
    """One way of asking all the questions."""

    name: str
    about: str
    fields: dict = field(default_factory=dict)
    """What its requests have that the others' do not."""
    alone: bool = False
    primed: bool = True
    """Each prompt is sent once before it counts, so that the cache has it."""
    held: bool = False
    gsm8k: bool = False
    """Whether prod-bench asks its questions this way too."""


# In the order they run. What says most comes first, and what takes longest last.
ARMS = {arm.name: arm for arm in (
    Arm("served", "as users get it", gsm8k=True),
    Arm("held", "replies held to their schema", held=True),
    Arm("k0", "no drafts", {"x_mtp_k": 0}, gsm8k=True),
    Arm("cold", "nothing from the prefix cache", {"x_cache": "bypass"}, primed=False),
    Arm("alone", "one question at a time", alone=True, gsm8k=True),
)}


@dataclass(frozen=True)
class Axis:
    """Two arms that differ in one thing. An answer is lost if it is right in the first and wrong in the second."""

    name: str
    way: str
    """What the second arm has, in a sentence."""
    against: str
    plain: str
    changed: str
    same_text: bool = False
    """Whether sparkplug promises the same text both ways (invariant I8)."""

    @property
    def about(self) -> str:
        return f"{self.way}, against {self.against}"

    @property
    def arm(self) -> str:
        """The arm that is run for this axis alone."""
        return self.changed if self.plain == "served" else self.plain


AXES = {axis.name: axis for axis in (
    Axis("before", "now", "the run before", "before", "served"),
    Axis("k", "with drafts", "K = 0", "k0", "served", same_text=True),
    Axis("streams", "with several requests at once", "one at a time", "alone", "served", same_text=True),
    Axis("cache", "with the prefix cache", "cold prompts", "cold", "served", same_text=True),
    Axis("constraint", "with a constraint", "free replies", "served", "held"),
)}


class Questions:
    """What is asked, and the fields that every arm asks it with."""

    def __init__(self, args: argparse.Namespace, settings: model_settings.Settings):
        self.settings = settings
        asked = [*args.suites, *(["gsm8k"] if args.gsm8k else [])]
        for name in asked:
            if name not in settings.suites:
                raise kit.UsageError(f"the suite {name} does not apply to {settings.title}")
        self.items = [
            item for suite in args.suites
            for item in suites.build(suite, args.seed, args.items, args.document_tokens)
        ]
        self.sampling = {"temperature": 0.0} if args.sampling == "greedy" else settings.sampling
        self.effort = args.effort or settings.reasoning["suites"]
        efforts = settings.reasoning["efforts"]
        if self.effort not in efforts:
            raise kit.UsageError(f"--effort {self.effort}: {settings.title} knows {join(efforts)}")
        self.limit, self.tells, self.pools = settings.context, False, False
        self.config = {
            "profile": settings.name, "suites": args.suites, "items": args.items, "seed": args.seed,
            "document_tokens": args.document_tokens, "streams": args.streams, "sampling": self.sampling,
            "reasoning_effort": self.effort, "max_tokens": {suite: settings.suites[suite] for suite in asked},
            "extra_body": args.extra_body, "questions": suites.fingerprint(self.items),
        }
        try:
            kit.encode({**self.sampling, **args.extra_body})
            clean(args.extra_body, DOWN)
        except (RecursionError, ValueError) as e:
            raise kit.UsageError(f"--extra-body or the sampling has a value that no request can carry: {e}") from None

    def meet(self, target: kit.Target) -> None:
        """Takes from the server what it takes to know whether a reply was whole: its context, whether it says
        ``length`` of a cut reply with calls if that is held to its tools (docs/M3_SERVER_NOTES.md, item 10), and
        whether it is one that can have a KV pool."""
        self.limit = target.max_model_len or self.settings.context
        self.tells = self.pools = target.is_sparkplug

    def of(self, arm: Arm) -> list[suites.Item]:
        """What an arm asks. A constraint applies to some of the suites only."""
        return [item for item in self.items if not arm.held or item.suite in suites.CONSTRAINED]

    def body(self, item: suites.Item, arm: Arm) -> dict:
        body = {
            **item.fields(constrained=arm.held), "max_tokens": self.settings.suites[item.suite],
            "reasoning_effort": self.effort, **self.sampling, **arm.fields,
        }
        if self.sampling.get("temperature", 1.0):  # Where a model's makers give none, the server's own is 1.
            body["seed"] = int(item.digest[:7], 16)
        return body


# --- What a server says -------------------------------------------------------------------------

KINDS = {dict: "an object", list: "a list", str: "a text"}
DEEPEST = 100
"""No reply that means something is nested deeper. Python's own limit depends on its version and on who is asking."""
DOWN = 3
"""So many levels down a journal or a report has what came from outside, at the most. It may not be too deep there."""
TOO_DEEP = "it is nested too deeply to be read"


class Malformed(kit.RunFailed):
    """A reply with HTTP 200 that is no chat completion. The server is there, so it costs a question and not the run."""


def clean(value, depth: int = 0):
    """The value as JSON and UTF-8 can have it: null for NaN and the infinities, and half a surrogate pair spelled out.

    Python reads both from a reply. Written down as they are, the one makes a file that other programs refuse, and the
    other makes none at all.
    """
    if depth > DEEPEST:
        raise RecursionError(TOO_DEEP)
    if isinstance(value, dict):
        return {clean(name): clean(inner, depth + 1) for name, inner in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(inner, depth + 1) for inner in value]
    if isinstance(value, str):
        return value.encode("utf-8", "backslashreplace").decode()
    return None if isinstance(value, float) and not math.isfinite(value) else value


def expect(value, kind: type, path: str):
    """The value, if it is what the API says it is."""
    if not isinstance(value, kind):
        raise Malformed(f"`{path}` is {suites.show(value)}, not {KINDS[kind]}")
    return value


def member(whole: dict, name: str, kind: type, path: str = "", needed: bool = True):
    """What a part of a reply has under a name. What is not needed may be missing or null."""
    if needed and name not in whole:
        raise Malformed(f"`{path}{name}` is missing")
    if not needed and whole.get(name) is None:
        return None
    return expect(whole[name], kind, path + name)


def tally(whole: dict, name: str, path: str = "") -> int | None:
    """A number of things that were counted, or ``None`` if the server does not say it."""
    value = whole.get(name)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 2**53 or value % 1:
        raise Malformed(f"`{path}{name}` is {suites.show(value)}, not a count")
    return int(value)


def unpack(answer) -> tuple[dict, str | None, dict]:
    """A completion's message, why it ended, and its tokens. ``Malformed`` names the first thing that is not as the API
    has it."""
    if not isinstance(answer, dict):
        raise Malformed(f"it is {suites.show(answer)}, not an object")
    choices = member(answer, "choices", list)
    if not choices:
        raise Malformed("`choices` is empty")
    choice = expect(choices[0], dict, "choices[0]")
    message = member(choice, "message", dict, "choices[0].")
    for name in ("content", "reasoning_content", "reasoning"):
        member(message, name, str, "message.", needed=False)
    for index, call in enumerate(member(message, "tool_calls", list, "message.", needed=False) or []):
        path = f"message.tool_calls[{index}]"
        function = member(expect(call, dict, path), "function", dict, f"{path}.")
        for name in ("name", "arguments"):
            member(function, name, str, f"{path}.function.")
    finish = member(choice, "finish_reason", str, "choices[0].", needed=False)
    usage = member(answer, "usage", dict, needed=False) or {}
    details = member(usage, "prompt_tokens_details", dict, "usage.", needed=False) or {}
    counts = {name: tally(usage, name, "usage.") for name in ("prompt_tokens", "completion_tokens")}
    counts["cached_tokens"] = tally(details, "cached_tokens", "usage.prompt_tokens_details.")
    return clean(message, DOWN), clean(finish), counts


def parts_of(reply: kit.Reply) -> tuple[dict, str | None, dict]:
    """``unpack`` for a reply as it came. A completion that the server gave up is no answer of the model's: its request
    failed, and can be sent again."""
    try:
        answer = reply.json(json.loads)
        parts, given_up = unpack(answer), kit.failure(answer)
    except Malformed as e:
        why = clean(str(e))
    except RecursionError:
        why = TOO_DEEP
    except kit.RunFailed as e:
        raise Malformed(str(e)) from None  # It is not even JSON.
    else:
        if given_up:
            raise kit.RunFailed(given_up)
        return parts
    raise Malformed(f"the reply is not a chat completion: {why}: {kit.shorten(reply.body)}")


def complaint(reply: kit.Reply) -> str:
    """What a reply with another status than 200 says."""
    return clean(reply.describe())


def text_of(message: dict) -> str:
    """A name for everything the model wrote, without the ids that the server made up."""
    calls = [call["function"] for call in message.get("tool_calls") or []]
    written = [kit.reasoning_of(message), message.get("content") or "", calls]
    return hashlib.sha256(json.dumps(written, sort_keys=True).encode()).hexdigest()[:12]


def counted(before: kit.Metrics | None, after: kit.Metrics | None) -> dict:
    """What the server's own counters say of the time between two scrapes. If one of them cannot be, none is believed:
    it is no number, or the server was started again in between and counts from zero."""
    found = kit.counted(before, after) if kit.credible(before, after) else {}
    if "mean_batch" in found:
        found["steps"] = kit.grown(before, after, kit.STEPS)  # A mean over several sessions needs their number.
    return found


def together(parts: list[dict]) -> dict:
    """What the server counted in an arm that took several sessions. What one of them cannot tell, nobody can."""
    if any(part.get("uncounted") for part in parts):
        return {"wall_s": sum(part.get("wall_s", 0) for part in parts), "uncounted": True}
    out = {name: value for part in parts for name, value in part.items()}
    for name in {"wall_s", "steps", "drafted", "cancelled"} & out.keys():
        out[name] = sum(part.get(name, 0) for part in parts)
    for name, weight in (("mean_batch", "steps"), ("acceptance", "drafted")):
        known = [part for part in parts if name in part]
        if whole := sum(part[weight] for part in known):
            out[name] = sum(part[name] * part[weight] for part in known) / whole
    if "modes" in out:
        out["modes"] = sorted({str(mode) for part in parts for mode in part.get("modes", [])})
    return out


# --- Asking -------------------------------------------------------------------------------------


def blank(item: suites.Item) -> dict:
    """The row of a question that has no answer yet."""
    return {"id": item.id, "kind": item.kind, "digest": item.digest, "right": False}


def ask(target: kit.Target, questions: Questions, arm: Arm, item: suites.Item) -> tuple[dict, dict]:
    """One question: its row for the report, and the message that answered it."""
    body = target.body(**questions.body(item, arm))
    refusals = 0

    def failed(error: str, **more) -> tuple[dict, dict]:
        return {**blank(item), "refusals": refusals, "error": clean(error), **more}, {}

    try:
        if arm.primed:
            reply, refusals = target.client.post_patiently(kit.CHAT, {**body, "max_tokens": 1})
            if reply.status != 200:
                return failed(complaint(reply))
        # Of its own, because over a whole arm a pool that was full once would leave every reply in doubt.
        watched = questions.pools and item.suite == "tools" and not (arm.held and questions.tells)
        before = target.metrics() if watched else None
        reply, more = target.client.post_patiently(kit.CHAT, body)
        ended = kit.pool_ended(before, target.metrics()) if watched else None
        refusals += more
        if reply.status != 200:
            return failed(complaint(reply))
        parts = parts_of(reply)
        return score(questions, arm, item, parts, round(reply.seconds, 3), refusals, ended), parts[0]
    except Malformed as e:
        return failed(str(e), malformed=True)
    except kit.RunFailed as e:
        return failed(str(e))
    except Exception as e:  # noqa: BLE001 - whatever else is wrong with a reply costs one question, and not the run
        return failed(f"nothing could be made of the reply: {type(e).__name__}: {e}")


def score(
    questions: Questions, arm: Arm, item: suites.Item, parts: tuple[dict, str | None, dict], seconds: float,
    refusals: int, pool_ended: int | None = None,
) -> dict:
    """The row of a question that was answered. ``pool_ended`` is how many replies a full KV pool ended meanwhile."""
    message, finish, usage = parts
    settings, tokens = questions.settings, usage["completion_tokens"]
    verdict = suites.judge(item, message, finish, settings.markers, tokens, settings.suites[item.suite])
    row = {
        **blank(item), "right": verdict.right, "reason": verdict.reason, "detail": verdict.detail,
        "finish_reason": finish, **usage, "text": text_of(message), "seconds": seconds, "refusals": refusals,
    }
    if pool_ended is not None:
        row["pool_ended"] = pool_ended
    if arm.held and finish != "length":
        row["broken"] = suites.nonconforming(item, message)
    return settle(row, settings.suites[item.suite], questions.limit, arm.held and questions.tells, questions.pools)


def settle(row: dict, max_tokens: int, limit: int, tells: bool = False, pools: bool = False) -> dict:
    """A row whose answer is right, looked at for how its reply ended. One that was cut off is not right. Of one that
    may have been, nobody can say: it is ``undecided``, and neither right nor lost. ``tells`` is for a server whose
    ``tool_calls`` says that every call is there, ``pools`` for one that ends replies too when its KV pool is full."""
    finish, prompt, tokens = (row.get(name) for name in ("finish_reason", "prompt_tokens", "completion_tokens"))
    if not row["right"]:
        return row
    if cut := kit.cut_off(finish, tokens, max_tokens):
        return {**row, "right": False, "reason": "cut off", "detail": cut}
    if finish != "tool_calls" or tells:
        return row
    if tokens is None or prompt is None:
        why = "the reply does not say how many tokens the prompt and it have"
    elif tokens >= max_tokens:
        why = f"it has all {max_tokens:,} tokens of max_tokens"
    elif prompt + tokens >= limit:
        why = f"the prompt's {prompt:,} tokens and its {tokens:,} fill the context of {limit:,}"
    elif pools and (ended := kit.count_of(row, "pool_ended")) is None:
        why = "the server's counters do not show that no full KV pool ended it"
    elif pools and ended:
        why = f"a full KV pool ended {ended:,} of the server's replies while it was made, and this may be one"
    else:
        return row
    why = f"{why}, and `tool_calls` does not say whether another call was cut off"
    return {**row, "right": False, "undecided": True, "reason": "not judged", "detail": why}


def reread(questions: Questions, arm: Arm, item: suites.Item, line: dict) -> tuple[dict, dict]:
    """The same as ``ask`` from a line that an earlier session wrote. The reply is judged once more, so that one set of
    rules holds for the whole run."""
    if line["digest"] != item.digest:
        raise ValueError(f"{item.id} was another question")
    refusals = tally(line, "refusals") or 0
    if line.get("malformed"):
        error = member(line, "error", str)
        return {**blank(item), "refusals": refusals, "error": error, "malformed": True}, {}
    usage = {"prompt_tokens": line.get("prompt_tokens"), "completion_tokens": line["completion_tokens"]}
    usage["prompt_tokens_details"] = {"cached_tokens": line.get("cached_tokens")}
    choice = {"message": line["message"], "finish_reason": line["finish_reason"]}
    parts = unpack({"choices": [choice], "usage": usage})
    ended = kit.count_of(line, "pool_ended")
    return score(questions, arm, item, parts, round(line["seconds"], 3), refusals, ended), parts[0]


def cache_evidence(rows: list[dict]) -> dict:
    """Usage pairs on successful suite replies, before GSM8K. Count only complete, consistent pairs in the sums."""
    evidence = dict(eligible=0, valid=0, missing=0, invalid=0, prompt_tokens=0, cached_tokens=0, unverified_cached_tokens=0)
    for row in rows:
        if "error" in row:
            continue
        evidence["eligible"] += 1
        prompt, cached = row.get("prompt_tokens"), row.get("cached_tokens")
        if prompt is None or cached is None:
            evidence["missing"] += 1
        elif type(prompt) is not int or type(cached) is not int or not (0 <= cached <= prompt < 2**53 and prompt > 0):
            evidence["invalid"] += 1
        else:
            evidence["valid"] += 1
            evidence["prompt_tokens"] += prompt
            evidence["cached_tokens"] += cached
            continue
        # A reported positive count on an incomplete or inconsistent pair is not proof of
        # a valid denominator, but must remain visible as an unverified observation.
        if type(cached) is int and 0 < cached < 2**53:
            evidence["unverified_cached_tokens"] += cached
    return evidence


def run_arm(
    target: kit.Target, questions: Questions, arm: Arm, streams: int, journal: "Journal | None", gsm8k: "Gsm8k | None",
) -> dict:
    """Asks every question the one way. Rows go to ``journal`` as they come in. What it has from an earlier session is
    not asked again."""
    items = questions.of(arm)
    streams = 1 if arm.alone else streams
    rows = journal.answered(arm) if journal else {}
    left = [item for item in items if item.id not in rows]
    known = f", {len(rows)} of them answered before" if rows else ""
    kit.log(f"{arm.name}: {arm.about}, {len(items)} questions{known}, {streams} at a time")
    before, started, failed = target.metrics(), time.perf_counter(), 0
    last, facts = before, {}

    def count(through: bool = False) -> dict:
        """What the server has counted in this arm by now. If it is gone before the arm is ``through``, what it said
        last holds. An arm that it was started anew in, or that it says nothing about at the end, has no counts."""
        nonlocal last
        now = target.metrics()
        if not kit.credible(last, now) or (through and None in (before, now)):
            facts.clear()
            facts["uncounted"] = True
        elif "uncounted" not in facts:
            facts.update(counted(before, now))
        last = now or last
        facts["wall_s"] = time.perf_counter() - started
        return journal.count(arm, facts) if journal else facts

    pool = ThreadPoolExecutor(streams)
    try:
        for future in as_completed([pool.submit(ask, target, questions, arm, item) for item in left]):
            row, message = future.result()
            rows[row["id"]] = row
            # Before the last answer is written in any case, so that an arm that has them all has its counters too.
            through = len(rows) == len(items)
            if through or time.perf_counter() - started - facts.get("wall_s", 0) > COUNT_EVERY:
                count(through)
            if journal:
                journal.add(arm, row, message)
            if "error" in row:
                kit.log(f"{arm.name} {row['id']} failed: {row['error']}")
            # A server that sends nonsense is not dead.
            failed = failed + 1 if "error" in row and "malformed" not in row else 0
            if failed == GIVE_UP:
                raise kit.RunFailed(f"{GIVE_UP} requests failed in a row, the last with {row['error']}")
            if len(rows) % 60 == 0 or len(rows) == len(items):
                kit.log(f"{arm.name} {len(rows)}/{len(items)}: {sum(row['right'] for row in rows.values())} right")
    finally:
        # After an interrupt only the requests in flight are waited for, not the ones never sent.
        pool.shutdown(cancel_futures=True)
        if journal and len(rows) < len(items):
            count()
    rows = [rows[item.id] for item in items]
    own = {name: sum(row.get(name) or 0 for row in rows) for name in
           ("prompt_tokens", "cached_tokens", "completion_tokens", "refusals")}
    if arm.name in ("served", "cold"):
        own["cache_evidence"] = cache_evidence(rows)
    asked_more = False
    if gsm8k is not None and arm.gsm8k:
        there = journal and journal.gsm8k_of(arm, gsm8k)
        asked_more = not there
        rows += there or gsm8k.run(target, arm, streams)
        own["completion_tokens"] = sum(row.get("completion_tokens") or 0 for row in rows)
        if journal:
            journal.has_gsm8k(arm)
    facts = {
        "streams": streams, "requests": len(items) * (2 if arm.primed else 1) + len(rows) - len(items),
        "failed": sum("error" in row for row in rows), "malformed": sum("malformed" in row for row in rows), **own,
        **count(through=asked_more),
    }
    return {"rows": rows, "facts": facts}


class Gsm8k:
    """GSM8K, asked and scored by prod-bench, which alone judges gate G-Q1. Its rows are only paired here."""

    def __init__(self, args: argparse.Namespace, max_tokens: int, folder: Path | None):
        self.dataset, self.count = Path(args.gsm8k), args.gsm8k_items
        self.max_tokens, self.folder = max_tokens, folder
        # What is missing is said now, and not when the suites have been asked for a quarter of an hour.
        self.binary = shutil.which(args.prod_bench)
        if self.binary is None:
            raise kit.UsageError(f"--prod-bench {args.prod_bench}: there is no such program")
        try:
            data = self.dataset.read_bytes()
        except OSError as e:
            raise kit.UsageError(f"--gsm8k {self.dataset}: {e.strerror}") from e
        if (there := sum(bool(line.strip()) for line in data.split(b"\n"))) < self.count:
            raise kit.UsageError(f"--gsm8k {self.dataset}: it has {there} questions, not {self.count}")
        self.config = {"items": self.count, "max_tokens": max_tokens, "sha256": hashlib.sha256(data).hexdigest()}

    def command(self, target: kit.Target, arm: Arm, streams: int, rows: Path) -> list[str]:
        extra = {**target.extra, **arm.fields}
        return [
            self.binary, "gsm8k", "--url", target.client.url, "--model", target.model, "--dataset", str(self.dataset),
            "--gsm8k-limit", str(self.count), "--gsm8k-max-tokens", str(self.max_tokens),
            "--gsm8k-concurrency", str(streams), "--out-jsonl", str(rows),
            # It takes whole seconds, and 0 of them are none.
            "--request-timeout", str(math.ceil(target.client.timeout)),
            *(["--extra-body", json.dumps(extra)] if extra else []),
        ]

    def run(self, target: kit.Target, arm: Arm, streams: int) -> list[dict]:
        kit.log(f"{arm.name}: GSM8K through prod-bench, {self.count} questions, {streams} at a time")
        with nullcontext(self.folder) if self.folder else tempfile.TemporaryDirectory() as folder:
            rows = self.rows_of(arm, folder)
            key = target.client.api_key
            env = {**os.environ, **({"PROD_BENCH_API_KEY": key} if key else {})}
            command = self.command(target, arm, streams, rows)
            try:
                rows.unlink(missing_ok=True)  # Those of an earlier run would be taken for this one's.
                done = subprocess.run(command, capture_output=True, text=True, errors="replace", env=env)
            except OSError as e:
                raise kit.RunFailed(f"prod-bench gsm8k could not be run: {e}") from e
            if done.returncode != 0:
                said = kit.shorten((done.stderr.strip().splitlines() or ["nothing"])[-1])
                raise kit.RunFailed(f"prod-bench gsm8k ended with exit code {done.returncode} and said: {said}")
            return self.rows_in(rows)

    @staticmethod
    def rows_of(arm: Arm, folder: Path | str) -> Path:
        return Path(folder) / f"gsm8k-{arm.name}.jsonl"

    def rows_in(self, file: Path) -> list[dict]:
        """The rows that prod-bench wrote to a file."""
        try:
            return self.read(file.read_bytes())
        except OSError as e:
            raise kit.RunFailed(f"prod-bench gsm8k wrote no rows: {e}") from e

    def read(self, written: bytes) -> list[dict]:
        """Prod-bench's rows in the order of the questions, one for each."""
        rows: dict[int, dict] = {}
        for number, line in enumerate(written.split(b"\n"), 1):
            if not line.strip():
                continue
            try:
                one = kit.read_json(line)
                index, row = one["idx"], self.row(one)
            except (KeyError, TypeError, ValueError):
                raise kit.RunFailed(f"prod-bench gsm8k wrote no row in line {number}: {kit.shorten(line)}") from None
            if index in rows:
                raise kit.RunFailed(f"prod-bench gsm8k wrote two rows for question {index}")
            rows[index] = row
        if len(rows) != self.count:
            raise kit.RunFailed(f"prod-bench gsm8k wrote {len(rows)} rows, not {self.count}")
        return [rows[index] for index in sorted(rows)]

    @staticmethod
    def row(one: dict) -> dict:
        """A row of prod-bench's in the form of this tool's. Whether its request failed is not for `correct` to say."""
        if kit.count_of(one, "idx") is None or not isinstance(one["correct"], bool):
            raise ValueError
        out = {
            "id": f"gsm8k-{one['idx']:03}", "kind": "gsm8k", "right": one["correct"], "reason": None, "detail": None,
            "digest": hashlib.sha256(f"{one['idx']}/{one['gold']}".encode()).hexdigest()[:12],
            "finish_reason": one["finish_reason"], "completion_tokens": kit.count_of(one, "completion_tokens"),
            "text": hashlib.sha256(json.dumps([one["content"], one["reasoning_len"]]).encode()).hexdigest()[:12],
        }
        if why := kit.failure({"error": one.get("error"), "choices": [one]}):
            return {**out, "right": False, "error": kit.shorten(one.get("error") or why)}
        if not one["correct"]:
            out["reason"] = "cut off" if one["truncated"] else "no answer" if one["pred"] is None else "wrong answer"
            out["detail"] = f"{one['pred']}, not {one['gold']}"
        return out


# --- Going on with a run that was cut off -------------------------------------------------------


class Journal:
    """What a run writes down as it goes, so that ``--resume`` can go on with it.

    ``paired.jsonl`` has a line for every answer. ``paired.run.json`` has what the lines do not say: how the questions
    were asked, and what the server counted in each arm. One start of this tool is a session of the run.
    """

    def __init__(self, report: kit.Report, questions: Questions, asked: dict):
        self.lines, self.file = report.path("jsonl"), report.path("run.json")
        self.questions = questions
        self.asked: dict = json.loads(json.dumps(clean(asked)))
        self.kept: dict[tuple[str, str], tuple[dict, dict]] = {}
        """The rows and the messages of earlier sessions, by arm and question."""
        self.earlier: dict[str, dict] = {}
        """What the server counted in them, by arm."""
        self.state = {"asked": self.asked, "sessions": [], "sent_again": 0, "counted": {}, "gsm8k": []}
        self.sink = None

    def resume(self) -> None:
        """Takes up what earlier sessions have written, or refuses to. Either way the files stay as they are for now."""
        where = f"--resume {self.lines.parent}"
        try:
            data = self.lines.read_bytes() if self.lines.exists() else b""
            if not data.strip():
                kit.log(f"{where}: no answer is there yet, so the run starts from its beginning")
                return
            state = json.loads(self.file.read_text(encoding="utf-8"))
            self.earlier = {arm: together([facts]) for arm, facts in state["counted"].items()}
            asked, there = state["asked"], state["asked"]["questions"]
            self.state = {
                **self.state, "sessions": [*state["sessions"]], "sent_again": state["sent_again"],
                "counted": dict(self.earlier), "gsm8k": [*map(str, state["gsm8k"])],
            }
            counts = [value for facts in self.earlier.values() for name, value in facts.items() if name != "modes"]
            numbers = [*self.state["sessions"], self.state["sent_again"], *counts]
            if not self.state["sessions"] or not all(0 <= number < 2**53 for number in numbers):
                raise ValueError("no session wrote that")
        except FileNotFoundError:
            raise kit.UsageError(f"{where}: {self.file.name}, which says how the answers there were asked for, is "
                                 f"missing. {START_OVER}") from None
        except OSError as e:
            raise kit.UsageError(f"{where}: {e.strerror}") from e
        except (ArithmeticError, AttributeError, KeyError, RecursionError, TypeError, ValueError):
            raise kit.UsageError(f"{where}: {self.file.name} cannot be read. {START_OVER}") from None
        # Other questions follow from another seed or suite, which says more.
        if changed := changes({**asked, "questions": None}, {**self.asked, "questions": None}):
            raise kit.UsageError(f"{where}: {'; '.join(changed)}. {START_OVER}")
        if there != self.asked["questions"]:
            raise kit.UsageError(f"{where}: these were other questions: suites.py has changed since. {START_OVER}")
        self.read(data)

    def read(self, data: bytes) -> None:
        """The answers among the lines. What is no answer is asked for again: a line that nothing can be read from, and
        a request that failed. Of two answers to one question the later one counts."""
        known = {(arm.name, item.id): (arm, item) for arm in ARMS.values() for item in self.questions.of(arm)}
        broken, failed, twice, number = [], set(), 0, 0
        for number, line in enumerate(data.removesuffix(b"\n").split(b"\n"), 1):
            if not line.strip():
                continue
            try:
                found = json.loads(line.decode())
                key = found["arm"], found["id"]
                arm, item = known[key]
                # What the server gave up was once written down as an answer.
                if "error" in found and not found.get("malformed") or found.get("finish_reason") in kit.GAVE_UP:
                    failed.add(key)
                    continue
                answer = reread(self.questions, arm, item, found)
            except Exception:  # noqa: BLE001 - whatever is wrong with a line, its question can be asked again
                broken.append(number)
                continue
            twice += key in self.kept
            self.kept[key] = answer
        again = len(failed - self.kept.keys())
        said = [f"{len(self.kept)} answers are there"]
        if again:
            said.append(f"{again} requests that failed are sent again")
        if twice:
            said.append(f"{twice} answers were given twice, and the later one counts")
        if broken[-1:] == [number] and not data.endswith(b"\n"):
            said.append(f"line {broken.pop()}, the last, was cut off")
        if broken:
            shown = [*map(str, broken[:8]), *([f"{len(broken) - 8} more"] if len(broken) > 8 else [])]
            said.append(f"nothing can be read from line {join(shown)}")
        self.state["sent_again"] += again
        kit.log(f"going on with {self.lines}: {'; '.join(said)}")

    def __enter__(self) -> "Journal":
        """From here on the files are this session's. The lines come first: where there are none, no later session asks
        how they were made."""
        text = b"".join(self.line(ARMS[arm], *answer) for (arm, _), answer in self.kept.items())
        self.state["sessions"].append(int(time.time()))
        try:
            if not self.lines.exists() or self.lines.read_bytes() != text:
                write_whole(self.lines, text)
            write_whole(self.file, self.dump())
            self.sink = self.lines.open("ab")
        except OSError as e:
            where = e.filename2 or e.filename or f"--out-dir {self.lines.parent}"
            raise kit.UsageError(f"{where}: {e.strerror}") from e
        return self

    def __exit__(self, *_exc) -> None:
        with suppress(OSError):  # Every line was written out when it came, or its failure was reported then.
            self.sink.close()

    @staticmethod
    def line(arm: Arm, row: dict, message: dict) -> bytes:
        text = json.dumps(clean({"arm": arm.name, **row, "message": message}), ensure_ascii=False, allow_nan=False)
        return f"{text}\n".encode()

    def dump(self) -> bytes:
        return json.dumps(clean(self.state), ensure_ascii=False, allow_nan=False, indent=1).encode()

    def answered(self, arm: Arm) -> dict[str, dict]:
        """The rows of an arm that earlier sessions have, by question."""
        return {name: row for (way, name), (row, _) in self.kept.items() if way == arm.name}

    def add(self, arm: Arm, row: dict, message: dict) -> None:
        """Writes an answer down."""
        try:
            self.sink.write(self.line(arm, row, message))
            self.sink.flush()
        except OSError as e:
            raise kit.RunFailed(f"{self.lines} could not be written: {e.strerror}") from e

    def count(self, arm: Arm, facts: dict) -> dict:
        """Saves what the server has counted in an arm in this session. Returns it together with the earlier ones'."""
        whole = self.state["counted"][arm.name] = together([self.earlier.get(arm.name, {}), facts])
        try:
            write_whole(self.file, self.dump())
        except OSError as e:
            raise kit.RunFailed(f"{self.file} could not be written: {e.strerror}") from e
        return whole

    def gsm8k_of(self, arm: Arm, gsm8k: Gsm8k) -> list[dict] | None:
        """The rows that prod-bench wrote for an arm in an earlier session of this run, if they are all there."""
        if arm.name not in self.state["gsm8k"]:
            return None
        try:
            return gsm8k.rows_in(gsm8k.rows_of(arm, gsm8k.folder))
        except kit.RunFailed as e:
            kit.log(f"{arm.name}: GSM8K is asked again: {e}")
            return None

    def has_gsm8k(self, arm: Arm) -> None:
        """Notes that prod-bench is through with an arm. The next ``count`` saves it."""
        self.state["gsm8k"] = [*dict.fromkeys([*self.state["gsm8k"], arm.name])]

    def history(self) -> dict | None:
        """What the report says about earlier sessions; ``None`` if there was none."""
        if len(self.state["sessions"]) < 2:
            return None
        return {"sessions": self.state["sessions"], "kept": len(self.kept), "sent_again": self.state["sent_again"]}


START_OVER = "Choose another --out-dir, or start over with --overwrite instead"


@contextmanager
def only_one(folder: Path | None):
    """Keeps a second run out of an ``--out-dir``: it would take the files from under the first. The lock is the
    system's, so it is gone with the process, however that ends."""
    handle = None
    try:
        if folder is not None and fcntl is not None:
            with suppress(OSError):  # Not every file system has locks.
                handle = os.open(folder, os.O_RDONLY)
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise kit.UsageError(f"--out-dir {folder}: another run is writing there") from None
        yield
    finally:
        if handle is not None:
            os.close(handle)


def write_whole(path: Path, data: bytes) -> None:
    """Writes a file at one stroke: if this is cut short, the old one is still there."""
    fresh = path.with_name(f"{path.name}.tmp")
    with fresh.open("wb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    os.replace(fresh, path)


def asked_as(target: dict, args: argparse.Namespace, questions: Questions, gsm8k: Gsm8k | None,
             before: dict | None) -> dict:
    """All that shapes the answers of a run, and what they are compared with: ``--resume`` wants it unchanged. The
    server may have moved to another address, though, and what is applied at the end may be another: ``--must-see``,
    ``--gate`` and ``--label``."""
    server = {name: value for name, value in target.items() if name not in ("url", "mtp_k")}
    return {
        "server": server, **questions.config, "compare": sorted(args.compare), "gsm8k": gsm8k and gsm8k.config,
        "before": before and {name: before["about"][name] for name in ("label", "started_unix")},
    }


def changes(there, here, path: str = "") -> list[str]:
    """What differs between two configurations, name by name."""
    if isinstance(there, dict) and isinstance(here, dict):
        return [said for name in dict.fromkeys([*there, *here])
                for said in changes(there.get(name), here.get(name), f"{path}.{name}" if path else name)]
    return [] if there == here else [f"`{path}` was {suites.show(there)} there and is {suites.show(here)} here"]


# --- Whether an arm was what its name says ------------------------------------------------------

PROBES = {
    "json": suites.Item(
        "probe-json", "json", "probe", [{"role": "user", "content": "Say hello."}], None,
        schema=suites.record(number=suites.whole("any number")),
    ),
    "tools": suites.Item(
        "probe-tools", "tools", "probe", [{"role": "user", "content": "Call `paint` with the colour blue."}], None,
        tools=[{"name": "paint", "description": "Paints the wall.",
                "parameters": suites.record(colour=suites.one_of(("red", "green"), "the colour"))}],
    ),
}
"""Requests that lead a free model out of the schema: a greeting is no JSON, and blue is not on the list."""


def unheld(target: kit.Target, questions: Questions, suite: str) -> str | None:
    """Why the server does not hold replies to a schema; ``None`` if it does."""
    probe = PROBES[suite]
    try:
        reply, _ = target.client.post_patiently(kit.CHAT, target.body(**questions.body(probe, ARMS["held"])))
    except (ArithmeticError, MemoryError, ValueError) as e:  # A header that no client can follow.
        raise kit.RunFailed(f"{target.client.url}{kit.CHAT}: {type(e).__name__}: {e}") from e
    if reply.status in (400, 422):
        return f"the server refuses {'`response_format`' if suite == 'json' else 'strict tools'}: {complaint(reply)}"
    if reply.status != 200:
        raise kit.RunFailed(f"{target.client.url}{kit.CHAT}: {complaint(reply)}")
    try:
        message, finish, _ = parts_of(reply)
    except Malformed as e:
        return f"asked for {suite} that is held to a schema, the server sent something else: {e}"
    if finish == "length":
        return "the reply that should show whether the server holds it to a schema was cut off"
    if suite == "tools" and not message.get("tool_calls"):
        return "no call was made that could show whether the server holds calls to their schema"
    broken = suites.nonconforming(probe, message)
    return broken and f"the server does not hold {suite} to a schema: {broken}"


def cache_problem(evidence: dict) -> str | None:
    if not evidence:
        return "no cache usage evidence for the suite replies"
    if not evidence["eligible"]:
        return "no successful suite replies with which to judge cache usage"
    if evidence["valid"] != evidence["eligible"]:
        return (f"cache usage could be verified for {evidence['valid']:,} of {evidence['eligible']:,} successful suite replies "
                f"({evidence['missing']:,} missing, {evidence['invalid']:,} invalid)")
    return None


def lacking(axis: str, served: dict) -> str | None:
    """Why the served arm did not have what an axis takes away, by the server's own counters; ``None`` if it had it."""
    if axis == "k":
        if served.get("drafted") is None:
            return "the server does not say how many tokens it drafts"
        if not served["drafted"]:
            return "the engine drafted nothing on its own"
    if axis == "streams":
        if served.get("mean_batch") is None:
            return "the server does not say how many requests it runs at once"
        if served["mean_batch"] < served["streams"] / 2:
            return f"only {served['mean_batch']:.2f} requests ran at once on average, not {served['streams']}"
    if axis == "cache":
        evidence = served.get("cache_evidence", {})
        if why := cache_problem(evidence):
            return why
        if (share := cached_share(evidence)) < CACHED:
            return f"only {100 * share:.0f} % of the prompts came from the cache"
    return None


def spoiled(axis: str, plain: dict) -> str | None:
    """Why the other arm was not without it, or cannot be known to have been; ``None`` if it was."""
    if axis == "k":
        if plain.get("drafted") is None:
            return "the server did not say afterwards how many tokens it had drafted: was it started anew?"
        if plain["drafted"]:
            return f"the server drafted {plain['drafted']:,} tokens although it was asked for none"
    if axis == "streams":
        if plain.get("mean_batch") is None:
            return "the server did not say afterwards how many requests it had run at once: was it started anew?"
        if plain["mean_batch"] > 1.05:
            return f"{plain['mean_batch']:.2f} requests ran at once in the arm of one: the server had other clients"
    if axis == "cache":
        evidence = plain.get("cache_evidence", {})
        why = cache_problem(evidence)
        reasons = []
        if cached := evidence.get("cached_tokens"):
            reasons.append(f"{cached:,} tokens came from the cache although it was to be passed by")
        if why:
            reasons.append(why)
        if reported := evidence.get("unverified_cached_tokens"):
            reasons.append(f"{reported:,} cached tokens reported without a valid usage pair")
        return "; ".join(reasons) or None
    return None


def cached_share(facts: dict) -> float:
    return facts["cached_tokens"] / facts["prompt_tokens"] if facts["prompt_tokens"] else 0.0


# --- Pairing ------------------------------------------------------------------------------------


def suite_of(row: dict) -> str:
    return row["id"].partition("-")[0]


def pair(plain: list[dict], changed: list[dict], alpha: float) -> dict:
    """The questions that both ways were asked, one by one.

    One that failed the plain way says nothing and is left out. One that failed the changed way is wrong. One that is
    undecided either way is left out too, but for its text, and named.
    """
    there = {row["id"]: row for row in plain if "error" not in row}
    asked = [(there[row["id"]], row) for row in changed if row["id"] in there]
    both = [(a, b) for a, b in asked if not (a.get("undecided") or b.get("undecided"))]
    lost = [b["id"] for a, b in both if a["right"] and not b["right"]]
    gained = [b["id"] for a, b in both if b["right"] and not a["right"]]
    p = kit.mcnemar_exact(len(lost), len(gained))
    worse, better = (p < alpha and len(more) > len(fewer) for more, fewer in ((lost, gained), (gained, lost)))
    # Where nothing was lost, what changed sides is noise, and as much of it was to be expected each way.
    churn = (len(lost) + len(gained)) / (2 * len(both)) if both else 0.0
    return {
        "items": len(both), "plain_right": sum(a["right"] for a, _ in both),
        "changed_right": sum(b["right"] for _, b in both), "lost": lost, "gained": gained, "p": p, "alpha": alpha,
        "worse": worse, "better": better,
        "visible_loss": None if worse or better or not both else kit.detectable_loss(len(both), churn, alpha),
        "undecided": [b["id"] for a, b in asked if a.get("undecided") or b.get("undecided")],
        "texts": sum("error" not in b for _, b in asked),
        "changed_text": [b["id"] for a, b in asked if "error" not in b and a["text"] != b["text"]],
    }


def compare(axis: Axis, plain: dict, changed: dict) -> dict:
    """All questions together at ``ALPHA``, and each suite at its part of it. So an axis on which nothing was lost is
    called worse in 5 % of runs at most: half of what the two-sided tests let through is on the side of a gain."""
    names = list(dict.fromkeys(map(suite_of, changed["rows"])))
    shared = [name for name in names if any(suite_of(row) == name for row in plain["rows"])]

    def only(rows: list[dict], *kept: str) -> list[dict]:
        return [row for row in rows if suite_of(row) in kept]

    whole = pair(only(plain["rows"], *shared), only(changed["rows"], *shared), ALPHA)
    kit.log(f"{axis.about}: lost {len(whole['lost'])}, gained {len(whole['gained'])}, {p_of(whole)}")
    return {
        "all": whole,
        "suites": {
            name: pair(only(plain["rows"], name), only(changed["rows"], name), ALPHA / len(shared)) for name in shared
        },
        "spoiled": spoiled(axis.name, plain["facts"]),
    }


def worse_in(found: dict) -> list[str]:
    """Where answers were lost by more than chance."""
    return [name for name, one in (("all suites together", found["all"]), *found["suites"].items()) if one["worse"]]


# --- An earlier run -----------------------------------------------------------------------------


def comparable(row: dict) -> bool:
    """Whether a row of an earlier report has what a comparison takes from it."""
    judged = isinstance(row.get("right"), bool) and isinstance(row.get("text"), str)
    return isinstance(row["id"], str) and "digest" in row and (judged or "error" in row)


def load_before(path: str, questions: Questions, gsm8k: Gsm8k | None, dry: bool) -> dict:
    """The served arm of an earlier report, if it asked the same questions in the same way."""
    file = Path(path) / "paired.json" if os.path.isdir(path) else Path(path)
    try:
        report = clean(json.loads(file.read_bytes()))
        served = {name: report["results"]["arms"]["served"][name] for name in ("rows", "facts")}
        if not all(map(comparable, served["rows"])):
            raise ValueError("a row lacks something")
        config, why = report["config"], unlike(report, questions, gsm8k, dry)
        # It may be from when a reply that was cut off could be right. GSM8K has a rule of its own.
        budgets, limit = questions.settings.suites, kit.count_of(report["target"], "max_model_len")
        pools = report["target"].get("server") == "sparkplug"
        served["rows"] = [
            settle(row, budgets[suite_of(row)], limit or questions.settings.context, pools=pools)
            if suite_of(row) in suites.SUITES and "error" not in row else row for row in served["rows"]
        ]
        asked_gsm8k = config.get("gsm8k") and config["gsm8k"]["sha256"]
        before = {**served, "about": {
            "label": report["label"], "started_unix": int(report["started_unix"]), "target": report["target"],
            "extra_body": config["extra_body"],
            "lacks_gsm8k": bool(gsm8k and not asked_gsm8k),
        }}
        # The comparison and the page are tried out on it now. What they miss would otherwise cost a whole arm.
        pair(before["rows"], before["rows"], ALPHA)
        spoiled("before", before["facts"])
        about_before({}, before)
    except OSError as e:
        raise kit.UsageError(f"--before {file}: {e.strerror or e}") from e
    except (ArithmeticError, AttributeError, KeyError, RecursionError, TypeError, ValueError):
        raise kit.UsageError(f"--before {file}: not a report of paired_eval.py with its first arm finished") from None
    if why:
        raise kit.UsageError(f"--before {file}: {why}")
    return before


def unlike(report: dict, questions: Questions, gsm8k: Gsm8k | None, dry: bool) -> str | None:
    """Why an earlier run cannot be compared with this one; ``None`` if it can."""
    there, here = report["config"], questions.config
    if ((report["target"].get("x_sparkplug") or {}).get("arch") == model_settings.DRY) != dry:
        return "one of the two runs is a dry run on the mock server"
    # A shorter run asks the first questions of a longer one, and a field may be what is to be tried.
    for name in here:
        if name not in ("suites", "items", "questions", "max_tokens", "extra_body") and there[name] != here[name]:
            return f"`{name}` was {json.dumps(there[name])} there and is {json.dumps(here[name])} here"
    for suite, budget in here["max_tokens"].items():
        if there["max_tokens"].get(suite, budget) != budget:
            return f"`max_tokens` for {suite} was {there['max_tokens'][suite]}"
    rows = {row["id"]: row for row in report["results"]["arms"]["served"]["rows"]}
    for item in questions.items:
        if item.id not in rows:
            return f"{item.id} was not asked there"
        if rows[item.id]["digest"] != item.digest:
            return f"{item.id} was another question there: suites.py has changed since"
    if gsm8k and there.get("gsm8k") and there["gsm8k"]["sha256"] != gsm8k.config["sha256"]:
        return "GSM8K was another file there"
    return None


# --- Verdicts -----------------------------------------------------------------------------------


def points(share: float | None) -> str:
    return "–" if share is None else f"{100 * share:.1f}"


def p_of(found: dict) -> str:
    return "p < 0.0001" if found["p"] < 0.0001 else f"p = {found['p']:.4f}"


def judge(axis: Axis, found: dict, must_see: float, off: str | None) -> kit.Gate:
    """Whether answers were lost on an axis. ``off`` is why this run is not judged at all."""
    whole = found["all"]
    lost, gained, share = len(whole["lost"]), len(whole["gained"]), whole["visible_loss"]
    value = f"{whole['items']} questions, lost {lost}, gained {gained}, {p_of(whole)}"
    if whole["better"]:
        value += ": better, and more than chance"
    if share is not None:
        value += f"; a loss of {points(share)} points would show in 80 % of runs"
    criterion = (
        f"{axis.about}: no loss by exact McNemar, at {ALPHA} over all or {ALPHA}/{len(found['suites']) or 1} in a "
        f"suite, and one of {must_see:g} points would show"
    )

    def verdict(verdict: str, reason: str | None = None) -> kit.Gate:
        return kit.Gate(f"answers@{axis.name}", criterion, value, verdict, reason)

    if off:
        return verdict(kit.UNJUDGED, off)
    if where := worse_in(found):
        return verdict(kit.FAIL, f"answers were lost in {join(where)}")
    if found["spoiled"]:
        return verdict(kit.UNJUDGED, found["spoiled"])
    if unsure := whole["undecided"]:
        return verdict(kit.UNJUDGED, f"nobody can say whether {len(unsure)} replies were whole, the first of them "
                                     f"that to {unsure[0]}")
    if whole["better"]:
        return verdict(kit.PASS)
    if share is None or 100 * share > must_see:
        cure = "raise --items" if whole["items"] else "none was answered both ways"
        return verdict(kit.UNJUDGED, f"too few questions to see a loss of {must_see:g} points: {cure}")
    if whole["plain_right"] < share * whole["items"]:
        return verdict(kit.UNJUDGED, f"only {whole['plain_right']} answers were right to begin with")
    return verdict(kit.PASS)


def judge_text(axis: Axis, found: dict, off: str | None) -> kit.Gate:
    """Whether the engine wrote the same text both ways, as sparkplug promises."""
    changed, texts = found["all"]["changed_text"], found["all"]["texts"]
    verdict, reason = kit.PASS, None
    if off or found["spoiled"]:
        verdict, reason = kit.UNJUDGED, off or found["spoiled"]
    elif changed:
        verdict, reason = kit.FAIL, f"changed: {', '.join(changed[:8])}{' …' if len(changed) > 8 else ''}"
    elif not texts:
        verdict, reason = kit.UNJUDGED, "no question was answered both ways"
    return kit.Gate(
        f"same-text@{axis.name}", f"{axis.about}: the same text to the letter (ARCHITECTURE §7.2, I8)",
        f"{texts - len(changed)} of {texts} texts are the same", verdict, reason,
    )


def judge_all(
    target: kit.Target, arms: dict, compared: dict, unasked: dict[str, str], must_see: float, off: str | None,
) -> list[kit.Gate]:
    gates = []
    for name, found in compared.items():
        gates.append(judge(AXES[name], found, must_see, off))
        if AXES[name].same_text and target.is_sparkplug:
            gates.append(judge_text(AXES[name], found, off))
    for name, reason in unasked.items():
        gates.append(kit.Gate(f"answers@{name}", AXES[name].about, "not compared", kit.UNJUDGED, reason))
    if "held" in arms:
        # A reply that was cut off, or never came, has not been looked at.
        whole = [row for row in arms["held"]["rows"] if "broken" in row]
        broken = [row for row in whole if row["broken"]]
        verdict = kit.UNJUDGED if off or not whole else kit.FAIL if broken else kit.PASS
        reason = f"{broken[0]['id']}: {broken[0]['broken']}" if broken else None if whole else "no reply was whole"
        gates.append(kit.Gate(
            "conforms@constraint", "every held reply that was not cut off conforms to its schema",
            f"{len(whole) - len(broken)} of {len(whole)} do", verdict, off or reason,
        ))
    if unsure := [(name, row) for name, arm in arms.items() for row in arm["rows"] if row.get("undecided")]:
        name, row = unsure[0]
        gates.append(kit.Gate(
            "whole-replies", "of every reply that looks right it is known whether it was cut off",
            f"{len(unsure)} may have been", kit.UNJUDGED, off or f"{name} {row['id']}: {row['detail']}",
        ))
    failed = {name: arm["facts"]["failed"] for name, arm in arms.items() if arm["facts"]["failed"]}
    asked = sum(arm["facts"]["requests"] for arm in arms.values())
    errors = [row for arm in arms.values() for row in arm["rows"] if "error" in row]
    value = f"{sum(failed.values())} of {asked:,} failed"
    if malformed := sum("malformed" in row for row in errors):
        value += f", {malformed} of them with a reply that is no chat completion"
    gates.append(kit.Gate(
        "requests", "no request failed", value,
        kit.UNJUDGED if off or not asked else kit.FAIL if failed else kit.PASS,
        off or (f"in {join([*failed])}; the first was {errors[0]['id']}: {errors[0]['error']}" if failed else
                None if asked else "nothing was asked"),
    ))
    return gates


# --- The report ---------------------------------------------------------------------------------


join = suites.join


def answer(compared: dict, gates: list[kit.Gate], saved: bool, stopped: str | None) -> str:
    """The first line of the report: whether the answers got worse."""
    verdicts = {gate.id: gate for gate in gates}
    out = [f"**The run stopped before its end**: {stopped}."] if stopped else []
    if stopped and saved:
        out.append("The same command with `--resume` goes on with it.")
    if found := compared.get("before"):
        gate, whole = verdicts["answers@before"], found["all"]
        counts = (f"Of {whole['items']} questions, {len(whole['lost'])} were right before and are wrong now, and "
                  f"{len(whole['gained'])} the other way round ({p_of(whole)}).")
        if worse_in(found):
            out.append(f"**The answers got worse**, in {join(worse_in(found))}. {counts}")
        elif gate.verdict == kit.PASS and whole["better"]:
            out.append(f"**The answers got better.** {counts}")
        elif gate.verdict == kit.PASS:
            out.append(f"**The answers did not get worse.** {counts} A loss of {points(whole['visible_loss'])} points "
                       "would have shown in 80 % of runs.")
        else:
            out.append(f"**Not judged whether the answers got worse**: {gate.reason}. {counts}")
    else:
        kept = " This report can be the one: give it to a later run with `--before`." if saved else ""
        out.append(f"**Whether the answers got worse takes a run from before the change** (`--before`).{kept}")
    others = [name for name in compared if name != "before"]
    if worse := [name for name in others if worse_in(compared[name])]:
        out.append(f"**Answers are lost** {join([AXES[name].way for name in worse])}.")
    if fine := [name for name in others if verdicts[f"answers@{name}"].verdict == kit.PASS]:
        out.append(f"None are lost {join([AXES[name].way for name in fine])}.")
    if broken := [gate for gate in gates if gate.verdict == kit.FAIL and not gate.id.startswith("answers@")]:
        out.append(f"**Something else failed**: {join([gate.id for gate in broken])}.")
    return " ".join(out)


def mark_of(one: dict) -> str:
    return " **worse**" if one["worse"] else " better" if one["better"] else ""


def render(
    first: str, target: dict, arms: dict, compared: dict, skipped: dict[str, str], before: dict | None,
    history: dict | None = None,
) -> str:
    """The Markdown page."""
    page = [first]
    rows = [
        [
            AXES[name].about if suite == "all" else "", suite, one["items"], one["changed_right"], one["plain_right"],
            len(one["lost"]), len(one["gained"]), p_of(one).removeprefix("p = ") + mark_of(one),
            points(one["visible_loss"]), f"{one['texts'] - len(one['changed_text'])} of {one['texts']}",
        ]
        for name, found in compared.items() for suite, one in (("all", found["all"]), *found["suites"].items())
    ]
    if rows:
        page.append(kit.table([
            "Compared", "Suite", "Questions", "Right", "Against", "Lost", "Gained", "p",
            "Loss that would show (points)", "Same text",
        ], rows))
        page.append(
            "*Right* counts for the first way named, *Against* for the second. *Lost* are right the second way and "
            "wrong the first. Where nothing was found, the table has the smallest loss that so many questions, with as "
            "much coming and going as there was here, would have shown in 80 % of runs."
        )
    page.append(f"The server: {build_of(target)}.{about_before(target, before) if before else ''}")
    if history:
        page.append(about_sessions(history))
    page += (f"Not compared: {AXES[name].about}. {reason[0].upper()}{reason[1:]}." for name, reason in skipped.items())
    page.append(kit.table(
        ["Arm", "What", "At once", "Requests", "Failed", "429s", "Right", "Prompt tokens", "From cache",
         "Answer tokens", "Time (s)", "Mean batch", "Drafts kept"],
        [arm_row(name, arm) for name, arm in arms.items()],
    ))
    wrong = {name: Counter(reason_of(row) for row in arm["rows"] if not row["right"]) for name, arm in arms.items()}
    if reasons := sum(wrong.values(), Counter()):
        page.append(kit.table(["What was wrong", *arms], [
            [reason, *(wrong[name][reason] or None for name in arms)] for reason, _ in reasons.most_common()
        ]))
    if lost := lost_rows(arms, compared):
        page.append(kit.table(["Lost", "Question", "Why it is wrong"], lost[:20]))
        if len(lost) > 20:
            page.append(f"{len(lost) - 20} more are in the JSON report.")
    return "\n\n".join(page)


def build_of(target: dict) -> str:
    own, build = target.get("x_sparkplug") or {}, target.get("build_info") or {}
    known = {"build": build.get("git_sha"), "recipe": own.get("recipe"), "K": own.get("mtp_k")}
    said = [f"{name} `{value}`" for name, value in known.items() if value is not None]
    return ", ".join(said) or str(target.get("server", "unknown"))


def moment(unix: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(unix))


def about_sessions(history: dict) -> str:
    """That a run was gone on with, and what was asked twice because of it."""
    sessions, again = history["sessions"], history["sent_again"]
    out = (f"This run took {len(sessions)} sessions (`--resume`): the first began at {moment(sessions[0])}, and "
           f"{history['kept']:,} answers are from before the last one.")
    if again:
        out += f" {again:,} requests that had failed in an earlier one were sent again, and only the last try counts."
    return out


def about_before(target: dict, before: dict) -> str:
    there = before["about"]
    out = f" The run before, `{there['label']}` of {moment(there['started_unix'])}: {build_of(there['target'])}."
    build = (target.get("build_info") or {}).get("git_sha")
    if build and build == (there["target"].get("build_info") or {}).get("git_sha"):
        out += " **That is the same build as now**, so only a flag can have changed. Is the new one running?"
    if there["extra_body"]:
        out += f" Its requests had {json.dumps(there['extra_body'])} in them."
    if there["lacks_gsm8k"]:
        out += " GSM8K was not asked then, so this comparison leaves it out."
    return out


def reason_of(row: dict) -> str:
    if "error" in row:
        return "a malformed reply" if "malformed" in row else "the request failed"
    return row["reason"] or ""


def arm_row(name: str, arm: dict) -> list:
    facts, rows = arm["facts"], arm["rows"]
    kept = facts.get("acceptance")
    evidence = facts.get("cache_evidence")
    cache = "unknown" if evidence is not None and cache_problem(evidence) else f"{100 * cached_share(evidence or facts):.0f} %"
    return [
        name, ARMS[name].about, facts["streams"], f"{facts['requests']:,}", facts["failed"], facts["refusals"],
        f"{sum(row['right'] for row in rows)} of {len(rows)}", f"{facts['prompt_tokens']:,}",
        cache, f"{facts['completion_tokens']:,}", kit.number(facts["wall_s"]),
        kit.number(facts.get("mean_batch"), 2), None if kept is None else f"{100 * kept:.0f} %",
    ]


def lost_rows(arms: dict, compared: dict) -> list[list]:
    out = []
    for name, found in compared.items():
        rows = {row["id"]: row for row in arms[AXES[name].changed]["rows"]}
        for one in found["all"]["lost"]:
            detail = rows[one].get("error") or f"{rows[one]['reason']}: {rows[one]['detail']}"
            out.append([AXES[name].way, one, detail])
    return out


# --- What a run asks for ------------------------------------------------------------------------


def prompt_text(item: suites.Item) -> str:
    return "\n".join([*(json.dumps(tool) for tool in item.tools), *(one["content"] for one in item.messages)])


def answer_text(item: suites.Item) -> str:
    solution = item.solution()
    return "\n".join([solution["content"] or "", *(call["name"] + call["arguments"] for call in solution["calls"])])


def tokens_to_read(items: list[suites.Item], cached: bool) -> int:
    """About how many prompt tokens an arm computes. With the cache, a document is read once up to its last anchor."""
    total, seen = 0, set()
    for item in items:
        tokens = suites.about_tokens(prompt_text(item))
        if cached and item.document and item.document in seen:
            tokens -= suites.about_tokens(item.document) // 4096 * 4096
        seen.add(item.document)
        total += tokens
    return total


def plan(questions: Questions, arms: list[Arm], streams: int, gsm8k_items: int) -> str:
    rows = []
    for arm in arms:
        items = questions.of(arm)
        more = gsm8k_items if arm.gsm8k else 0
        budgets = [questions.settings.suites[item.suite] for item in items]
        rows.append([
            arm.name, arm.about, 1 if arm.alone else streams, len(items) * (2 if arm.primed else 1) + more,
            tokens_to_read(items, arm.primed), sum(suites.about_tokens(answer_text(item)) for item in items),
            ANSWER_TOKENS * (len(items) + more), sum(budgets) + more * questions.settings.suites.get("gsm8k", 0),
        ])
    totals = ["all", "", None, *(sum(row[column] for row in rows) for column in range(3, 8))]
    header = ["Arm", "What", "At once", "Requests", "Prompt tokens to read", "Answer tokens: right answers alone",
              f"{ANSWER_TOKENS} an answer", "the most"]
    shown = [[*row[:3], *(f"{value:,}" for value in row[3:])] for row in [*rows, totals]]
    notes = (
        f"{len(questions.items)} questions of {join(questions.config['suites'])}, for {questions.settings.title}. "
        "[ESTIMATE: token counts by `suites.about_tokens`, 6 to 7 % above NemoChonk's tokenizer in prompts of known "
        f"length; {ANSWER_TOKENS} is what an answer of GSM8K-300 took (docs/M2_NOTES.md §10), with more reasoning than "
        "the suites ask for]"
    )
    if gsm8k_items:
        notes += f" GSM8K's {gsm8k_items} prompts are not in the prompt tokens."
    return f"{notes}\n\n{kit.table(header, shown)}"


# --- Command line -------------------------------------------------------------------------------

OWN_FIELDS = kit.OWN_FIELDS | frozenset("""tools tool_choice response_format max_tokens max_completion_tokens
    temperature seed reasoning_effort x_mtp_k x_cache stream_options n""".split())
"""What the arms and the suites set themselves."""


def comparisons(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    if names == ["none"]:
        return []
    if unknown := set(names) - set(model_settings.COMPARISONS):
        raise argparse.ArgumentTypeError(f"there is no {', '.join(sorted(unknown))}")
    return list(dict.fromkeys(names))


def points_to_see(text: str) -> float:
    """So many of the 100 points there are to lose. No run is large enough to see a loss of none."""
    try:
        value = float(text)
    except ValueError:
        value = math.nan
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number of points above 0 and up to 100")
    return value


def suite(text: str) -> str:
    if text not in suites.SUITES:
        raise argparse.ArgumentTypeError(f"there is no suite {text}; there is {', '.join(suites.SUITES)}")
    return text


def arguments(argv: list[str] | None) -> argparse.Namespace:
    p = kit.parser("Asks the same questions in two ways and says whether answers were lost.")
    every = ",".join(model_settings.COMPARISONS)
    p.add_argument("--before", metavar="REPORT", help="an earlier run's --out-dir or paired.json, to compare with")
    p.add_argument("--compare", type=comparisons, default=comparisons(every), metavar="LIST",
                   help=f"what to switch, or none (default: {every})")
    p.add_argument("--profile", default="auto", metavar="NAME",
                   help="a file of models/ or a path (default: by what the server serves)")
    p.add_argument("--suites", type=kit.list_of(suite), default=[*suites.SUITES], metavar="LIST",
                   help=f"(default: {','.join(suites.SUITES)})")
    p.add_argument("--items", type=kit.positive, default=suites.ITEMS, help="questions a suite (default: %(default)s)")
    p.add_argument("--seed", type=int, default=suites.SEED, help="another asks other questions (default: %(default)s)")
    p.add_argument("--document-tokens", type=kit.positive, default=suites.DOCUMENT_TOKENS, metavar="N",
                   help="about how long the documents of `quote` are (default: %(default)s)")
    p.add_argument("--streams", type=kit.positive, default=8, help="questions at a time (default: %(default)s)")
    p.add_argument("--sampling", choices=("greedy", "stock"), default="greedy",
                   help="temperature 0, or what the model's makers advise, with a seed (default: %(default)s)")
    p.add_argument("--effort", help="reasoning_effort (default: the profile's)")
    p.add_argument("--must-see", type=points_to_see, default=MUST_SEE, metavar="POINTS",
                   help="nothing passes that could have missed a loss of so many points (default: %(default)g)")
    p.add_argument("--gsm8k", metavar="FILE", help="also ask GSM8K's test set, through prod-bench")
    p.add_argument("--prod-bench", metavar="BINARY", default="prod-bench", help="(default: %(default)s)")
    p.add_argument("--gsm8k-items", type=kit.positive, default=GSM8K_ITEMS, metavar="N", help="(default: %(default)s)")
    p.add_argument("--reference-only", action="store_true",
                   help="allow a recipe that the model's file does not list as judged; nothing is judged then")
    p.add_argument("--plan", action="store_true", help="say how many requests and tokens this takes, and ask nothing")
    p.add_argument("--resume", action="store_true",
                   help="go on with the run in --out-dir that was cut off, and ask only what has no answer there. A "
                        "run that was not like this one is refused, and nothing is deleted, even with --overwrite")
    args = p.parse_args(argv)
    if own := OWN_FIELDS & args.extra_body.keys():
        p.error(f"--extra-body: {', '.join(sorted(own))} is set by the runs themselves")
    if args.gsm8k and "ignore_eos" in args.extra_body:
        p.error("--extra-body: prod-bench asks GSM8K, and does not take ignore_eos")
    if args.resume and not args.out_dir:
        p.error("--resume goes on with what is in --out-dir: name it")
    return args


def reported(args: argparse.Namespace) -> kit.Report:
    """The report of this run. The files that ``--resume`` goes on with are not in its way."""

    def there(name: str) -> bool:
        return bool(args.out_dir) and os.path.exists(os.path.join(args.out_dir, name))

    going_on = args.resume and there("paired.jsonl")
    try:
        return kit.Report("paired", argparse.Namespace(**{
            **vars(args), "label": args.label and clean(args.label), "overwrite": args.overwrite or going_on,
        }))
    except kit.UsageError as e:
        if not args.resume and not args.overwrite and there("paired.run.json"):
            raise kit.UsageError(f"{e}, or go on with that run by --resume") from None
        raise


def reached(args: argparse.Namespace) -> kit.Target:
    """The server that is asked. What it says of itself goes into reports, so it is cleaned at once."""
    target = kit.target_of(args)
    try:
        target.entry = clean(target.entry, DOWN)
    except RecursionError:
        raise kit.RunFailed(f"{target.client.url}/v1/models: the reply is no list of models") from None
    return target


DRY_RUN = "a dry run on the mock server"


def check_server(target: kit.Target, args: argparse.Namespace, settings: model_settings.Settings) -> str | None:
    """Refuses a server that this run cannot be made on. Returns why the run is not judged, if it is not."""
    limit = target.max_model_len or settings.context
    longest = max(args.document_tokens, suites.SHORTEST_DOCUMENT)
    if "quote" in args.suites and limit < longest + settings.suites["quote"] + 500:
        instead = "choose a smaller --document-tokens"
        if args.document_tokens <= suites.SHORTEST_DOCUMENT:
            instead = f"leave out `quote`, whose documents have {suites.SHORTEST_DOCUMENT:,} at least"
        raise kit.UsageError(f"the server takes {limit} tokens: {instead}")
    if args.gsm8k and target.client.tls:
        raise kit.UsageError("--gsm8k: prod-bench speaks http:// only, not https://")
    if target.max_concurrency and target.max_concurrency < args.streams:
        raise kit.UsageError(f"the server runs {target.max_concurrency} requests at once: give --streams that many")
    if target.x_sparkplug.get("arch") == model_settings.DRY:
        return DRY_RUN
    recipe = target.x_sparkplug.get("recipe")
    recipe = None if recipe is None else str(recipe)
    why = settings.not_judged(recipe)
    if why and not args.reference_only:
        raise kit.UsageError(f"`{recipe}` is not a judged recipe of {settings.title}: {why}. --reference-only runs it "
                             "all the same, and judges nothing")
    return f"for reference only: `{recipe}` is not a judged recipe" if why else None


def choose(target: kit.Target, args: argparse.Namespace, questions: Questions) -> tuple[list[Axis], dict, dict]:
    """The axes to compare; those that do not apply, and those that this server cannot be judged on, with the reasons.
    What can be known before the first question is found out here, because an arm takes long."""
    axes, skipped, unasked = [], {}, {}
    for name in args.compare:
        applies = questions.settings.comparisons[name]
        if applies is not True:
            skipped[name] = applies
        elif name == "streams" and args.streams == 1:
            skipped[name] = "--streams is 1"
        elif name in ("k", "cache") and not target.is_sparkplug:
            skipped[name] = "only sparkplug can be asked for it"
        elif name == "k" and target.x_sparkplug.get("mtp_k") == 0:
            unasked[name] = "the server was started with K = 0"
        elif name == "constraint" and (why := no_constraint(target, args.suites, questions)):
            unasked[name] = why
        else:
            axes.append(AXES[name])
    return axes, skipped, unasked


def no_constraint(target: kit.Target, asked: list[str], questions: Questions) -> str | None:
    held = [name for name in asked if name in suites.CONSTRAINED]
    if not held:
        return "neither tools nor json is asked"
    return "; ".join(why for name in held if (why := unheld(target, questions, name))) or None


@kit.cli
def main(argv: list[str] | None = None) -> int:
    args = arguments(argv)
    if args.plan:
        settings = model_settings.named("nemochonk-nano" if args.profile == "auto" else args.profile)
        # As `choose`, as far as it needs no server: one stream at a time is the arm `alone` already.
        asked = [name for name in args.compare if not (name == "streams" and args.streams == 1)]
        wanted = {"served", *(AXES[name].arm for name in asked if settings.comparisons[name] is True)}
        arms = [arm for name, arm in ARMS.items() if name in wanted]
        kit.say(plan(Questions(args, settings), arms, args.streams, args.gsm8k_items if args.gsm8k else 0))
        return kit.OK
    report = reported(args)
    with only_one(report.out_dir):
        return run(args, report)


def run(args: argparse.Namespace, report: kit.Report) -> int:
    """Asks, compares and reports. Returns the exit code."""
    target = reached(args)
    settings = model_settings.of(target) if args.profile == "auto" else model_settings.named(args.profile)
    questions = Questions(args, settings)
    questions.meet(target)
    off = check_server(target, args, settings)
    gsm8k = Gsm8k(args, settings.suites["gsm8k"], report.out_dir) if args.gsm8k else None
    before = load_before(args.before, questions, gsm8k, off == DRY_RUN) if args.before else None
    # Asked now, because at the end of a run that stops there may be no server to ask.
    described = clean(target.describe())
    journal = None
    if report.out_dir:
        journal = Journal(report, questions, asked_as(described, args, questions, gsm8k, before))
        if args.resume:
            journal.resume()
    axes, skipped, unasked = choose(target, args, questions)

    arms: dict[str, dict] = {}
    compared: dict[str, dict] = {}
    stopped: BaseException | None = None
    with journal or nullcontext():
        try:
            arms["served"] = run_arm(target, questions, ARMS["served"], args.streams, journal, gsm8k)
            if before:
                compared["before"] = compare(AXES["before"], before, arms["served"])
            for axis in sorted(axes, key=lambda axis: [*ARMS].index(axis.arm)):
                if why := lacking(axis.name, arms["served"]["facts"]):
                    unasked[axis.name] = why
                    continue
                arms[axis.arm] = run_arm(target, questions, ARMS[axis.arm], args.streams, journal, gsm8k)
                compared[axis.name] = compare(axis, arms[axis.plain], arms[axis.changed])
        except (Exception, KeyboardInterrupt) as e:
            if journal:
                kit.log(f"what was answered is in {journal.lines}: the same command with --resume goes on from there")
            if not arms:
                raise
            # What is known by now took minutes to find out, so it is still reported, whatever went wrong.
            stopped = e
            left = [axis.name for axis in axes if axis.name not in compared and axis.name not in unasked]
            unasked.update(dict.fromkeys(left, "the run stopped before it"))

    compared = {name: compared[name] for name in AXES if name in compared}
    said = stopped and ("interrupted" if isinstance(stopped, KeyboardInterrupt) else str(stopped) or repr(stopped))
    gates = judge_all(target, arms, compared, unasked, args.must_see, off)
    first = answer(compared, gates, report.out_dir is not None, said)
    history = journal and journal.history()
    config = {**questions.config, "compare": args.compare, "must_see": args.must_see,
              "reference_only": args.reference_only, "gsm8k": gsm8k and gsm8k.config, "settings": asdict(settings)}
    results = {"answer": first, "arms": arms, "compared": compared, "skipped": skipped, "unasked": unasked,
               "before": before and before["about"], "stopped": said, "resumed": history}
    page = render(first, described, arms, compared, skipped, before, history)
    report.finish(described, clean(config), clean(results), gates, page)
    if stopped:
        raise stopped
    return kit.exit_code(gates, args.gate)


if __name__ == "__main__":
    sys.exit(main())
